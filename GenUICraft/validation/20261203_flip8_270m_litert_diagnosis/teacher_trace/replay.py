"""Compare the first differing decoded choices against the step-6400 W8 forward."""
import argparse
import csv
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "training" / "src"))
from ir_training.qat.fake_quant import QATSpec, fake_quantize_weight

SOURCE = "96cd453c03ef304d90f1ca488e045898aa11ca6e5babef96e90b17f4357c5f46"
MATERIALIZED = "693b4e4d279e6e15b35402cf11daa03b16c1be756d37a792593d81a7a190d1d1"
TOKENIZER = "daab2354f8a74e70d70b4d1f804939b68a8c9624dd06cb7858e52dd8970e9726"
CONFIG = "875fdc5b8d013995bbca13583e123a771dff5008bb3209f478ee42842b68957b"
REQUESTS = "039e66b779370617ebe7304dbb0bfa24ec893f5350e768c5df09404051f77f2c"
FIELDS = ("case", "backend", "status", "prefix_len", "gguf_id", "litert_id", "teacher_top_id",
          "teacher_top_margin", "gguf_below_best", "litert_below_best")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reference(checkpoint):
    weights = checkpoint / "model.safetensors"
    digest = file_hash(weights)
    if digest not in (SOURCE, MATERIALIZED) or file_hash(checkpoint / "config.json") != CONFIG:
        raise ValueError("Expected the original step-6400 checkpoint or its verified W8 forward weights.")
    model = AutoModelForCausalLM.from_pretrained(
        str(checkpoint), local_files_only=True, dtype=torch.float32, attn_implementation="sdpa",
    ).eval()
    if digest == MATERIALIZED:
        return model
    spec = QATSpec.from_config(yaml.safe_load((checkpoint / "training_config.yaml").read_bytes()))
    with weights.open("rb") as f:
        prefix = f.read(8)
        header = f.read(struct.unpack("<Q", prefix)[0])
    entries = json.loads(header)
    entries.pop("__metadata__", None)
    state = model.state_dict()
    proof = hashlib.sha256(prefix + header)
    for name in sorted(entries, key=lambda k: entries[k]["data_offsets"][0]):
        tensor = state[name]
        if tensor.ndim == 2:
            for block in tensor.split(1024):
                block.copy_(fake_quantize_weight(block, spec))
        proof.update(memoryview(tensor.contiguous().numpy()).cast("B"))
    if proof.hexdigest() != MATERIALIZED:
        raise ValueError("Materialized QAT weights differ from the audited W8 reference.")
    return model


def response(args, arm, case):
    path = args.results / arm / (case + ".json")
    if path.is_file():
        return json.loads(path.read_bytes())["text"]
    if arm == "gguf_npu":
        return json.loads((args.gguf_npu_archive / (case + ".json")).read_bytes())["content"]
    if arm == "litert_npu":
        return (args.litert_npu_archive / (case + ".out")).read_bytes().decode()
    raise FileNotFoundError(path)


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(3)
    if file_hash(args.requests) != REQUESTS or file_hash(args.checkpoint / "tokenizer.json") != TOKENIZER:
        raise ValueError("Frozen request or checkpoint tokenizer hash differs.")
    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    model = load_reference(args.checkpoint)
    with args.scores.open(encoding="utf8", newline="") as stream:
        hashes = {(r["backend"], r["id"]): r["raw_sha256"] for r in csv.DictReader(stream)}
    table = []
    for line in args.requests.read_bytes().splitlines():
        record = json.loads(line)
        case = record["id"]
        histories = {}
        for backend in ("cpu", "gpu", "npu"):
            texts = []
            for fmt in ("gguf", "litert"):
                arm = f"{fmt}_{backend}"
                text = response(args, arm, case)
                if hashlib.sha256(text.encode()).hexdigest() != hashes[arm, case]:
                    raise ValueError(f"Output identity changed for {arm}/{case}")
                texts.append(text)
            row = {"case": case, "backend": backend}
            table.append(row)
            if texts[0] == texts[1]:
                row["status"] = "byte-identical"
                continue
            a, b = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
            common = min(len(a), len(b))
            index = next((i for i in range(common) if a[i] != b[i]), common)
            if index == common:
                row["status"] = "prefix-only"
                continue
            if backend == "npu":
                actual = json.loads((args.gguf_npu_archive / (case + ".json")).read_bytes())
                if actual["content"] != texts[0]:
                    raise ValueError(f"Archived NPU raw text differs for {case}")
                if actual["tokens"][:index + 1] != a[:index + 1]:
                    row["status"] = "noncanonical-gguf-prefix"
                    continue
            row.update(status="divergence", prefix_len=index, gguf_id=a[index], litert_id=b[index])
            histories.setdefault(tuple(a[:index]), []).append(row)
        for prefix, rows in histories.items():
            ids = torch.tensor([record["input_ids"] + list(prefix)])
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
            values, indices = logits.topk(2)
            for row in rows:
                row.update(teacher_top_id=int(indices[0]), teacher_top_margin=float(values[0] - values[1]),
                           gguf_below_best=float(values[0] - logits[row["gguf_id"]]),
                           litert_below_best=float(values[0] - logits[row["litert_id"]]))
    if len(table) != 150:
        raise ValueError("Incomplete 50-prompt by 3-backend comparison.")
    with args.output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "requests", "results", "gguf-npu-archive", "litert-npu-archive", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--scores", type=Path, default=HERE.parents[1] / "20261203_flip8_270m_cool_comparison/bixby_scores.csv")
    evaluate(parser.parse_args())
