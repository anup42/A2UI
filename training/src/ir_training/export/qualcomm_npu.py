"""Opt-in SM8850 LiteRT-LM export from the selected, dense trained checkpoints."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import mmap
import platform
import random
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import tomllib

from ir_training.common.config import load_yaml
from ir_training.common.jsonl import read_jsonl, write_jsonl
from ir_training.data.bixby50 import validate_source_only_rows
from ir_training.eval.golden_set import load_fixed_golden_rows
from ir_training.eval.prepared_contract import checked_preparation_manifest, file_sha256
from ir_training.export import qualcomm_parity
from ir_training.export.gemma4_text_compat import NPU_LITERT_TORCH_VERSION
from ir_training.export.litertlm_inspector import inspect_litertlm
from ir_training.export.litertlm_mtp import find_model_section
from ir_training.export.qualcomm_rope import preserve_rotary_positions
from ir_training.pipeline.deployment_recovery import deployment_lock

TRAINING = Path(__file__).resolve().parents[3]
BIXBY = TRAINING / "data/eval/bixby50_v1"
TEMPLATE = TRAINING / "configs/export/gemma4_e2b_training_minijinja.jinja"
SOC = "SM8850"
TARGET = "tf_lite_prefill_decode"
EMBEDDER = "tf_lite_embedder"
PER_LAYER = "tf_lite_per_layer_embedder"
PACKAGE = "model.litertlm"
REQUESTS = "bixby50_requests.jsonl"
SPLIT = "bixby50.jsonl"
PARITY = "checkpoint_parity.json"
OUTPUT_TOKENS = 4000
CALIBRATION_STEPS = 128
QAIRT_BUILD = "2.50.0.260828"
VERSIONS = {
    "litert-torch": NPU_LITERT_TORCH_VERSION,
    "transformers": "5.16.1",
    "ai-edge-litert": "2.3.0",
    "ai-edge-litert-sdk-qualcomm": "2.3.0",
    "litert-lm-builder": "0.18.1",
    "ai-edge-quantizer": "0.10.0",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_binding(
    profile: str, checkpoint: Path, config_path: Path
) -> tuple[dict, dict]:
    """Bind the existing training/merge receipts before allowing HF to load weights."""
    config = load_yaml(config_path)
    if (checkpoint / "adapter_config.json").exists() or not list(
        checkpoint.glob("model*.safetensors")
    ):
        raise ValueError("Expected a dense trained safetensors checkpoint")
    if profile == "270m":
        from ir_training.qat.gemma270m_w8 import validate_selected_270m_qat
        from ir_training.train.resume_contract import _verify_source_inventory

        receipt_path = checkpoint / "training_metadata.json"
        receipt = read_json(receipt_path)
        validate_selected_270m_qat(config, receipt, checkpoint)
        if (receipt.get("qat") or {}).get("true_fake_quant") is not True:
            raise ValueError("Missing 270M training-time QAT evidence")
        _verify_source_inventory(checkpoint, receipt)
    elif profile == "e2b":
        receipt_path = checkpoint / "qat_mtp_merge_metadata.json"
        receipt = read_json(receipt_path)
        if (
            read_json(checkpoint / "config.json").get("model_type") != "gemma4_text"
            or receipt.get("manifest_version") != 4
            or receipt.get("continued_qat_performed") is not True
            or receipt.get("qat_profile") != "gemma4_e2b_mobile_retained_scale_wna8o8"
            or not all(
                (receipt.get(key) or {}).get("verified") is True
                for key in (
                    "mobile_training_seed",
                    "mobile_qparams",
                    "training_run_metadata",
                )
            )
        ):
            raise ValueError(
                "Expected the official retained-mobile E2B QAT LoRA merge receipt"
            )
        weights = sorted(checkpoint.glob("model*.safetensors"))
        index = checkpoint / "model.safetensors.index.json"
        if index.is_file():
            weights.append(index)
        expected = receipt["merged_model_files"]
        actual = [
            {"path": p.name, "size": p.stat().st_size, "sha256": file_sha256(p)}
            for p in weights
        ]
        if sorted(actual, key=lambda x: x["path"]) != sorted(
            expected, key=lambda x: x["path"]
        ):
            raise ValueError(
                "E2B merged checkpoint inventory differs from its signed-off merge"
            )
    else:
        raise ValueError(f"Unknown NPU export profile {profile!r}")
    if file_sha256(config_path) != receipt.get("training_config_sha256"):
        raise ValueError("Training config differs from checkpoint provenance")
    return config, {
        "checkpoint_receipt_sha256": file_sha256(receipt_path),
        "config_sha256": file_sha256(checkpoint / "config.json"),
        "training_config_sha256": receipt["training_config_sha256"],
    }


def training_calibration(
    prepared: Path,
    manifest: dict,
    adapter,
    tokenizer,
    cache_length: int,
    reserved_paths: list[Path],
):
    """Deterministic sample of distinct training sources; never use evaluation prompts for calibration."""
    from ir_training.data.audit_filter import (
        _identity_keys_overlap,
        _row_identity_keys,
        _source_hashes,
        load_reserved_cohorts,
    )

    path = prepared / "train.jsonl"
    digest = file_sha256(path)
    if digest != manifest["splits"]["train"]["output_sha256"]:
        raise ValueError("Calibration train split differs from its preparation receipt")
    reserved = load_reserved_cohorts(reserved_paths)
    sample = []
    seen = set()
    rng = random.Random(8850)
    for row in read_jsonl(path):
        source = row.get("raw_response_text") or row["response_text"]
        source_digest = hashlib.sha256(source.encode("utf-8")).digest()
        if source_digest in seen:
            continue
        seen.add(source_digest)
        slot = len(sample) if len(sample) < 32 else rng.randrange(len(seen))
        if slot < 32:
            if (
                _identity_keys_overlap(_row_identity_keys(row), reserved["identities"])
                or _source_hashes(row) & reserved["responses"]
            ):
                raise ValueError("Held-out source in calibration training data")
            if slot == len(sample):
                sample.append(row)
            else:
                sample[slot] = row
    if len(sample) != 32:
        raise ValueError("Expected 32 distinct training sources for NPU calibration")
    prompts = []
    for row in sample:
        if row["messages"][-1]["role"] != "assistant":
            raise ValueError("Expected a supervised training row for calibration")
        prompt = adapter.format_example(
            row, tokenizer=tokenizer, include_assistant=False
        )
        ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        full = adapter.format_example(row, tokenizer=tokenizer, include_assistant=True)
        if not full.startswith(prompt):
            raise ValueError("Calibration prompt differs from the supervised training template")
        # SFT tokenizes the formatted assistant suffix separately, including its end-of-turn marker.
        answer_ids = list(tokenizer(full[len(prompt):], add_special_tokens=False)["input_ids"])
        if not ids or not answer_ids or len(ids) + len(answer_ids) > cache_length:
            raise ValueError("Supervised calibration sequence does not fit or align with the training prompt")
        prompts.append({"text": prompt, "input_ids": ids, "answer_ids": answer_ids})
    return prompts, {
        "train_sha256": digest,
        "sample_ids": [row["id"] for row in sample],
        "decode_steps_per_window": CALIBRATION_STEPS,
        "windows": "teacher_forced_opening_and_tail",
    }


def _calibrate_answers(original, calibration, *args, **kwargs):
    """Profile real training continuations including late rows, links and closing tags."""
    import numpy as np
    from litert_torch.generative.export_hf.experimental.calib import sampling_executor

    pending = {row["text"]: row for row in calibration}
    if len(pending) != len(calibration):
        raise ValueError("Duplicate formatted training prompt during calibration")

    def sample(executor, request, max_sample_step):
        row = pending.pop(request)
        answer = row["answer_ids"]
        width = min(max_sample_step, len(answer))
        for start in dict.fromkeys((0, max(width, len(answer) - width))):
            if start >= len(answer):
                continue
            state = executor.init_decode_state(request)
            if state.token_ids.tolist() != [row["input_ids"]]:
                raise ValueError("Calibration executor token IDs differ from training")
            ids = row["input_ids"] + answer[:start]
            state.token_ids = np.asarray([ids], dtype=np.int32)
            state.num_input_tokens = len(ids)
            state = executor.prefill_embeds(state)
            while not state.generate:
                state = executor.prefill_chunk(state)
            for token in answer[start:start + width]:
                state = executor.decode_step(state, token_ids_override=np.asarray([[token]], dtype=np.int32))
                state.logits = None  # Each vocabulary distribution is needed only for this step.
            del state
        return ["calibrated supervised continuation"]

    with patch.object(sampling_executor.Executor, "sample_text", sample):
        result = original(*args, enable_formatting=False, **kwargs)
    if pending:
        raise ValueError("Static calibration did not visit every selected training source")
    return result


def prepare_requests(profile: str, checkpoint: Path, config: dict, cache_length: int | None):
    from ir_training.eval.prepared_contract import (
        verify_golden_preparation,
        verify_loaded_evaluation_tokenizer,
    )
    from ir_training.models.registry import create_adapter
    from ir_training.pipeline.deployment_export import verify_deployment_template

    prepared = Path(config["run"]["dataset_dir"])
    manifest = checked_preparation_manifest(prepared)
    if profile == "270m":
        binding = (
            read_json(checkpoint / "training_metadata.json").get(
                "prepared_dataset_binding"
            )
            or {}
        )
        if binding.get("manifest_sha256") != file_sha256(prepared / "manifest.json"):
            raise ValueError("Prepared data differs from the selected 270M checkpoint")
    cohorts = config["final_evaluation_datasets"]
    reserved_paths = []
    for name in ("golden32", "golden35", "bixby50"):
        path = Path(cohorts[name]["split_path"])
        if file_sha256(path) != cohorts[name]["split_sha256"]:
            raise ValueError(f"Bound {name} split changed")
        reserved_paths.append(path)
    split = Path(cohorts["bixby50"]["split_path"])
    max_prompt = int(config["golden_eval"]["max_input_tokens"])
    binding = verify_golden_preparation(
        prepared,
        split,
        required_rows=50,
        max_sequence=int(config["training"]["max_seq_length"]),
        max_prompt=max_prompt,
        expected_kind="source_only_holdout",
    )
    if any(cohorts["bixby50"].get(key) != value for key, value in binding.items()):
        raise ValueError("Prepared Bixby50 differs from the original training run")
    rows = load_fixed_golden_rows(split, required_rows=50)
    validate_source_only_rows(rows, read_json(BIXBY / "benchmark_manifest.json"))
    model = dict(
        config["model"], tokenizer_source=str(checkpoint), model_source=str(checkpoint)
    )
    adapter = create_adapter(model)
    tokenizer = adapter.load_tokenizer()
    verify_loaded_evaluation_tokenizer(tokenizer, model, manifest)
    if profile == "e2b":
        verify_deployment_template(
            tokenizer,
            chat_template_kwargs=model.get("chat_template_kwargs"),
            examples=[row["messages"] for row in rows],
        )
    max_new = OUTPUT_TOKENS
    context_limit = int(model["max_context_tokens"])
    ceiling = context_limit if cache_length is None else cache_length
    if ceiling > context_limit:
        raise ValueError(
            "Requested static cache exceeds the checkpoint's trained model context"
        )
    if max_new <= 0 or max_new >= ceiling:
        raise ValueError(
            f"NPU evaluation requires {max_new} new tokens plus room for the prompt"
        )
    requests = []
    for row in sorted(rows, key=lambda item: item["id"]):
        prompt = adapter.format_example(
            row, tokenizer=tokenizer, include_assistant=False
        )
        ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        if not ids or len(ids) > max_prompt or len(ids) + max_new > ceiling:
            raise ValueError(
                f"{row['id']} requires {len(ids)} prompt + {max_new} output tokens "
                f"(prompt limit {max_prompt}, cache {ceiling})"
            )
        requests.append({"id": row["id"], "prompt": prompt, "input_ids": ids})
    calibration, calibration_proof = training_calibration(
        prepared, manifest, adapter, tokenizer, ceiling, reserved_paths
    )
    if cache_length is None:
        required = max(len(r["input_ids"]) + max_new for r in requests)
        for row in calibration:
            required = max(required, len(row["input_ids"]) + len(row["answer_ids"]))
        cache_length = (required + 127) // 128 * 128
        if cache_length > context_limit:
            raise ValueError("Aligned static cache exceeds the checkpoint's trained model context")
    return (
        requests,
        calibration,
        {
            "cache_length": cache_length,
            "max_input_tokens": max_prompt,
            "max_output_tokens": max_new,
            "calibration": calibration_proof,
            "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
            "bixby50_split_sha256": file_sha256(split),
            "bixby50_manifest_sha256": binding["manifest_sha256"],
        },
    )


def _dispatch_signatures(graph, schema) -> dict[str, int]:
    signatures = {}
    for i in range(graph.SignatureDefsLength()):
        sig = graph.SignatureDefs(i)
        name = sig.SignatureKey().decode()
        section = graph.Subgraphs(sig.SubgraphIndex())
        count = 0
        for j in range(section.OperatorsLength()):
            op = graph.OperatorCodes(section.Operators(j).OpcodeIndex())
            if (
                op.BuiltinCode() == schema.BuiltinOperator.CUSTOM
                and op.CustomCode() == b"DISPATCH_OP"
            ):
                count += 1
        if not count or name in signatures:
            raise ValueError(f"Invalid or uncompiled target signature {name!r}")
        signatures[name] = count
    if not {"prefill_128", "decode"} <= signatures.keys():
        raise ValueError("Missing compiled prefill or decode signature")
    return signatures


def _check_shared_cache_inputs(
    graph, *, stage: str, expected_kv: set[str] | None = None
) -> None:
    """The Android executor binds the same KV storage to prefill and decode."""
    contracts = {}
    for i in range(graph.SignatureDefsLength()):
        sig = graph.SignatureDefs(i)
        name = sig.SignatureKey().decode()
        if name not in {"prefill_128", "decode"}:
            continue
        subgraph = graph.Subgraphs(sig.SubgraphIndex())
        inputs = {}
        for j in range(sig.InputsLength()):
            port = sig.Inputs(j)
            key = port.Name().decode()
            if not key.startswith("kv_cache_"):
                continue
            if key in inputs:
                raise ValueError(f"{stage}: duplicate KV cache input {name}/{key}")
            tensor = subgraph.Tensors(port.TensorIndex())
            quant = tensor.Quantization()
            inputs[key] = (
                tensor.Type(),
                tuple(tensor.Shape(k) for k in range(tensor.ShapeLength())),
                tuple(quant.Scale(k) for k in range(quant.ScaleLength())) if quant else (),
                tuple(quant.ZeroPoint(k) for k in range(quant.ZeroPointLength())) if quant else (),
                quant.QuantizedDimension() if quant and quant.ScaleLength() > 1 else None,
            )
        contracts[name] = inputs
    if not contracts.get("decode") or "prefill_128" not in contracts:
        raise ValueError(f"{stage}: missing split-cache decode inputs or prefill signature")
    if expected_kv is not None and contracts["decode"].keys() != expected_kv:
        raise ValueError(f"{stage}: decode KV cache inputs differ from executor metadata")
    # Some prefill signatures omit unused cache inputs. Every exposed input
    # still needs compatible storage, even when no dispatch op consumes it.
    for key, contract in contracts["prefill_128"].items():
        if contract != contracts["decode"].get(key):
            raise ValueError(
                f"{stage}: Incompatible shared KV cache {key} in prefill_128 and decode "
                "(element type, shape or quantization differs)"
            )


def _omit_unused_prefill_cache(path: Path) -> None:
    """A dead FP32 prefill input must never bind the decoder's quantized KV buffer."""
    from ai_edge_litert import schema_py_generated as s

    with path.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as data:
        graph = s.Model.GetRootAsModel(data, 0)
        signatures = [graph.SignatureDefs(i) for i in range(graph.SignatureDefsLength())]
        (sig,) = [item for item in signatures if item.SignatureKey() == b"prefill_128"]
        (decode,) = [item for item in signatures if item.SignatureKey() == b"decode"]
        decoder = graph.Subgraphs(decode.SubgraphIndex())
        decode_shapes = {}
        for i in range(decode.InputsLength()):
            port = decode.Inputs(i)
            tensor = decoder.Tensors(port.TensorIndex())
            if port.Name().startswith(b"kv_cache_") and tensor.Type() == s.TensorType.INT16:
                decode_shapes[port.Name()] = tuple(tensor.ShapeAsNumpy())
        sub = graph.Subgraphs(sig.SubgraphIndex())
        if sum(item.SubgraphIndex() == sig.SubgraphIndex() for item in signatures) != 1:
            raise ValueError("Cannot edit a shared prefill subgraph")
        live = {sub.Outputs(i) for i in range(sub.OutputsLength())}
        live.update(sig.Outputs(i).TensorIndex() for i in range(sig.OutputsLength()))
        for j in range(sub.OperatorsLength()):
            op = sub.Operators(j)
            live.update(op.Inputs(i) for i in range(op.InputsLength()))
            live.update(op.Outputs(i) for i in range(op.OutputsLength()))
            live.update(op.Intermediates(i) for i in range(op.IntermediatesLength()))
        ports = [sig.Inputs(i) for i in range(sig.InputsLength())]
        dead = {
            port.TensorIndex() for port in ports
            if port.Name() in decode_shapes and port.TensorIndex() not in live
            and sub.Tensors(port.TensorIndex()).Type() == s.TensorType.FLOAT32
            and tuple(sub.Tensors(port.TensorIndex()).ShapeAsNumpy()) == decode_shapes[port.Name()]
        }
        if not dead:
            return
        indices = [sub.Inputs(i) for i in range(sub.InputsLength())]
        if sorted(indices) != sorted({p.TensorIndex() for p in ports}) or len(indices) != len(ports):
            raise ValueError("Ambiguous prefill input mapping")
        # Compact the two FlatBuffer vectors in place. Main graphs can exceed 2 GiB
        # and contain absolute external weight offsets. No table or payload may move.
        kept_indices = [i for i in indices if i not in dead]
        start = sub._tab.Vector(sub._tab.Offset(6))  # SubGraph.inputs: [int]
        struct.pack_into(f"<I{len(kept_indices)}i", data, start - 4, len(kept_indices), *kept_indices)
        start = sig._tab.Vector(sig._tab.Offset(4))  # SignatureDef.inputs: [TensorMap]
        kept_tables = [p._tab.Pos for p in ports if p.TensorIndex() not in dead]
        offsets = [target - (start + 4 * i) for i, target in enumerate(kept_tables)]
        struct.pack_into(f"<I{len(offsets)}I", data, start - 4, len(offsets), *offsets)


def inspect_npu_package(path: Path, profile: str) -> dict:
    from ai_edge_litert import schema_py_generated as schema
    from litert_lm_builder.runtime.proto import executor_metadata_pb2

    package = inspect_litertlm(path, inspect_tflite=False)
    required = [TARGET, EMBEDDER, "tf_lite_aux"]
    if profile == "e2b":
        required.append(PER_LAYER)
    sections = {name: find_model_section(package, name) for name in required}
    tflite = [s for s in package["sections"] if s["data_type_name"] == "TFLiteModel"]
    if len(tflite) != len(required) or any(
        not s["ordered_after_previous"] or not s["size"] for s in package["sections"]
    ):
        raise ValueError(
            "Expected a target-only split-cache package without duplicate or empty sections"
        )
    types = [s["data_type_name"] for s in package["sections"]]
    if (
        types.count("LlmMetadataProto") != 1
        or types.count("ExecutorMetadataProto") != 1
        or sum(types.count(t) for t in ("SP_Tokenizer", "HF_Tokenizer_Zlib")) < 1
    ):
        raise ValueError("Missing runtime metadata or tokenizer")
    helpers = {EMBEDDER: ("embedder",), "tf_lite_aux": ("cache_update", "mask", "rope")}
    if profile == "e2b":
        helpers[PER_LAYER] = ("per_layer_embedder",)
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
    ):
        metadata = next(
            s
            for s in package["sections"]
            if s["data_type_name"] == "ExecutorMetadataProto"
        )
        executor = executor_metadata_pb2.ExecutorMetadata.FromString(
            mapped[metadata["begin_offset"] : metadata["end_offset"]]
        ).llm_executor_metadata
        # E2B's final 20 layers share KV. Gemma 3 270M owns KV at every layer.
        layers = 15 if profile == "e2b" else 18
        expected_kv = {
            f"kv_cache_{kind}_{i}" for i in range(layers) for kind in ("k", "v")
        }
        if (
            executor.max_history_size <= 0
            or len(executor.state_buffers) != len(expected_kv)
            or {buf.decode_input_name for buf in executor.state_buffers} != expected_kv
        ):
            raise ValueError("Unexpected SM8850 executor KV cache layout")
        for name, section in sections.items():
            with memoryview(mapped)[
                section["begin_offset"] : section["end_offset"]
            ] as view:
                if bytes(view[4:8]) != b"TFL3":
                    raise ValueError(f"Invalid FlatBuffer in {name}")
                graph = schema.Model.GetRootAsModel(view, 0)
                if name == TARGET:
                    signatures = _dispatch_signatures(graph, schema)
                    _check_shared_cache_inputs(
                        graph, stage="Compiled SM8850 graph", expected_kv=expected_kv
                    )
                    if mapped.find(
                        f"v{QAIRT_BUILD}".encode("ascii"),
                        section["begin_offset"], section["end_offset"],
                    ) < 0:
                        raise ValueError(f"Target graph lacks QAIRT {QAIRT_BUILD} compiler identity")
                else:
                    expected = {
                        signature
                        for role in helpers[name]
                        for signature in (f"prefill_{role}_128", f"decode_{role}")
                    }
                    available = {
                        graph.SignatureDefs(i).SignatureKey().decode()
                        for i in range(graph.SignatureDefsLength())
                    }
                    if not expected <= available:
                        raise ValueError(
                            f"{name} lacks runtime signatures {sorted(expected - available)}"
                        )
    return {
        "sections": required,
        "dispatch_ops_per_signature": signatures,
        "compiled_cache_length": executor.max_history_size,
        "qairt_build": QAIRT_BUILD,
    }


def _quantize_sections(*, input_litertlm, output_litertlm, cache_length, verify_stage, **settings):
    """Keep the original package manifest, tokenizer and executor metadata through static PTQ."""
    import litert_lm_builder
    from ai_edge_litert import schema_py_generated as schema
    from litert_lm_builder import litertlm_peek
    from litert_torch.generative.export_hf.experimental.calib.quantize import quantize

    with tempfile.TemporaryDirectory(dir=Path(output_litertlm).parent) as tmp:
        unpacked = Path(tmp)
        litertlm_peek.peek_litertlm_file(str(input_litertlm), tmp, sys.stdout)
        manifest = unpacked / "model.toml"
        with manifest.open("rb") as stream:
            sections = {
                s["model_type"]: unpacked / s["data_path"]
                for s in tomllib.load(stream)["section"]
                if s["section_type"] == "TFLiteModel"
            }
        main, aux = sections["prefill_decode"], sections["aux"]
        verify_stage("float_split", sections)
        quantize(model_path=str(main), aux_model_path=str(aux), **settings)
        corrected_aux = aux.with_name(aux.name + ".rotary.tflite")
        preserve_rotary_positions(aux, aux.with_name(aux.name + ".quantized.tflite"), corrected_aux, cache_length)
        corrected_aux.replace(aux)
        main.with_name(main.name + ".quantized.tflite").replace(main)
        _omit_unused_prefill_cache(main)
        with (
            main.open("rb") as stream,
            mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
        ):
            graph = schema.Model.GetRootAsModel(mapped, 0)
            _check_static_quantization(graph, schema)
            _check_shared_cache_inputs(graph, stage="Quantized graph before Qualcomm compilation")
        verify_stage("w8a16_split", sections)
        builder = litert_lm_builder.LitertLmFileBuilder.from_toml_file(str(manifest))
        with Path(output_litertlm).open("wb") as output:
            builder.build(output)


def _check_static_quantization(graph, schema):
    """Require physical W8 constants and calibrated A16 tensors on every target signature."""
    if not graph.SignatureDefsLength():
        raise ValueError("Static quantization produced no target signatures")
    for i in range(graph.SignatureDefsLength()):
        sig = graph.SignatureDefs(i)
        subgraph = graph.Subgraphs(sig.SubgraphIndex())
        weight = activation = False
        for j in range(subgraph.TensorsLength()):
            tensor = subgraph.Tensors(j)
            quant = tensor.Quantization()
            if not quant or not quant.ScaleLength():
                continue
            buf = graph.Buffers(tensor.Buffer())
            stored = bool(buf.DataLength() or buf.Size())
            weight |= stored and tensor.Type() == schema.TensorType.INT8
            activation |= not stored and tensor.Type() == schema.TensorType.INT16
            if weight and activation:
                break
        if not (weight and activation):
            raise ValueError(
                f"Static W8/A16 tensors missing from {sig.SignatureKey()!r}"
            )


def _convert(
    profile: str,
    checkpoint: Path,
    work: Path,
    cache_length: int,
    calibration: list[dict],
    verify_stage,
    prepare_model,
):
    from litert_torch.generative.export_hf import export, export_utils
    from litert_torch.generative.export_hf.core import export_lib

    from ir_training.export.gemma4_text_compat import gemma4_text_export_context

    # Calibrate the float main graph. The host lookup tables can use W8 directly.
    def quantize_lookups(original):
        def wrapped(source, config, artifacts):
            return original(
                source,
                dataclasses.replace(config, quantization_recipe="dynamic_wi8_afp32"),
                artifacts,
            )

        return wrapped

    options = {}
    calib_dir = work / "calibration_inputs"
    write_jsonl(calib_dir / "train.jsonl", ({"text": r["text"]} for r in calibration))
    original_load = export_lib.load_model

    def load_qat_model(*args, **kwargs):
        artifacts = original_load(*args, **kwargs)
        prepare_model(artifacts.model)
        return artifacts

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(export_lib, "load_model", load_qat_model))
        stack.enter_context(
            patch.object(
                export_utils,
                "calib_func",
                functools.partial(_calibrate_answers, export_utils.calib_func, calibration),
            )
        )
        stack.enter_context(
            patch.object(export_utils, "quant_func", functools.partial(
                _quantize_sections, cache_length=cache_length, verify_stage=verify_stage
            ))
        )
        stack.enter_context(patch.object(tempfile, "tempdir", str(work)))
        if profile == "e2b":
            stack.enter_context(gemma4_text_export_context(qualcomm_npu=True))
            options["jinja_chat_template_override"] = str(TEMPLATE)
            # Fused projections read/concatenate weights directly and skip their distinct A8 edges.
            options.update(fuse_qkv=False, fuse_gate_up=False, use_swiglu_composite=False,
                           use_qkv_norm_rope_composite=False)
        for name in ("export_embedder_model", "export_additional_models"):
            stack.enter_context(
                patch.object(
                    export_lib, name, quantize_lookups(getattr(export_lib, name))
                )
            )
        export.export(
            model=str(checkpoint),
            output_dir=str(work),
            task="text_generation",
            aot_backend="qualcomm",
            aot_soc_model=SOC,
            use_litert_lm_compiler=True,
            calibration_dataset_dir=str(calib_dir),
            calibration_eval_task_names="train",
            max_calibration_decode_steps=CALIBRATION_STEPS,
            use_float_input_output_normalizer=profile == "270m",
            use_v2=False,
            model_dtype="float32",
            quantization_recipe="",
            cache_length=cache_length,
            prefill_lengths=[128],
            externalize_embedder=True,
            split_cache=True,
            enable_dynamic_shape=False,
            enable_gpu_dynamic_cache=False,
            enable_gpu_dynamic_prefill=False,
            export_vision_encoder=False,
            export_audio_encoder=False,
            bundle_litert_lm=True,
            trust_remote_code=False,
            **options,
        )


def export_checkpoint(
    profile: str,
    checkpoint: Path,
    training_config: Path,
    output: Path,
    cache_length: int | None,
    retained_export_report: Path | None = None,
    mobile_qparams: Path | None = None,
) -> Path:
    from ir_training.export.qualcomm_qat import bind_qat_model

    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise RuntimeError(
            "Qualcomm AOT compilation requires the isolated Linux x86-64 export environment"
        )
    for dist, expected in VERSIONS.items():
        actual = importlib.metadata.version(dist)
        if actual != expected:
            raise RuntimeError(f"Expected {dist}=={expected}, found {actual}")
    checkpoint, training_config, output = (
        checkpoint.resolve(),
        training_config.resolve(),
        output.resolve(),
    )
    if output.is_relative_to(checkpoint) or (
        cache_length is not None and (cache_length <= 128 or cache_length % 128)
    ):
        raise ValueError(
            "Use a separate output directory and a static cache length divisible by 128"
        )
    with deployment_lock(output):
        if output.exists():
            raise FileExistsError(output)
        config, provenance = checkpoint_binding(profile, checkpoint, training_config)
        requests, calibration, limits = prepare_requests(
            profile, checkpoint, config, cache_length
        )
        cache_length = limits["cache_length"]
        prepare_model, qat_identity = bind_qat_model(
            profile, checkpoint, config, retained_export_report, mobile_qparams)
        probe = requests[0]
        by_id = {r["id"]: r for r in requests}
        split = Path(config["final_evaluation_datasets"]["bixby50"]["split_path"])
        rows = {row["id"]: row for row in load_fixed_golden_rows(split, required_rows=50)}
        trace = {"source_id": probe["id"], "input_ids_sha256": qualcomm_parity.ids_hash(probe)}
        trace["gpu_control"] = qualcomm_parity.gpu_control(
            profile, provenance.get("checkpoint_receipt_sha256"), qat_identity, by_id)

        def verify_stage(stage, sections):
            executor = qualcomm_parity.load_split(sections, checkpoint, cache_length)
            observed = qualcomm_parity.split_logits(executor, probe, int(reference[0].argmax()))
            qualcomm_parity.compare_logits(stage, reference, observed, trace)
            qualcomm_parity.record_quality(stage, trace, by_id, rows, tokenizer, eos, OUTPUT_TOKENS,
                                           functools.partial(qualcomm_parity.split_tokens, executor))

        with tempfile.TemporaryDirectory(
            dir=output.parent, prefix=f".{output.name}-"
        ) as temp:
            staging = Path(temp)
            try:
                reference, tokenizer, eos = qualcomm_parity.reference_checks(
                    checkpoint, prepare_model, probe, trace, by_id, rows, OUTPUT_TOKENS)
                _convert(profile, checkpoint, staging, cache_length, calibration, verify_stage, prepare_model)
                qualcomm_parity.verified_first_id(trace, probe)
                for stage in ("checkpoint", "float_split", "w8a16_split"):
                    qualcomm_parity.check_quality_stage(trace, stage, by_id)
            except Exception as error:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=output.parent,
                    prefix=f"{output.name}-failed-", suffix=".json", delete=False,
                ) as failure:
                    json.dump({**provenance, "qat_source": qat_identity, **trace, "error": str(error)}, failure, indent=2)
                error.add_note(f"SM8850 checkpoint comparison saved to {failure.name}")
                raise
            artifact = staging / PACKAGE
            inspection = inspect_npu_package(artifact, profile)
            if inspection["compiled_cache_length"] != cache_length:
                raise ValueError(
                    "Compiled executor cache differs from the requested context length"
                )
            if (
                checkpoint_binding(profile, checkpoint, training_config)[1]
                != provenance
            ):
                raise ValueError("Checkpoint changed during export")
            deliverable = staging / "deliverable"
            deliverable.mkdir()
            artifact.rename(deliverable / PACKAGE)
            write_jsonl(deliverable / REQUESTS, requests)
            (deliverable / PARITY).write_text(json.dumps(trace, indent=2) + "\n", encoding="utf-8")
            for source, dest, digest in (
                (split, SPLIT, limits["bixby50_split_sha256"]),
                (
                    split.parent / "manifest.json",
                    "manifest.json",
                    limits["bixby50_manifest_sha256"],
                ),
            ):
                shutil.copyfile(source, deliverable / dest)
                if file_sha256(deliverable / dest) != digest:
                    raise ValueError(
                        f"Bixby50 scoring context changed during export: {dest}"
                    )
            receipt = {
                "format": "a2ui-sm8850-npu-v3",
                "soc": SOC,
                "profile": profile,
                "mtp": False,
                "compiler_input": "static_a16w8_main_w8_lookup",
                "qat_source": qat_identity,
                "versions": VERSIONS,
                **provenance,
                **limits,
                **inspection,
                "model_sha256": file_sha256(deliverable / PACKAGE),
                "requests_sha256": file_sha256(deliverable / REQUESTS),
                "checkpoint_parity_sha256": file_sha256(deliverable / PARITY),
            }
            (deliverable / "export.json").write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
            deliverable.rename(output)
    return output / PACKAGE
