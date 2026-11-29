"""Check the prefill/decode handoff and free-running Express quality before SM8850 AOT."""

from __future__ import annotations

import functools
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ir_training.generation_policy import closing_sentinel_end

QUALITY_IDS = ("BXP-001", "BXP-017", "BXP-033")
MAX_SCORE_DROP = 5.0  # Absolute raw v5.4 points across the fixed smoke cohort.


def gpu_control(profile, receipt, source, requests):
    path = (
        Path(__file__).resolve().parents[3]
        / "configs/export/sm8850_gpu_quality_controls.json"
    )
    control = json.loads(path.read_text(encoding="utf-8")).get(receipt)
    if control is not None:
        if profile != control["profile"] or (
            profile == "e2b"
            and source["gpu_package_sha256"] != control["gpu_model_sha256"]
        ):
            raise ValueError("GPU quality control model identity mismatch")
        for key, expected in control["cases"].items():
            if (
                hashlib.sha256(requests[key]["prompt"].encode()).hexdigest()
                != expected["prompt_sha256"]
            ):
                raise ValueError(f"GPU quality control prompt mismatch for {key}")
    return control


def check_gpu_quality(control, results, stage):
    for key, expected in (control or {}).get("cases", {}).items():
        actual = results[key]
        if (expected["raw_valid"] and not actual["raw_valid"]) or (
            not math.isfinite(actual["v5_4"])
            or expected["v5_4"] - actual["v5_4"] > MAX_SCORE_DROP
        ):
            raise ValueError(
                f"{stage}: {key} regressed against GPU control "
                f"(raw v5.4 {actual['v5_4']:.2f} vs {expected['v5_4']:.2f}, "
                f"strict {actual['raw_valid']} vs {expected['raw_valid']})"
            )


def reference_checks(checkpoint, prepare_model, probe, trace, requests, rows, budget):
    from transformers import AutoTokenizer

    from ir_training.generation_policy import preserve_generation_eos

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False
    )
    model = load_checkpoint(checkpoint)
    prepare_model(model)
    eos = preserve_generation_eos(model, tokenizer)
    reference = checkpoint_logits(model, probe["input_ids"])
    compare_logits("checkpoint", reference, reference, trace)
    record_quality(
        "checkpoint",
        trace,
        requests,
        rows,
        tokenizer,
        eos,
        budget,
        functools.partial(checkpoint_tokens, model),
    )
    return reference, tokenizer, eos


def load_checkpoint(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()


def checkpoint_logits(model, ids):
    import torch

    with torch.inference_mode():
        first = model(input_ids=torch.tensor([ids]), logits_to_keep=1, use_cache=True)
        logits = first.logits[0, -1].float()
        second = model(
            input_ids=logits.argmax().reshape(1, 1),
            past_key_values=first.past_key_values,
            logits_to_keep=1,
            use_cache=True,
        )
        return [logits.numpy(), second.logits[0, -1].float().numpy()]


def load_split(sections, checkpoint, cache_length):
    from litert_torch.generative.export_hf.experimental.calib import (
        loader,
        sampling_executor,
    )

    config = loader.load_models(
        model_path=str(sections["prefill_decode"]),
        embedder_model_path=str(sections["embedder"]),
        auxiliary_model_path=str(sections["aux"]),
        transformers_model_path=str(checkpoint),
        per_layer_embedder_model_path=str(sections["per_layer_embedder"])
        if "per_layer_embedder" in sections
        else None,
        spm_path=None,
        max_kv_cache_size=cache_length,
        enable_calibration=False,
    )
    return sampling_executor.Executor(config, stream_output=False)


def _prefill(executor, request):
    state = executor.init_decode_state(request["prompt"])
    if state.token_ids.tolist() != [request["input_ids"]]:
        raise ValueError(
            "Split executor token IDs differ from the selected checkpoint prompt"
        )
    state = executor.prefill_embeds(state)
    while not state.generate:
        state = executor.prefill_chunk(state)
    if int(state.time_step) != len(request["input_ids"]) - 1:
        raise ValueError("Split executor did not reach the last real prompt token")
    return state


def split_logits(executor, request, first_id):
    state = executor.decode_step(
        _prefill(executor, request), token_ids_override=np.array([[first_id]], np.int32)
    )
    state = executor.decode_step(state)
    return list(state.logits[0])


def checkpoint_tokens(model, request):
    import torch

    ids = torch.tensor([request["input_ids"]])
    cache = None
    while True:
        with torch.inference_mode():
            result = model(
                input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            logits = result.logits[0, -1]
            if not logits.isfinite().all():
                raise ValueError("Nonfinite QAT checkpoint logits")
            ids = logits.argmax().reshape(1, 1)
            cache = result.past_key_values
            token = int(ids.item())
            del result, logits
        yield token


def split_tokens(executor, request):
    state = _prefill(executor, request)
    while True:
        state = executor.decode_step(state)
        logits = state.logits[0, -1]
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite split model logits")
        token = int(logits.argmax())
        state.next_decode_token = np.asarray([[token]], dtype=np.int32)
        state.logits = None
        yield token


def quality_output(tokens, tokenizer, eos, budget, row):
    from ir_training.data.url_preprocess import restore_url_placeholders
    from ir_training.eval.generate import build_prediction_record
    from ir_training.eval.metrics import score_prediction

    ids, text, stop = [], "", "output_limit"
    for _, token in zip(range(budget), tokens):
        ids.append(token)
        if token in eos:
            stop = "eos"
            break
        text = tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        # Diagnose the broken checkpoint immediately, even if all three executors agree.
        prefix = text.lstrip()
        if prefix and not ("<a2ui>".startswith(prefix) or prefix.startswith("<a2ui>")):
            stop = "invalid_opening"
            break
        if "</a2ui>" in text and closing_sentinel_end(text) is not None:
            stop = "closed"
            break
    prediction = build_prediction_record(row, text)
    urls = prediction["url_map"]
    metrics = score_prediction(
        prediction["response_text"],
        None,
        restore_url_placeholders(prediction["raw_generated_text"], urls),
        metric_version="v5_4",
        intent=prediction["intent_bucket"] or prediction["intent"],
        assets=restore_url_placeholders(prediction["assets"], urls),
        expected_ui_contract=restore_url_placeholders(
            prediction["expected_ui_contract_v5_4"]
            or prediction["expected_ui_contract"],
            urls,
        ),
        expected_ui_contract_source=(
            prediction["expected_ui_contract_v5_4_source"]
            or prediction["expected_ui_contract_source"]
        ),
    )
    return {
        "token_ids": ids,
        "text": text,
        "stop": stop,
        "raw_valid": metrics["schema_valid_strict"],
        "v5_4": metrics["generation_reward_v5_4"],
    }


def check_quality_stage(trace, stage, requests):
    refs = trace["quality"]["checkpoint"]
    actual = trace["quality"][stage]
    if set(refs) != set(QUALITY_IDS) or set(actual) != set(QUALITY_IDS):
        raise ValueError(f"{stage}: incomplete SM8850 quality cohort")
    loss = 0.0
    for key in QUALITY_IDS:
        result, ref = actual[key], refs[key]
        if (
            result["prompt_sha256"] != ids_hash(requests[key])
            or not result["token_ids"]
            or result["stop"] not in ("eos", "closed")
            or not result["text"].lstrip().startswith("<a2ui>")
            or not math.isfinite(result["v5_4"])
            or not 0 <= result["v5_4"] <= 100
            or (ref["raw_valid"] and not result["raw_valid"])
            or (ref["stop"] == "closed" and result["stop"] != "closed")
        ):
            raise ValueError(
                f"{stage}: failed Express quality on {key} (stop={result['stop']}, "
                f"strict={result['raw_valid']}, v5.4={result['v5_4']:.2f})"
            )
        loss += ref["v5_4"] - result["v5_4"]
    if (
        not any(item["raw_valid"] for item in refs.values())
        or loss / len(refs) > MAX_SCORE_DROP
    ):
        raise ValueError(
            f"{stage}: insufficient strict Express quality or excessive raw v5.4 loss"
        )
    check_gpu_quality(trace.get("gpu_control"), actual, stage)


def record_quality(stage, trace, requests, rows, tokenizer, eos, budget, generate):
    results = trace.setdefault("quality", {}).setdefault(stage, {})
    for key in QUALITY_IDS:
        request = requests[key]
        result = quality_output(generate(request), tokenizer, eos, budget, rows[key])
        result["prompt_sha256"] = ids_hash(request)
        results[key] = result
        if stage != "checkpoint":
            a, b = trace["quality"]["checkpoint"][key]["token_ids"], result["token_ids"]
            result["first_different_token_index"] = next(
                (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None,
            )
        if result["stop"] == "invalid_opening":
            raise ValueError(
                f"{stage}: {key} generated {result['text']!r} instead of an Express opening"
            )
    check_quality_stage(trace, stage, requests)


def compare_logits(stage, reference, observed, report):
    """Record both distributions even on failure. Use identical history for the second step."""
    rows = []
    report[stage] = rows
    for ref, actual in zip(reference, observed, strict=True):
        if (
            actual.shape != ref.shape
            or actual.ndim != 1
            or actual.size < 5
            or not (np.isfinite(actual).all() and np.isfinite(ref).all())
        ):
            raise ValueError(f"{stage}: invalid next-token logits")
        order = np.argsort(actual)[-5:][::-1]
        rows.append(
            {
                "top_ids": order.tolist(),
                "top_logits": actual[order].astype(float).tolist(),
                "argmax": int(actual.argmax()),
                "expected": int(ref.argmax()),
                "max_abs_error": float(np.max(np.abs(ref - actual))),
            }
        )
    if len(rows) != 2 or any(r["argmax"] != r["expected"] for r in rows):
        raise ValueError(f"{stage}: checkpoint greedy token mismatch: {rows}")


def ids_hash(request):
    return hashlib.sha256(
        " ".join(map(str, request["input_ids"])).encode("ascii")
    ).hexdigest()


def verified_first_id(trace, request):
    if trace.get("source_id") != request["id"] or trace.get(
        "input_ids_sha256"
    ) != ids_hash(request):
        raise ValueError("Checkpoint parity prompt differs from the device prompt")
    steps = trace.get("checkpoint", [])
    expected = [row["argmax"] for row in steps]
    if len(expected) != 2 or any(type(i) is not int or i < 0 for i in expected):
        raise ValueError("Missing checkpoint next-token reference")
    for stage in ("checkpoint", "float_split", "w8a16_split"):
        actual = trace.get(stage, [])
        if [row["argmax"] for row in actual] != expected or [
            row["expected"] for row in actual
        ] != expected:
            raise ValueError(f"Missing or divergent checkpoint logits at {stage}")
    return expected[0]
