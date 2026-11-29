"""Compare the first prefill-to-decode handoff against the selected dense checkpoint."""

from __future__ import annotations

import hashlib

import numpy as np


def checkpoint_logits(checkpoint, ids):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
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


def split_logits(sections, checkpoint, request, cache_length, first_id):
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
    executor = sampling_executor.Executor(config)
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
    state = executor.decode_step(
        state, token_ids_override=np.array([[first_id]], np.int32)
    )
    state = executor.decode_step(state)
    return list(state.logits[0])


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
