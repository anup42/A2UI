"""Recreate the selected QAT forward pass on the two disposable SM8850 export models."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import mmap
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ir_training.eval.prepared_contract import file_sha256
from ir_training.export.litertlm_inspector import inspect_litertlm
from ir_training.export.litertlm_mtp import find_model_section
from ir_training.qat.fake_quant import QATSpec, fake_quantize_weight
from ir_training.qat.mobile_qparams import MobileQParams

RETAINED_GATES = {
    "exact_205_key_buffer_bijection",
    "frozen_72_byte_exact",
    "official_retained_weight_scales_exact",
    "official_retained_a8_scales_exact",
    "zero_adapter_target_byte_exact",
    "restored_official_payload_target_byte_exact",
    "graph_layout_execution_identity",
    "package_parseable",
}


@torch.no_grad()
def _apply_w8(model, spec):
    embedding = model.get_input_embeddings().weight
    if embedding is not model.get_output_embeddings().weight:
        raise ValueError("270M input and output embeddings must share their W8 matrix")
    matrices = [param for param in model.parameters() if param.ndim == 2]
    if len(matrices) != 127:
        raise ValueError("Expected 126 projection matrices and one tied embedding")
    for weight in matrices:
        if weight.dtype != torch.float32 or weight.is_meta:
            raise ValueError("270M QAT requires materialized FP32 master weights")
        for rows in weight.split(1024):
            rows.copy_(fake_quantize_weight(rows, spec))


class RetainedLinear(torch.nn.Module):
    """Keep the two published A8 edges visible in the exported inference graph."""

    def __init__(self, linear, input_scale, output_scale):
        super().__init__()
        if not all(
            s is not None and math.isfinite(s) and s >= 0
            for s in (input_scale, output_scale)
        ):
            raise ValueError("Invalid retained activation scale")
        self.weight, self.bias = linear.weight, linear.bias
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.input_scale, self.output_scale = input_scale, output_scale

    @staticmethod
    def _srq(x, scale):
        # Scale is a verified immutable Python float, including the published zero bypass.
        return (x / scale).round().clamp(-128, 127) * scale if scale else x

    def forward(self, x):
        result = torch.nn.functional.linear(
            self._srq(x, self.input_scale), self.weight, self.bias
        )
        return self._srq(result, self.output_scale)


def _weight_from_buffer(packed, row, scales):
    bits, shape = row["bits"], tuple(row["shape"])
    count = math.prod(shape)
    if (
        bits not in (2, 4)
        or len(shape) != 2
        or min(shape) <= 0
        or tuple(scales.reshape(-1).shape) != (shape[0],)
        or len(packed) != (count * bits + 7) // 8
        or hashlib.sha256(packed).hexdigest() != row["packed_sha256"]
    ):
        raise ValueError(
            f"Retained weight bytes or scales differ for {row['hf_weight_key']}"
        )
    raw = np.frombuffer(packed, dtype=np.uint8)
    codes = np.empty(raw.size * (8 // bits), dtype=np.int8)
    sign = 1 << (bits - 1)
    for lane in range(8 // bits):
        unsigned = (raw >> (lane * bits)) & ((1 << bits) - 1)
        codes[lane :: 8 // bits] = (unsigned ^ sign).astype(np.int8) - sign
    return torch.from_numpy(codes[:count].reshape(shape)) * scales.reshape(-1, 1)


@torch.no_grad()
def _apply_retained(model, *, package, section, rows, qparams):
    from ai_edge_litert import schema_py_generated as schema

    begin, end = section["begin_offset"], section["end_offset"]
    with (
        package.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        graph = schema.Model.GetRootAsModel(data, begin)
        for key in (*rows, *qparams.frozen_activation_weight_keys()):
            path = key.removesuffix(".weight")
            linear = model.get_submodule(path)
            if not isinstance(linear, torch.nn.Linear) or linear.weight.is_meta:
                raise ValueError(f"Missing retained linear projection {path}")
            if key in rows:
                row = rows[key]
                index = row["official_buffer"]
                if (
                    not 0 < index < graph.BuffersLength()
                    or list(linear.weight.shape) != row["shape"]
                ):
                    raise ValueError(
                        f"Retained projection shape or buffer mismatch for {key}"
                    )
                buffer = graph.Buffers(index)
                if buffer.DataLength():
                    packed = buffer.DataAsNumpy().tobytes()
                elif (
                    0 < buffer.Offset() < buffer.Offset() + buffer.Size() <= end - begin
                ):
                    packed = data[
                        begin + buffer.Offset() : begin
                        + buffer.Offset()
                        + buffer.Size()
                    ]
                else:
                    raise ValueError(f"Missing retained projection buffer for {key}")
                scales = qparams.load_scale(
                    key,
                    weight_shape=tuple(linear.weight.shape),
                    bits=row["bits"],
                    group_size=None,
                )
                linear.weight.copy_(_weight_from_buffer(packed, row, scales))
            model.set_submodule(
                path,
                RetainedLinear(
                    linear,
                    qparams.activation_scale(key, "input"),
                    qparams.activation_scale(key, "output"),
                ),
            )


def bind_qat_model(profile, checkpoint, config, report_path=None, qparams_path=None):
    """Return one preparation function used by both HF and the actual LiteRT loader."""
    if profile == "270m":
        if report_path or qparams_path:
            raise ValueError("Retained export inputs apply only to E2B")
        spec = QATSpec.from_config(config)
        if (
            spec.weight_bits != 8
            or spec.activation_bits != 32
            or spec.quantizer != "ste_ai_edge"
            or spec.scale_mode != "dynamic"
            or not spec.weight_symmetric
            or not spec.weight_per_channel
            or spec.weight_axis != 0
            or spec.group_size
            or spec.exclude_modules
            or spec.module_quant_configs
            or spec.modules_to_not_convert
            or spec.module_group_sizes
            or not spec.quantize_embeddings
        ):
            raise ValueError("Unsupported 270M W8 QAT scope for SM8850")
        return functools.partial(_apply_w8, spec=spec), {
            "forward": "trained_per_row_w8_fp32"
        }

    report_path = (
        report_path
        or checkpoint.parent
        / "retained_scale_export/gemma4_retained_scale_code_only_report.json"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    merge = checkpoint / "qat_mtp_merge_metadata.json"
    merge_scales = json.loads(merge.read_text(encoding="utf-8"))["mobile_qparams"]
    identity = report["mobile_qparams_identity"]
    trained = report["trained_quantization"]
    if (
        report["mode"] != "retained_scale_code_only_v1"
        or report["passed"] is not True
        or report["executed"] is not True
        or trained["verified"] is not True
        or not RETAINED_GATES <= report["gates"].keys()
        or not all(v is True for v in report["gates"].values())
        or identity.get("verified") is not True
        or report["merged_checkpoint_identity"].get("verified") is not True
        or report["merged_checkpoint_identity"]["metadata_sha256"] != file_sha256(merge)
    ):
        raise ValueError("Retained GPU export is not bound to this verified E2B merge")
    package = report_path.parent / Path(report["output_litertlm"]).name
    package_hash = file_sha256(package)
    if package_hash != report["output_sha256"]:
        raise ValueError("Retained GPU package SHA-256 differs from its export receipt")
    qparams = MobileQParams((qparams_path or Path(identity["contract_path"])).resolve())
    for field in ("contract_sha256", "scale_storage_sha256"):
        if (
            getattr(qparams, field) != identity[field]
            or identity[field] != merge_scales[field]
        ):
            raise ValueError(f"Retained E2B {field} differs from merge or GPU export")
    section = find_model_section(
        inspect_litertlm(package, inspect_tflite=False), "tf_lite_prefill_decode"
    )
    telemetry = trained["telemetry"]
    rows = {r["hf_weight_key"]: r for r in telemetry}
    assignments = {
        (r["hf_weight_key"], r["buffer"], r["bits"])
        for r in report["scope"]["assignments"]
        if r["scope"] == "mutable_projection"
    }
    if (
        len(telemetry) != 205
        or set(rows) != set(qparams.trainable_projection_weight_keys())
        or {(k, r["official_buffer"], r["bits"]) for k, r in rows.items()}
        != assignments
        or len({r["official_buffer"] for r in telemetry}) != 205
        or Counter(r["bits"] for r in telemetry) != {2: 60, 4: 145}
        or len(qparams.frozen_activation_weight_keys()) != 70
        or any(
            section[k] != report["target_section"][k]
            for k in ("begin_offset", "end_offset")
        )
    ):
        raise ValueError("Expected the exact retained E2B W2/W4 and frozen A8 scope")
    return functools.partial(
        _apply_retained, package=package, section=section, rows=rows, qparams=qparams
    ), {
        "forward": "retained_gpu_codes_and_a8_edges",
        "gpu_package_sha256": package_hash,
        "retained_report_sha256": file_sha256(report_path),
        "contract_sha256": qparams.contract_sha256,
        "scale_storage_sha256": qparams.scale_storage_sha256,
    }
