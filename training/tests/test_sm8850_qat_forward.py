import copy
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ir_training.export import qualcomm_npu as npu
from ir_training.export import qualcomm_parity as parity

torch = pytest.importorskip("torch")
from ir_training.export import qualcomm_qat as qat
from ir_training.qat.fake_quant import QATSpec, fake_quantize_weight, mobile_srq_ste


def test_real_tied_w8_forward_materializes_the_training_grid_once():
    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(1030, 4)
    model.layers = torch.nn.ModuleList(
        torch.nn.Linear(4, 4, bias=False) for _ in range(126)
    )
    model.head = torch.nn.Linear(4, 1030, bias=False)
    model.head.weight = model.embedding.weight
    model.get_input_embeddings = lambda: model.embedding
    model.get_output_embeddings = lambda: model.head
    spec = QATSpec(quantizer="ste_ai_edge", activation_bits=32)
    before = model.embedding.weight.detach().clone()
    expected = fake_quantize_weight(before, spec)
    projected = fake_quantize_weight(model.layers[-1].weight, spec).detach()
    qat._apply_w8(model, spec)
    assert model.embedding.weight is model.head.weight
    assert not torch.equal(before, expected)
    assert torch.equal(model.head.weight, expected)
    assert torch.equal(model.layers[-1].weight, projected)
    model.head.weight = torch.nn.Parameter(before)
    with pytest.raises(ValueError, match="share"):
        qat._apply_w8(model, spec)


@pytest.mark.parametrize(
    ("bits", "packed", "codes"),
    [
        (2, bytes([0b01101100]), [0, -1, -2, 1]),
        (4, bytes([0x8F, 0x70]), [-1, -8, 0, 7]),
    ],
)
def test_gpu_projection_bytes_and_both_retained_edges_survive_export(
    tmp_path, bits, packed, codes
):
    import flatbuffers
    from ai_edge_litert import schema_py_generated as schema

    buf = schema.BufferT()
    buf.data = np.frombuffer(packed, dtype=np.uint8)
    graph = schema.ModelT()
    graph.buffers = [schema.BufferT(), buf]
    builder = flatbuffers.Builder(256)
    builder.Finish(graph.Pack(builder), file_identifier=b"TFL3")
    package = tmp_path / "selected.litertlm"
    package.write_bytes(b"prefix!" + builder.Output())
    section = {"begin_offset": 7, "end_offset": package.stat().st_size}
    scales = torch.tensor([0.125, 0.5])
    row = {
        "hf_weight_key": "proj.weight",
        "official_buffer": 1,
        "bits": bits,
        "shape": [2, 2],
        "packed_sha256": hashlib.sha256(packed).hexdigest(),
    }
    provider = SimpleNamespace(
        frozen_activation_weight_keys=lambda: ["frozen.weight"],
        activation_scale=lambda key, edge: 0.5 if edge == "input" else 0.125,
        load_scale=lambda *a, **kw: scales,
    )
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(2, 2, bias=False)
    model.frozen = torch.nn.Linear(2, 2, bias=False)
    frozen = model.frozen.weight.detach().clone()
    qat._apply_retained(
        model,
        package=package,
        section=section,
        rows={"proj.weight": row},
        qparams=provider,
    )
    expected = torch.tensor(codes).reshape(2, 2) * scales[:, None]
    assert torch.equal(model.proj.weight, expected)
    assert torch.equal(model.frozen.weight, frozen)
    x = torch.tensor([[0.76, -100.1]])

    def srq(v, s):
        return mobile_srq_ste(v, s, inference_forward=True)

    for layer, weight in [(model.proj, expected), (model.frozen, frozen)]:
        traced = torch.export.export(layer, (x,)).module()
        with torch.no_grad():
            assert torch.equal(
                traced(x), srq(torch.nn.functional.linear(srq(x, 0.5), weight), 0.125)
            )
    with pytest.raises(ValueError, match="bytes or scales"):
        qat._weight_from_buffer(bytes(len(packed)), row, scales)


def test_retained_package_is_bound_to_all_205_gpu_buffers(tmp_path, monkeypatch):
    merge = tmp_path / "qat_mtp_merge_metadata.json"
    identities = {"contract_sha256": "a" * 64, "scale_storage_sha256": "b" * 64}
    merge.write_text(json.dumps({"mobile_qparams": identities}))
    gpu = tmp_path / "gpu.litertlm"
    gpu.write_bytes(b"verified test package")
    rows = [
        {
            "hf_weight_key": f"proj.{i}",
            "bits": 2 if i < 60 else 4,
            "official_buffer": i + 1,
        }
        for i in range(205)
    ]
    provider = SimpleNamespace(
        **identities,
        trainable_projection_weight_keys=lambda: tuple(
            r["hf_weight_key"] for r in rows
        ),
        frozen_activation_weight_keys=lambda: tuple(f"frozen.{i}" for i in range(70)),
    )
    monkeypatch.setattr(qat, "MobileQParams", lambda path: provider)
    section = {
        "data_type_name": "TFLiteModel",
        "items": [{"key": "model_type", "value": "tf_lite_prefill_decode"}],
        "begin_offset": 4,
        "end_offset": 20,
    }
    monkeypatch.setattr(
        qat, "inspect_litertlm", lambda *a, **kw: {"sections": [section]}
    )
    assignments = [
        {
            "scope": "mutable_projection",
            "buffer": r["official_buffer"],
            "bits": r["bits"],
            "hf_weight_key": r["hf_weight_key"],
        }
        for r in rows
    ]
    report = {
        "mode": "retained_scale_code_only_v1",
        "passed": True,
        "executed": True,
        "gates": dict.fromkeys(qat.RETAINED_GATES, True),
        "merged_checkpoint_identity": {
            "verified": True,
            "metadata_sha256": qat.file_sha256(merge),
        },
        "mobile_qparams_identity": {
            "verified": True,
            **identities,
            "contract_path": "mock.json",
        },
        "trained_quantization": {"verified": True, "telemetry": rows},
        "target_section": section,
        "scope": {"assignments": assignments},
        "output_sha256": qat.file_sha256(gpu),
        "output_litertlm": str(gpu),
    }
    path = tmp_path / "gpu.json"
    path.write_text(json.dumps(report))
    prepare, proof = qat.bind_qat_model("e2b", tmp_path, {}, path)
    assert prepare.func is qat._apply_retained and proof[
        "gpu_package_sha256"
    ] == qat.file_sha256(gpu)
    assignments[0]["buffer"] = 299
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="exact retained"):
        qat.bind_qat_model("e2b", tmp_path, {}, path)
    gpu.write_bytes(b"different model package")
    with pytest.raises(ValueError, match="SHA-256"):
        qat.bind_qat_model("e2b", tmp_path, {}, path)


def test_wrong_merge_cannot_use_another_e2b_package(tmp_path):
    (tmp_path / "qat_mtp_merge_metadata.json").write_text(
        json.dumps({"mobile_qparams": {}})
    )
    report = tmp_path / "retained.json"
    report.write_text(
        json.dumps(
            {
                "mode": "retained_scale_code_only_v1",
                "passed": True,
                "executed": True,
                "trained_quantization": {"verified": True},
                "mobile_qparams_identity": {"verified": True},
                "gates": dict.fromkeys(qat.RETAINED_GATES, True),
                "merged_checkpoint_identity": {
                    "verified": True,
                    "metadata_sha256": "wrong",
                },
            }
        )
    )
    with pytest.raises(ValueError, match="not bound"):
        qat.bind_qat_model("e2b", tmp_path, {}, report)


def test_calibration_profiles_trained_opening_and_tail_and_restores_executor(
    monkeypatch,
):
    class Executor:
        def init_decode_state(self, request):
            return SimpleNamespace(token_ids=np.array([[9]]), generate=True)

        def prefill_embeds(self, state):
            seen.append(("prefill", state.token_ids.tolist()[0]))
            return state

        def decode_step(self, state, token_ids_override):
            seen.append(("decode", int(token_ids_override.item())))
            return state

        def sample_text(self, request, max_sample_step):
            raise AssertionError("Unexpected free-running calibration")

    module = SimpleNamespace(sampling_executor=SimpleNamespace(Executor=Executor))
    monkeypatch.setitem(
        sys.modules, "litert_torch.generative.export_hf.experimental.calib", module
    )
    seen, original = [], Executor.sample_text
    calibration = [
        {"text": "training", "input_ids": [9], "answer_ids": [1, 2, 3, 4, 5, 6]}
    ]

    def calibrate(enable_formatting):
        assert not enable_formatting
        Executor().sample_text("training", 2)

    npu._calibrate_answers(calibrate, calibration)
    assert seen == [
        ("prefill", [9]),
        ("decode", 1),
        ("decode", 2),
        ("prefill", [9, 1, 2, 3, 4]),
        ("decode", 5),
        ("decode", 6),
    ]
    assert Executor.sample_text is original
    with pytest.raises(ValueError, match="every selected"):
        npu._calibrate_answers(lambda **kwargs: None, calibration)


def test_two_token_agreement_is_insufficient_for_express_quality():
    requests = {k: {"input_ids": [1, 2]} for k in parity.QUALITY_IDS}
    refs = {
        k: {
            "token_ids": [3, 4, 5],
            "stop": "closed",
            "text": "<a2ui>ok</a2ui>",
            "prompt_sha256": parity.ids_hash(r),
            "raw_valid": True,
            "v5_4": 85.0,
        }
        for k, r in requests.items()
    }
    for change in (
        {"raw_valid": False},
        {"v5_4": 65.0},
        {"stop": "output_limit"},
        {"text": "LaptopLaptop"},
    ):
        actual = copy.deepcopy(refs)
        actual[parity.QUALITY_IDS[0]].update(change)
        with pytest.raises(ValueError, match="quality"):
            parity.check_quality_stage(
                {"quality": {"checkpoint": refs, "w8a16_split": actual}},
                "w8a16_split",
                requests,
            )


def test_quality_control_preserves_working_gpu_behavior_even_when_all_host_stages_agree(
    tmp_path,
):
    from ir_training.eval.qualcomm_npu import check_device_quality

    case = {"raw_valid": True, "v5_4": 92.4, "text": "<a2ui>weather</a2ui>"}
    host = dict.fromkeys(parity.QUALITY_IDS, case)
    trace = {
        "quality": {"w8a16_split": host},
        "gpu_control": {"cases": {parity.QUALITY_IDS[0]: case}},
    }
    rows = [
        {
            "id": key,
            "raw_generated_text": "Laptop",
            "raw_metrics": {
                "schema_valid_strict": False,
                "generation_reward_v5_4": 0.0,
            },
        }
        for key in parity.QUALITY_IDS
    ]
    npu.write_jsonl(tmp_path / "scored_predictions.jsonl", rows)
    with pytest.raises(ValueError, match="regressed against GPU control"):
        check_device_quality(tmp_path, trace, {})
    report = json.loads((tmp_path / "native_quality_vs_host.json").read_text())
    assert report["BXP-001"]["first_different_character_vs_w8a16"] == 0
    assert report["BXP-001"]["host_raw_valid"] and not report["BXP-001"]["raw_valid"]


def test_all_50_gpu_control_accepts_actual_gpu_and_rejects_actual_npu(tmp_path):
    import csv

    from ir_training.eval.qualcomm_npu import check_device_quality

    controls = npu.read_json(parity.GPU_CONTROLS)["native_bixby50"]
    receipt, control = next(iter(controls.items()))
    bound = {"profile": "270m", "checkpoint_receipt_sha256": receipt,
             "requests_sha256": control["requests_sha256"]}
    fixture = Path(__file__).resolve().parents[2] / "GenUICraft/validation/20261203_flip8_270m_cool_comparison/bixby_scores.csv"
    with fixture.open(encoding="utf-8") as stream:
        results = list(csv.DictReader(stream))
    host = {key: {"text": "", "v5_4": 0, "raw_valid": False} for key in parity.QUALITY_IDS}
    trace = {"quality": {"w8a16_split": host}}
    for backend in ("litert_gpu", "litert_npu"):
        rows = [{"id": r["id"], "raw_generated_text": "", "raw_metrics": {
            "schema_valid_strict": r["strict_raw"] == "True", "generation_reward_v5_4": float(r["raw_v5_4"])}}
                for r in results if r["backend"] == backend]
        assert len(rows) == 50
        npu.write_jsonl(tmp_path / "scored_predictions.jsonl", rows)
        if backend == "litert_gpu":
            check_device_quality(tmp_path, trace, bound)
        else:
            with pytest.raises(ValueError, match="25.01, strict 14/50"):
                check_device_quality(tmp_path, trace, bound)
    with pytest.raises(ValueError, match="binding differs"):
        check_device_quality(tmp_path, trace, {**bound, "requests_sha256": "different"})
    npu.write_jsonl(tmp_path / "scored_predictions.jsonl", rows[:-1])
    with pytest.raises(ValueError, match="all 50 scored IDs"):
        check_device_quality(tmp_path, trace, bound)


def test_real_weather_scorer_rejects_repetition_and_scores_the_raw_program():
    row = npu.load_fixed_golden_rows(npu.BIXBY / npu.SPLIT, required_rows=50)[0]
    pieces = [
        "<",
        "a2ui>",
        '\nroot=Column([t])\nt=Text("Bengaluru")\n',
        "</a2ui>",
        "Laptop",
    ]
    tokenizer = SimpleNamespace(
        decode=lambda ids, **kw: "".join(pieces[i] for i in ids)
    )
    bad = parity.quality_output(iter([4, 4, 4]), tokenizer, set(), 4000, row)
    assert (
        bad["token_ids"] == [4]
        and bad["stop"] == "invalid_opening"
        and not bad["raw_valid"]
    )
    good = parity.quality_output(iter([0, 1, 2, 3, 4]), tokenizer, set(), 4000, row)
    assert good["stop"] == "closed" and good["raw_valid"] and good["v5_4"] > bad["v5_4"]
