import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ir_training.export import qualcomm_parity
from ir_training.export.qualcomm_rope import preserve_rotary_positions


def rotary_fixture(path, *, quantized):
    """Real prefill and decode TFLite graphs with a calibrated position range of 16."""
    s = pytest.importorskip("ai_edge_litert.schema_py_generated")
    from ai_edge_litert.tools import flatbuffer_utils

    model = s.ModelT()
    model.version = 3
    model.buffers = [s.BufferT()]
    model.signatureDefs, model.subgraphs, model.operatorCodes = [], [], []
    for name, length in (("prefill_rope_128", 128), ("decode_rope", 1)):
        graph, sig = s.SubGraphT(), s.SignatureDefT()
        graph.name = sig.signatureKey = name.encode()
        sig.subgraphIndex = len(model.subgraphs)
        model.subgraphs.append(graph)
        model.signatureDefs.append(sig)
        graph.tensors, graph.operators, graph.outputs, sig.outputs = [], [], [], []

        def tensor(name, shape, dtype, scale=None, *, graph=graph):
            item = s.TensorT()
            item.name, item.shape, item.type = name.encode(), shape, dtype
            if scale:
                item.quantization = s.QuantizationParametersT()
                item.quantization.scale, item.quantization.zeroPoint = [scale], [0]
            graph.tensors.append(item)
            return len(graph.tensors) - 1

        def port(name, idx):
            entry = s.TensorMapT()
            entry.name, entry.tensorIndex = name.encode(), idx
            return entry

        def op(code, src, dest, options=None, *, graph=graph):
            opcode, run = s.OperatorCodeT(), s.OperatorT()
            opcode.builtinCode = opcode.deprecatedBuiltinCode = code
            run.opcodeIndex, run.inputs, run.outputs = (
                len(model.operatorCodes),
                [src],
                [dest],
            )
            if options is not None:
                run.builtinOptionsType, run.builtinOptions = options
            model.operatorCodes.append(opcode)
            graph.operators.append(run)

        shape = [1, length, 1, 1]
        pos = tensor("input_pos", [length], s.TensorType.INT32)
        graph.inputs, sig.inputs = [pos], [port("input_pos", pos)]
        cast = tensor("f32_pos", [length], s.TensorType.FLOAT32)
        cast_opts = s.CastOptionsT()
        cast_opts.inDataType, cast_opts.outDataType = (
            s.TensorType.INT32,
            s.TensorType.FLOAT32,
        )
        op(s.BuiltinOperator.CAST, pos, cast, (s.BuiltinOptions.CastOptions, cast_opts))
        if quantized:
            clipped = tensor("int16_pos", [length], s.TensorType.INT16, 16 / 32767)
            op(s.BuiltinOperator.QUANTIZE, cast, clipped)
            cast = tensor("clipped_pos", [length], s.TensorType.FLOAT32)
            op(s.BuiltinOperator.DEQUANTIZE, clipped, cast)
        expanded = tensor("expanded", shape, s.TensorType.FLOAT32)
        reshape = s.ReshapeOptionsT()
        reshape.newShape = shape
        op(
            s.BuiltinOperator.RESHAPE,
            cast,
            expanded,
            (s.BuiltinOptions.ReshapeOptions, reshape),
        )
        for key, code in (
            ("pos_emb_cos", s.BuiltinOperator.COS),
            ("pos_emb_sin", s.BuiltinOperator.SIN),
        ):
            result = tensor(key + "_fp", shape, s.TensorType.FLOAT32)
            op(code, expanded, result)
            if quantized:
                output = tensor(key, shape, s.TensorType.INT16, 1 / 32767)
                op(s.BuiltinOperator.QUANTIZE, result, output)
                result = output
            graph.outputs.append(result)
            sig.outputs.append(port(key, result))
    flatbuffer_utils.write_model(model, str(path))


def test_rotary_positions_across_compiled_cache(tmp_path):
    pytest.importorskip("ai_edge_litert")
    from ai_edge_litert.interpreter import Interpreter

    source, quantized = tmp_path / "fp.tflite", tmp_path / "a16.tflite"
    rotary_fixture(source, quantized=False)
    rotary_fixture(quantized, quantized=True)
    ids = np.array([3999], dtype=np.int32)

    def decode(path, positions):
        runner = Interpreter(model_path=str(path)).get_signature_runner("decode_rope")
        return runner(input_pos=positions)["pos_emb_cos"]

    assert np.array_equal(decode(quantized, ids), decode(quantized, ids + 1))
    fixed = tmp_path / "fixed.tflite"
    preserve_rotary_positions(source, quantized, fixed, 4096)
    for pos in (ids, ids + 1, np.array([4095], np.int32)):
        assert abs(decode(fixed, pos).item() / 32767 - np.cos(pos).item()) <= 1 / 32767
    assert not np.array_equal(decode(fixed, ids), decode(fixed, ids + 1))


def test_checkpoint_comparison_distinguishes_wrong_prefill_and_decode():
    ref = [np.arange(7.0), np.arange(7.0)[::-1]]
    request = {"id": "BXP-001", "input_ids": [2, 5, 9]}
    trace = {
        "source_id": request["id"],
        "input_ids_sha256": qualcomm_parity.ids_hash(request),
    }
    for stage in ("checkpoint", "float_split", "w8a16_split"):
        qualcomm_parity.compare_logits(stage, ref, ref, trace)
    assert qualcomm_parity.verified_first_id(trace, request) == 6
    for step in (0, 1):
        wrong = ref.copy()
        wrong[step] = wrong[step][::-1]
        with pytest.raises(ValueError, match="greedy token mismatch"):
            qualcomm_parity.compare_logits("w8a16_split", ref, wrong, trace)
        with pytest.raises(ValueError, match="divergent"):
            qualcomm_parity.verified_first_id(trace, request)
    with pytest.raises(ValueError, match="invalid next-token logits"):
        qualcomm_parity.compare_logits(
            "float_split", ref, [ref[0] * np.nan, ref[1]], trace
        )
    with pytest.raises(ValueError, match="prompt differs"):
        qualcomm_parity.verified_first_id(trace, {**request, "input_ids": [2, 7]})


@pytest.mark.parametrize("matching_prompt", [False, True])
def test_split_logits_uses_exact_prompt_and_checkpoint_first_token(
    monkeypatch, matching_prompt
):
    ids = [2, 3, 9]
    forced = []
    scores = np.arange(18).reshape(1, 2, 9)

    class Executor:
        def __init__(self, config, stream_output):
            assert not stream_output
            assert (
                config["auxiliary_model_path"] == "aux"
                and not config["enable_calibration"]
            )

        def init_decode_state(self, prompt):
            assert prompt == "<bos>weather"
            tokens = ids if matching_prompt else [2, 2, 3, 9]
            return SimpleNamespace(
                token_ids=np.array([tokens]), time_step=0, generate=False
            )

        def prefill_embeds(self, state):
            return state

        def prefill_chunk(self, state):
            state.time_step, state.generate = len(ids) - 1, True
            return state

        def decode_step(self, state, token_ids_override=None):
            forced.append(
                None if token_ids_override is None else token_ids_override.item()
            )
            state.logits = scores[:, : len(forced)]
            return state

    module = SimpleNamespace(
        loader=SimpleNamespace(load_models=lambda **kw: kw),
        sampling_executor=SimpleNamespace(Executor=Executor),
    )
    monkeypatch.setitem(
        sys.modules, "litert_torch.generative.export_hf.experimental.calib", module
    )
    sections = {
        key: key for key in ("prefill_decode", "embedder", "aux", "per_layer_embedder")
    }
    executor = qualcomm_parity.load_split(sections, "trained", 8192)
    args = (executor, {"prompt": "<bos>weather", "input_ids": ids}, 4)
    if matching_prompt:
        assert np.array_equal(qualcomm_parity.split_logits(*args), scores[0])
        assert forced == [4, None]
    else:
        with pytest.raises(ValueError, match="token IDs differ"):
            qualcomm_parity.split_logits(*args)
        assert forced == []


def test_checkpoint_reference_matches_full_greedy_prefix(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Gemma3TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        max_position_embeddings=64,
    )
    model = transformers.Gemma3ForCausalLM(cfg).eval()
    model.save_pretrained(tmp_path)
    ids = [2, 3, 19, 11]
    restored = qualcomm_parity.load_checkpoint(tmp_path)
    first, second = qualcomm_parity.checkpoint_logits(restored, ids)
    stream = qualcomm_parity.checkpoint_tokens(restored, {"input_ids": ids})
    assert [next(stream), next(stream)] == [first.argmax(), second.argmax()]
    with torch.no_grad():
        baseline = model(
            torch.tensor([[*ids, int(first.argmax())]]), use_cache=False
        ).logits[0]
    np.testing.assert_allclose(first, baseline[-2].numpy(), atol=1e-5)
    np.testing.assert_allclose(second, baseline[-1].numpy(), atol=1e-5)
