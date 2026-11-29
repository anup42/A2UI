"""Keep rotary positions accurate across the entire SM8850 cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _encode(values, tensor):
    from ai_edge_litert import schema_py_generated as s

    q = tensor.quantization
    if (
        tensor.type != s.TensorType.INT16
        or not q
        or len(q.scale) != 1
        or len(q.zeroPoint) != 1
    ):
        raise ValueError("Expected a per-tensor INT16 rotary output")
    scale, zero = float(q.scale[0]), int(q.zeroPoint[0])
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(values).all():
        raise ValueError("Invalid rotary values or quantization scale")
    codes = np.rint(values.astype(np.float64) / scale) + zero
    bounded = np.clip(codes, -32768, 32767)
    if np.max(np.abs((bounded - zero) * scale - values)) > 1.01 * scale:
        raise ValueError(
            "Rotary output range cannot represent the checkpoint rotations"
        )
    return bounded.astype("<i2")


def preserve_rotary_positions(
    float_aux: Path, quantized_aux: Path, output_path: Path, cache_length: int
) -> None:
    """Tabulate the original helper. Quantize sine/cosine only at the decoder boundary."""
    from ai_edge_litert import schema_py_generated as s
    from ai_edge_litert.interpreter import Interpreter
    from ai_edge_litert.tools import flatbuffer_utils

    model = flatbuffer_utils.read_model(str(quantized_aux))
    ref = Interpreter(model_path=str(float_aux))
    opcode = s.OperatorCodeT()
    opcode.builtinCode = opcode.deprecatedBuiltinCode = s.BuiltinOperator.GATHER
    opcode.version = 4  # INT16 input and output
    gather_index = len(model.operatorCodes)
    model.operatorCodes.append(opcode)
    signatures = {sig.signatureKey: sig for sig in model.signatureDefs}
    prefill = ref.get_signature_runner("prefill_rope_128")
    positions = np.arange(cache_length, dtype=np.int32)
    if cache_length < 128 or cache_length % 128:
        raise ValueError("Expected complete 128-position rotary blocks")
    blocks = [prefill(input_pos=block) for block in positions.reshape(-1, 128)]
    tables = {
        key: np.concatenate([b[key] for b in blocks], axis=1) for key in blocks[0]
    }
    if any(v.dtype != np.float32 for v in tables.values()):
        raise ValueError(
            "Rotary reference must use the original floating-point outputs"
        )
    shared_buffers = {}
    output_tensors = {}
    for name, length in (("prefill_rope_128", 128), ("decode_rope", 1)):
        sig = signatures[name.encode()]
        if sum(x.subgraphIndex == sig.subgraphIndex for x in model.signatureDefs) != 1:
            raise ValueError("Rotary subgraph must have a unique signature")
        graph = model.subgraphs[sig.subgraphIndex]
        if len(sig.inputs) != 1 or sig.inputs[0].name != b"input_pos":
            raise ValueError("Unexpected rotary input signature")
        pos = graph.tensors[sig.inputs[0].tensorIndex]
        if pos.type != s.TensorType.INT32 or list(pos.shape) != [length]:
            raise ValueError("Invalid rotary position vector")
        results = {
            port.name.decode(): graph.tensors[port.tensorIndex] for port in sig.outputs
        }
        if results.keys() != tables.keys() or len(results) != len(sig.outputs):
            raise ValueError("Rotary signatures disagree on output names")
        output_tensors[name] = results
        graph.operators = []
        for port in sig.outputs:
            key = port.name.decode()
            output, table = results[key], tables[key]
            if list(output.shape) != [1, length, 1, table.shape[-1]] or (
                table.shape != (1, cache_length, 1, table.shape[-1])
            ):
                raise ValueError(f"Incompatible rotary layout for {name}/{key}")
            q = output.quantization
            codes = _encode(table, output)
            identity = (key, float(q.scale[0]), int(q.zeroPoint[0]))
            if identity not in shared_buffers:
                buf = s.BufferT()
                buf.data = codes.view(np.uint8).ravel()
                shared_buffers[identity] = len(model.buffers)
                model.buffers.append(buf)
            constant = s.TensorT()
            constant.name = f"{name}/{key}_table".encode()
            constant.shape, constant.type = list(table.shape), output.type
            constant.quantization, constant.buffer = q, shared_buffers[identity]
            op = s.OperatorT()
            op.opcodeIndex = gather_index
            op.inputs, op.outputs = (
                [len(graph.tensors), sig.inputs[0].tensorIndex],
                [port.tensorIndex],
            )
            op.builtinOptionsType = s.BuiltinOptions.GatherOptions
            op.builtinOptions = s.GatherOptionsT()
            op.builtinOptions.axis = 1
            graph.tensors.append(constant)
            graph.operators.append(op)
    flatbuffer_utils.write_model(model, str(output_path))
    fixed = Interpreter(model_path=str(output_path))
    # Exercise the serialized helpers and both signatures, including the last cache slot.
    for name, length in (("prefill_rope_128", 128), ("decode_rope", 1)):
        before, after = ref.get_signature_runner(name), fixed.get_signature_runner(name)
        for block in positions.reshape(-1, length):
            actual = after(input_pos=block)
            for key, expected in before(input_pos=block).items():
                codes = _encode(expected, output_tensors[name][key])
                if np.abs(actual[key].astype(np.int32) - codes).max() > 1:
                    raise ValueError(
                        f"Rotary parity failed at {name}/{key}, position {block[0]}"
                    )
