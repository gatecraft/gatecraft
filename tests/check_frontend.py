# tests/check_frontend.py
#
# Frontend checks: JSON/ONNX ingestion, reference ops, elementwise RTL.

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft import ref
from gatecraft.backends import isir as isir_backend
from gatecraft.backends import rtl_backend
from gatecraft.frontend.graph import load_graph


def test_frontend_tiny_block():
    spec = {
        "name": "tiny_block",
        "inputs": [{"name": "x", "shape": [1, 4], "dtype": "int8"}],
        "outputs": ["out"],
        "nodes": [
            {"op": "matmul", "name": "qkv", "inputs": ["x", "W"]},
            {"op": "add", "name": "y", "inputs": ["qkv", "b"]},
            {"op": "relu", "name": "out", "inputs": ["y"]},
        ],
        "constants": {
            "W": {"shape": [4, 4], "dtype": "int8", "values": [[1, 0, 0, 1], [0, 2, 0, 0], [0, 0, -1, 0], [1, 0, 0, 1]]},
            "b": {"shape": [4], "dtype": "int8", "values": [1, -1, 0, 2]},
        },
    }
    model, params = load_graph(spec)
    x = np.array([[1, -2, 3, -1]], dtype=np.int64)

    got = ref.evaluate(model, {"x": x, **params})["out"]

    W = np.array([[1, 0, 0, 1], [0, 2, 0, 0], [0, 0, -1, 0], [1, 0, 0, 1]], dtype=np.int64)
    b = np.array([1, -1, 0, 2], dtype=np.int64)
    exp = np.maximum(x @ W + b, 0)
    assert np.array_equal(got, exp), f"{got} != {exp}"

    # RTL (generated from the ISIR spec) should emit one module per node.
    v = rtl_backend.emit_verilog_from_gir(model)
    for k in ("matmul_qkv", "add_y", "relu_out"):
        assert k in v, f"missing RTL module {k}; have {sorted(v)}"
        assert f"module {k}" in v[k]
        assert "endmodule" in v[k]

    # ISIR should emit one schema-conformant spec per op.
    specs = isir_backend.emit_isir(model)
    assert set(specs) == {"matmul_qkv", "add_y", "relu_out"}, sorted(specs)
    for key, txt in specs.items():
        doc = json.loads(txt)
        assert doc["isir_version"] == "0.1"
        assert "rules" in doc["module"]
        assert doc["module"]["name"] == key
    print("test_frontend_tiny_block OK")


def test_reference_ops():
    from gatecraft.gir import Fixed, Module, Model, Tensor, gelu, silu, softmax, layernorm, rmsnorm
    x = Tensor("x", [2, 3], Fixed(16, 8, True))
    m = Module("ops", inputs=[x], nodes=[
        gelu("g", x, x.dtype),
        silu("s", x, x.dtype),
        softmax("sm", x, x.dtype),
        layernorm("ln", x, x.dtype),
        rmsnorm("rn", x, x.dtype),
    ], outputs=[Tensor("g", [2, 3], x.dtype), Tensor("s", [2, 3], x.dtype),
                Tensor("sm", [2, 3], x.dtype), Tensor("ln", [2, 3], x.dtype),
                Tensor("rn", [2, 3], x.dtype)])
    model = Model("ops", [m])
    xq = np.array([[256, -512, 0], [1024, 128, -256]], dtype=np.int64)  # Q7.8
    xf = xq.astype(np.float64) / 256.0

    out = ref.evaluate(model, {"x": xq})
    scale = 256.0  # frac = 8: dequantize fixed-point outputs before comparing
    dq = {k: v.astype(np.float64) / scale for k, v in out.items()}
    tol = 1.5 / scale  # quantization error bound (LUT-backed ops)
    pwl_tol = 0.3      # PWL activations approximate the float (uniform segments)

    def gelu_f(t):
        return 0.5 * t * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (t + 0.044715 * t ** 3)))

    assert np.allclose(dq["g"], gelu_f(xf), atol=pwl_tol)
    assert np.allclose(dq["s"], xf / (1.0 + np.exp(-xf)), atol=pwl_tol)
    sm = np.exp(xf - xf.max(-1, keepdims=True))
    sm = sm / sm.sum(-1, keepdims=True)
    assert np.allclose(dq["sm"], sm, atol=3 / scale)  # exp PWL adds ~1.7 LSB
    mu = xf.mean(-1, keepdims=True)
    var = (xf ** 2).mean(-1, keepdims=True) - mu ** 2
    assert np.allclose(dq["ln"], (xf - mu) / np.sqrt(var + 1e-5), atol=tol)
    rms = np.sqrt((xf ** 2).mean(-1, keepdims=True) + 1e-5)
    assert np.allclose(dq["rn"], xf / rms, atol=tol)
    print("test_reference_ops OK")


def test_onnx_if_available():
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("test_onnx_if_available SKIPPED (onnx not installed)")
        return

    import onnx
    from onnx import helper, TensorProto, numpy_helper
    from gatecraft.frontend.onnx import load_onnx

    W = np.array([[1, 0, 0, 1], [0, 2, 0, 0], [0, 0, -1, 0], [1, 0, 0, 1]], dtype=np.int8)
    b = np.array([1, -1, 0, 2], dtype=np.int8)

    nodes = [
        helper.make_node("MatMul", ["x", "W"], ["qkv"]),
        helper.make_node("Add", ["qkv", "b"], ["y"]),
        helper.make_node("Relu", ["y"], ["out"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny_onnx",
        [helper.make_tensor_value_info("x", TensorProto.INT8, [1, 4])],
        [helper.make_tensor_value_info("out", TensorProto.INT8, [1, 4])],
        initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b")],
    )
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    proto.ir_version = 8

    model, params = load_onnx(proto)
    x = np.array([[1, -2, 3, -1]], dtype=np.int64)
    got = ref.evaluate(model, {"x": x, **params})["out"]
    exp = np.maximum(x @ W.astype(np.int64) + b.astype(np.int64), 0)
    assert np.array_equal(got, exp), f"{got} != {exp}"
    print("test_onnx_if_available OK")


if __name__ == "__main__":
    test_frontend_tiny_block()
    test_reference_ops()
    test_onnx_if_available()
    print("ALL CHECKS PASSED")
