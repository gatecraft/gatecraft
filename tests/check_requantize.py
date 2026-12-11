# tests/check_requantize.py
#
# Requantization checks: + ONNX frontend (HF -> GIR -> ISIR).
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.gir import Fixed, Tensor, Module, Model
from gatecraft import gir, ref
from gatecraft.luts import activation_lut
from gatecraft.backends import rtl_backend


def _onnx_fc():
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    W = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.float32)
    w = numpy_helper.from_array(W, name="W")
    mm = helper.make_node("MatMul", ["x", "W"], ["h"])
    gelu = helper.make_node("Gelu", ["h"], ["y"])
    g = helper.make_graph([mm, gelu], "fc",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
                          initializer=[w])
    return helper.make_model(g)


def test_requantize_reference():
    wide, narrow = Fixed(34, 16, True), Fixed(8, 4, True)
    x = Tensor("X", [4], wide)
    n = gir.requantize("Y", x, narrow)
    mod = Module("rq", inputs=[x], outputs=[Tensor("Y", [4], narrow)], nodes=[n])
    model = Model("rq", [mod])
    xv = np.array([1000, -1000, 100000, -100000], dtype=np.int64)
    got = ref.evaluate(model, {"X": xv})["Y"]
    exp = np.clip(np.right_shift(xv, 12), -128, 127)
    assert np.array_equal(got, exp), f"{got} != {exp}"


def test_onnx_frontend_requantize_and_reference():
    try:
        from gatecraft.frontend.onnx import load_onnx
    except ImportError:
        print("test_onnx_frontend_requantize_and_reference SKIPPED (onnx not installed)")
        return
    model, params = load_onnx(_onnx_fc())
    ops = [n.op for n in model.modules[0].nodes]
    assert ops == ["matmul", "requantize", "gelu"], ops

    x = np.random.default_rng(0).integers(-40, 41, size=(2, 4)).astype(np.int64)
    got = ref.evaluate(model, {"x": x}, params)["y"]
    h = x @ params["W"]
    # default activation format is Fixed(16,8): requantize shifts 16 -> 8 bits,
    # then the gelu is the PWL approximation (bit-exact with the emitted RTL).
    h_rq = np.clip(np.right_shift(h, 8), -32768, 32767)
    from gatecraft.luts import pwl_table, pwl_eval
    exp = pwl_eval(h_rq, pwl_table("gelu", Fixed(16, 8, True)), Fixed(16, 8, True))
    assert np.array_equal(got, exp), f"{got} != {exp}"

    # ISIR -> RTL should emit a module per node (matmul / requantize / gelu).
    v = rtl_backend.emit_verilog_from_gir(model)
    for k in ("matmul_h", "requantize_h_rq", "gelu_y"):
        assert k in v and f"module {k}" in v[k], k


if __name__ == "__main__":
    test_requantize_reference()
    print("test_requantize_reference OK")
    test_onnx_frontend_requantize_and_reference()
    print("test_onnx_frontend_requantize_and_reference OK")
    print("ALL CHECKS PASSED")
