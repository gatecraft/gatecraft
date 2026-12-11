# tests/check_shape_ops.py
#
# Shape-op checks: transpose/reshape + ONNX frontend expansion.
# 
# The ONNX frontend now handles Identity/Cast/Constant (alias/skip), Transpose and
# Reshape (GIR shape ops), and Gather (embedding) — plus the LUT-requantization fix
# that narrows softmax/norm inputs so their 2**W LUTs don't explode.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.gir import Fixed, Tensor, Module, Model, transpose, reshape
from gatecraft import ref
from gatecraft.backends import rtl_backend


def test_transpose_reshape_reference_and_rtl():
    fmt = Fixed(8, 0, True)
    x = Tensor("X", [2, 3], fmt)
    t = transpose("T", x, fmt, [1, 0])
    r = reshape("R", x, fmt, [6])
    m = Module("m", inputs=[x], outputs=[Tensor("T", [3, 2], fmt), Tensor("R", [6], fmt)],
               nodes=[t, r])
    model = Model("m", [m])
    xv = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    out = ref.evaluate(model, {"X": xv})
    assert np.array_equal(out["T"], xv.T)
    assert np.array_equal(out["R"], xv.reshape(6))
    rtl = rtl_backend.emit_verilog_from_gir(model)
    assert "transpose_T" in rtl and "reshape_R" in rtl


def test_onnx_shape_ops_and_alias():
    try:
        import onnx
        from onnx import helper, TensorProto, numpy_helper
        from gatecraft.frontend.onnx import load_onnx
    except ImportError:
        print("test_onnx_shape_ops_and_alias SKIPPED (onnx not installed)")
        return
    # a -> Identity -> Transpose -> Reshape -> Identity
    nodes = [
        helper.make_node("Identity", ["a"], ["i1"]),
        helper.make_node("Transpose", ["i1"], ["t"], perm=[1, 0]),
        helper.make_node("Reshape", ["t", "shape"], ["r"]),
        helper.make_node("Identity", ["r"], ["y"]),
    ]
    shape = numpy_helper.from_array(np.array([6], dtype=np.int64), name="shape")
    g = helper.make_graph(nodes, "s",
                          [helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [6])],
                          initializer=[shape])
    model, _ = load_onnx(helper.make_model(g))
    ops = [n.op for n in model.modules[0].nodes]
    assert ops == ["transpose", "reshape"], ops


if __name__ == "__main__":
    test_transpose_reshape_reference_and_rtl()
    print("test_transpose_reshape_reference_and_rtl OK")
    test_onnx_shape_ops_and_alias()
    print("test_onnx_shape_ops_and_alias OK")
    print("ALL CHECKS PASSED")
