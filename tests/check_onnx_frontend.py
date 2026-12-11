# tests/check_onnx_frontend.py
#
# ONNX frontend checks: model ingestion + constant-weight handling.
# 
# `gatecraft.frontend.onnx.load_onnx` parses an ONNX `ModelProto` (the HuggingFace
# `torch.onnx.export` path) into the normalized graph, quantizing initializers to
# fixed-point `params` and recording their dtypes.  The reference then resolves
# constant operands (e.g. a MatMul weight) from `params`.  Skipped when `onnx` is
# not installed.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft import ref


def _build_fc():
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    W = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.float32) / 16.0
    w = numpy_helper.from_array(W, name="W")
    mm = helper.make_node("MatMul", ["x", "W"], ["y"])
    g = helper.make_graph([mm], "fc",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
                          initializer=[w])
    return helper.make_model(g)


def test_onnx_frontend_and_constant_weight():
    try:
        from gatecraft.frontend.onnx import load_onnx
    except ImportError:
        print("test_onnx_frontend_and_constant_weight SKIPPED (onnx not installed)")
        return

    model, params = load_onnx(_build_fc())
    assert model.name == "fc"
    assert "W" in params and params["W"].shape == (4, 3)
    assert model.attrs.get("constant_dtypes", {}).get("W").width == 16

    # constant-weight matmul: reference output == x @ Wq (fixed-point)
    x = np.random.default_rng(0).integers(-8, 9, size=(2, 4)).astype(np.int64)
    got = ref.evaluate(model, {"x": x}, params)["y"]
    exp = x @ params["W"]
    assert np.array_equal(got, exp), f"{got} != {exp}"


def test_onnx_op_coverage():
    import onnx
    from onnx import helper, TensorProto
    # Silu / RMSNormalization / Gemm should all map to a GIR op.
    nodes = [
        helper.make_node("Silu", ["a"], ["b"]),
        helper.make_node("RMSNormalization", ["b"], ["c"]),
    ]
    g = helper.make_graph(nodes, "ops",
                          [helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])],
                          [helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 3])])
    from gatecraft.frontend.onnx import load_onnx
    model, params = load_onnx(helper.make_model(g))
    ops = [n.op for n in model.modules[0].nodes]
    # default activation format is Fixed(16,8): fp32 inputs (also Fixed(16,8))
    # are already narrow enough, so no requantize is inserted.
    assert ops == ["silu", "rmsnorm"], ops


def test_onnx_where_mask_and_const_fold():
    """The transformers-eager causal mask (Softmax(Where(triu_bool, scores,
    -3.4e38))) folds away into softmax(causal=True), and constant-only math
    chains (Add(zeros, Pow(1.0, 0.5)) == 1.0) fold so Div-by-scalar lowers to
    a scale op."""
    import onnx
    from onnx import helper, TensorProto, numpy_helper

    q = helper.make_tensor_value_info("q", TensorProto.FLOAT, [2, 2])
    k = helper.make_tensor_value_info("k", TensorProto.FLOAT, [2, 2])
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])
    w = numpy_helper.from_array(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32), name="w")
    tri = np.array([[True, False], [True, True]])
    ones = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="c1")
    half = numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="c05")
    shape0 = numpy_helper.from_array(np.array([], dtype=np.int64), name="cshape")
    nodes = [
        helper.make_node("MatMul", ["q", "k"], ["scores"]),
        helper.make_node("Constant", [], ["triu"], value=numpy_helper.from_array(tri)),
        helper.make_node("Constant", [], ["min"], value=numpy_helper.from_array(
            np.array(-3.4e38, dtype=np.float32))),
        helper.make_node("Where", ["triu", "scores", "min"], ["masked"]),
        helper.make_node("Softmax", ["masked"], ["probs"], axis=-1),
        # scalar chain: Add(zeros, Pow(1.0, 0.5)) == 1.0 -> Div -> scale
        helper.make_node("ConstantOfShape", ["cshape"], ["zeros"],
                         value=numpy_helper.from_array(np.array(0.0, dtype=np.float32))),
        helper.make_node("Pow", ["c1", "c05"], ["p"]),
        helper.make_node("Add", ["zeros", "p"], ["one"]),
        helper.make_node("MatMul", ["x", "w"], ["mm"]),
        helper.make_node("Div", ["mm", "one"], ["scaled"]),
    ]
    g = helper.make_graph(nodes, "fold", [q, k, x], [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [2, 2]),
                                                  helper.make_tensor_value_info("scaled", TensorProto.FLOAT, [2, 2])],
                          initializer=[w, ones, half, shape0])
    from gatecraft.frontend.onnx import load_onnx
    model, params = load_onnx(helper.make_model(g))
    ops = [n.op for n in model.modules[0].nodes]
    assert "where" not in ops, f"Where mask not folded: {ops}"
    assert "scale" in ops, f"Div-by-folded-scalar not lowered to scale: {ops}"
    softmaxes = [n for n in model.modules[0].nodes if n.op == "softmax"]
    assert len(softmaxes) == 1 and softmaxes[0].attr("causal") is True, \
        f"softmax not marked causal: {[n.attrs for n in softmaxes]}"
    assert not any(n.op in ("pow", "add") and n.name in ("p", "one") for n in model.modules[0].nodes)
    print("test_onnx_where_mask_and_const_fold OK")


if __name__ == "__main__":
    test_onnx_frontend_and_constant_weight()
    print("test_onnx_frontend_and_constant_weight OK")
    test_onnx_op_coverage()
    print("test_onnx_op_coverage OK")
    test_onnx_where_mask_and_const_fold()
    print("test_onnx_where_mask_and_const_fold OK")
    print("ALL CHECKS PASSED")
