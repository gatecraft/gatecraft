# tests/check_softmax_attention.py
#
# Softmax/attention checks: scale + softmax RTL + synthesizable attention head.

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft import ref
from gatecraft.backends import rtl_backend
from gatecraft.frontend.graph import load_graph
from gatecraft.gir import Fixed, Model, Module, Tensor, scale, softmax


def test_scale_reference():
    x = Tensor("x", [4], Fixed(16, 8, True))
    m = Module("s", inputs=[x], nodes=[scale("y", x, x.dtype, 0.5)],
               outputs=[Tensor("y", [4], x.dtype)])
    xq = np.array([256, -512, 1024, 3], dtype=np.int64)  # Q7.8
    got = ref.evaluate(Model("s", [m]), {"x": xq})["y"]
    c, s = 32768, 16  # 0.5 = 32768/2^16
    exp = np.right_shift(xq * c, s)
    assert np.array_equal(got, exp), (got, exp)
    print("test_scale_reference OK")


def test_softmax_fixed_matches_float():
    x = Tensor("x", [2, 3], Fixed(16, 8, True))
    m = Module("sm", inputs=[x], nodes=[softmax("y", x, x.dtype)],
               outputs=[Tensor("y", [2, 3], x.dtype)])
    xq = np.array([[256, -512, 1024], [128, -256, 0]], dtype=np.int64)  # Q7.8
    got = ref.evaluate(Model("sm", [m]), {"x": xq})["y"]

    xf = xq.astype(np.float64) / 256.0
    z = xf - xf.max(-1, keepdims=True)
    e = np.exp(z)
    exp = e / e.sum(-1, keepdims=True)
    got_f = got.astype(np.float64) / 256.0
    assert np.allclose(got_f, exp, atol=3 / 256.0), (got_f, exp)
    # probabilities must sum to ~1 in Q0.8
    assert np.allclose(got.sum(-1).astype(np.float64) / 256.0, 1.0, atol=0.02)
    print("test_softmax_fixed_matches_float OK")


def test_softmax_rtl_generation():
    x = Tensor("x", [2, 3], Fixed(16, 8, True))
    m = Module("sm", inputs=[x], nodes=[softmax("y", x, x.dtype)],
               outputs=[Tensor("y", [2, 3], x.dtype)])
    v = rtl_backend.emit_verilog_from_gir(Model("sm", [m]))
    src = v["softmax_y"]
    assert "module softmax_y" in src
    assert "endmodule" in src
    print("test_softmax_rtl_generation OK")


def test_full_attention_head_synthesizable():
    qd = {"kind": "fixed", "width": 8, "frac": 4, "signed": True}
    spec = {
        "name": "attn",
        "inputs": [
            {"name": "q", "shape": [3, 4], "dtype": qd},
            {"name": "kt", "shape": [4, 3], "dtype": qd},
            {"name": "v", "shape": [3, 4], "dtype": qd},
        ],
        "outputs": ["out"],
        "nodes": [{"op": "attention", "name": "out", "inputs": ["q", "kt", "v"]}],
    }
    model, _ = load_graph(spec)
    ops = [n.op for n in model.modules[0].nodes]
    assert ops == ["matmul", "scale", "requantize", "softmax", "matmul"], ops

    # Every node in the attention head must now have an RTL module (via ISIR).
    v = rtl_backend.emit_verilog_from_gir(model)
    expected = {"matmul_out_scores", "scale_out_scaled", "requantize_out_scaled_rq",
                "softmax_out_probs", "matmul_out"}
    assert set(v) == expected, (sorted(v), sorted(expected))

    # And the reference still evaluates end-to-end.
    q = np.array([[16, -8, 4, 0], [0, 16, -8, 4], [8, 0, 0, 16]], dtype=np.int64)
    kt = np.array([[16, 0, 8], [-8, 16, 0], [4, -8, 0], [0, 4, 16]], dtype=np.int64)
    vv = np.array([[16, 0, 0, 8], [0, 16, -8, 0], [8, 0, 16, 0]], dtype=np.int64)
    got = ref.evaluate(model, {"q": q, "kt": kt, "v": vv})["out"]
    assert got.shape == (3, 4)
    print("test_full_attention_head_synthesizable OK")


if __name__ == "__main__":
    test_scale_reference()
    test_softmax_fixed_matches_float()
    test_softmax_rtl_generation()
    test_full_attention_head_synthesizable()
    print("ALL CHECKS PASSED")
