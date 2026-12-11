# tests/check_rope.py
#
# RoPE checks: rotary position embedding reference + ISIR→RTL + ONNX.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.gir import Fixed, Tensor, Module, Model
from gatecraft import gir, ref
from gatecraft.backends import rtl_backend


def _build(head_dim=4, r=2, max_seq=8):
    fmt = Fixed(8, 4, True)
    x = Tensor("X", [r, head_dim], fmt)
    pos = Tensor("pos", [1], Fixed(3, 0, False))
    n = gir.rotary("Y", x, fmt, pos, base=10000.0, max_seq=max_seq)
    mod = Module("rope", inputs=[x, pos], outputs=[Tensor("Y", [r, head_dim], fmt)], nodes=[n])
    return Model("rope", [mod])


def test_rotary_reference():
    xv = np.array([[32, 48, 64, 16], [16, 32, 48, 64]], dtype=np.int64)
    out = ref.evaluate(_build(), {"X": xv, "pos": np.array([3])})["Y"]
    assert out.tolist() == [[-38, -44, 64, 16], [-20, -30, 48, 64]], out.tolist()


def test_rotary_rtl_via_isir():
    src = rtl_backend.emit_verilog_from_gir(_build())["rotary_Y"]
    assert "module rotary_Y" in src
    assert "endmodule" in src


def test_onnx_rotary_mapping():
    try:
        import onnx
        from onnx import helper, TensorProto
        from gatecraft.frontend.onnx import load_onnx
    except ImportError:
        print("test_onnx_rotary_mapping SKIPPED (onnx not installed)")
        return
    node = helper.make_node("RotaryEmbedding", ["x", "pos"], ["y"], interleaved=0)
    g = helper.make_graph([node], "rope",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])])
    model, _ = load_onnx(helper.make_model(g))
    assert [n.op for n in model.modules[0].nodes] == ["rotary"], [n.op for n in model.modules[0].nodes]


if __name__ == "__main__":
    test_rotary_reference()
    print("test_rotary_reference OK")
    test_rotary_rtl_via_isir()
    print("test_rotary_rtl_via_isir OK")
    test_onnx_rotary_mapping()
    print("test_onnx_rotary_mapping OK")
    print("ALL CHECKS PASSED")
