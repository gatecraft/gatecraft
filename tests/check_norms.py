# tests/check_norms.py
#
# Norm checks: RMSNorm / LayerNorm fixed-point reference + ISIR→RTL.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.gir import Fixed, Tensor, Module, Model
from gatecraft import gir, ref
from gatecraft.backends import rtl_backend


def _build(op):
    fmt = Fixed(8, 4, True)
    x_t = Tensor("X", [2, 4], fmt)
    node = gir.rmsnorm("Y", x_t, fmt) if op == "rmsnorm" else gir.layernorm("Y", x_t, fmt)
    y_t = Tensor("Y", [2, 4], fmt)
    mod = Module("norms", inputs=[x_t], outputs=[y_t], nodes=[node])
    return Model("norms", [mod])


def test_reference_norms():
    xv = np.array([[32, 48, 64, 16], [16, 32, 48, 64]], dtype=np.int64)  # [2,3,4,1] @ F=4
    rms = ref.evaluate(_build("rmsnorm"), {"X": xv})["Y"]
    ln = ref.evaluate(_build("layernorm"), {"X": xv})["Y"]
    # hand-computed fixed-point golden (F=4); rsqrt uses the real sqrt (rounded)
    assert rms.tolist() == [[12, 18, 24, 6], [6, 12, 18, 24]], rms.tolist()
    assert ln.tolist() == [[-7, 7, 21, -21], [-21, -7, 7, 21]], ln.tolist()


def test_norm_rtl_via_isir():
    for op in ("rmsnorm", "layernorm"):
        src = rtl_backend.emit_verilog_from_gir(_build(op))[f"{op}_Y"]
        assert f"module {op}_Y" in src
        assert "endmodule" in src


if __name__ == "__main__":
    test_reference_norms()
    print("test_reference_norms OK")
    test_norm_rtl_via_isir()
    print("test_norm_rtl_via_isir OK")
    print("ALL CHECKS PASSED")
