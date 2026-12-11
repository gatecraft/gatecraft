# tests/check_embedding.py
#
# Embedding checks: fixed-point reference + ISIR→RTL.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.gir import Fixed, Tensor, Memory, Module, Model
from gatecraft import gir, ref
from gatecraft.backends import rtl_backend


def _build(vocab=8, hidden=4, batch=2):
    fmt = Fixed(8, 4, True)
    ids = Tensor("ids", [batch], Fixed(3, 0, False))
    table = Memory("emb_table", vocab * hidden, fmt, purpose="weight")
    y = Tensor("Y", [batch, hidden], fmt)
    node = gir.embedding("Y", ids, table, fmt, vocab, hidden)
    mod = Module("emb", inputs=[ids], outputs=[y], memories=[table], nodes=[node])
    return Model("emb", [mod])


def _params(vocab=8, hidden=4):
    return {"emb_table": np.arange(vocab * hidden, dtype=np.int64).reshape(vocab, hidden)}


def test_embedding_reference():
    ids = np.array([1, 5], dtype=np.int64)
    out = ref.evaluate(_build(), {"ids": ids}, _params())["Y"]
    assert out.tolist() == [[4, 5, 6, 7], [20, 21, 22, 23]], out.tolist()


def test_embedding_rtl_via_isir():
    src = rtl_backend.emit_verilog_from_gir(_build(), params=_params())["embedding_Y"]
    assert "module embedding_Y" in src
    assert "endmodule" in src


if __name__ == "__main__":
    test_embedding_reference()
    print("test_embedding_reference OK")
    test_embedding_rtl_via_isir()
    print("test_embedding_rtl_via_isir OK")
    print("ALL CHECKS PASSED")
