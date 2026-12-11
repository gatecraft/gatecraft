# tests/check_fixed_point.py
#
# Fixed-point checks: arithmetic correctness + configurable activation format.
# 
# Fixes the reference semantics that let a real GPT-2 export run end-to-end in
# fixed point: add/sub must align differing fracs, div is fixed-point (not real)
# division, pow widens its format by the exponent, and embedding takes the table's
# format (not the id's).
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.gir import Fixed, Tensor, Module, Model, Node, add, div, pow as gpw, embedding
from gatecraft import ref


def test_add_frac_alignment():
    # a in Q3.4, b in Q7.8: add must align both to Q7.8 (the output format).
    af, bf = Fixed(8, 4, True), Fixed(16, 8, True)
    a = Tensor("A", [2], af)
    b = Tensor("B", [2], bf)
    n = add("C", a, b, Fixed(17, 8, True))
    m = Module("m", inputs=[a, b], outputs=[Tensor("C", [2], Fixed(17, 8, True))], nodes=[n])
    model = Model("m", [m])
    av = np.array([8, -8], dtype=np.int64)     # 0.5, -0.5 in Q3.4
    bv = np.array([256, 128], dtype=np.int64)  # 1.0, 0.5 in Q7.8
    got = ref.evaluate(model, {"A": av, "B": bv})["C"]
    exp = av * 16 + bv  # align a to Q7.8: *2^(8-4)
    assert np.array_equal(got, exp), f"{got} != {exp}"


def test_div_fixed_point():
    # 1.0 / 2.828 in Q7.8 -> 0.3536 -> round(256*256/724) = 90
    fmt = Fixed(16, 8, True)
    a = Tensor("A", [2], fmt)
    b = Tensor("B", [2], fmt)
    n = div("C", a, b, fmt)
    m = Module("m", inputs=[a, b], outputs=[Tensor("C", [2], fmt)], nodes=[n])
    model = Model("m", [m])
    av = np.array([256, 512], dtype=np.int64)  # 1.0, 2.0
    bv = np.array([724, 724], dtype=np.int64)  # 2.828
    got = ref.evaluate(model, {"A": av, "B": bv})["C"]
    exp = np.round(av * 256 / bv).astype(np.int64)  # a * 2^F / b
    assert np.array_equal(got, exp), f"{got} != {exp}"


def test_pow_widens_format():
    # pow(x, 3) widens Q7.8 -> Qs23.24 (24 frac bits).
    fmt = Fixed(16, 8, True)
    x = Tensor("X", [2], fmt)
    n = gpw("P", x, Fixed(48, 24, True), 3.0)
    m = Module("m", inputs=[x], outputs=[Tensor("P", [2], Fixed(48, 24, True))], nodes=[n])
    model = Model("m", [m])
    xv = np.array([256, -128], dtype=np.int64)  # 1.0, -0.5
    got = ref.evaluate(model, {"X": xv})["P"]
    exp = (xv ** 3).astype(np.int64)  # raw integer cube = Q(3*8)
    assert np.array_equal(got, exp), f"{got} != {exp}"


def test_embedding_table_format():
    # embedding output takes the table (weight) format, not the id format.
    table = Tensor("T", [4, 2], Fixed(16, 8, True), const=True)
    ids = Tensor("ids", [2], Fixed(32, 0, True))
    n = embedding("E", ids, table, Fixed(16, 8, True), 4, 2)
    m = Module("m", inputs=[ids, table], outputs=[Tensor("E", [2, 2], Fixed(16, 8, True))], nodes=[n])
    model = Model("m", [m])
    tv = np.array([[10, 20], [30, 40], [50, 60], [70, 80]], dtype=np.int64)
    got = ref.evaluate(model, {"ids": np.array([1, 3])}, {"T": tv})["E"]
    assert np.array_equal(got, tv[[1, 3]]), f"{got} != {tv[[1, 3]]}"


def test_scale_clip_wide_format():
    # A scale op whose output format is wider than 64 bits (Qs34.32, 66 bits)
    # must not crash np.clip (its int64 bounds overflow C longs); the result
    # clips to the int64-representable range instead.
    x = Tensor("X", [2], Fixed(64, 32, True))
    n = Node("scale", "S", [x.name], Fixed(66, 32, True), [2], {"factor": 1.0})
    m = Module("m", inputs=[x], outputs=[Tensor("S", [2], Fixed(66, 32, True))], nodes=[n])
    model = Model("m", [m])
    xv = np.array([-1261916, 1382370], dtype=np.int64)
    got = ref.evaluate(model, {"X": xv})["S"]
    assert np.array_equal(got, xv), f"{got} != {xv}"


if __name__ == "__main__":
    test_add_frac_alignment()
    print("test_add_frac_alignment OK")
    test_div_fixed_point()
    print("test_div_fixed_point OK")
    test_pow_widens_format()
    print("test_pow_widens_format OK")
    test_embedding_table_format()
    print("test_embedding_table_format OK")
    test_scale_clip_wide_format()
    print("test_scale_clip_wide_format OK")
    print("ALL CHECKS PASSED")
