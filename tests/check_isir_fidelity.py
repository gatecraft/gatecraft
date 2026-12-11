# tests/check_isir_fidelity.py
#
# ISIR spec fidelity checks: the .isir emitted per op must describe the
# machine the RTL backend actually generates (not a simplified stand-in).
# Covers the systolic-faithful matmul spec, memory-based softmax/norms,
# embedding gather, argmax scan, and the output-range properties.
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gatecraft.backends import isir as isir_backend
from gatecraft.gir import Fixed, Tensor, Module, Model, Node, matmul, Systolic, softmax, rmsnorm, embedding, argmax


def _spec(model, key):
    return json.loads(isir_backend.emit_isir(model)[key])["module"]


def test_systolic_matmul_spec_matches_rtl_fsm():
    fmt = Fixed(8, 0, True)
    a = Tensor("A", [4, 8], fmt)
    b = Tensor("B", [8, 6], fmt)
    n = matmul("C", a, b, Fixed(24, 0, True), systolic=Systolic(2, 2))
    model = Model("m", [Module("m", inputs=[a, b], nodes=[n])])
    doc = _spec(model, "matmul_C")
    # the emitted systolic RTL FSM: IDLE/RUN/FLUSH/DONE + store tile
    assert [r["name"] for r in doc["rules"]] == ["start", "run_step", "store_tile", "flush", "done_return"], \
        f"rules: {[r['name'] for r in doc['rules']]}"
    prop_names = {p["name"] for p in doc["properties"]}
    for p in ("pe_mac_step_0_0", "p_step_0_0", "pe_acc_bounds_0_0", "a_flow", "b_flow",
              "step_bounds", "done_implies_idle"):
        assert p in prop_names, f"missing property {p}"
    assert "systolic" in doc["metadata"]["gatecraft"], "systolic plan metadata missing"
    # the scalar MAC spec is only for non-systolic matmuls
    n2 = matmul("D", a, b, Fixed(24, 0, True))
    model2 = Model("m", [Module("m", inputs=[a, b], nodes=[n2])])
    assert [r["name"] for r in _spec(model2, "matmul_D")["rules"]] == ["idle_start", "mac", "done_return"]
    print("test_systolic_matmul_spec_matches_rtl_fsm OK")


def test_softmax_norm_embedding_argmax_faithful():
    fmt = Fixed(8, 4, True)
    x = Tensor("X", [1, 4], fmt)
    # softmax (causal): memory-based FSM with blackbox exp/recip
    n = softmax("S", x, fmt, causal=True)
    doc = _spec(Model("m", [Module("m", inputs=[x], nodes=[n])]), "softmax_S")
    assert [r["name"] for r in doc["rules"]] == ["start", "max_stage", "exp_stage", "norm_stage", "done_return"]
    assert "c_mem" in {s["name"] for s in doc["state"]}, "softmax spec missing c_mem"
    assert {f["name"] for f in doc.get("functions", [])} == {"exp", "recip"}
    # rmsnorm: internal reduction FSM + rsqrt blackbox (inline-finalize,
    # mirroring _emit_norm: the reduce rule's k==L cycle writes the ms)
    n = rmsnorm("N", x, fmt)
    doc = _spec(Model("m", [Module("m", inputs=[x], nodes=[n])]), "rmsnorm_N")
    rules = [r["name"] for r in doc["rules"]]
    assert rules == ["start", "reduce", "normalize", "done_return"], rules
    assert any("mem_write red" in a for r in doc["rules"] for a in r["action"])
    # embedding: gather FSM with mem_read
    ids = Tensor("ids", [2], Fixed(3, 0, False))
    table = Tensor("T", [8, 4], fmt, const=True)
    n = embedding("E", ids, table, fmt, 8, 4)
    doc = _spec(Model("m", [Module("m", inputs=[ids, table], nodes=[n])]), "embedding_E")
    assert "mem_read" in " ".join(a for r in doc["rules"] for a in r["action"]), \
        "embedding spec must use mem_read"
    # argmax: running-max scan
    logits = Tensor("L", [1, 8], fmt)
    n = argmax("A", logits, Fixed(8, 4, True))
    doc = _spec(Model("m", [Module("m", inputs=[logits], nodes=[n])]), "argmax_A")
    assert [r["name"] for r in doc["rules"]] == ["start", "scan", "done_return"]
    assert "m_running_max" in {p["name"] for p in doc["properties"]}
    print("test_softmax_norm_embedding_argmax_faithful OK")


def test_output_range_properties():
    fmt = Fixed(8, 4, True)
    a = Tensor("A", [2], fmt)
    b = Tensor("B", [2], fmt)
    n = Node("add", "Y", [a.name, b.name], Fixed(9, 4, True), [2])
    doc = _spec(Model("m", [Module("m", inputs=[a, b], nodes=[n])]), "add_Y")
    assert "y_bounds" in {p["name"] for p in doc["properties"]}, "add spec missing y_bounds"
    n = Node("pow", "P", [a.name], Fixed(12, 6, True), [2], {"exponent": 2.0})
    doc = _spec(Model("m", [Module("m", inputs=[a], nodes=[n])]), "pow_P")
    assert "y_bounds" in {p["name"] for p in doc["properties"]}, "pow spec missing y_bounds"
    print("test_output_range_properties OK")


def test_kv_cache_specs_faithful():
    from gatecraft.gir import Fixed, Tensor, Memory, Module, Model, kv_write, kv_attention
    fmt = Fixed(8, 4, True)
    k = Tensor("k", [1, 4], fmt)
    v = Tensor("v", [1, 4], fmt)
    cache = Memory("kv_cache", 2 * 1 * 8 * 4, fmt, purpose="kv")
    n1 = kv_write("W", k, v, cache, fmt, seq=8, heads=1, head_dim=4)
    n2 = kv_attention("A", k, cache, fmt, seq=8, heads=1, head_dim=4)
    model = Model("m", [Module("m", inputs=[k, v], memories=[cache], nodes=[n1, n2])])
    # kv_write: matches _emit_kv_write's FSM
    doc = _spec(model, "kv_write_W")
    assert [r["name"] for r in doc["rules"]] == ["start", "k_write", "v_write", "advance", "done_return"], \
        [r["name"] for r in doc["rules"]]
    assert {"k_addr_correct", "v_addr_correct", "d_bounds"} <= {p["name"] for p in doc["properties"]}
    # kv_attention: matches _emit_kv_attention's 7-state FSM
    doc = _spec(model, "kv_attention_A")
    assert [r["name"] for r in doc["rules"]] == ["start", "scores", "max_stage", "exp_stage",
                                                 "norm_stage", "output_stage", "done_return"], \
        [r["name"] for r in doc["rules"]]
    prop_names = {p["name"] for p in doc["properties"]}
    assert {"score_step", "m_running_max", "p_norm", "j_bounds"} <= prop_names
    assert {f["name"] for f in doc.get("functions", [])} == {"exp", "recip"}
    print("test_kv_cache_specs_faithful OK")


def test_pwl_blackboxes_pinned_by_axioms():
    """The blackbox nonlinearities must be pinned to their concrete PWL tables
    by boundary-point axioms (not just trivial axioms), with the table
    parameters attached in metadata."""
    fmt = Fixed(16, 8, True)
    x = Tensor("X", [1, 4], fmt)
    n = Node("tanh", "T", [x.name], fmt, [1, 4])
    doc = _spec(Model("m", [Module("m", inputs=[x], nodes=[n])]), "tanh_T")
    axioms = doc.get("axioms", [])
    assert len(axioms) >= 66, f"expected >=66 tanh axioms, got {len(axioms)}"
    assert any(a["name"].startswith("tanh_pt_") for a in axioms), "missing point axioms"
    assert any(a["name"] == "tanh_range" for a in axioms), "missing range axiom"
    pwl = doc["metadata"]["gatecraft"].get("pwl", {})
    assert "tanh" in pwl and "m" in pwl["tanh"] and "b" in pwl["tanh"], "PWL table metadata missing"
    # every point axiom must match the bit-exact reference table
    import re
    import numpy as np
    from gatecraft.luts import pwl_eval, pwl_table
    table = pwl_table("tanh", fmt)
    n_checked = 0
    for a in axioms:
        m = re.match(r"\(eq \(tanh (\d+)\) (-?\d+)\)", a["statement"])
        if m:
            q, y = int(m.group(1)), int(m.group(2))
            xv = q - (1 << 16) if q >= (1 << 15) else q
            assert y == int(pwl_eval(np.asarray([xv]), table, fmt)[0]), f"axiom mismatch at q={q}"
            n_checked += 1
    assert n_checked >= 65, f"only {n_checked} point axioms checked"
    print("test_pwl_blackboxes_pinned_by_axioms OK")


if __name__ == "__main__":
    test_systolic_matmul_spec_matches_rtl_fsm()
    print("test_systolic_matmul_spec_matches_rtl_fsm OK")
    test_softmax_norm_embedding_argmax_faithful()
    print("test_softmax_norm_embedding_argmax_faithful OK")
    test_output_range_properties()
    print("test_output_range_properties OK")
    test_kv_cache_specs_faithful()
    print("test_kv_cache_specs_faithful OK")
    test_pwl_blackboxes_pinned_by_axioms()
    print("test_pwl_blackboxes_pinned_by_axioms OK")
    print("ALL ISIR FIDELITY CHECKS PASSED")
