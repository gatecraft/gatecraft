# src/gatecraft/backends/isir.py
#
# ISIR backend: emit ``.isir`` specification files.
# 
# GateCraft uses **two IRs** for distinct jobs:
# 
# * **GIR** (``gatecraft/gir.py``) — the *datapath* IR: tensors, fixed-point formats,
#   matmul/attention/norms/activations.
# * **ISIR** (InterScope IR, spec version 0.1) — the *verification* IR.  This backend
#   lowers the **verifiable control/spec subset** of each module (handshake FSM:
#   state, counters, done) into a schema-conformant ``.isir`` spec with rules,
#   directives and safety properties, so it can be checked with SymbiYosys, Kōika or
#   ACL2 via InterScope.

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Dict, List, Optional

from .. import gir
from ..gir import Fixed, Model, Node, ceil_log2, fixed_accumulator, fixed_product, width_of
from ..luts import scale_const


_NAME_BAD = re.compile(r"[^A-Za-z0-9_]+")


def _safe_module_name(op: str, name: str) -> str:
    """ISIR module names must match ^[a-zA-Z_][a-zA-Z0-9_]*$ (InterScope's
    schema); ONNX node names contain '/', '.' etc. so sanitize them while
    keeping the op prefix for traceability."""
    s = f"{op}_{name}"
    s = re.sub(r"_+", "_", _NAME_BAD.sub("_", s)).strip("_")
    if not s or not (s[0].isalpha() or s[0] == "_"):
        s = "_" + s
    return s


def emit_isir(model: Model, validate: bool = True) -> Dict[str, str]:
    """Return one ``.isir`` spec per compute node, keyed ``{op}_{name}``."""
    out: Dict[str, str] = {}
    for mod in model.modules:
        for node in mod.nodes:
            key = _safe_module_name(node.op, node.name)
            doc = _spec_for_node(mod, node)
            if validate:
                errs = validate_isir(doc)
                if errs:
                    raise ValueError(f"ISIR spec for '{key}' failed validation: {errs}")
            out[key] = json.dumps(doc, indent=2) + "\n"
    return out


def validate_isir(doc: dict) -> List[str]:
    """Lightweight structural validation against the ISIR 0.1 required keys.

    Full JSON-Schema validation is available via InterScope's
    ``conf/schemas/isir_schema.yaml`` (vendored at
    ``third_party/isir_schema.yaml``).
    """
    errs: List[str] = []
    if not isinstance(doc, dict):
        return ["document is not an object"]
    if doc.get("isir_version") != "0.1":
        errs.append("isir_version must be '0.1'")
    mod = doc.get("module")
    if not isinstance(mod, dict):
        return errs + ["missing 'module' object"]
    for req in ("name", "clocks", "resets", "state", "rules"):
        if req not in mod:
            errs.append(f"module missing required key '{req}'")
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", str(mod.get("name", ""))):
        errs.append(f"module name {mod.get('name')!r} must match ^[a-zA-Z_][a-zA-Z0-9_]*$ "
                    "(InterScope's schema rejects ONNX node names with '/' or '.')")
    for c in mod.get("clocks", []):
        if c.get("edge") not in ("posedge", "negedge"):
            errs.append(f"clock {c.get('name')} has invalid edge")
    for r in mod.get("resets", []):
        if r.get("polarity") not in ("active_high", "active_low"):
            errs.append(f"reset {r.get('name')} has invalid polarity")
    for s in mod.get("state", []):
        if s.get("kind") not in ("register", "memory", "wire"):
            errs.append(f"state {s.get('name')} has invalid kind")
    for p in mod.get("properties", []):
        if not p.get("name") or not p.get("kind") or not isinstance(p.get("expression"), dict):
            errs.append(f"property {p.get('name')} is missing name/kind/expression")
    prop_names = {p.get("name") for p in mod.get("properties", [])}
    for po in mod.get("proof_obligations", []):
        if not po.get("property") or not po.get("engine"):
            errs.append("proof obligation is missing 'property' or 'engine'")
        if po.get("property") and po["property"] not in prop_names:
            errs.append(f"proof obligation references undefined property '{po['property']}'")
        if po.get("engine") == "theorem_proving" and not po.get("backend"):
            errs.append(f"proof obligation '{po.get('property')}' needs a 'backend' for theorem_proving")
    return errs


def _spec_for_node(mod: gir.Module, node: Node) -> dict:
    if node.op == "matmul":
        return _systolic_matmul_spec(mod, node) if node.attr("systolic") is not None \
            else _matmul_spec(mod, node)
    if node.op == "sparse_matmul":
        return _sparse_matmul_spec(mod, node)
    if node.op in ("add", "sub", "mul", "relu", "div"):
        return _elementwise_spec(mod, node)
    if node.op == "scale":
        return _scale_spec(mod, node)
    if node.op in ("gelu", "silu", "sigmoid", "tanh", "sqrt"):
        return _activation_spec(mod, node)
    if node.op == "softmax":
        return _softmax_spec(mod, node)
    if node.op in ("layernorm", "rmsnorm"):
        return _norm_spec(mod, node)
    if node.op in ("reshape", "transpose", "slice", "expand"):
        return _shape_spec(mod, node)
    if node.op == "pow":
        return _pow_spec(mod, node)
    if node.op == "requantize":
        return _requantize_spec(mod, node)
    if node.op == "embedding":
        return _embedding_spec(mod, node)
    if node.op == "argmax":
        return _argmax_spec(mod, node)
    if node.op == "kv_write":
        return _kv_write_spec(mod, node)
    if node.op == "kv_attention":
        return _kv_attention_spec(mod, node)
    if node.op == "eq":
        return _eq_spec(mod, node)
    if node.op == "where":
        return _where_spec(mod, node)
    if node.op == "rotary":
        return _rotary_spec(mod, node)
    return _generic_op_spec(mod, node)


def _clk() -> List[dict]:
    from ..settings import settings
    return [{"name": "clk", "edge": "posedge", "period": settings.clock_period}]


def _rst() -> List[dict]:
    return [{"name": "rst_n", "polarity": "active_low", "async": False, "affects": "all"}]


def _io(name: str, direction: str, type_: str, protocol: str = "fixed_cycle") -> dict:
    return {"name": name, "direction": direction, "type": type_, "protocol": protocol}


def _reg(name: str, type_: str, initial: Any = 0) -> dict:
    return {"name": name, "kind": "register", "type": type_, "initial": initial}


def _type_of(dt: Any) -> str:
    try:
        w = width_of(dt)
        # Encode signedness so InterScope's `--compile --backend direct` path can
        # sign-extend fixed-point operands (the default `bits<N>` is unsigned).
        if isinstance(dt, Fixed) and dt.signed:
            return f"signed<bits<{w}>>"
        return f"bits<{w}>"
    except TypeError:
        return "bool"


def _start_assume() -> dict:
    return {"type": "assume", "name": "start_only_when_idle",
            "expression": "(or (not (read start)) (eq (read fsm) 0))"}


def _streaming_rules(size: int, compute_actions: List[str], reset_actions: List[str]) -> List[dict]:
    read = lambda x: f"(read {x})"
    last = f"(eq {read('i')} {size - 1})"
    return [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": [f"(write fsm 1)", f"(write i 0)", f"(write done 0)"] + reset_actions},
        {"name": "compute",
         "condition": f"(eq {read('fsm')} 1)",
         "action": compute_actions + [
             f"(write i (ite {last} 0 (add {read('i')} 1)))",
             f"(write fsm (ite {last} 2 1))",
             f"(write done (ite {last} 1 0))"]},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 2)",
         "action": [f"(write done 0)", "(write fsm 0)"]},
    ]


def _assemble(design: str, ios_in: List[dict], ios_out: List[dict], state: List[dict],
              rules: List[dict], directives: List[dict], properties: List[dict],
              proof_obligations: List[dict], category: str, note: str,
              functions: Optional[List[dict]] = None,
              axioms: Optional[List[dict]] = None) -> dict:
    module: Dict[str, Any] = {
        "name": _safe_module_name(*design.split("_", 1)) if "/" in design or "." in design else design,
        "version": "0.1",
        "clocks": _clk(),
        "resets": _rst(),
        "inputs": ios_in,
        "outputs": ios_out,
        "state": state,
        "rules": rules,
        "directives": directives,
        "properties": properties,
        "proof_obligations": proof_obligations,
        "schedule": {"kind": "parallel"},
        "metadata": {
            "design_category": category,
            "design_level": 1,
            "expected_properties": [p["name"] for p in properties],
            "gatecraft": {"note": note},
        },
    }
    if functions:
        module["functions"] = functions
    if axioms:
        module["axioms"] = axioms
    return {"isir_version": "0.1", "module": module}


def _matmul_spec(mod: gir.Module, node: Node) -> dict:
    a_t = mod.tensor_map()[node.inputs[0]]
    b_t = mod.tensor_map()[node.inputs[1]]
    M, K = a_t.shape[0], a_t.shape[1]
    N = b_t.shape[1]
    M_W = ceil_log2(M)
    K_W = ceil_log2(K)

    af = a_t.dtype if isinstance(a_t.dtype, Fixed) else None
    bf = b_t.dtype if isinstance(b_t.dtype, Fixed) else None
    if af is None or bf is None:
        raise TypeError("matmul ISIR spec requires Fixed dtypes")
    A_W, B_W = af.width, bf.width
    ACC_W = fixed_accumulator(fixed_product(af, bf), K).width

    # Control FSM encoding: fsm in {0=IDLE,1=RUN,2=DONE}
    m, k, fsm, done, start, acc = "m", "k", "fsm", "done", "start", "acc"
    a, b = "a", "b"

    def read(x):
        return f"(read {x})"

    last_k = f"(eq {read(k)} {K - 1})"
    last_m = f"(eq {read(m)} {M - 1})"
    complete = f"(and {last_k} {last_m})"

    # The ``mac`` rule models the datapath (like examples/mac/mac.isir) with the
    # ``(mul ...)`` expression, and carries the control counters in the same rule.
    rules = [
        {
            "name": "idle_start",
            "condition": f"(and (eq {read(fsm)} 0) {read(start)})",
            "action": [
                f"(write {fsm} 1)",
                f"(write {m} 0)",
                f"(write {k} 0)",
                f"(write {acc} 0)",
                f"(write {done} 0)",
            ],
        },
        {
            "name": "mac",
            "condition": f"(eq {read(fsm)} 1)",
            "action": [
                f"(write {acc} (add {read(acc)} (mul {read(a)} {read(b)})))",
                f"(write {k} (ite {last_k} 0 (add {read(k)} 1)))",
                f"(write {m} (ite {last_k} (ite {last_m} {read(m)} (add {read(m)} 1)) {read(m)}))",
                f"(write {fsm} (ite {complete} 2 1))",
                f"(write {done} (ite {complete} 1 0))",
            ],
        },
        {
            "name": "done_return",
            "condition": f"(eq {read(fsm)} 2)",
            "action": [f"(write {done} 0)"],
        },
    ]

    directives = [
        {
            "type": "assume",
            "name": "start_only_when_idle",
            "expression": f"(or (not {read(start)}) (eq {read(fsm)} 0))",
        },
        {
            "type": "assume",
            "name": "operands_bounded",
            "expression": f"(and (le {read(a)} {(1 << (A_W - 1)) - 1}) (le {read(b)} {(1 << (B_W - 1)) - 1}))",
        },
    ]

    properties = [
        {
            "name": "m_k_bounds",
            "kind": "safety",
            "expression": {
                "kind": "always",
                "operand": f"(and (lt {read(m)} {M}) (lt {read(k)} {K}))",
            },
            "proof_status": "unproved",
        },
        {
            "name": "done_implies_complete",
            "kind": "safety",
            "expression": {
                "kind": "always",
                "operand": f"(or (not {read(done)}) (eq {read(fsm)} 2))",
            },
            "proof_status": "unproved",
        },
        {
            "name": "acc_mac",
            "kind": "transition",
            "expression": {
                "kind": "transition",
                # Unscoped on purpose: the rule-splitting pass renames rules,
                # which orphans `"rule": "mac"`; the unscoped statement is
                # equivalent here because only the mac rule changes `acc`.
                "operand": f"(eq {read(acc)} (add (prev {acc}) (mul {a} {b})))",
            },
            "proof_status": "unproved",
        },
    ]

    proof_obligations = [
        {"property": "acc_mac", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "m_k_bounds", "status": "unproved", "engine": "theorem_proving", "backend": "acl2"},
        {"property": "done_implies_complete", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "done_implies_complete", "engine": "model_checking"},
        {"property": "m_k_bounds", "engine": "model_checking"},
    ]

    state = [
        {"name": fsm, "kind": "register", "type": "bits<2>", "initial": 0},
        {"name": m, "kind": "register", "type": f"bits<{M_W}>", "initial": 0},
        {"name": k, "kind": "register", "type": f"bits<{K_W}>", "initial": 0},
        {"name": done, "kind": "register", "type": "bool", "initial": False},
        {"name": acc, "kind": "register", "type": f"bits<{ACC_W}>", "initial": 0},
    ]

    return {
        "isir_version": "0.1",
        "module": {
            "name": _safe_module_name(node.op, node.name),
            "version": "0.1",
            "clocks": _clk(),
            "resets": [{"name": "rst_n", "polarity": "active_low", "async": False, "affects": "all"}],
            "inputs": [
                {"name": start, "direction": "input", "type": "bool", "protocol": "fixed_cycle"},
                {"name": a, "direction": "input", "type": f"bits<{A_W}>", "protocol": "fixed_cycle"},
                {"name": b, "direction": "input", "type": f"bits<{B_W}>", "protocol": "fixed_cycle"},
            ],
            "outputs": [
                {"name": done, "direction": "output", "type": "bool", "protocol": "fixed_cycle"},
                {"name": "acc", "direction": "output", "type": f"bits<{ACC_W}>", "protocol": "fixed_cycle"},
            ],
            "state": state,
            "rules": rules,
            "directives": directives,
            "properties": properties,
            "proof_obligations": proof_obligations,
            "schedule": {"kind": "parallel"},
            "metadata": {
                "design_category": "matmul",
                "design_level": 2,
                "expected_properties": ["acc_mac", "m_k_bounds", "done_implies_complete"],
                "gatecraft": {
                    "note": "verification spec (control FSM + MAC datapath via (mul ...)); "
                            "RTL is generated from this ISIR spec by gatecraft.backends.rtl",
                    "shape": {"M": M, "K": K, "N": N},
                    **_systolic_meta(node, M, K, N),
                },
            },
        },
    }


def _systolic_meta(node: Node, M: int, K: int, N: int) -> Dict[str, Any]:
    """Surface a matmul's systolic target (automated tiling) in the spec metadata."""
    from ..gir import Systolic, systolic_plan
    s = node.attr("systolic")
    if s is None:
        return {}
    if isinstance(s, Systolic):
        plan = s.plan(M, K, N)
    else:
        plan = Systolic(**s).plan(M, K, N)
    return {
        "systolic": {
            "grid": [plan.rows, plan.cols],
            "dataflow": plan.dataflow,
            "tiles": {"m": plan.m_tiles, "n": plan.n_tiles, "k_steps": plan.k_steps},
            "cycles": plan.cycles,
            "pe_utilization": round(plan.pe_utilization, 4),
        }
    }


def _sparse_matmul_spec(mod: gir.Module, node: Node) -> dict:
    """2:4 sparse matmul: control FSM (a ``j`` counter over the K/2 non-zeros)
    with a ``(mul a w_val)`` MAC term; the 2:4 gather is done by the host, which
    presents the gathered ``a`` each cycle (sparsity captured in metadata)."""
    design = f"{node.op}_{node.name}"
    tm = mod.tensor_map()
    a_t = tm[node.inputs[0]]
    wv_t = tm[node.inputs[1]]
    M, K = a_t.shape
    _, N = wv_t.shape
    J = K // 2                     # number of non-zero terms per output
    A_W = width_of(a_t.dtype)
    W_W = width_of(wv_t.dtype)
    ACC_W = width_of(node.dtype)
    J_W = ceil_log2(J)
    read = lambda x: f"(read {x})"

    start, j, done, acc = "start", "j", "done", "acc"
    rules = [
        {"name": "idle_start", "condition": f"(and (eq {read('fsm')} 0) {read(start)})",
         "action": ["(write fsm 1)", f"(write {j} 0)", f"(write {acc} 0)", "(write done 0)"]},
        {"name": "mac", "condition": f"(eq {read('fsm')} 1)",
         "action": [
             f"(write {acc} (add {read(acc)} (mul a w_val)))",
             f"(ite (eq {read(j)} {J - 1}) (write fsm 2) (write {j} (add {read(j)} 1)))",
         ]},
        {"name": "done_return", "condition": f"(eq {read('fsm')} 2)",
         "action": ["(write done 1)", "(write fsm 0)"]},
    ]
    directives = [_start_assume()]
    properties = [
        {"name": "done_implies_finish", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(or (not {read(done)}) (eq {read('fsm')} 0))"}},
        {"name": "acc_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(and (ge {read(acc)} -{1 << (ACC_W - 1)}) (le {read(acc)} {(1 << (ACC_W - 1)) - 1}))"}},
    ]
    po = [
        {"property": "done_implies_finish", "engine": "model_checking"},
        {"property": "acc_bounds", "engine": "model_checking"},
    ]
    state = [
        {"name": "fsm", "kind": "register", "type": "bits<2>", "initial": 0},
        {"name": j, "kind": "register", "type": f"bits<{J_W}>", "initial": 0},
        {"name": done, "kind": "register", "type": "bool", "initial": False},
        {"name": acc, "kind": "register", "type": f"bits<{ACC_W}>", "initial": 0},
    ]
    return {
        "isir_version": "0.1",
        "module": {
            "name": _safe_module_name(*design.split("_", 1)) if "/" in design or "." in design else design,
            "version": "0.1",
            "clocks": [_clk()[0]],
            "resets": [_rst()[0]],
            "inputs": [
                {"name": start, "direction": "input", "type": "bool", "protocol": "fixed_cycle"},
                {"name": "a", "direction": "input", "type": f"bits<{A_W}>", "protocol": "fixed_cycle"},
                {"name": "w_val", "direction": "input", "type": f"bits<{W_W}>", "protocol": "fixed_cycle"},
                {"name": "w_idx", "direction": "input", "type": "bits<2>", "protocol": "fixed_cycle"},
            ],
            "outputs": [
                {"name": done, "direction": "output", "type": "bool", "protocol": "fixed_cycle"},
                {"name": "acc", "direction": "output", "type": f"bits<{ACC_W}>", "protocol": "fixed_cycle"},
            ],
            "state": state,
            "rules": rules,
            "directives": directives,
            "properties": properties,
            "proof_obligations": po,
            "schedule": {"kind": "parallel"},
            "metadata": {
                "design_category": "sparse_matmul",
                "design_level": 2,
                "gatecraft": {
                    "note": "2:4 sparse GEMM control FSM over K/2 non-zeros; the 2:4 gather "
                            "(a[(j/2)*4 + w_idx]) is presented by the host as input 'a'.",
                    "shape": {"M": M, "K": K, "N": N, "J": J},
                },
            },
        },
    }


def _elementwise_spec(mod: gir.Module, node: Node) -> dict:
    design = f"{node.op}_{node.name}"
    tm = mod.tensor_map()
    ins = [tm[i] for i in node.inputs]
    size = math.prod(ins[0].shape) if ins[0].shape else 1
    read = lambda x: f"(read {x})"

    if node.op == "relu":
        wa = width_of(ins[0].dtype)
        W = wa
        ios_in = [_io("x", "input", f"signed<bits<{wa}>>")]
        compute = [f"(write y (ite (lt {read('x')} 0) 0 {read('x')}))"]
        prop = f"(eq {read('y')} (ite (lt x 0) 0 x))"
    else:
        wa, wb = width_of(ins[0].dtype), width_of(ins[1].dtype)
        W = width_of(node.dtype)
        sym = {"add": "add", "sub": "sub", "mul": "mul", "div": "div"}[node.op]
        ios_in = [_io("a", "input", f"signed<bits<{wa}>>"), _io("b", "input", f"signed<bits<{wb}>>")]
        a_expr, b_expr = read('a'), read('b')
        if node.op in ("add", "sub"):
            # align both operands to the output frac before combining.
            # Left-shifts must be *multiplies* (Verilog `<<` truncates to the
            # operand width); right-shifts are arithmetic shifts.
            af, bf, of = ins[0].dtype, ins[1].dtype, node.dtype
            if isinstance(af, Fixed) and isinstance(bf, Fixed) and isinstance(of, Fixed):
                a_scale = of.frac - af.frac
                b_scale = of.frac - bf.frac
                if a_scale > 0:
                    a_expr = f"(mul {a_expr} {1 << a_scale})"
                elif a_scale < 0:
                    a_expr = f"(ashr {a_expr} {-a_scale})"
                if b_scale > 0:
                    b_expr = f"(mul {b_expr} {1 << b_scale})"
                elif b_scale < 0:
                    b_expr = f"(ashr {b_expr} {-b_scale})"
            compute = [f"(write y ({sym} {a_expr} {b_expr}))"]
        elif node.op == "div":
            # y = round(a * 2^scale / b), scale = bf.frac - af.frac + of.frac
            af, bf, of = ins[0].dtype, ins[1].dtype, node.dtype
            if isinstance(af, Fixed) and isinstance(bf, Fixed) and isinstance(of, Fixed):
                scale = bf.frac - af.frac + of.frac
                if scale > 0:
                    a_expr = f"(mul {a_expr} {1 << scale})"
                elif scale < 0:
                    a_expr = f"(ashr {a_expr} {-scale})"
                num = f"(add {a_expr} (ashr {read('b')} 1))"
                compute = [f"(write y (div {num} {read('b')}))"]
            else:
                compute = [f"(write y (div {a_expr} {b_expr}))"]
        else:
            compute = [f"(write y ({sym} {a_expr} {b_expr}))"]
        prop = f"(eq {read('y')} ({sym} {a_expr} {b_expr}))"

    ios_in.append(_io("start", "input", "bool"))
    ios_out = [_io("y", "output", f"signed<bits<{W}>>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", f"signed<bits<{W}>>", 0)]
    rules = _streaming_rules(size, compute, ["(write y 0)"])
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "compute", "operand": prop}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {size})"}},
    ]
    props.append(
        {"name": "y_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always",
                        "operand": f"(or (le {read('y')} {(1 << (W - 1)) - 1}) (ge {read('y')} {1 << (W - 1)}))"}})
    po = [
        {"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "i_bounds", "status": "unproved", "engine": "theorem_proving", "backend": "acl2"},
        {"property": "i_bounds", "engine": "model_checking"},
        {"property": "y_bounds", "engine": "model_checking"},
    ]
    return _assemble(design, ios_in, ios_out, state, rules, [_start_assume()], props, po,
                     node.op, f"{node.op} over {size} element(s)")


def _scale_spec(mod: gir.Module, node: Node) -> dict:
    design = f"{node.op}_{node.name}"
    t = mod.tensor_map()[node.inputs[0]]
    W = width_of(t.dtype)
    size = math.prod(t.shape) if t.shape else 1
    c, s = scale_const(node.attr("factor", 1.0))
    read = lambda x: f"(read {x})"
    ios_in = [_io("x", "input", f"bits<{W}>"), _io("start", "input", "bool")]
    ios_out = [_io("y", "output", f"bits<{W}>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", f"bits<{W}>", 0)]
    compute = [f"(write y (ashr (mul {read('x')} {c}) {s}))"]
    rules = _streaming_rules(size, compute, ["(write y 0)"])
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "compute",
                        "operand": f"(eq {read('y')} (ashr (mul x {c}) {s}))"}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {size})"}},
    ]
    po = [
        {"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "i_bounds", "status": "unproved", "engine": "theorem_proving", "backend": "acl2"},
        {"property": "i_bounds", "engine": "model_checking"},
    ]
    return _assemble(design, ios_in, ios_out, state, rules, [_start_assume()], props, po,
                     "scale", f"scale by {node.attr('factor', 1.0)} ~ {c}/2^{s} (>> {s} applied in RTL)")


def _pwl_axioms(fn: str, table: dict, kind: str, fmt, out_hi: int = None) -> list:
    """Pin an uninterpreted function to its concrete PWL table.

    The RTL evaluates the blackbox with exactly this table, so boundary-point
    axioms make the function spec concrete instead of vacuous: a
    piecewise-linear function is fully determined by its N+1 segment-boundary
    values.  Inputs are emitted as two's-complement bit patterns (non-negative
    literals); outputs may be negative (ISIR accepts negative int literals)."""
    import numpy as np

    from ..luts import geo_pwl_eval, pwl_eval, pwl_exp_eval

    W = table.get("W", fmt.width)
    mask = (1 << W) - 1
    N = table["N"]
    seg_shift = table["seg_shift"]
    lo = table["lo"]
    axioms = []
    if kind in ("uniform", "exp"):
        seg_w = 1 << seg_shift
        ev = (lambda x: pwl_exp_eval(np.asarray([x]), table)[0]) if kind == "exp" \
            else (lambda x: pwl_eval(np.asarray([x]), table, fmt)[0])
        for i in range(N):
            x = lo + i * seg_w
            axioms.append({"name": f"{fn}_pt_{i}",
                           "statement": f"(eq ({fn} {x & mask}) {int(ev(x))})"})
        x_last = 0 if kind == "exp" else (1 << (W - 1)) - 1
        axioms.append({"name": f"{fn}_pt_last",
                       "statement": f"(eq ({fn} {x_last & mask}) {int(ev(x_last))})"})
    else:  # geometric (sqrt/rsqrt/recip): pin the mantissa PWL + one sample per octave
        if out_hi is None:
            out_hi = (1 << W) - 1
        M_F = table["MF"]
        seg_w = 1 << seg_shift
        ev = lambda q: geo_pwl_eval(np.asarray([q]), table, 0, out_hi)[0]
        j0 = (M_F + 1) // 2
        sh = 2 * j0 - M_F
        for i in range(N):
            q = (table["lo"] + i * seg_w) << sh
            axioms.append({"name": f"{fn}_m_pt_{i}",
                           "statement": f"(eq ({fn} {q & mask}) {int(ev(q))})"})
        w_mid = table["lo"] + (N // 2) * seg_w
        for j in range(W // 2 + 1):
            q = (w_mid << (2 * j - M_F)) if 2 * j >= M_F else (w_mid >> (M_F - 2 * j))
            axioms.append({"name": f"{fn}_oct_{j}",
                           "statement": f"(eq ({fn} {q & mask}) {int(ev(q))})"})
    axioms.append({"name": f"{fn}_range",
                   "statement": f"(le ({fn} v) {(1 << W) - 1})"})
    return axioms


def _attach_pwl_metadata(doc: dict, fn: str, table: dict, kind: str) -> dict:
    """Attach the concrete PWL table parameters to the spec metadata so the
    verification tooling (and reviewers) can cross-check the axioms."""
    import numpy as np

    meta = {"kind": kind, "segments": int(table["N"]),
            "seg_shift": int(table.get("seg_shift", 0)), "SF": int(table.get("SF", 0)),
            "lo": int(table.get("lo", 0))}
    for key in ("m", "b"):
        if key in table:
            meta[key] = [int(v) for v in np.asarray(table[key]).flatten()]
    doc["module"]["metadata"]["gatecraft"].setdefault("pwl", {})[fn] = meta
    return doc


def _activation_spec(mod: gir.Module, node: Node) -> dict:
    """gelu/silu/sigmoid — the nonlinearity is a *blackbox* (uninterpreted function)."""
    design = f"{node.op}_{node.name}"
    t = mod.tensor_map()[node.inputs[0]]
    W = width_of(t.dtype)
    size = math.prod(t.shape) if t.shape else 1
    fn = node.op
    read = lambda x: f"(read {x})"
    ios_in = [_io("x", "input", f"bits<{W}>"), _io("start", "input", "bool")]
    ios_out = [_io("y", "output", f"bits<{W}>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", f"bits<{W}>", 0)]
    rules = _streaming_rules(size, [f"(write y ({fn} {read('x')}))"], ["(write y 0)"])
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "compute",
                        "operand": f"(eq {read('y')} ({fn} x))"}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {size})"}},
    ]
    po = [
        {"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "i_bounds", "status": "unproved", "engine": "theorem_proving", "backend": "acl2"},
        {"property": "i_bounds", "engine": "model_checking"},
    ]
    fmt = t.dtype
    if fn == "sqrt":
        from ..luts import geo_sqrt_table
        table = geo_sqrt_table(fmt.frac)
        axioms = _pwl_axioms(fn, table, "geo", fmt, out_hi=(1 << W) - 1)
        pwl_kind = "geo"
    else:
        from ..luts import pwl_table
        table = pwl_table(fn, fmt)
        axioms = _pwl_axioms(fn, table, "uniform", fmt)
        pwl_kind = "uniform"
    functions = [{"name": fn, "params": [{"name": "x", "type": f"bits<{W}>"}], "return": f"bits<{W}>"}]
    doc = _assemble(design, ios_in, ios_out, state, rules, [_start_assume()], props, po,
                    node.op, f"{node.op} blackbox pinned to its concrete PWL table "
                    f"({len(axioms)} axioms, bit-exact with the RTL)",
                    functions=functions, axioms=axioms)
    return _attach_pwl_metadata(doc, fn, table, pwl_kind)


def _softmax_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the emitted memory-based softmax: per-row max (with
    the causal ``x_eff`` mask) -> exp sum -> normalize, over a ``c_mem`` output
    memory.  ``exp``/``recip`` remain blackboxes (PWL tables are the bind)."""
    t = mod.tensor_map()[node.inputs[0]]
    shape = list(t.shape)
    L = shape[-1]
    R = math.prod(shape[:-1]) if len(shape) > 1 else 1
    W = width_of(t.dtype)
    F = t.dtype.frac
    S = R * L
    SW = W + ceil_log2(L)
    MIN = -(1 << (W - 1))
    MIN &= (1 << W) - 1  # two's-complement bit pattern (Koika/Coq reject negative numerals)
    causal = bool(node.attr("causal", False))
    read = lambda x: f"(read {x})"
    x_eff = (f"(ite (gt {read('j')} (mod {read('row')} {L})) {MIN} {read('x')})"
             if causal else read("x"))
    ios_in = [_io("start", "input", "bool"), _io("x", "input", f"signed<bits<{W}>>")]
    ios_out = [_io("y", "output", f"signed<bits<{W}>>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<3>", 0), _reg("row", f"bits<{ceil_log2(R)}>", 0),
             _reg("j", f"bits<{ceil_log2(L)}>", 0), _reg("done", "bool", False),
             _reg("m", f"signed<bits<{W}>>", MIN & ((1 << W) - 1)), _reg("s_sum", f"signed<bits<{SW}>>", 0),
             _reg("y", f"signed<bits<{W}>>", 0),
             {"name": "c_mem", "kind": "memory", "type": f"bits<{W}>", "depth": S, "initial": 0}]
    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write row 0)", "(write j 0)",
                    f"(write m {MIN})", "(write s_sum 0)", "(write done 0)"]},
        {"name": "max_stage",
         "condition": f"(eq {read('fsm')} 1)",
         "action": [f"(write m (ite (gt {x_eff} {read('m')}) {x_eff} {read('m')}))",
                    f"(write j (ite (eq {read('j')} {L - 1}) 0 (add {read('j')} 1)))",
                    f"(write fsm (ite (eq {read('j')} {L - 1}) 2 1))"]},
        {"name": "exp_stage",
         "condition": f"(eq {read('fsm')} 2)",
         "action": [f"(write s_sum (add {read('s_sum')} (exp (sub {x_eff} {read('m')}))))",
                    f"(write j (ite (eq {read('j')} {L - 1}) 0 (add {read('j')} 1)))",
                    f"(write fsm (ite (eq {read('j')} {L - 1}) 3 2))"]},
        {"name": "norm_stage",
         "condition": f"(eq {read('fsm')} 3)",
         "action": [f"(write y (ashr (mul (exp (sub {x_eff} {read('m')})) (recip {read('s_sum')})) {F}))",
                    f"(mem_write c_mem (add (mul {read('row')} {L}) {read('j')}) {read('y')})",
                    f"(write j (ite (eq {read('j')} {L - 1}) 0 (add {read('j')} 1)))",
                    f"(write row (ite (and (eq {read('j')} {L - 1}) (not (eq {read('row')} {R - 1}))) (add {read('row')} 1) {read('row')}))",
                    f"(write m (ite (and (eq {read('j')} {L - 1}) (not (eq {read('row')} {R - 1}))) {MIN} {read('m')}))",
                    f"(write s_sum (ite (and (eq {read('j')} {L - 1}) (not (eq {read('row')} {R - 1}))) 0 {read('s_sum')}))",
                    f"(write fsm (ite (and (eq {read('j')} {L - 1}) (eq {read('row')} {R - 1})) 4 3))",
                    f"(write done (ite (and (eq {read('j')} {L - 1}) (eq {read('row')} {R - 1})) 1 0))"]},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 4)",
         "action": ["(write done 0)", "(write fsm 0)"]},
    ]
    props = [
        {"name": "y_norm", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "norm_stage",
                        "operand": f"(eq {read('y')} (ashr (mul (exp (sub {x_eff.replace(read('x'), '(prev x)').replace(read('m'), '(prev m)').replace(read('j'), '(prev j)').replace(read('row'), '(prev row)')})) (recip (prev s_sum))) {F}))"}},
        {"name": "r_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('row')} {R})"}},
        {"name": "j_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('j')} {L})"}},
    ]
    po = [
        {"property": "y_norm", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "r_bounds", "status": "unproved", "engine": "theorem_proving", "backend": "acl2"},
        {"property": "j_bounds", "engine": "model_checking"},
    ]
    functions = [
        {"name": "exp", "params": [{"name": "x", "type": f"signed<bits<{W}>>"}], "return": f"signed<bits<{W}>>"},
        {"name": "recip", "params": [{"name": "v", "type": f"signed<bits<{SW}>>"}], "return": f"signed<bits<{SW}>>"},
    ]
    from ..luts import geo_recip_table, pwl_exp_table
    exp_table = pwl_exp_table(t.dtype)
    recip_table = geo_recip_table(F)
    axioms = (_pwl_axioms("exp", exp_table, "exp", t.dtype)
              + _pwl_axioms("recip", recip_table, "geo", t.dtype, out_hi=1 << (2 * F)))
    doc = _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                    [_start_assume()], props, po, "softmax",
                    f"memory-based softmax (R={R}xL={L}, causal={causal}); exp/recip pinned to their PWL tables",
                    functions=functions, axioms=axioms)
    doc["module"]["metadata"]["gatecraft"]["causal"] = causal
    _attach_pwl_metadata(doc, "exp", exp_table, "exp")
    _attach_pwl_metadata(doc, "recip", recip_table, "geo")
    return doc


def _norm_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the emitted memory-based norm: internal per-token
    reduction (sum for LayerNorm mean, sum-of-squares for RMSNorm ms, then
    variance for LayerNorm), then y = (x - mean) * rsqrt(var + eps) >> F
    (or x * rsqrt(ms + eps) >> F).  ``rsqrt`` remains a blackbox (PWL table)."""
    t = mod.tensor_map()[node.inputs[0]]
    shape = list(t.shape)
    L = shape[-1]
    T = math.prod(shape[:-1]) if len(shape) > 1 else 1
    W = width_of(t.dtype)
    F = t.dtype.frac
    S = T * L
    RW = 2 * W + ceil_log2(L) + 1
    is_rms = node.op == "rmsnorm"
    read = lambda x: f"(read {x})"
    ios_in = [_io("start", "input", "bool"), _io("x", "input", f"signed<bits<{W}>>")]
    ios_out = [_io("y", "output", f"signed<bits<{W}>>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<3>", 0), _reg("tk", f"bits<{ceil_log2(T)}>", 0),
             _reg("k", f"bits<{ceil_log2(L + 1)}>", 0), _reg("done", "bool", False),
             _reg("acc", f"signed<bits<{RW}>>", 0), _reg("y", f"signed<bits<{W}>>", 0),
             {"name": "red", "kind": "memory", "type": f"bits<{W}>", "depth": T, "initial": 0},
             {"name": "red2", "kind": "memory", "type": f"bits<{2 * W}>", "depth": T, "initial": 0}]
    eps = f"(mul {int(round(node.attr('eps', 1e-5) * (1 << (2 * F))))} 1)"
    accumulating = f"(lt {read('k')} {L})"
    tk_next = f"(ite (and (not {accumulating}) (not (eq {read('tk')} {T - 1}))) (add {read('tk')} 1) (ite (and (not {accumulating}) (eq {read('tk')} {T - 1})) 0 {read('tk')}))"
    reduce_acc = f"(add {read('acc')} {'(mul ' + read('x') + ' ' + read('x') + ')' if is_rms else read('x')})"
    var_acc = f"(add {read('acc')} (mul (sub {read('x')} (mem_read red {read('tk')})) (sub {read('x')} (mem_read red {read('tk')}))))"
    # Mirrors _emit_norm exactly: each reduction runs k = 0..L; the cycle at
    # k == L (not accumulating) writes the mean/ms (or variance) and resets
    # k to 0, advancing tk (and fsm) in the same rule.
    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write tk 0)", "(write k 0)", "(write acc 0)", "(write done 0)"]},
        {"name": "reduce",
         "condition": f"(eq {read('fsm')} 1)",
         "action": [
             f"(write acc (ite {accumulating} {reduce_acc} 0))",
             f"(mem_write red {read('tk')} (div {read('acc')} {L}))",
             f"(write k (ite {accumulating} (add {read('k')} 1) 0))",
             f"(write tk {tk_next})",
             f"(write fsm (ite (and (not {accumulating}) (eq {read('tk')} {T - 1})) {2 if is_rms else 3} 1))"]},
    ]
    if is_rms:
        rules += [
            {"name": "normalize",
             "condition": f"(eq {read('fsm')} 2)",
             "action": [f"(write y (ashr (mul {read('x')} (rsqrt (add (mem_read red {read('tk')}) {eps}))) {F}))",
                        f"(write k (ite (eq {read('k')} {L - 1}) 0 (add {read('k')} 1)))",
                        f"(write tk (ite (and (eq {read('k')} {L - 1}) (not (eq {read('tk')} {T - 1}))) (add {read('tk')} 1) {read('tk')}))",
                        f"(write fsm (ite (and (eq {read('k')} {L - 1}) (eq {read('tk')} {T - 1})) 3 2))",
                        f"(write done (ite (and (eq {read('k')} {L - 1}) (eq {read('tk')} {T - 1})) 1 0))"]},
        ]
        y_prop = f"(eq {read('y')} (ashr (mul (prev x) (rsqrt (add (prev red) {eps}))) {F}))"
        norm_note = f"rmsnorm (R={T}xL={L}): internal ms reduction + rsqrt blackbox"
    else:
        rules += [
            {"name": "reduce_var",
             "condition": f"(eq {read('fsm')} 2)",
             "action": [
                 f"(write acc (ite {accumulating} {var_acc} 0))",
                 f"(mem_write red2 {read('tk')} (div {read('acc')} {L}))",
                 f"(write k (ite {accumulating} (add {read('k')} 1) 0))",
                 f"(write tk {tk_next})",
                 f"(write fsm (ite (and (not {accumulating}) (eq {read('tk')} {T - 1})) 3 2))"]},
            {"name": "normalize",
             "condition": f"(eq {read('fsm')} 3)",
             "action": [f"(write y (ashr (mul (sub {read('x')} (mem_read red {read('tk')})) (rsqrt (add (mem_read red2 {read('tk')}) {eps}))) {F}))",
                        f"(write k (ite (eq {read('k')} {L - 1}) 0 (add {read('k')} 1)))",
                        f"(write tk (ite (and (eq {read('k')} {L - 1}) (not (eq {read('tk')} {T - 1}))) (add {read('tk')} 1) {read('tk')}))",
                        f"(write fsm (ite (and (eq {read('k')} {L - 1}) (eq {read('tk')} {T - 1})) 4 3))",
                        f"(write done (ite (and (eq {read('k')} {L - 1}) (eq {read('tk')} {T - 1})) 1 0))"]},
        ]
        y_prop = f"(eq {read('y')} (ashr (mul (sub (prev x) (prev red)) (rsqrt (add (prev red2) {eps}))) {F}))"
        norm_note = f"layernorm (R={T}xL={L}): internal mean/variance reduction + rsqrt blackbox"
    rules += [
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} {6 if not is_rms else 4})",
         "action": ["(write done 0)", "(write fsm 0)"]},
    ]
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "normalize", "operand": y_prop}},
        {"name": "k_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always",
                        "operand": f"(and (lt {read('k')} {L + 1}) (or (not (eq {read('fsm')} {2 if is_rms else 3})) (lt {read('k')} {L})))"}},
    ]
    po = [
        {"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "k_bounds", "status": "unproved", "engine": "theorem_proving", "backend": "acl2"},
        {"property": "k_bounds", "engine": "model_checking"},
    ]
    idx_w = 2 * F + 4  # rsqrt LUT index width (RMS clamp at 4 * 2**(2F))
    functions = [{"name": "rsqrt", "params": [{"name": "v", "type": f"bits<{idx_w}>"}], "return": f"bits<{idx_w}>"}]
    from ..luts import geo_rsqrt_table
    rsqrt_table = geo_rsqrt_table(F)
    axioms = _pwl_axioms("rsqrt", rsqrt_table, "geo", t.dtype, out_hi=1 << (2 * F))
    doc = _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                    [_start_assume()], props, po, node.op, norm_note,
                    functions=functions, axioms=axioms)
    _attach_pwl_metadata(doc, "rsqrt", rsqrt_table, "geo")
    return doc


def _shape_spec(mod: gir.Module, node: Node) -> dict:
    """reshape/transpose/slice/expand — pure data movement (identity copy; the
    index mapping is applied by the top-level scheduler)."""
    design = f"{node.op}_{node.name}"
    tm = mod.tensor_map()
    in_t = None
    for i in node.inputs:
        t = tm.get(i)
        if t is not None and not t.const:
            in_t = t
            break
    if in_t is None:
        in_t = tm[node.inputs[0]]
    W = width_of(node.dtype)
    in_W = width_of(in_t.dtype)
    size = math.prod(node.shape) if node.shape else 1
    read = lambda x: f"(read {x})"
    iname = in_t.name
    ios_in = [_io(iname, "input", f"signed<bits<{in_W}>>"), _io("start", "input", "bool")]
    ios_out = [_io("y", "output", f"signed<bits<{W}>>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", f"signed<bits<{W}>>", 0)]
    rules = _streaming_rules(size, [f"(write y {read(iname)})"], ["(write y 0)"])
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "compute",
                        "operand": f"(eq {read('y')} {read(iname)})"}},
    ]
    po = [{"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"}]
    return _assemble(design, ios_in, ios_out, state, rules, [_start_assume()], props, po,
                     node.op, f"{node.op}: identity data movement (index mapping in the scheduler)")


def _pow_spec(mod: gir.Module, node: Node) -> dict:
    """pow — ``y = x**e`` for integer e (repeated fixed-point multiply)."""
    design = f"{node.op}_{node.name}"
    tm = mod.tensor_map()
    t = tm[node.inputs[0]]
    W = width_of(t.dtype)
    OW = width_of(node.dtype)
    size = math.prod(node.shape) if node.shape else 1
    e = node.attr("exponent", 2.0)
    if e != int(e):
        raise NotImplementedError(f"pow with non-integer exponent {e}")
    e = int(e)
    read = lambda x: f"(read {x})"
    expr = read('x')
    for _ in range(e - 1):
        expr = f"(mul {expr} {read('x')})"
    ios_in = [_io("x", "input", f"bits<{W}>"), _io("start", "input", "bool")]
    ios_out = [_io("y", "output", f"bits<{OW}>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", f"bits<{OW}>", 0)]
    rules = _streaming_rules(size, [f"(write y {expr})"], ["(write y 0)"])
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "compute", "operand": f"(eq {read('y')} {expr})"}},
    ]
    props.append(
        {"name": "y_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always",
                        "operand": f"(or (le {read('y')} {(1 << (OW - 1)) - 1}) (ge {read('y')} {1 << (OW - 1)}))"}})
    po = [{"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
          {"property": "y_bounds", "engine": "model_checking"}]
    return _assemble(design, ios_in, ios_out, state, rules, [_start_assume()], props, po,
                     node.op, f"pow: y = x**{e} via repeated fixed-point multiply")


def _requantize_spec(mod: gir.Module, node: Node) -> dict:
    """requantize — narrow/round a fixed-point value (arithmetic shift + clip)."""
    design = f"{node.op}_{node.name}"
    tm = mod.tensor_map()
    t = tm[node.inputs[0]]
    xf = t.dtype
    of = node.dtype
    shift = xf.frac - of.frac
    W = width_of(xf)
    OW = width_of(of)
    size = math.prod(node.shape) if node.shape else 1
    lo = -(1 << (OW - 1))
    hi = (1 << (OW - 1)) - 1
    read = lambda x: f"(read {x})"
    expr = f"(ashr {read('x')} {shift})" if shift > 0 else read('x')
    expr = f"(ite (lt {expr} {lo}) {lo} (ite (gt {expr} {hi}) {hi} {expr}))"
    ios_in = [_io("x", "input", f"bits<{W}>"), _io("start", "input", "bool")]
    ios_out = [_io("y", "output", f"bits<{OW}>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", f"bits<{OW}>", 0)]
    rules = _streaming_rules(size, [f"(write y {expr})"], ["(write y 0)"])
    props = [
        {"name": "y_bounded", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(and (ge {read('y')} {lo}) (le {read('y')} {hi}))"}},
    ]
    po = [{"property": "y_bounded", "engine": "model_checking"}]
    return _assemble(design, ios_in, ios_out, state, rules, [_start_assume()], props, po,
                     node.op, f"requantize: y = clip(x >> {shift}, {lo}, {hi})")


def _systolic_matmul_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the *emitted* systolic array (gatecraft.backends.rtl):
    R×C PEs, skewed operand flow, 2-stage pipelined MAC, outer tiling and the
    IDLE/RUN/FLUSH/DONE control FSM.  The input SRAMs are host-presented as
    per-cycle wires (``a_in_<i>``/``b_in_<j>``), exactly as the RTL reads them;
    golden equivalence follows by induction over ``pe_mac_step``
    (acc accumulates Σ a·b over the K steps of a tile)."""
    from ..gir import Systolic, systolic_plan
    tm = mod.tensor_map()
    a_t = tm[node.inputs[0]]
    b_t = tm[node.inputs[1]]
    M, K = a_t.shape[-2], a_t.shape[-1]
    N = b_t.shape[-1]
    plan = systolic_plan(node)
    R, C = plan.rows, plan.cols
    m_tiles = (M + R - 1) // R
    n_tiles = (N + C - 1) // C
    STEPS = K + R + C
    A_W = width_of(a_t.dtype)
    B_W = width_of(b_t.dtype)
    ACC_W = width_of(node.dtype)
    read = lambda x: f"(read {x})"

    state = [
        # The systolic spec's own FSM model has five states (0..4: idle, run,
        # store, flush, done_return), so fsm needs 3 bits; the emitted RTL
        # folds store into RUN and uses 2 bits, and the fidelity checks
        # compare observable I/O, not state encodings.
        _reg("fsm", "bits<3>", 0),
        _reg("s_cnt", f"bits<{ceil_log2(STEPS)}>", 0),
        _reg("mt", f"bits<{max(1, ceil_log2(m_tiles))}>", 0),
        _reg("nt", f"bits<{max(1, ceil_log2(n_tiles))}>", 0),
        _reg("c_idx", f"bits<{max(1, ceil_log2(R * C))}>", 0),
        _reg("done", "bool", False),
        _reg("y_valid", "bool", False),
        _reg("y", f"signed<bits<{ACC_W}>>", 0),
    ]
    for i in range(R):
        for j in range(C):
            state += [
                _reg(f"a_ff_{i}_{j}", f"signed<bits<{A_W}>>", 0),
                _reg(f"b_ff_{i}_{j}", f"signed<bits<{B_W}>>", 0),
                _reg(f"p_{i}_{j}", f"signed<bits<{A_W + B_W}>>", 0),
                _reg(f"acc_{i}_{j}", f"signed<bits<{ACC_W}>>", 0),
                _reg(f"c_tile_{i}_{j}", f"signed<bits<{ACC_W}>>", 0),
            ]
    ios_in = [_io("start", "input", "bool")]
    ios_in += [_io(f"a_in_{i}", "input", f"signed<bits<{A_W}>>") for i in range(R)]
    ios_in += [_io(f"b_in_{j}", "input", f"signed<bits<{B_W}>>") for j in range(C)]
    ios_out = [_io("done", "output", "bool"), _io("y", "output", f"signed<bits<{ACC_W}>>"),
               _io("y_valid", "output", "bool")]

    step_last = f"(eq {read('s_cnt')} {STEPS - 1})"
    cidx_last = f"(eq {read('c_idx')} {R * C - 1})"
    nt_last = f"(eq {read('nt')} {n_tiles - 1})"
    mt_last = f"(eq {read('mt')} {m_tiles - 1})"
    last_tile = f"(and {nt_last} {mt_last})"

    actions = []
    for i in range(R):
        for j in range(C):
            a_src = f"a_in_{i}" if j == 0 else f"a_ff_{i}_{j - 1}"
            b_src = f"b_in_{j}" if i == 0 else f"b_ff_{i - 1}_{j}"
            actions += [
                f"(write a_ff_{i}_{j} {read(a_src)})",
                f"(write b_ff_{i}_{j} {read(b_src)})",
                f"(write p_{i}_{j} (mul {read('a_ff_' + str(i) + '_' + str(j))} {read('b_ff_' + str(i) + '_' + str(j))}))",
                f"(write acc_{i}_{j} (add {read('acc_' + str(i) + '_' + str(j))} {read('p_' + str(i) + '_' + str(j))}))",
            ]
    actions += [f"(write s_cnt (add {read('s_cnt')} 1))",
                f"(write fsm (ite {step_last} 2 1))"]
    run_reset = []
    for i in range(R):
        for j in range(C):
            run_reset += [f"(write a_ff_{i}_{j} 0)", f"(write b_ff_{i}_{j} 0)",
                          f"(write p_{i}_{j} 0)", f"(write acc_{i}_{j} 0)"]

    store_actions = [f"(write c_tile_{i}_{j} (add {read('acc_' + str(i) + '_' + str(j))} {read('p_' + str(i) + '_' + str(j))}))"
                     for i in range(R) for j in range(C)]
    store_actions += ["(write c_idx 0)", "(write fsm 3)"]

    # c_tile is addressed by c_idx in the RTL flush; express as an ite chain.
    tile_expr = read("c_tile_0_0")
    for idx in range(1, R * C):
        i, j = idx // C, idx % C
        tile_expr = f"(ite (eq {read('c_idx')} {idx}) {read('c_tile_' + str(i) + '_' + str(j))} {tile_expr})"

    flush_actions = [
        f"(write y {tile_expr})",
        "(write y_valid 1)",
        f"(write c_idx (ite {cidx_last} 0 (add {read('c_idx')} 1)))",
        # tile counters advance on the last flush element
        f"(write nt (ite (and {cidx_last} (not {nt_last})) (add {read('nt')} 1) (ite {cidx_last} 0 {read('nt')})))",
        f"(write mt (ite (and {cidx_last} (and {nt_last} (not {mt_last}))) (add {read('mt')} 1) (ite (and {cidx_last} {nt_last}) 0 {read('mt')})))",
        f"(write fsm (ite (and {cidx_last} {last_tile}) 4 (ite {cidx_last} 1 {read('fsm')})))",
        f"(write done (ite (and {cidx_last} {last_tile}) true {read('done')}))",
    ] + [f"(write a_ff_{i}_{j} (ite (and {cidx_last} (not {last_tile})) 0 {read('a_ff_' + str(i) + '_' + str(j))}))" for i in range(R) for j in range(C)] \
      + [f"(write b_ff_{i}_{j} (ite (and {cidx_last} (not {last_tile})) 0 {read('b_ff_' + str(i) + '_' + str(j))}))" for i in range(R) for j in range(C)] \
      + [f"(write p_{i}_{j} (ite (and {cidx_last} (not {last_tile})) 0 {read('p_' + str(i) + '_' + str(j))}))" for i in range(R) for j in range(C)] \
      + [f"(write acc_{i}_{j} (ite (and {cidx_last} (not {last_tile})) 0 {read('acc_' + str(i) + '_' + str(j))}))" for i in range(R) for j in range(C)]

    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write s_cnt 0)", "(write mt 0)", "(write nt 0)",
                    "(write c_idx 0)", "(write done false)"] + run_reset},
        {"name": "run_step", "condition": f"(eq {read('fsm')} 1)", "action": actions},
        {"name": "store_tile", "condition": f"(eq {read('fsm')} 2)", "action": store_actions},
        {"name": "flush", "condition": f"(eq {read('fsm')} 3)", "action": flush_actions},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 4)",
         "action": ["(write done false)", "(write y_valid false)", "(write fsm 0)"]},
    ]

    pe = lambda i, j, body: body.replace("{i}", str(i)).replace("{j}", str(j))
    properties = []
    for i, j in ((0, 0), (R - 1, C - 1)):
        properties += [
            {"name": f"pe_mac_step_{i}_{j}", "kind": "transition", "proof_status": "unproved",
             "expression": {"kind": "transition", "rule": "run_step",
                            "operand": pe(i, j, f"(eq {read('acc_{i}_{j}')} (add (prev acc_{i}_{j}) (prev p_{i}_{j})))")}},
            {"name": f"p_step_{i}_{j}", "kind": "transition", "proof_status": "unproved",
             "expression": {"kind": "transition", "rule": "run_step",
                            "operand": pe(i, j, f"(eq {read('p_{i}_{j}')} (mul (prev a_ff_{i}_{j}) (prev b_ff_{i}_{j})))")}},
            {"name": f"pe_acc_bounds_{i}_{j}", "kind": "safety", "proof_status": "unproved",
             "expression": {"kind": "always",
                            "operand": pe(i, j, f"(or (le {read('acc_' + str(i) + '_' + str(j))} {(1 << (ACC_W - 1)) - 1}) (ge {read('acc_' + str(i) + '_' + str(j))} {1 << (ACC_W - 1)}))")}},
        ]
    properties += [
        {"name": "a_flow", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "run_step",
                        "operand": f"(eq {read('a_ff_0_1')} (prev a_ff_0_0))"}},
        {"name": "b_flow", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "run_step",
                        "operand": f"(eq {read('b_ff_1_0')} (prev b_ff_0_0))"}},
        {"name": "step_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('s_cnt')} {STEPS})"}},
        {"name": "done_implies_idle", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(or (not {read('done')}) (eq {read('fsm')} 4))"}},
    ]
    po = [
        {"property": "pe_mac_step_0_0", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "pe_mac_step_0_0", "engine": "model_checking"},
        {"property": "p_step_0_0", "engine": "model_checking"},
        {"property": "a_flow", "engine": "model_checking"},
        {"property": "b_flow", "engine": "model_checking"},
        {"property": "pe_acc_bounds_0_0", "engine": "model_checking"},
        {"property": "step_bounds", "status": "unproved", "engine": "theorem_proving", "backend": "acl2"},
        {"property": "done_implies_idle", "engine": "model_checking"},
    ]

    doc = _assemble(
        f"{node.op}_{node.name}", ios_in, ios_out, state, rules, [_start_assume()],
        properties, po, "matmul_systolic",
        f"systolic {R}x{C} array, {m_tiles}x{n_tiles} tiles, {STEPS} steps/tile; "
        "golden equivalence by induction over pe_mac_step (acc == Σ a·b per tile)")
    doc["module"]["metadata"]["gatecraft"].update({
        "note": "faithful spec of the emitted systolic RTL",
        "shape": {"M": M, "K": K, "N": N},
        **_systolic_meta(node, M, K, N)})
    return doc


def _embedding_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the emitted embedding gather FSM: streams the table
    row ``table[ids*hidden + i%hidden]`` for ``seq*hidden`` elements."""
    tm = mod.tensor_map()
    ids_t = tm[node.inputs[0]]
    table_name = node.inputs[1]
    vocab = int(node.attr("vocab"))
    hidden = int(node.attr("hidden"))
    W = width_of(node.dtype)
    seq = math.prod(ids_t.shape) if ids_t.shape else 1
    SH = seq * hidden
    read = lambda x: f"(read {x})"
    addr = f"(add (mul {read('ids')} {hidden}) (mod {read('i')} {hidden}))"
    ios_in = [_io("start", "input", "bool"), _io("ids", "input", "bits<32>")]
    ios_out = [_io("y", "output", f"signed<bits<{W}>>"), _io("done", "output", "bool")]
    state = [
        _reg("fsm", "bits<2>", 0),
        _reg("i", f"bits<{ceil_log2(SH)}>", 0),
        _reg("done", "bool", False),
        _reg("y", f"signed<bits<{W}>>", 0),
        {"name": table_name, "kind": "memory", "type": f"bits<{W}>", "depth": vocab * hidden, "initial": 0},
    ]
    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write i 0)", "(write done 0)"]},
        {"name": "gather",
         "condition": f"(eq {read('fsm')} 1)",
         "action": [f"(write y (mem_read {table_name} {addr}))",
                    f"(write i (ite (eq {read('i')} {SH - 1}) 0 (add {read('i')} 1)))",
                    f"(write fsm (ite (eq {read('i')} {SH - 1}) 2 1))",
                    f"(write done (ite (eq {read('i')} {SH - 1}) 1 0))"]},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 2)",
         "action": ["(write done 0)", "(write fsm 0)"]},
    ]
    props = [
        {"name": "y_gather", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "gather",
                        "operand": f"(eq {read('y')} (mem_read {table_name} {addr}))"}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {SH})"}},
    ]
    po = [{"property": "y_gather", "engine": "model_checking"},
          {"property": "i_bounds", "engine": "model_checking"}]
    return _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                     [_start_assume()], props, po, "embedding",
                     f"embedding gather over {SH} elements (table ROM lookup via mem_read)")


def _argmax_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the emitted argmax scan: running max + first-index
    tracking (matches the RTL's ``(a[i] > m) ? i : idx`` update)."""
    tm = mod.tensor_map()
    x_t = tm[node.inputs[0]]
    V = x_t.shape[-1]
    R = math.prod(x_t.shape[:-1]) if len(x_t.shape) > 1 else 1
    W = width_of(x_t.dtype)
    MIN = -(1 << (W - 1))
    MIN &= (1 << W) - 1  # two's-complement bit pattern (Koika/Coq reject negative numerals)
    read = lambda x: f"(read {x})"
    ios_in = [_io("start", "input", "bool"), _io("x", "input", f"signed<bits<{W}>>")]
    ios_out = [_io("c_idx", "output", f"bits<{ceil_log2(V)}>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("row", f"bits<{ceil_log2(R)}>", 0),
             _reg("i", f"bits<{ceil_log2(V)}>", 0), _reg("m", f"signed<bits<{W}>>", MIN & ((1 << W) - 1)),
             _reg("idx", f"bits<{ceil_log2(V)}>", 0), _reg("c_idx", f"bits<{ceil_log2(V)}>", 0),
             _reg("done", "bool", False)]
    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", f"(write m {MIN})", "(write i 0)", "(write idx 0)",
                    "(write c_idx 0)", "(write done 0)"]},
        {"name": "scan",
         "condition": f"(eq {read('fsm')} 1)",
         "action": [f"(write m (ite (gt {read('x')} {read('m')}) {read('x')} {read('m')}))",
                    f"(write idx (ite (gt {read('x')} {read('m')}) {read('i')} {read('idx')}))",
                    f"(write c_idx (ite (gt {read('x')} {read('m')}) {read('i')} {read('idx')}))",
                    f"(write i (add {read('i')} 1))",
                    f"(write fsm (ite (eq {read('i')} {V - 1}) 2 1))",
                    f"(write done (ite (eq {read('i')} {V - 1}) 1 0))"]},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 2)",
         "action": ["(write done 0)", "(write fsm 0)"]},
    ]
    props = [
        {"name": "m_running_max", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "scan",
                        "operand": f"(ge {read('m')} (prev m))"}},
        {"name": "idx_valid", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('idx')} {V})"}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {V})"}},
    ]
    po = [{"property": "m_running_max", "engine": "model_checking"},
          {"property": "idx_valid", "engine": "model_checking"},
          {"property": "i_bounds", "engine": "model_checking"}]
    return _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                     [_start_assume()], props, po, "argmax",
                     f"argmax scan over {V} logits (running max, first index)")


def _kv_write_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the emitted KV-cache write FSM: for each head, emits
    the K then V write at ``pos`` (kv_we/kv_addr/kv_din), reading the values
    back out of the (host-loaded) ``kv_mem``.  Matches ``_emit_kv_write``."""
    heads = int(node.attr("heads"))
    head_dim = int(node.attr("head_dim"))
    T = int(node.attr("seq"))
    W = width_of(node.dtype)
    QN = heads * head_dim
    SH = T * head_dim
    read = lambda x: f"(read {x})"
    ios_in = [_io("start", "input", "bool"), _io("pos", "input", f"bits<{ceil_log2(T)}>")]
    ios_out = [_io("kv_we", "output", "bool"),
               _io("kv_addr", "output", f"bits<{ceil_log2(2 * heads * SH)}>"),
               _io("kv_din", "output", f"signed<bits<{W}>>"),
               _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<3>", 0), _reg("h", f"bits<{ceil_log2(heads)}>", 0),
             _reg("d", f"bits<{ceil_log2(head_dim + 1)}>", 0), _reg("done", "bool", False),
             _reg("kv_we", "bool", False), _reg("kv_addr", f"bits<{ceil_log2(2 * heads * SH)}>", 0),
             _reg("kv_din", f"signed<bits<{W}>>", 0),
             {"name": "kv_mem", "kind": "memory", "type": f"bits<{W}>", "depth": 2 * QN, "initial": 0}]
    k_addr = f"(add (mul {read('h')} {SH}) (add (mul {read('pos')} {head_dim}) {read('d')}))"
    v_addr = f"(add {heads * SH} (add (mul {read('h')} {SH}) (add (mul {read('pos')} {head_dim}) {read('d')})))"
    k_src = f"(add (mul {read('h')} {head_dim}) {read('d')})"
    v_src = f"(add {QN} (add (mul {read('h')} {head_dim}) {read('d')}))"
    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write h 0)", "(write d 0)", "(write done 0)", "(write kv_we 0)"]},
        {"name": "k_write",
         "condition": f"(eq {read('fsm')} 1)",
         "action": ["(write kv_we 1)", f"(write kv_addr {k_addr})",
                    f"(write kv_din (mem_read kv_mem {k_src}))", "(write fsm 2)"]},
        {"name": "v_write",
         "condition": f"(eq {read('fsm')} 2)",
         "action": ["(write kv_we 1)", f"(write kv_addr {v_addr})",
                    f"(write kv_din (mem_read kv_mem {v_src}))", "(write fsm 3)"]},
        {"name": "advance",
         "condition": f"(eq {read('fsm')} 3)",
         "action": ["(write kv_we 0)",
                    f"(write d (ite (eq {read('d')} {head_dim - 1}) 0 (add {read('d')} 1)))",
                    f"(write h (ite (and (eq {read('d')} {head_dim - 1}) (not (eq {read('h')} {heads - 1}))) (add {read('h')} 1) {read('h')}))",
                    f"(write fsm (ite (and (eq {read('d')} {head_dim - 1}) (eq {read('h')} {heads - 1})) 4 1))",
                    f"(write done (ite (and (eq {read('d')} {head_dim - 1}) (eq {read('h')} {heads - 1})) 1 0))"]},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 4)",
         "action": ["(write done 0)", "(write fsm 0)"]},
    ]
    props = [
        {"name": "k_addr_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "k_write",
                        "operand": f"(eq {read('kv_addr')} (add (mul (prev h) {SH}) (add (mul (prev pos) {head_dim}) (prev d))))"}},
        {"name": "v_addr_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "v_write",
                        "operand": f"(eq {read('kv_addr')} (add {heads * SH} (add (mul (prev h) {SH}) (add (mul (prev pos) {head_dim}) (prev d)))))"}},
        {"name": "d_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('d')} {head_dim})"}},
    ]
    po = [{"property": "k_addr_correct", "engine": "model_checking"},
          {"property": "v_addr_correct", "engine": "model_checking"},
          {"property": "d_bounds", "engine": "model_checking"}]
    return _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                     [_start_assume()], props, po, "kv_write",
                     f"KV-cache write at pos (heads={heads}, T={T}, head_dim={head_dim})")


def _kv_attention_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the emitted multi-head cached attention: per-head
    scores (dot product), causal softmax (blackbox exp/recip), then the
    weighted V sum, over the host-loaded Q/K/V memories.  Matches
    ``_emit_kv_attention``'s 7-state FSM."""
    heads = int(node.attr("heads"))
    head_dim = int(node.attr("head_dim"))
    T = int(node.attr("seq"))
    W = width_of(node.dtype)
    F = node.dtype.frac
    QN = heads * head_dim
    SH = T * head_dim
    SW = W + ceil_log2(T)
    ACC_W = 2 * W + ceil_log2(max(head_dim, T))
    MIN = -(1 << (W - 1))
    MIN &= (1 << W) - 1  # two's-complement bit pattern (Koika/Coq reject negative numerals)
    read = lambda x: f"(read {x})"
    ios_in = [_io("start", "input", "bool"), _io("pos", "input", f"bits<{ceil_log2(T)}>")]
    ios_out = [_io("y", "output", f"signed<bits<{W}>>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<3>", 0), _reg("hd", f"bits<{ceil_log2(heads)}>", 0),
             _reg("j", f"bits<{ceil_log2(T + 1)}>", 0), _reg("d", f"bits<{ceil_log2(head_dim + 1)}>", 0),
             _reg("done", "bool", False), _reg("acc", f"signed<bits<{ACC_W}>>", 0),
             _reg("m", f"signed<bits<{W}>>", MIN & ((1 << W) - 1)), _reg("s_sum", f"signed<bits<{SW}>>", 0),
             _reg("y", f"signed<bits<{W}>>", 0),
             {"name": "Q", "kind": "memory", "type": f"bits<{W}>", "depth": QN, "initial": 0},
             {"name": "Kc", "kind": "memory", "type": f"bits<{W}>", "depth": heads * SH, "initial": 0},
             {"name": "Vc", "kind": "memory", "type": f"bits<{W}>", "depth": heads * SH, "initial": 0},
             {"name": "s_mem", "kind": "memory", "type": f"bits<{W}>", "depth": heads * T, "initial": 0},
             {"name": "p_mem", "kind": "memory", "type": f"bits<{W}>", "depth": heads * T, "initial": 0}]
    q_idx = f"(add (mul {read('hd')} {head_dim}) {read('d')})"
    k_idx = f"(add (mul {read('hd')} {SH}) (add (mul {read('j')} {head_dim}) {read('d')}))"
    v_idx = f"(add (mul {read('hd')} {SH}) (add (mul {read('j')} {head_dim}) {read('d')}))"
    s_idx = f"(add (mul {read('hd')} {T}) {read('j')})"
    clip_w = lambda e: f"(ite (lt {e} {MIN}) {MIN} (ite (gt {e} {(1 << (W - 1)) - 1}) {(1 << (W - 1)) - 1} {e}))"
    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write hd 0)", "(write j 0)", "(write d 0)",
                    "(write acc 0)", "(write done 0)"]},
        {"name": "scores",
         "condition": f"(eq {read('fsm')} 1)",
         "action": [
             f"(write acc (ite (lt {read('d')} {head_dim}) (add {read('acc')} (mul (mem_read Q {q_idx}) (mem_read Kc {k_idx}))) (ite (and (eq {read('j')} {read('pos')}) (eq {read('hd')} {heads - 1})) 0 {read('acc')})))",
             f"(write d (ite (lt {read('d')} {head_dim}) (add {read('d')} 1) 0))",
             f"(mem_write s_mem {s_idx} {clip_w('(ashr (mul ' + read('acc') + f' {1 << (2 * F)}) {3 * F})')})",
             f"(write j (ite (not (lt {read('d')} {head_dim})) (ite (eq {read('j')} {read('pos')}) 0 (add {read('j')} 1)) {read('j')}))",
             f"(write hd (ite (and (not (lt {read('d')} {head_dim})) (eq {read('j')} {read('pos')}) (not (eq {read('hd')} {heads - 1}))) (add {read('hd')} 1) {read('hd')}))",
             f"(write fsm (ite (and (not (lt {read('d')} {head_dim})) (eq {read('j')} {read('pos')}) (eq {read('hd')} {heads - 1})) 2 1))",
             f"(write m (ite (and (not (lt {read('d')} {head_dim})) (eq {read('j')} {read('pos')}) (eq {read('hd')} {heads - 1})) {MIN} {read('m')}))",
         ]},
        {"name": "max_stage",
         "condition": f"(eq {read('fsm')} 2)",
         "action": [f"(write m (ite (gt (mem_read s_mem {s_idx}) {read('m')}) (mem_read s_mem {s_idx}) {read('m')}))",
                    f"(write j (ite (eq {read('j')} {read('pos')}) 0 (add {read('j')} 1)))",
                    f"(write fsm (ite (eq {read('j')} {read('pos')}) 3 2))"]},
        {"name": "exp_stage",
         "condition": f"(eq {read('fsm')} 3)",
         "action": [f"(write s_sum (add {read('s_sum')} (exp (sub (mem_read s_mem {s_idx}) {read('m')}))))",
                    f"(write j (ite (eq {read('j')} {read('pos')}) 0 (add {read('j')} 1)))",
                    f"(write fsm (ite (eq {read('j')} {read('pos')}) 4 3))"]},
        {"name": "norm_stage",
         "condition": f"(eq {read('fsm')} 4)",
         "action": [f"(mem_write p_mem {s_idx} (ashr (mul (exp (sub (mem_read s_mem {s_idx}) {read('m')})) (recip {read('s_sum')})) {F}))",
                    f"(write j (ite (eq {read('j')} {read('pos')}) 0 (add {read('j')} 1)))",
                    f"(write m (ite (and (eq {read('j')} {read('pos')}) (not (eq {read('hd')} {heads - 1}))) {MIN} {read('m')}))",
                    f"(write s_sum (ite (and (eq {read('j')} {read('pos')}) (not (eq {read('hd')} {heads - 1}))) 0 {read('s_sum')}))",
                    f"(write hd (ite (and (eq {read('j')} {read('pos')}) (not (eq {read('hd')} {heads - 1}))) (add {read('hd')} 1) {read('hd')}))",
                    f"(write fsm (ite (and (eq {read('j')} {read('pos')}) (eq {read('hd')} {heads - 1})) 5 4))",
                    f"(write acc (ite (and (eq {read('j')} {read('pos')}) (eq {read('hd')} {heads - 1})) 0 {read('acc')}))",
                    f"(write d (ite (and (eq {read('j')} {read('pos')}) (eq {read('hd')} {heads - 1})) 0 {read('d')}))"]},
        {"name": "output_stage",
         "condition": f"(eq {read('fsm')} 5)",
         "action": [
             f"(write acc (ite (le {read('j')} {read('pos')}) (add {read('acc')} (mul (mem_read p_mem {s_idx}) (mem_read Vc {v_idx}))) 0))",
             f"(write j (ite (le {read('j')} {read('pos')}) (add {read('j')} 1) 0))",
             f"(write y (ite (le {read('j')} {read('pos')}) {read('y')} {clip_w('(ashr ' + read('acc') + f' {F})')}))",
             f"(write d (ite (and (not (le {read('j')} {read('pos')})) (not (eq {read('d')} {head_dim - 1}))) (add {read('d')} 1) {read('d')}))",
             f"(write hd (ite (and (not (le {read('j')} {read('pos')})) (eq {read('d')} {head_dim - 1}) (not (eq {read('hd')} {heads - 1}))) (add {read('hd')} 1) {read('hd')}))",
             f"(write fsm (ite (and (not (le {read('j')} {read('pos')})) (eq {read('d')} {head_dim - 1}) (eq {read('hd')} {heads - 1})) 6 5))",
             f"(write done (ite (and (not (le {read('j')} {read('pos')})) (eq {read('d')} {head_dim - 1}) (eq {read('hd')} {heads - 1})) 1 0))"]},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 6)",
         "action": ["(write done 0)", "(write fsm 0)"]},
    ]
    props = [
        {"name": "score_step", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "scores",
                        "operand": f"(eq {read('acc')} (ite (lt (prev d) {head_dim}) (add (prev acc) (mul (mem_read Q (add (mul (prev hd) {head_dim}) (prev d))) (mem_read Kc (add (mul (prev hd) {SH}) (add (mul (prev j) {head_dim}) (prev d)))))) (prev acc)))"}},
        {"name": "m_running_max", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "max_stage",
                        "operand": f"(ge {read('m')} (prev m))"}},
        {"name": "p_norm", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "norm_stage",
                        "operand": f"(eq (mem_read p_mem {s_idx}) (ashr (mul (exp (sub (mem_read s_mem (add (mul (prev hd) {T}) (prev j)))) (prev m)) (recip (prev s_sum))) {F}))"}},
        {"name": "j_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('j')} {T + 1})"}},
    ]
    po = [{"property": "score_step", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
          {"property": "score_step", "engine": "model_checking"},
          {"property": "m_running_max", "engine": "model_checking"},
          {"property": "p_norm", "engine": "model_checking"},
          {"property": "j_bounds", "engine": "model_checking"}]
    functions = [
        {"name": "exp", "params": [{"name": "x", "type": f"signed<bits<{W}>>"}], "return": f"signed<bits<{W}>>"},
        {"name": "recip", "params": [{"name": "v", "type": f"signed<bits<{SW}>>"}], "return": f"signed<bits<{SW}>>"},
    ]
    from ..luts import geo_recip_table, pwl_exp_table
    exp_table = pwl_exp_table(node.dtype)
    recip_table = geo_recip_table(F)
    axioms = (_pwl_axioms("exp", exp_table, "exp", node.dtype)
              + _pwl_axioms("recip", recip_table, "geo", node.dtype, out_hi=1 << (2 * F)))
    doc = _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                    [_start_assume()], props, po, "kv_attention",
                    f"multi-head cached attention (heads={heads}, T={T}, head_dim={head_dim}); exp/recip pinned to their PWL tables",
                    functions=functions, axioms=axioms)
    _attach_pwl_metadata(doc, "exp", exp_table, "exp")
    _attach_pwl_metadata(doc, "recip", recip_table, "geo")
    return doc


def _eq_spec(mod: gir.Module, node: Node) -> dict:
    """elementwise equality: y = (a == b), 1-bit output."""
    t = mod.tensor_map()[node.inputs[0]]
    W = width_of(t.dtype)
    size = math.prod(t.shape) if t.shape else 1
    read = lambda x: f"(read {x})"
    ios_in = [_io("a", "input", f"bits<{W}>"), _io("b", "input", f"bits<{W}>"),
              _io("start", "input", "bool")]
    ios_out = [_io("y", "output", "bits<1>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", "bits<1>", 0)]
    rules = _streaming_rules(size, [f"(write y (eq a b))"], ["(write y 0)"])
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "compute",
                        "operand": f"(eq {read('y')} (eq a b))"}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {size})"}},
    ]
    po = [{"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
          {"property": "i_bounds", "engine": "model_checking"}]
    return _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                     [_start_assume()], props, po, "eq",
                     f"eq over {size} elements (bitwise equality)")


def _where_spec(mod: gir.Module, node: Node) -> dict:
    """where/mux: y = c ? a : b."""
    t = mod.tensor_map()[node.inputs[1]]
    W = width_of(t.dtype)
    size = math.prod(t.shape) if t.shape else 1
    read = lambda x: f"(read {x})"
    ios_in = [_io("c", "input", "bits<1>"), _io("a", "input", f"bits<{W}>"),
              _io("b", "input", f"bits<{W}>"), _io("start", "input", "bool")]
    ios_out = [_io("y", "output", f"bits<{W}>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("i", f"bits<{ceil_log2(size)}>", 0),
             _reg("done", "bool", False), _reg("y", f"bits<{W}>", 0)]
    rules = _streaming_rules(size, [f"(write y (ite c a b))"], [f"(write y 0)"])
    props = [
        {"name": "y_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "compute",
                        "operand": f"(eq {read('y')} (ite c a b))"}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {size})"}},
    ]
    po = [{"property": "y_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
          {"property": "i_bounds", "engine": "model_checking"}]
    return _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                     [_start_assume()], props, po, "where",
                     f"where over {size} elements (mux)")


def _rotary_spec(mod: gir.Module, node: Node) -> dict:
    """Faithful spec of the emitted RoPE datapath: per (row, pair), load x0/x1,
    read cos/sin from the baked LUT memories at idx = pos*half + i, then
    y0 = (x0*c - x1*s) >> F and y1 = (x1*c + x0*s) >> F."""
    import numpy as np

    from ..luts import rope_tables
    t = mod.tensor_map()[node.inputs[0]]
    shape = list(t.shape)
    H = shape[-1]
    R = math.prod(shape[:-1]) if len(shape) > 1 else 1
    W = width_of(t.dtype)
    F = t.dtype.frac
    half = H // 2
    base = float(node.attr("base"))
    max_seq = int(node.attr("max_seq"))
    cos_t, sin_t = rope_tables(max_seq, half, F, base)
    cos_t = [int(v & ((1 << W) - 1)) for v in np.asarray(cos_t).flatten()]
    sin_t = [int(v & ((1 << W) - 1)) for v in np.asarray(sin_t).flatten()]
    read = lambda x: f"(read {x})"
    idx = f"(add (mul pos {half}) {read('i')})"
    ios_in = [_io("a", "input", f"signed<bits<{W}>>"), _io("pos", "input", f"bits<{ceil_log2(max_seq)}>"),
              _io("start", "input", "bool")]
    ios_out = [_io("y", "output", f"signed<bits<{W}>>"), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<3>", 0), _reg("r", f"bits<{ceil_log2(R)}>", 0),
             _reg("i", f"bits<{ceil_log2(half + 1)}>", 0), _reg("done", "bool", False),
             _reg("x0", f"signed<bits<{W}>>", 0), _reg("x1", f"signed<bits<{W}>>", 0),
             _reg("c", f"signed<bits<{W}>>", 0), _reg("s", f"signed<bits<{W}>>", 0),
             _reg("y", f"signed<bits<{W}>>", 0),
             {"name": "cos_t", "kind": "memory", "type": f"bits<{W}>", "depth": max_seq * half, "initial": 0},
             {"name": "sin_t", "kind": "memory", "type": f"bits<{W}>", "depth": max_seq * half, "initial": 0}]
    last_pair = f"(eq {read('i')} {half - 1})"
    last_row = f"(eq {read('r')} {R - 1})"
    last_all = f"(and {last_pair} {last_row})"
    rules = [
        {"name": "start",
         "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write r 0)", "(write i 0)", "(write done 0)"]},
        {"name": "ld_x0",
         "condition": f"(eq {read('fsm')} 1)",
         "action": [f"(write x0 a)", "(write fsm 2)"]},
        {"name": "ld_x1",
         "condition": f"(eq {read('fsm')} 2)",
         "action": [f"(write x1 a)", f"(write c (mem_read cos_t {idx}))",
                    f"(write s (mem_read sin_t {idx}))", "(write fsm 3)"]},
        {"name": "rot0",
         "condition": f"(eq {read('fsm')} 3)",
         "action": [f"(write y (ashr (sub (mul {read('x0')} {read('c')}) (mul {read('x1')} {read('s')})) {F}))",
                    "(write fsm 4)"]},
        {"name": "rot1",
         "condition": f"(eq {read('fsm')} 4)",
         "action": [f"(write y (ashr (add (mul {read('x1')} {read('c')}) (mul {read('x0')} {read('s')})) {F}))",
                    f"(write i (ite {last_pair} 0 (add {read('i')} 1)))",
                    f"(write r (ite (and {last_pair} (not {last_row})) (add {read('r')} 1) {read('r')}))",
                    f"(write fsm (ite {last_all} 5 1))",
                    f"(write done (ite {last_all} 1 0))"]},
        {"name": "done_return",
         "condition": f"(eq {read('fsm')} 5)",
         "action": ["(write done 0)", "(write fsm 0)"]},
    ]
    props = [
        {"name": "y0_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "rot0",
                        "operand": f"(eq {read('y')} (ashr (sub (mul (prev x0) (prev c)) (mul (prev x1) (prev s))) {F}))"}},
        {"name": "y1_correct", "kind": "transition", "proof_status": "unproved",
         "expression": {"kind": "transition", "rule": "rot1",
                        "operand": f"(eq {read('y')} (ashr (add (mul (prev x1) (prev c)) (mul (prev x0) (prev s))) {F}))"}},
        {"name": "i_bounds", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(lt {read('i')} {half})"}},
    ]
    po = [
        {"property": "y0_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "y1_correct", "status": "unproved", "engine": "theorem_proving", "backend": "koika"},
        {"property": "i_bounds", "engine": "model_checking"},
    ]
    doc = _assemble(f"{node.op}_{node.name}", ios_in, ios_out, state, rules,
                    [_start_assume()], props, po, "rotary",
                    f"RoPE rotation over {R} rows x {half} pairs (LUT: {max_seq} positions)")
    doc["module"]["metadata"]["gatecraft"]["rope"] = {
        "base": base, "max_seq": max_seq, "half": half,
        "cos": cos_t, "sin": sin_t,
    }
    return doc


def _generic_op_spec(mod: gir.Module, node: Node) -> dict:
    design = f"{node.op}_{node.name}"
    tm = mod.tensor_map()
    ios_in = []
    for i in node.inputs:
        if i not in tm:      # a Memory operand (embedding table / KV cache)
            continue
        t = tm[i]
        if t.const:
            continue
        ios_in.append(_io(t.name, "input", _type_of(t.dtype)))
    ios_in.append(_io("start", "input", "bool"))
    ios_out = [_io("out", "output", _type_of(node.dtype)), _io("done", "output", "bool")]
    state = [_reg("fsm", "bits<2>", 0), _reg("done", "bool", False)]
    read = lambda x: f"(read {x})"
    rules = [
        {"name": "start", "condition": f"(and (eq {read('fsm')} 0) {read('start')})",
         "action": ["(write fsm 1)", "(write done 0)"]},
        {"name": "finish", "condition": f"(eq {read('fsm')} 1)",
         "action": ["(write fsm 2)", "(write done 1)"]},
        {"name": "done_return", "condition": f"(eq {read('fsm')} 2)",
         "action": ["(write done 0)"]},
    ]
    props = [
        {"name": "done_implies_finish", "kind": "safety", "proof_status": "unproved",
         "expression": {"kind": "always", "operand": f"(or (not {read('done')}) (eq {read('fsm')} 2))"}},
    ]
    po = [{"property": "done_implies_finish", "engine": "model_checking"}]
    return _assemble(design, ios_in, ios_out, state, rules, [_start_assume()], props, po,
                     node.op, f"{node.op}: control skeleton (op-specific spec TBD)")
