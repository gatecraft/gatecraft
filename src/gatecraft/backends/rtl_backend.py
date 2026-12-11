# src/gatecraft/backends/rtl_backend.py
#
# GateCraft RTL backend (renamed from ``isir_to_rtl``).

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


def _sanitize(name: str) -> str:
    """Map an ONNX/GIR tensor or node name to a legal Verilog identifier."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def parse_sexpr(s: Any) -> Any:
    if isinstance(s, (list, tuple)):
        return [parse_sexpr(x) for x in s]
    if isinstance(s, bool) or isinstance(s, int):
        return s
    tokens = str(s).replace("(", " ( ").replace(")", " ) ").split()
    pos = [0]

    def _parse() -> Any:
        tok = tokens[pos[0]]
        pos[0] += 1
        if tok == "(":
            items: List[Any] = []
            while tokens[pos[0]] != ")":
                items.append(_parse())
            pos[0] += 1  # consume ')'
            return items
        if tok == "true":
            return True
        if tok == "false":
            return False
        try:
            return int(tok)
        except ValueError:
            return tok

    return _parse()


_OPS = {
    "add": "+", "sub": "-", "mul": "*", "div": "/", "mod": "%",
    "eq": "==", "neq": "!=", "gt": ">", "lt": "<", "ge": ">=", "le": "<=",
    "ashr": ">>>", "lshr": ">>", "shl": "<<",
}


def _expr(expr: Any, blackboxes: Dict[str, Tuple[int, Any]]) -> str:
    if isinstance(expr, bool):
        return "1'b1" if expr else "1'b0"
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, str):
        return expr  # identifier: register or input (bare)
    if not isinstance(expr, list) or not expr:
        raise ValueError(f"bad expression {expr!r}")
    op = expr[0]
    args = expr[1:]

    if op == "read":
        return _expr(args[0], blackboxes)
    if op == "ite":
        return f"({_expr(args[0], blackboxes)} ? {_expr(args[1], blackboxes)} : {_expr(args[2], blackboxes)})"
    if op == "not":
        return f"(!{_expr(args[0], blackboxes)})"
    if op == "and":
        return f"({_expr(args[0], blackboxes)} && {_expr(args[1], blackboxes)})"
    if op == "or":
        return f"({_expr(args[0], blackboxes)} || {_expr(args[1], blackboxes)})"
    if op in _OPS:
        lhs = _expr(args[0], blackboxes)
        rhs = _expr(args[1], blackboxes)
        if op == "mul":
            # Emit integer constants as wide signed literals so the product is
            # not truncated.  Verilator uses SystemVerilog self-determined sizing
            # (max operand width), whereas Icarus/Verilog-2001 sizes the product
            # by context; an unsized literal such as `a * 1099511627776` would
            # collapse to the literal's width in Verilator.
            if isinstance(args[0], int) and not isinstance(args[0], bool):
                lhs = f"256'sd{args[0]}"
            if isinstance(args[1], int) and not isinstance(args[1], bool):
                rhs = f"256'sd{args[1]}"
        return f"({lhs} {_OPS[op]} {rhs})"
    if op in blackboxes:
        binding = blackboxes[op]
        if isinstance(binding, tuple) and len(binding) == 2 and binding[0] in ("pwl", "geo"):
            return f"pwl_{op}({_expr(args[0], blackboxes)})"
        return f"lut_{op}[{_expr(args[0], blackboxes)}]"
    raise ValueError(f"unsupported operator '{op}' in direct ISIR→RTL lowering")


def _emit_pwl(a, fname: str, table: dict, W_in: Optional[int] = None) -> None:
    """Emit a piecewise-linear blackbox: N slope/intercept tables + a combinational
    ``function pwl_<name>(x) = (x*m[idx] >>> SF) + b[idx]`` (bit-exact with ref)."""
    W, N, F, SF = table["W"], table["N"], table["F"], table["SF"]
    seg_shift = table["seg_shift"]
    off = table["off"]
    m = table["m"]
    b = table["b"]
    M_W = SF + 3  # slope fits in ~[-4, 4) * 2^SF
    WI = W if W_in is None else W_in   # input width (may be wider than the data W)
    a(f"    // blackbox '{fname}' -> PWL ({N} segments, slope Q0.{SF}, intercept Q{F})")
    a(f"    reg signed [{M_W - 1}:0] pwl_{fname}_m [0:{N - 1}];")
    a(f"    reg signed [{W - 1}:0] pwl_{fname}_b [0:{N - 1}];")
    a(f"    initial begin")
    for i in range(N):
        a(f"        pwl_{fname}_m[{i}] = {int(m[i])};")
        a(f"        pwl_{fname}_b[{i}] = {int(b[i])};")
    a(f"    end")
    a(f"    function signed [{W - 1}:0] pwl_{fname};")
    a(f"        input signed [{WI - 1}:0] x;")
    a(f"        integer idx;")
    a(f"        reg signed [{WI - 1}:0] xc;")
    a(f"        reg signed [{WI + M_W - 1}:0] prod;")
    a(f"        begin")
    if "clamp_hi" in table:
        a(f"            xc = (x < {table['lo']}) ? {table['lo']} : ((x > {table['clamp_hi']}) ? {table['clamp_hi']} : x);")
    else:
        a(f"            xc = x;")
    a(f"            idx = (xc + {off}) >> {seg_shift};")
    a(f"            if (idx < 0) idx = 0; else if (idx >= {N}) idx = {N - 1};")
    a(f"            prod = xc * pwl_{fname}_m[idx];")
    a(f"            pwl_{fname} = (prod >>> {SF}) + pwl_{fname}_b[idx];")
    if "out_lo" in table:
        a(f"            if (pwl_{fname} < {table['out_lo']}) pwl_{fname} = {table['out_lo']};")
        a(f"            else if (pwl_{fname} > {table['out_hi']}) pwl_{fname} = {table['out_hi']};")
    a(f"        end")
    a(f"    endfunction")
    a("")


def _emit_geo_pwl(a, fname: str, table: dict) -> None:
    """Emit a geometric PWL blackbox: leading-1 normalize x to [2**MF, 4*2**MF), PWL the
    mantissa, then shift by the exponent (<<j / >>j / >>2j).  Bit-exact with ref."""
    M_F, N, SF = table["MF"], table["N"], table["SF"]
    seg_shift = table["seg_shift"]
    lo = table["lo"]
    m, b = table["m"], table["b"]
    scale, scale_sign = table["scale"], table["scale_sign"]
    post_shift = table.get("post_shift", 0)
    M_W = table["m_w"]
    a(f"    // blackbox '{fname}' -> geometric PWL ({N} segments, leading-1 normalize)")
    a(f"    reg signed [{M_W - 1}:0] pwl_{fname}_m [0:{N - 1}];")
    a(f"    reg signed [31:0] pwl_{fname}_b [0:{N - 1}];")
    a(f"    initial begin")
    for i in range(N):
        a(f"        pwl_{fname}_m[{i}] = {int(m[i])};")
        a(f"        pwl_{fname}_b[{i}] = {int(b[i])};")
    a(f"    end")
    a(f"    function signed [31:0] pwl_{fname};")
    a(f"        input [31:0] x;")
    a(f"        integer i, j, k;")
    a(f"        integer pwl_idx;")
    a(f"        reg signed [31:0] w_fp;")
    a(f"        reg signed [63:0] prod;")
    a(f"        reg signed [31:0] mant;")
    a(f"        begin")
    a(f"            i = 0;")
    a(f"            for (k = 0; k < 32; k = k + 1) if (x[k]) i = k;")
    a(f"            j = i >> 1;")
    a(f"            if (2*j >= {M_F}) w_fp = x >> (2*j - {M_F}); else w_fp = x << ({M_F} - 2*j);")
    a(f"            pwl_idx = (w_fp - {lo}) >> {seg_shift};")
    a(f"            if (pwl_idx < 0) pwl_idx = 0; else if (pwl_idx >= {N}) pwl_idx = {N - 1};")
    a(f"            prod = w_fp * pwl_{fname}_m[pwl_idx];")
    a(f"            mant = (prod >>> {SF}) + pwl_{fname}_b[pwl_idx];")
    if scale_sign > 0:
        a(f"            pwl_{fname} = mant << ({scale} * j);")
    else:
        a(f"            pwl_{fname} = (({scale} * j == 0) ? mant : ((mant + (1 << ({scale} * j - 1))) >> ({scale} * j)));")
    if post_shift:
        a(f"            pwl_{fname} = pwl_{fname} >> {post_shift};")
    a(f"        end")
    a(f"    endfunction")
    a("")


def _type_width(t: Any) -> Optional[int]:
    if isinstance(t, str):
        if t.startswith("signed<bits<"):
            return int(t[12:-2])
        if t.startswith("bits<"):
            return int(t[5:-1])
    return None


def _state_decl(name: str, t: Any, initial: Any) -> str:
    if isinstance(t, dict) and t.get("type") == "memory":
        elem = t.get("elem", "bits<8>")
        depth = t.get("depth", 8)
        w = _type_width(elem) or 8
        return f"    reg signed [{w - 1}:0] {name} [0:{depth - 1}];"
    w = _type_width(t)
    if w is None:
        return f"    reg {name};"
    return f"    reg signed [{w - 1}:0] {name};"


def _reset(name: str, t: Any, initial: Any) -> str:
    if isinstance(t, dict) and t.get("type") == "memory":
        return ""  # memories reset via loop (see below)
    if isinstance(initial, bool):
        bit = "1'b1" if initial else "1'b0"
        return f"            {name} <= {bit};"
    return f"            {name} <= {int(initial or 0)};"


def _rename_sexpr(text: Any, rename: Dict[str, str]) -> Any:
    """Rename every atom in an s-expression string that matches a key in ``rename``."""
    import re as _re
    if not isinstance(text, str):
        return text
    return _re.sub(r"[^\s()]+", lambda m: rename.get(m.group(0), m.group(0)), text)


def emit_verilog(doc: dict, blackbox_tables: Optional[Dict[str, Tuple[int, Any]]] = None) -> str:
    """Emit one Verilog module for an ISIR ``module`` dict.

    This is GateCraft's *signed* fixed-point lowering of the ISIR control/spec
    subset.  InterScope's ``--compile --backend direct`` path emits the same
    subset from the same ``.isir`` (with ``rst_n`` and the ``a_*``/``c_*``
    handshake), but as **unsigned** ``bits<N>`` — ISIR's type system has no
    ``frac``/``signed``, so GateCraft keeps the signed lowering here for the
    datapath and uses InterScope's ``direct`` path as the differential/replay
    reference."""
    blackboxes = blackbox_tables or {}
    mod = doc["module"]
    name = _sanitize(mod["name"])

    inputs = mod.get("inputs", [])
    outputs = mod.get("outputs", [])
    state = mod.get("state", [])
    rules = mod.get("rules", [])
    functions = mod.get("functions", [])

    # Sanitize io/state/function names (ONNX tensor paths -> legal identifiers).
    rename: Dict[str, str] = {}
    for io in inputs + outputs:
        rename[io["name"]] = _sanitize(io["name"])
    for s in state:
        rename[s["name"]] = _sanitize(s["name"])
    for f in functions:
        rename[f["name"]] = _sanitize(f["name"])
    for io in inputs + outputs:
        io["name"] = rename[io["name"]]
    for s in state:
        s["name"] = rename[s["name"]]
    for f in functions:
        f["name"] = rename[f["name"]]
    for r in rules:
        r["condition"] = _rename_sexpr(r.get("condition"), rename)
        r["action"] = [_rename_sexpr(a, rename) for a in r.get("action", [])]

    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: direct ISIR 0.1 -> Verilog (no Koika/cuttlec).")
    a(f"module {name} (")
    ports = ["    input  wire clk", "    input  wire rst_n"]
    for io in inputs:
        w = _type_width(io["type"])
        ports.append(f"    input  wire signed [{w - 1}:0] {io['name']}" if w else f"    input  wire {io['name']}")
    for io in outputs:
        w = _type_width(io["type"])
        ports.append(f"    output reg  signed [{w - 1}:0] {io['name']}" if w else f"    output reg  {io['name']}")
    a(",\n".join(ports))
    a(");")
    a("")
    out_names = {io["name"] for io in outputs}

    # Blackbox LUT ROMs (or PWL segment tables for activations)
    for fn in functions:
        fname = fn["name"]
        if fname not in blackboxes:
            raise ValueError(f"no LUT table bound for blackbox function '{fname}'")
        binding = blackboxes[fname]
        if isinstance(binding, tuple) and len(binding) == 2 and binding[0] == "pwl":
            table = binding[1]
            _emit_pwl(a, fname, table)
            continue
        if isinstance(binding, tuple) and len(binding) == 2 and binding[0] == "geo":
            table = binding[1]
            _emit_geo_pwl(a, fname, table)
            continue
        w, table = binding
        n = len(table)
        a(f"    // blackbox '{fname}' -> LUT ROM ({n} entries, {w} bits)")
        a(f"    reg signed [{w - 1}:0] lut_{fname} [0:{n - 1}];")
        a(f"    integer lut_idx;")
        a(f"    initial begin")
        for i, v in enumerate(table):
            a(f"        lut_{fname}[{i}] = {int(v)};")
        a(f"    end")
        a("")

    # State registers (skip names that are already declared as output ports —
    # `done` and `y` are both state and output).
    for s in state:
        if s["name"] in out_names:
            continue
        a(_state_decl(s["name"], s.get("type"), s.get("initial", 0)))
    a("")

    # Rule logic
    a("    always @(posedge clk or negedge rst_n) begin")
    a("        if (!rst_n) begin")
    for s in state:
        r = _reset(s["name"], s.get("type"), s.get("initial", 0))
        if r:
            a(r)
    a("        end else begin")
    for rule in rules:
        cond = rule.get("condition")
        if cond is None or cond == "true" or cond is True:
            cond_v = "1'b1"
        else:
            cond_v = _expr(parse_sexpr(cond), blackboxes)
        a(f"            if ({cond_v}) begin")
        for action in rule.get("action", []):
            act = parse_sexpr(action)
            if isinstance(act, list) and act and act[0] == "write":
                dest = act[1]
                rhs = _expr(act[2], blackboxes)
                a(f"                {dest} <= {rhs};")
        a(f"            end")
    a("        end")
    a("    end")
    a("")
    a("endmodule")
    return "\n".join(L) + "\n"


def blackbox_tables_for(mod: Any, node: Any) -> Dict[str, Tuple[int, Any]]:
    """Bind each uninterpreted function in a GIR node's ISIR spec to a concrete
    LUT table (built here, where the fixed-point ``frac`` is known)."""
    from ..gir import Fixed, ceil_log2
    from ..luts import activation_lut, exp_lut, reciprocal_lut, rsqrt_lut, sqrt_lut, pwl_table, pwl_exp_table, geo_sqrt_table, geo_rsqrt_table, geo_recip_table

    t = mod.tensor_map()[node.inputs[0]]
    if node.op in ("gelu", "silu", "sigmoid", "tanh"):
        fmt = t.dtype
        if not isinstance(fmt, Fixed):
            raise TypeError(f"activation '{node.op}' requires a Fixed input")
        return {node.op: ("pwl", pwl_table(node.op, fmt))}

    if node.op == "sqrt":
        fmt = t.dtype
        if not isinstance(fmt, Fixed):
            raise TypeError(f"sqrt requires a Fixed input")
        return {"sqrt": ("geo", geo_sqrt_table(fmt.frac))}

    if node.op == "softmax":
        fmt = t.dtype
        if not isinstance(fmt, Fixed):
            raise TypeError("softmax requires a Fixed input")
        W, F = fmt.width, fmt.frac
        return {
            "exp": ("pwl", pwl_exp_table(fmt)),
            "recip": ("geo", geo_recip_table(F)),
        }

    if node.op in ("layernorm", "rmsnorm"):
        fmt = t.dtype
        if not isinstance(fmt, Fixed):
            raise TypeError(f"{node.op} requires a Fixed input")
        W, F = fmt.width, fmt.frac
        return {"rsqrt": ("geo", geo_rsqrt_table(F))}

    return {}


def _np():
    import numpy as np
    return np


def _emit_systolic(mod: Any, node: Any, plan: Any,
                   params: Optional[Dict[str, Any]] = None,
                   rom_files: Optional[Dict[str, str]] = None) -> str:
    """Emit an output-stationary 2D systolic PE array for a GEMM.

    The array is ``rows``×``cols`` PEs; activations flow left→right (skewed by
    row), weights flow top→bottom (skewed by column), and partial sums stay in the
    PEs.  A ``[M,K] @ [K,N]`` GEMM is *outer-tiled* onto the fixed ``R×C`` array:
    the FSM loops over ``m_tiles × n_tiles`` output tiles, running the ``K``-step
    systolic pass per tile and zero-padding edge tiles.  Each PE's MAC is 2-stage
    (multiply then accumulate) so the critical path is a single multiplier/adder.

    When ``b`` is a constant weight (present in ``params``), it is baked in as a
    ``$readmemh`` ROM (no ``b_we/b_addr/b_din`` ports), which is BRAM-friendly."""
    from ..gir import width_of, ceil_log2
    import numpy as np
    tm = mod.tensor_map()
    a_t = tm[node.inputs[0]]
    b_t = tm[node.inputs[1]]
    A_W = width_of(a_t.dtype)
    B_W = width_of(b_t.dtype)
    ACC_W = width_of(node.dtype)
    ash = list(a_t.shape)
    bsh = list(b_t.shape)
    M, K = ash[-2], ash[-1]
    _, N = bsh[-2], bsh[-1]
    B = 1
    for d in ash[:-2]:
        B *= d
    B_b = 1
    for d in bsh[:-2]:
        B_b *= d
    if B_b != B and B_b != 1:
        raise NotImplementedError(
            f"batched systolic requires B==B_b or B_b==1 (broadcast); got B={B}, B_b={B_b}")
    b_broadcast = (B_b == 1 and B > 1)
    b_arr = (params or {}).get(node.inputs[1]) if isinstance(params, dict) else None
    b_const = b_arr is not None
    R, C = plan.rows, plan.cols
    m_tiles = (M + R - 1) // R
    n_tiles = (N + C - 1) // C

    STEPS = K + R + C
    STEP_W = ceil_log2(STEPS)
    PROD_W = A_W + B_W
    A_ADDR_W = ceil_log2(B * M * K)
    B_ADDR_W = ceil_log2(B_b * K * N)
    FL_W = max(1, ceil_log2(R * C))
    IDX_W = max(1, ceil_log2(B * M * N))
    BT_W = max(1, ceil_log2(B))
    MT_W = max(1, ceil_log2(m_tiles))
    NT_W = max(1, ceil_log2(n_tiles))

    name = _sanitize(f"matmul_{node.name}")
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: output-stationary systolic array for '{node.name}'")
    a(f"// grid {R}x{C}, GEMM [{B}, {M},{K}]@[{B_b}, {K},{N}] -> {m_tiles}x{n_tiles} tiles, "
      f"{STEPS} cycles/tile; streams the C tile out via c_dout/c_valid")
    a(f"module {name} #(")
    a(f"    parameter integer B = {B}, M = {M}, N = {N}, K = {K},")
    a(f"    parameter integer R = {R}, C = {C},")
    a(f"    parameter integer A_W = {A_W}, B_W = {B_W}, ACC_W = {ACC_W}")
    a(f") (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    output reg  done,")
    a(f"    input  wire a_we, input wire [{A_ADDR_W-1}:0] a_addr, input wire signed [{A_W-1}:0] a_din,")
    if not b_const:
        a(f"    input  wire b_we, input wire [{B_ADDR_W-1}:0] b_addr, input wire signed [{B_W-1}:0] b_din,")
    a(f"    output reg  signed [{ACC_W-1}:0] c_dout,")
    a(f"    output reg  c_valid,")
    a(f"    output reg  [{IDX_W-1}:0] c_out_idx")
    a(f");")
    a(f"    localparam integer STEPS = K + R + C;")
    a(f"    localparam integer M_TILES = {m_tiles}, N_TILES = {n_tiles};")
    a(f"    localparam [1:0] IDLE = 2'd0, RUN = 2'd1, FLUSH = 2'd2, DONE = 2'd3;")
    a(f"")
    a(f"    reg signed [{A_W-1}:0] a_mem [0:B*M*K-1];")
    a(f"    reg signed [{B_W-1}:0] b_mem [0:{B_b}*K*N-1];")
    a(f"    reg signed [{ACC_W-1}:0] c_tile [0:{R * C}-1];")
    a(f"    always @(posedge clk) if (a_we) a_mem[a_addr] <= a_din;")
    if b_const:
        if rom_files is not None:
            rom_name = f"b_{name}.hex"
            a(f"    initial $readmemh(\"{rom_name}\", b_mem);")
            rom_files[rom_name] = _hex_mem(np.asarray(b_arr).reshape(-1), B_W)
        else:
            a(f"    initial begin")
            for i, v in enumerate(np.asarray(b_arr).reshape(-1)):
                a(f"        b_mem[{i}] = {int(v)};")
            a(f"    end")
    else:
        a(f"    always @(posedge clk) if (b_we) b_mem[b_addr] <= b_din;")
    a(f"")
    a(f"    reg [1:0] state;")
    a(f"    reg [{STEP_W-1}:0] step;")
    a(f"    reg [{BT_W-1}:0] bt;")
    a(f"    reg [{MT_W-1}:0] mt;")
    a(f"    reg [{NT_W-1}:0] nt;")
    a(f"    reg [{FL_W-1}:0] c_idx;")
    a(f"")
    # skewed load wires, offset by the current batch/tile; OOB rows/cols -> 0.
    for i in range(R):
        a(f"    wire signed [{A_W-1}:0] a_in_{i} = ((mt*R + {i} < M) && (step >= {i}) && (step - {i} < K)) ? a_mem[(bt*M + mt*R + {i})*K + step - {i}] : 0;")
    for j in range(C):
        bb = "0" if b_broadcast else "bt"
        a(f"    wire signed [{B_W-1}:0] b_in_{j} = ((nt*C + {j} < N) && (step >= {j}) && (step - {j} < K)) ? b_mem[({bb}*K + step - {j})*N + nt*C + {j}] : 0;")
    a(f"")
    # PE grid state: operands + a registered product (2-stage MAC).
    for i in range(R):
        for j in range(C):
            a(f"    reg signed [{A_W-1}:0] a_ff_{i}_{j};")
            a(f"    reg signed [{B_W-1}:0] b_ff_{i}_{j};")
            a(f"    reg signed [{PROD_W-1}:0] p_{i}_{j};")
            a(f"    reg signed [{ACC_W-1}:0] acc_{i}_{j};")
    a(f"")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            state <= IDLE; step <= 0; bt <= 0; mt <= 0; nt <= 0; c_idx <= 0;")
    a(f"            done <= 1'b0; c_valid <= 1'b0; c_dout <= 0;")
    for i in range(R):
        for j in range(C):
            a(f"            a_ff_{i}_{j} <= 0; b_ff_{i}_{j} <= 0; p_{i}_{j} <= 0; acc_{i}_{j} <= 0;")
    a(f"        end else begin")
    a(f"            case (state)")
    a(f"                IDLE: begin")
    a(f"                    done <= 1'b0; c_valid <= 1'b0;")
    a(f"                    if (start) begin state <= RUN; step <= 0; bt <= 0; mt <= 0; nt <= 0; c_idx <= 0; end")
    a(f"                end")
    a(f"                RUN: begin")
    a(f"                    c_valid <= 1'b0;")
    a(f"                    if (step == STEPS-1) begin")
    for i in range(R):
        for j in range(C):
            a(f"                        c_tile[{i * C + j}] <= acc_{i}_{j} + p_{i}_{j};")
    a(f"                        c_idx <= 0; state <= FLUSH;")
    a(f"                    end else begin")
    for i in range(R):
        for j in range(C):
            a_src = f"a_in_{i}" if j == 0 else f"a_ff_{i}_{j-1}"
            b_src = f"b_in_{j}" if i == 0 else f"b_ff_{i-1}_{j}"
            a(f"                        a_ff_{i}_{j} <= {a_src};")
            a(f"                        b_ff_{i}_{j} <= {b_src};")
            a(f"                        p_{i}_{j} <= a_ff_{i}_{j} * b_ff_{i}_{j};")
            a(f"                        acc_{i}_{j} <= acc_{i}_{j} + p_{i}_{j};")
    a(f"                        step <= step + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                FLUSH: begin")
    a(f"                    if ((mt*R + (c_idx / C) < M) && (nt*C + (c_idx % C) < N)) begin")
    a(f"                        c_dout <= c_tile[c_idx];")
    a(f"                        c_valid <= 1'b1;")
    a(f"                        c_out_idx <= bt*M*N + (mt*R + (c_idx / C))*N + (nt*C + (c_idx % C));")
    a(f"                    end else begin")
    a(f"                        c_valid <= 1'b0;")
    a(f"                    end")
    a(f"                    if (c_idx == {R * C - 1}) begin")
    a(f"                        c_idx <= 0;")
    a(f"                        if (nt == N_TILES-1) begin")
    a(f"                            nt <= 0;")
    a(f"                            if (mt == M_TILES-1) begin")
    a(f"                                mt <= 0;")
    a(f"                                if (bt == B-1) begin state <= DONE; done <= 1'b1; end")
    a(f"                                else bt <= bt + 1;")
    a(f"                            end else mt <= mt + 1;")
    a(f"                        end else nt <= nt + 1;")
    a(f"                        if (!(bt == B-1 && mt == M_TILES-1 && nt == N_TILES-1)) begin")
    a(f"                            state <= RUN;")
    a(f"                            step <= 0;")
    for i in range(R):
        for j in range(C):
            a(f"                            a_ff_{i}_{j} <= 0; b_ff_{i}_{j} <= 0; p_{i}_{j} <= 0; acc_{i}_{j} <= 0;")
    a(f"                        end")
    a(f"                    end else begin")
    a(f"                        c_idx <= c_idx + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                DONE: begin done <= 1'b0; c_valid <= 1'b0; state <= IDLE; end")
    a(f"                default: state <= IDLE;")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _emit_systolic_stream(mod: Any, node: Any, plan: Any,
                          params: Optional[Dict[str, Any]] = None,
                          rom_files: Optional[Dict[str, str]] = None) -> str:
    """Emit an output-stationary systolic array with *streamed* weight tiles.

    Like :func:`_emit_systolic`, but the constant weight ``b`` is NOT baked in
    as a full on-chip ROM.  Instead the module holds a single N-tile buffer
    ``b_mem[K*C]`` (a few KB of BRAM) and exposes a streaming write port
    ``b_we/b_addr/b_din``.  A DMA host feeds one ``K*C`` tile per N-tile before
    the systolic pass (FSM: IDLE -> LOAD -> RUN -> FLUSH -> next tile | DONE).

    The full weight is kept off-chip (DRAM) and written to ``rom_files`` so a
    testbench DRAM model can serve the tiles.
    """
    from ..gir import width_of, ceil_log2
    import numpy as np
    tm = mod.tensor_map()
    a_t = tm[node.inputs[0]]
    b_t = tm[node.inputs[1]]
    A_W = width_of(a_t.dtype)
    B_W = width_of(b_t.dtype)
    ACC_W = width_of(node.dtype)
    ash = list(a_t.shape)
    bsh = list(b_t.shape)
    M, K = ash[-2], ash[-1]
    _, N = bsh[-2], bsh[-1]
    B = 1
    for d in ash[:-2]:
        B *= d
    B_b = 1
    for d in bsh[:-2]:
        B_b *= d
    if B_b != B and B_b != 1:
        raise NotImplementedError(
            f"batched systolic requires B==B_b or B_b==1 (broadcast); got B={B}, B_b={B_b}")
    b_broadcast = (B_b == 1 and B > 1)
    b_arr = (params or {}).get(node.inputs[1]) if isinstance(params, dict) else None
    R, C = plan.rows, plan.cols
    m_tiles = (M + R - 1) // R
    n_tiles = (N + C - 1) // C

    STEPS = K + R + C
    STEP_W = ceil_log2(STEPS)
    PROD_W = A_W + B_W
    A_ADDR_W = ceil_log2(B * M * K)
    TILE = K * C
    B_ADDR_W = max(1, ceil_log2(TILE))
    FL_W = max(1, ceil_log2(R * C))
    IDX_W = max(1, ceil_log2(B * M * N))
    BT_W = max(1, ceil_log2(B))
    MT_W = max(1, ceil_log2(m_tiles))
    NT_W = max(1, ceil_log2(n_tiles))
    BCNT_W = max(1, ceil_log2(TILE + 1))

    name = _sanitize(f"matmul_{node.name}")
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: output-stationary systolic array with STREAMED weight for '{node.name}'")
    a(f"// grid {R}x{C}, GEMM [{B},{M},{K}]@[{B_b},{K},{N}] -> {m_tiles}x{n_tiles} tiles;")
    a(f"// weight tile buffer = K*C = {TILE} entries (streamed via b_we/b_addr/b_din)")
    a(f"module {name} #(")
    a(f"    parameter integer B = {B}, M = {M}, N = {N}, K = {K},")
    a(f"    parameter integer R = {R}, C = {C},")
    a(f"    parameter integer A_W = {A_W}, B_W = {B_W}, ACC_W = {ACC_W}")
    a(f") (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    output reg  done,")
    a(f"    input  wire a_we, input wire [{A_ADDR_W-1}:0] a_addr, input wire signed [{A_W-1}:0] a_din,")
    a(f"    input  wire b_we, input wire [{B_ADDR_W-1}:0] b_addr, input wire signed [{B_W-1}:0] b_din,")
    a(f"    output reg  signed [{ACC_W-1}:0] c_dout,")
    a(f"    output reg  c_valid,")
    a(f"    output reg  [{IDX_W-1}:0] c_out_idx,")
    a(f"    output wire b_load")
    a(f");")
    a(f"    localparam integer STEPS = K + R + C;")
    a(f"    localparam integer TILE = K * C;")
    a(f"    localparam integer M_TILES = {m_tiles}, N_TILES = {n_tiles};")
    a(f"    localparam [2:0] IDLE = 3'd0, LOAD = 3'd1, RUN = 3'd2, FLUSH = 3'd3, DONE = 3'd4;")
    a(f"")
    a(f"    reg signed [{A_W-1}:0] a_mem [0:B*M*K-1];")
    a(f"    reg signed [{B_W-1}:0] b_mem [0:{TILE}-1];")
    a(f"    reg signed [{ACC_W-1}:0] c_tile [0:{R * C}-1];")
    a(f"    always @(posedge clk) if (a_we) a_mem[a_addr] <= a_din;")
    a(f"    always @(posedge clk) if (b_we) b_mem[b_addr] <= b_din;")
    a(f"")
    a(f"    reg [2:0] state;")
    a(f"    reg [{STEP_W-1}:0] step;")
    a(f"    reg [{BT_W-1}:0] bt;")
    a(f"    reg [{MT_W-1}:0] mt;")
    a(f"    reg [{NT_W-1}:0] nt;")
    a(f"    reg [{FL_W-1}:0] c_idx;")
    a(f"    reg [{BCNT_W-1}:0] b_cnt;")
    a(f"    // b_load is deasserted on the final write of the tile, so a registered")
    a(f"    // DMA streamer never over-fetches into the next tile.")
    a(f"    assign b_load = (state == LOAD) && !(b_we && b_cnt == TILE-1);")
    a(f"")
    for i in range(R):
        a(f"    wire signed [{A_W-1}:0] a_in_{i} = ((mt*R + {i} < M) && (step >= {i}) && (step - {i} < K)) ? a_mem[(bt*M + mt*R + {i})*K + step - {i}] : 0;")
    for j in range(C):
        a(f"    wire signed [{B_W-1}:0] b_in_{j} = ((nt*C + {j} < N) && (step >= {j}) && (step - {j} < K)) ? b_mem[(step - {j})*C + {j}] : 0;")
    a(f"")
    for i in range(R):
        for j in range(C):
            a(f"    reg signed [{A_W-1}:0] a_ff_{i}_{j};")
            a(f"    reg signed [{B_W-1}:0] b_ff_{i}_{j};")
            a(f"    reg signed [{PROD_W-1}:0] p_{i}_{j};")
            a(f"    reg signed [{ACC_W-1}:0] acc_{i}_{j};")
    a(f"")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            state <= IDLE; step <= 0; bt <= 0; mt <= 0; nt <= 0; c_idx <= 0; b_cnt <= 0;")
    a(f"            done <= 1'b0; c_valid <= 1'b0; c_dout <= 0;")
    for i in range(R):
        for j in range(C):
            a(f"            a_ff_{i}_{j} <= 0; b_ff_{i}_{j} <= 0; p_{i}_{j} <= 0; acc_{i}_{j} <= 0;")
    a(f"        end else begin")
    a(f"            case (state)")
    a(f"                IDLE: begin")
    a(f"                    done <= 1'b0; c_valid <= 1'b0;")
    a(f"                    if (start) begin state <= LOAD; bt <= 0; mt <= 0; nt <= 0; b_cnt <= 0; end")
    a(f"                end")
    a(f"                LOAD: begin")
    a(f"                    if (b_we) b_cnt <= b_cnt + 1;")
    a(f"                    if (b_we && b_cnt == TILE-1) begin")
    a(f"                        state <= RUN; step <= 0;")
    for i in range(R):
        for j in range(C):
            a(f"                        a_ff_{i}_{j} <= 0; b_ff_{i}_{j} <= 0; p_{i}_{j} <= 0; acc_{i}_{j} <= 0;")
    a(f"                    end")
    a(f"                end")
    a(f"                RUN: begin")
    a(f"                    c_valid <= 1'b0;")
    a(f"                    if (step == STEPS-1) begin")
    for i in range(R):
        for j in range(C):
            a(f"                        c_tile[{i * C + j}] <= acc_{i}_{j} + p_{i}_{j};")
    a(f"                        c_idx <= 0; state <= FLUSH;")
    a(f"                    end else begin")
    for i in range(R):
        for j in range(C):
            a_src = f"a_in_{i}" if j == 0 else f"a_ff_{i}_{j-1}"
            b_src = f"b_in_{j}" if i == 0 else f"b_ff_{i-1}_{j}"
            a(f"                        a_ff_{i}_{j} <= {a_src};")
            a(f"                        b_ff_{i}_{j} <= {b_src};")
            a(f"                        p_{i}_{j} <= a_ff_{i}_{j} * b_ff_{i}_{j};")
            a(f"                        acc_{i}_{j} <= acc_{i}_{j} + p_{i}_{j};")
    a(f"                        step <= step + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                FLUSH: begin")
    a(f"                    if ((mt*R + (c_idx / C) < M) && (nt*C + (c_idx % C) < N)) begin")
    a(f"                        c_dout <= c_tile[c_idx];")
    a(f"                        c_valid <= 1'b1;")
    a(f"                        c_out_idx <= bt*M*N + (mt*R + (c_idx / C))*N + (nt*C + (c_idx % C));")
    a(f"                    end else begin")
    a(f"                        c_valid <= 1'b0;")
    a(f"                    end")
    a(f"                    if (c_idx == {R * C - 1}) begin")
    a(f"                        c_idx <= 0;")
    a(f"                        if (nt == N_TILES-1) begin")
    a(f"                            nt <= 0;")
    a(f"                            if (mt == M_TILES-1) begin")
    a(f"                                mt <= 0;")
    a(f"                                if (bt == B-1) begin state <= DONE; done <= 1'b1; end")
    a(f"                                else bt <= bt + 1;")
    a(f"                            end else mt <= mt + 1;")
    a(f"                        end else nt <= nt + 1;")
    a(f"                        if (!(bt == B-1 && mt == M_TILES-1 && nt == N_TILES-1)) begin")
    a(f"                            state <= LOAD;")
    a(f"                            b_cnt <= 0;")
    for i in range(R):
        for j in range(C):
            a(f"                            a_ff_{i}_{j} <= 0; b_ff_{i}_{j} <= 0; p_{i}_{j} <= 0; acc_{i}_{j} <= 0;")
    a(f"                        end")
    a(f"                    end else begin")
    a(f"                        c_idx <= c_idx + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                DONE: begin done <= 1'b0; c_valid <= 1'b0; state <= IDLE; end")
    a(f"                default: state <= IDLE;")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"endmodule")

    if b_arr is not None and rom_files is not None:
        rom_name = f"b_{name}.hex"
        rom_files[rom_name] = _hex_mem(np.asarray(b_arr).reshape(-1), B_W)
    return "\n".join(L) + "\n"


def _emit_systolic_stream_db(mod: Any, node: Any, plan: Any,
                             params: Optional[Dict[str, Any]] = None,
                             rom_files: Optional[Dict[str, str]] = None,
                             burst: int = 1) -> str:
    """Streamed weight, *double-buffered* so tile load overlaps tile compute.

    The weight is kept in DRAM and streamed through two on-chip ``K*C`` tile
    buffers (ping-pong).  While tile ``t`` computes from buffer ``t%2``, tile
    ``t+1`` streams into buffer ``(t+1)%2``.  A free-running load process (its
    own ``b_cnt``/``load_buf``/``ready``/``load_tile``) accepts ``b_we`` writes
    independently of the compute FSM, which simply waits for ``ready[buf_sel]``
    before each pass.  ``b_load`` deasserts on the tile's final write so a
    registered DMA never over-fetches into the next buffer.

    ``burst`` writes ``burst`` consecutive weight entries per cycle through a
    wide ``b_din`` word (``burst * B_W`` bits), cutting the DMA load cycles by
    ``burst``.  ``TILE`` must be divisible by ``burst``.
    """
    from ..gir import width_of, ceil_log2
    import numpy as np
    tm = mod.tensor_map()
    a_t = tm[node.inputs[0]]
    b_t = tm[node.inputs[1]]
    A_W = width_of(a_t.dtype)
    B_W = width_of(b_t.dtype)
    ACC_W = width_of(node.dtype)
    ash = list(a_t.shape)
    bsh = list(b_t.shape)
    M, K = ash[-2], ash[-1]
    _, N = bsh[-2], bsh[-1]
    B = 1
    for d in ash[:-2]:
        B *= d
    B_b = 1
    for d in bsh[:-2]:
        B_b *= d
    if B_b != B and B_b != 1:
        raise NotImplementedError(
            f"batched systolic requires B==B_b or B_b==1 (broadcast); got B={B}, B_b={B_b}")
    b_broadcast = (B_b == 1 and B > 1)
    b_arr = (params or {}).get(node.inputs[1]) if isinstance(params, dict) else None
    R, C = plan.rows, plan.cols
    m_tiles = (M + R - 1) // R
    n_tiles = (N + C - 1) // C

    STEPS = K + R + C
    STEP_W = ceil_log2(STEPS)
    PROD_W = A_W + B_W
    A_ADDR_W = ceil_log2(B * M * K)
    TILE = K * C
    BURST = burst
    if TILE % BURST != 0:
        BURST = 1  # fall back to single-entry streaming when the tile isn't burst-aligned
    TILE_B = TILE // BURST
    B_ADDR_W = max(1, ceil_log2(TILE_B))
    FL_W = max(1, ceil_log2(R * C))
    IDX_W = max(1, ceil_log2(B * M * N))
    BT_W = max(1, ceil_log2(B))
    MT_W = max(1, ceil_log2(m_tiles))
    NT_W = max(1, ceil_log2(n_tiles))
    BCNT_W = max(1, ceil_log2(TILE + 1))

    name = _sanitize(f"matmul_{node.name}")
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: output-stationary systolic array, DOUBLE-BUFFERED streamed weight for '{node.name}'")
    a(f"// grid {R}x{C}, GEMM [{B},{M},{K}]@[{B_b},{K},{N}] -> {m_tiles}x{n_tiles} tiles;")
    a(f"// two {TILE}-entry weight tile buffers (ping-pong), streamed via b_we/b_addr/b_din")
    a(f"module {name} #(")
    a(f"    parameter integer B = {B}, M = {M}, N = {N}, K = {K},")
    a(f"    parameter integer R = {R}, C = {C},")
    a(f"    parameter integer A_W = {A_W}, B_W = {B_W}, ACC_W = {ACC_W}")
    a(f") (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    output reg  done,")
    a(f"    input  wire a_we, input wire [{A_ADDR_W-1}:0] a_addr, input wire signed [{A_W-1}:0] a_din,")
    a(f"    input  wire b_we, input wire [{B_ADDR_W-1}:0] b_addr, input wire signed [{BURST*B_W-1}:0] b_din,")
    a(f"    output reg  signed [{ACC_W-1}:0] c_dout,")
    a(f"    output reg  c_valid,")
    a(f"    output reg  [{IDX_W-1}:0] c_out_idx,")
    a(f"    output wire b_load,")
    a(f"    output wire b_buf")
    a(f");")
    a(f"    localparam integer STEPS = K + R + C;")
    a(f"    localparam integer TILE = K * C;")
    a(f"    localparam integer M_TILES = {m_tiles}, N_TILES = {n_tiles};")
    a(f"    localparam [2:0] IDLE = 3'd0, WAIT = 3'd1, RUN = 3'd2, FLUSH = 3'd3, DONE = 3'd4;")
    a(f"")
    a(f"    reg signed [{A_W-1}:0] a_mem [0:B*M*K-1];")
    a(f"    reg signed [{B_W-1}:0] b_mem [0:{2 * TILE}-1];")
    a(f"    reg signed [{ACC_W-1}:0] c_tile [0:{R * C}-1];")
    a(f"    // register declarations (before any use, for Icarus ordering)")
    a(f"    reg load_buf;")
    a(f"    reg [{BCNT_W-1}:0] b_cnt;")
    a(f"    reg [1:0] ready;")
    a(f"    reg [{NT_W-1}:0] load_tile;")
    a(f"    reg buf_sel;")
    a(f"    reg [2:0] state;")
    a(f"    reg [{STEP_W-1}:0] step;")
    a(f"    reg [{BT_W-1}:0] bt;")
    a(f"    reg [{MT_W-1}:0] mt;")
    a(f"    reg [{NT_W-1}:0] nt;")
    a(f"    reg [{FL_W-1}:0] c_idx;")
    a(f"    always @(posedge clk) if (a_we) a_mem[a_addr] <= a_din;")
    if BURST == 1:
        a(f"    always @(posedge clk) if (b_we) b_mem[load_buf*TILE + b_addr] <= b_din;")
    else:
        a(f"    always @(posedge clk) if (b_we) begin")
        for b in range(BURST):
            a(f"        b_mem[load_buf*TILE + b_addr*{BURST} + {b}] <= b_din[{B_W*(b+1)-1}:{B_W*b}];")
        a(f"    end")
    a(f"")
    a(f"    // ---- free-running load process (ping-pong) ----")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            load_buf <= 0; b_cnt <= 0; ready <= 2'b0; load_tile <= 0;")
    a(f"        end else begin")
    a(f"            if (b_we) b_cnt <= b_cnt + {BURST};")
    a(f"            if (b_we && b_cnt == TILE-{BURST}) begin")
    a(f"                ready[load_buf] <= 1'b1;")
    a(f"            end")
    a(f"            if (b_cnt == TILE && !ready[!load_buf] && buf_sel != !load_buf) begin")
    a(f"                load_buf <= !load_buf;")
    a(f"                b_cnt <= 0;")
    a(f"                load_tile <= load_tile + 1;")
    a(f"            end")
    a(f"        end")
    a(f"    end")
    a(f"    assign b_buf = load_buf;")
    a(f"    assign b_load = (state != IDLE && state != DONE) && (load_tile < N_TILES) && (b_cnt < TILE) && !(b_we && b_cnt == TILE-{BURST});")
    a(f"")
    a(f"    // ---- compute FSM ----")
    a(f"")
    for i in range(R):
        a(f"    wire signed [{A_W-1}:0] a_in_{i} = ((mt*R + {i} < M) && (step >= {i}) && (step - {i} < K)) ? a_mem[(bt*M + mt*R + {i})*K + step - {i}] : 0;")
    for j in range(C):
        a(f"    wire signed [{B_W-1}:0] b_in_{j} = ((nt*C + {j} < N) && (step >= {j}) && (step - {j} < K)) ? b_mem[buf_sel*TILE + (step - {j})*C + {j}] : 0;")
    a(f"")
    for i in range(R):
        for j in range(C):
            a(f"    reg signed [{A_W-1}:0] a_ff_{i}_{j};")
            a(f"    reg signed [{B_W-1}:0] b_ff_{i}_{j};")
            a(f"    reg signed [{PROD_W-1}:0] p_{i}_{j};")
            a(f"    reg signed [{ACC_W-1}:0] acc_{i}_{j};")
    a(f"")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            state <= IDLE; step <= 0; bt <= 0; mt <= 0; nt <= 0; c_idx <= 0; buf_sel <= 0;")
    a(f"            done <= 1'b0; c_valid <= 1'b0; c_dout <= 0;")
    for i in range(R):
        for j in range(C):
            a(f"            a_ff_{i}_{j} <= 0; b_ff_{i}_{j} <= 0; p_{i}_{j} <= 0; acc_{i}_{j} <= 0;")
    a(f"        end else begin")
    a(f"            case (state)")
    a(f"                IDLE: begin")
    a(f"                    done <= 1'b0; c_valid <= 1'b0;")
    a(f"                    if (start) begin state <= WAIT; bt <= 0; mt <= 0; nt <= 0; buf_sel <= 0; end")
    a(f"                end")
    a(f"                WAIT: begin")
    a(f"                    c_valid <= 1'b0;")
    a(f"                    if (ready[buf_sel]) begin")
    a(f"                        state <= RUN; step <= 0; ready[buf_sel] <= 1'b0;")
    for i in range(R):
        for j in range(C):
            a(f"                        a_ff_{i}_{j} <= 0; b_ff_{i}_{j} <= 0; p_{i}_{j} <= 0; acc_{i}_{j} <= 0;")
    a(f"                    end")
    a(f"                end")
    a(f"                RUN: begin")
    a(f"                    c_valid <= 1'b0;")
    a(f"                    if (step == STEPS-1) begin")
    for i in range(R):
        for j in range(C):
            a(f"                        c_tile[{i * C + j}] <= acc_{i}_{j} + p_{i}_{j};")
    a(f"                        c_idx <= 0; state <= FLUSH;")
    a(f"                    end else begin")
    for i in range(R):
        for j in range(C):
            a_src = f"a_in_{i}" if j == 0 else f"a_ff_{i}_{j-1}"
            b_src = f"b_in_{j}" if i == 0 else f"b_ff_{i-1}_{j}"
            a(f"                        a_ff_{i}_{j} <= {a_src};")
            a(f"                        b_ff_{i}_{j} <= {b_src};")
            a(f"                        p_{i}_{j} <= a_ff_{i}_{j} * b_ff_{i}_{j};")
            a(f"                        acc_{i}_{j} <= acc_{i}_{j} + p_{i}_{j};")
    a(f"                        step <= step + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                FLUSH: begin")
    a(f"                    if ((mt*R + (c_idx / C) < M) && (nt*C + (c_idx % C) < N)) begin")
    a(f"                        c_dout <= c_tile[c_idx];")
    a(f"                        c_valid <= 1'b1;")
    a(f"                        c_out_idx <= bt*M*N + (mt*R + (c_idx / C))*N + (nt*C + (c_idx % C));")
    a(f"                    end else begin")
    a(f"                        c_valid <= 1'b0;")
    a(f"                    end")
    a(f"                    if (c_idx == {R * C - 1}) begin")
    a(f"                        c_idx <= 0;")
    a(f"                        if (nt == N_TILES-1) begin")
    a(f"                            nt <= 0;")
    a(f"                            if (mt == M_TILES-1) begin")
    a(f"                                mt <= 0;")
    a(f"                                if (bt == B-1) begin state <= DONE; done <= 1'b1; end")
    a(f"                                else bt <= bt + 1;")
    a(f"                            end else mt <= mt + 1;")
    a(f"                        end else nt <= nt + 1;")
    a(f"                        if (!(bt == B-1 && mt == M_TILES-1 && nt == N_TILES-1)) begin")
    a(f"                            buf_sel <= !buf_sel;")
    a(f"                            state <= WAIT;")
    a(f"                        end")
    a(f"                    end else begin")
    a(f"                        c_idx <= c_idx + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                DONE: begin done <= 1'b0; c_valid <= 1'b0; state <= IDLE; end")
    a(f"                default: state <= IDLE;")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"endmodule")

    if b_arr is not None and rom_files is not None:
        rom_name = f"b_{name}.hex"
        rom_files[rom_name] = _hex_mem(np.asarray(b_arr).reshape(-1), B_W)
    return "\n".join(L) + "\n"


def _emit_systolic_ws(mod: Any, node: Any, plan: Any) -> str:
    """Emit a *weight-stationary* 2D systolic array for a GEMM.

    The weights are pre-loaded into a per-PE register file (``w_ff``), so they
    persist in the array; activations are broadcast along each row and each PE
    accumulates ``acc += a[k] * w_ff[k]`` over ``K`` cycles.  This is the TPU-style
    dataflow: the weight register file is *not* re-streamed from memory, which
    lets the array reuse resident weights across autoregressive tokens."""
    from ..gir import width_of, ceil_log2
    tm = mod.tensor_map()
    a_t = tm[node.inputs[0]]
    b_t = tm[node.inputs[1]]
    A_W = width_of(a_t.dtype)
    B_W = width_of(b_t.dtype)
    ACC_W = width_of(node.dtype)
    ash = list(a_t.shape)
    bsh = list(b_t.shape)
    M, K = ash[-2], ash[-1]
    _, N = bsh[-2], bsh[-1]
    B = 1
    for d in ash[:-2]:
        B *= d
    B_b = 1
    for d in bsh[:-2]:
        B_b *= d
    if B_b != B and B_b != 1:
        raise NotImplementedError(
            f"batched weight-stationary requires B==B_b or B_b==1; got B={B}, B_b={B_b}")
    b_broadcast = (B_b == 1 and B > 1)
    R, C = plan.rows, plan.cols
    m_tiles = (M + R - 1) // R
    n_tiles = (N + C - 1) // C

    PROD_W = A_W + B_W
    A_ADDR_W = ceil_log2(B * M * K)
    B_ADDR_W = ceil_log2(B_b * K * N)
    C_ADDR_W = ceil_log2(B * M * N)
    K_W = max(1, ceil_log2(K))
    BT_W = max(1, ceil_log2(B))
    MT_W = max(1, ceil_log2(m_tiles))
    NT_W = max(1, ceil_log2(n_tiles))

    name = _sanitize(f"matmul_{node.name}")
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: weight-stationary systolic array for '{node.name}'")
    a(f"// grid {R}x{C}, GEMM [{B},{M},{K}]@[{B_b},{K},{N}] -> {m_tiles}x{n_tiles} tiles, "
      f"K={K} load + {K} run cycles/tile")
    a(f"module {name} #(")
    a(f"    parameter integer B = {B}, M = {M}, N = {N}, K = {K},")
    a(f"    parameter integer R = {R}, C = {C},")
    a(f"    parameter integer A_W = {A_W}, B_W = {B_W}, ACC_W = {ACC_W}")
    a(f") (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    output reg  done,")
    a(f"    input  wire a_we, input wire [{A_ADDR_W-1}:0] a_addr, input wire signed [{A_W-1}:0] a_din,")
    a(f"    input  wire b_we, input wire [{B_ADDR_W-1}:0] b_addr, input wire signed [{B_W-1}:0] b_din,")
    a(f"    input  wire [{C_ADDR_W-1}:0] c_addr, output wire signed [{ACC_W-1}:0] c_dout")
    a(f");")
    a(f"    localparam integer M_TILES = {m_tiles}, N_TILES = {n_tiles};")
    a(f"    localparam [2:0] IDLE = 3'd0, LOAD = 3'd1, RUN = 3'd2, DONE = 3'd3;")
    a(f"")
    a(f"    reg signed [{A_W-1}:0] a_mem [0:B*M*K-1];")
    a(f"    reg signed [{B_W-1}:0] b_mem [0:{B_b}*K*N-1];")
    a(f"    reg signed [{ACC_W-1}:0] c_mem [0:B*M*N-1];")
    a(f"    always @(posedge clk) if (a_we) a_mem[a_addr] <= a_din;")
    a(f"    always @(posedge clk) if (b_we) b_mem[b_addr] <= b_din;")
    a(f"")
    a(f"    reg [2:0] state;")
    a(f"    reg [{K_W-1}:0] step;")
    a(f"    reg [{BT_W-1}:0] bt;")
    a(f"    reg [{MT_W-1}:0] mt;")
    a(f"    reg [{NT_W-1}:0] nt;")
    a(f"")
    # resident weight register file + accumulator per PE
    for i in range(R):
        for j in range(C):
            a(f"    reg signed [{B_W-1}:0] w_ff_{i}_{j} [0:K-1];")
            a(f"    reg signed [{ACC_W-1}:0] acc_{i}_{j};")
    a(f"")
    # broadcast activations for the current row/k
    for i in range(R):
        a(f"    wire signed [{A_W-1}:0] a_in_{i} = ((mt*R + {i} < M) && (step < K)) ? a_mem[(bt*M + mt*R + {i})*K + step] : 0;")
    a(f"")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            state <= IDLE; step <= 0; bt <= 0; mt <= 0; nt <= 0; done <= 1'b0;")
    for i in range(R):
        for j in range(C):
            a(f"            acc_{i}_{j} <= 0;")
    a(f"        end else begin")
    a(f"            case (state)")
    a(f"                IDLE: begin")
    a(f"                    done <= 1'b0;")
    a(f"                    if (start) begin state <= LOAD; step <= 0; bt <= 0; mt <= 0; nt <= 0; end")
    a(f"                end")
    a(f"                LOAD: begin  // load B[:, nt*C+j] into each PE's weight file")
    for i in range(R):
        for j in range(C):
            bb = "0" if b_broadcast else "bt"
            a(f"                    if ((mt*R + {i} < M) && (nt*C + {j} < N)) w_ff_{i}_{j}[step] <= b_mem[({bb}*K + step)*N + nt*C + {j}];")
    a(f"                    if (step == K-1) begin state <= RUN; step <= 0; end")
    a(f"                    else step <= step + 1;")
    a(f"                end")
    a(f"                RUN: begin  // accumulate a_in * w_ff over K cycles")
    for i in range(R):
        for j in range(C):
            a(f"                    acc_{i}_{j} <= acc_{i}_{j} + a_in_{i} * w_ff_{i}_{j}[step];")
    a(f"                    if (step == K-1) begin")
    for i in range(R):
        for j in range(C):
            a(f"                        if ((mt*R + {i} < M) && (nt*C + {j} < N)) c_mem[(bt*M + mt*R + {i})*N + nt*C + {j}] <= acc_{i}_{j} + a_in_{i} * w_ff_{i}_{j}[step];")
    a(f"                        if (nt == N_TILES-1) begin")
    a(f"                            nt <= 0;")
    a(f"                            if (mt == M_TILES-1) begin")
    a(f"                                mt <= 0;")
    a(f"                                if (bt == B-1) begin state <= DONE; done <= 1'b1; end")
    a(f"                                else bt <= bt + 1;")
    a(f"                            end else mt <= mt + 1;")
    a(f"                        end else nt <= nt + 1;")
    a(f"                        step <= 0; state <= LOAD;")
    for i in range(R):
        for j in range(C):
            a(f"                        acc_{i}_{j} <= 0;")
    a(f"                    end else step <= step + 1;")
    a(f"                end")
    a(f"                DONE: begin done <= 1'b0; state <= IDLE; end")
    a(f"                default: state <= IDLE;")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"")
    a(f"    assign c_dout = c_mem[c_addr];")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _hex_mem(flat: Any, width: int) -> str:
    """Two's-complement hex text for ``$readmemh`` (one value per line)."""
    mask = (1 << width) - 1
    nd = max(1, width // 4)
    return "\n".join(f"{int(v) & mask:0{nd}x}" for v in flat)


def baked_tensors(model: Any, params: Optional[Dict[str, Any]] = None) -> set:
    """Tensor names baked into the RTL as ROMs (embedding tables + constant-weight
    matmul ``b`` operands).  These need no top-level memory."""
    baked = set()
    p = params or {}
    for mod in model.modules:
        for n in mod.nodes:
            if n.op == "embedding" and len(n.inputs) > 1:
                baked.add(n.inputs[1])
            elif n.op == "matmul" and len(n.inputs) > 1 and n.inputs[1] in p:
                baked.add(n.inputs[1])
    return baked


def _emit_embedding(node: Any, table: Any, ids_shape: List[int], key: str,
                    rom_files: Optional[Dict[str, str]] = None) -> str:
    """Emit an embedding table-lookup module (baked weight ROM + gather FSM)."""
    import numpy as np
    from ..gir import width_of, ceil_log2

    vocab = int(node.attr("vocab"))
    hidden = int(node.attr("hidden"))
    seq = 1
    for d in ids_shape:
        seq *= d
    W = width_of(node.dtype)
    VH = vocab * hidden
    SH = seq * hidden
    IW = ceil_log2(SH)
    flat = np.asarray(table).reshape(-1).astype(np.int64)

    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: embedding table lookup for '{node.name}'")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire signed [31:0] ids,  // token index")
    a(f"    output reg  signed [{W - 1}:0] out,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W - 1}:0] emb_table [0:{VH - 1}];")
    if rom_files is not None:
        rom_name = f"emb_{key}.hex"
        a(f"    initial $readmemh(\"{rom_name}\", emb_table);")
        rom_files[rom_name] = _hex_mem(flat, W)
    else:
        a(f"    initial begin")
        for i, v in enumerate(flat):
            a(f"        emb_table[{i}] = {int(v)};")
        a(f"    end")
    a(f"    reg [1:0] fsm;")
    a(f"    reg [{IW - 1}:0] i;")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            fsm <= 0; i <= 0; done <= 1'b0; out <= 0;")
    a(f"        end else begin")
    a(f"            if ((fsm == 0) && start) begin fsm <= 1; i <= 0; done <= 0; out <= 0; end")
    a(f"            if (fsm == 1) begin")
    a(f"                out <= emb_table[ids * {hidden} + (i % {hidden})];")
    a(f"                i <= (i == {SH - 1}) ? 0 : (i + 1);")
    a(f"                fsm <= (i == {SH - 1}) ? 2 : 1;")
    a(f"                done <= (i == {SH - 1}) ? 1 : 0;")
    a(f"            end")
    a(f"            if (fsm == 2) begin done <= 0; fsm <= 0; end")
    a(f"        end")
    a(f"    end")
    a(f"")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _emit_embedding_stream(node: Any, table: Any, ids_shape: List[int], key: str,
                           rom_files: Optional[Dict[str, str]] = None) -> str:
    """Emit an embedding lookup whose table is *streamed* from DRAM.

    The full ``[vocab, hidden]`` table stays off-chip (DRAM); the module holds
    only a ``seq*hidden`` row buffer, which the (row-addressed) DMA fills by
    reading ``dram[ids[elem//hidden] * hidden + (elem % hidden)]``.  The gather
    FSM then streams the buffered rows exactly like :func:`_emit_embedding`.
    """
    import numpy as np
    from ..gir import width_of, ceil_log2

    hidden = int(node.attr("hidden"))
    seq = 1
    for d in ids_shape:
        seq *= d
    W = width_of(node.dtype)
    SH = seq * hidden
    IW = ceil_log2(SH)
    AW = max(1, ceil_log2(SH))
    flat = np.asarray(table).reshape(-1).astype(np.int64)

    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: STREAMED embedding table lookup for '{node.name}'")
    a(f"// row buffer = seq*hidden = {SH} entries; the full table stays in DRAM")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire emb_we, input wire [{AW - 1}:0] emb_addr, input wire signed [{W - 1}:0] emb_din,")
    a(f"    output reg  signed [{W - 1}:0] out,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W - 1}:0] emb_buf [0:{SH - 1}];")
    a(f"    always @(posedge clk) if (emb_we) emb_buf[emb_addr] <= emb_din;")
    a(f"    reg [1:0] fsm;")
    a(f"    reg [{IW - 1}:0] i;")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            fsm <= 0; i <= 0; done <= 1'b0; out <= 0;")
    a(f"        end else begin")
    a(f"            if ((fsm == 0) && start) begin fsm <= 1; i <= 0; done <= 0; out <= 0; end")
    a(f"            if (fsm == 1) begin")
    a(f"                out <= emb_buf[i];")
    a(f"                i <= (i == {SH - 1}) ? 0 : (i + 1);")
    a(f"                fsm <= (i == {SH - 1}) ? 2 : 1;")
    a(f"                done <= (i == {SH - 1}) ? 1 : 0;")
    a(f"            end")
    a(f"            if (fsm == 2) begin done <= 0; fsm <= 0; end")
    a(f"        end")
    a(f"    end")
    a(f"")
    a(f"endmodule")

    if rom_files is not None:
        rom_name = f"emb_{key}.hex"
        rom_files[rom_name] = _hex_mem(flat, W)
    return "\n".join(L) + "\n"


def _emit_attn_kv(key: str, T: int, H: int, W: int = 16, F: int = 8,
                  scale_int: Optional[int] = None, write_through: bool = True) -> str:
    """Emit the cached-attention (KV-cache) primitive for a *single head*.

    ``K_cache``/``V_cache`` hold up to ``T`` tokens of ``H``-wide K/V.  Each run
    appends one token (``K``/``V`` at ``pos``) and computes the causal attention
    ``softmax(Q·K_cache[:pos+1]ᵀ)·V_cache[:pos+1]`` as a vector FSM: per-token
    dot products, PWL exp + reciprocal softmax, then a weighted sum.  This is the
    decode-side dataflow; the prefill still uses the full ``MatMul → Softmax →
    MatMul_1`` lowering.

    ``scale_int`` is the Q16.16 attention scale (``round(2**16 / head_dim)`` for
    GPT-2's ``1/head_dim`` QK scaling, applied to each score); ``None`` = no scale.
    """
    from ..gir import ceil_log2, Fixed
    from ..luts import pwl_exp_table, geo_recip_table
    PW = max(1, ceil_log2(T))
    JW = max(1, ceil_log2(T + 1))
    KW = max(1, ceil_log2(2 * T * H))
    AW = max(1, ceil_log2((3 if write_through else 1) * H))
    CW = max(1, ceil_log2(H))
    HW = max(1, ceil_log2(H + 1))
    PROD_W = W + W
    ACC_W = PROD_W + ceil_log2(max(H, T))
    SW = W + ceil_log2(T)
    fmt = Fixed(W, F, True)
    exp_tab = pwl_exp_table(fmt)
    recip_tab = geo_recip_table(F)
    lo = -(1 << (W - 1))
    hi = (1 << (W - 1)) - 1
    TH = T * H
    if scale_int is None:
        scale_int = 1 << (2 * F)  # 1.0 in Q16.16 → score = acc >> F (no scaling)
    SCALE_SHIFT = 4 * F - F  # product frac (2F+2F) -> output frac F: 3F
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: cached attention (KV-cache) primitive, T={T} H={H}")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire [{PW-1}:0] pos,")
    a(f"    input  wire qk_we, input wire [{AW-1}:0] qk_addr, input wire signed [{W-1}:0] qk_din,")
    a(f"    input  wire kv_we, input wire [{KW-1}:0] kv_addr, input wire signed [{W-1}:0] kv_din,")
    a(f"    input  wire [{CW-1}:0] c_addr, output wire signed [{W-1}:0] c_dout,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W-1}:0] Kc [0:{TH-1}];")
    a(f"    reg signed [{W-1}:0] Vc [0:{TH-1}];")
    a(f"    reg signed [{W-1}:0] Q [0:{H-1}];")
    a(f"    reg signed [{W-1}:0] s_mem [0:{T-1}];")
    a(f"    reg signed [{W-1}:0] p_mem [0:{T-1}];")
    a(f"    reg signed [{W-1}:0] out_mem [0:{H-1}];")
    a(f"    always @(posedge clk) if (kv_we) begin")
    a(f"        if (kv_addr < {TH}) Kc[kv_addr] <= kv_din;")
    a(f"        else Vc[kv_addr - {TH}] <= kv_din;")
    a(f"    end")
    a(f"    always @(posedge clk) if (qk_we) begin")
    if write_through:
        a(f"        if (qk_addr < {H}) Q[qk_addr] <= qk_din;")
        a(f"        else if (qk_addr < {2*H}) Kc[pos*{H} + (qk_addr - {H})] <= qk_din;")
        a(f"        else Vc[pos*{H} + (qk_addr - {2*H})] <= qk_din;")
    else:
        a(f"        Q[qk_addr] <= qk_din;")
    a(f"    end")
    _emit_pwl(a, "exp", exp_tab, W_in=W + 1)
    _emit_geo_pwl(a, "recip", recip_tab)
    a(f"    assign c_dout = out_mem[c_addr];")
    a(f"    reg [3:0] state;")
    a(f"    reg [{JW-1}:0] j;")
    a(f"    reg [{HW-1}:0] h;")
    a(f"    reg signed [{ACC_W-1}:0] acc;")
    a(f"    reg signed [{W-1}:0] m;")
    a(f"    reg signed [{SW-1}:0] s_sum;")
    a(f"    wire signed [{ACC_W + 15}:0] acc_scaled = acc * {scale_int};")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            state <= 0; j <= 0; h <= 0; acc <= 0; m <= {lo}; s_sum <= 0; done <= 1'b0;")
    a(f"        end else begin")
    a(f"            case (state)")
    a(f"                0: begin done <= 1'b0; if (start) begin state <= 1; j <= 0; h <= 0; acc <= 0; end end")
    a(f"                1: begin  // scores: s[j] = dot(Q, Kc[j]) * scale >>> 3F")
    a(f"                    if (h < {H}) begin")
    a(f"                        acc <= acc + Q[h] * Kc[j*{H} + h];")
    a(f"                        h <= h + 1;")
    a(f"                    end else begin")
    a(f"                        s_mem[j] <= ((acc_scaled >>> {SCALE_SHIFT}) < {lo}) ? {lo} : (((acc_scaled >>> {SCALE_SHIFT}) > 32'sd{hi}) ? 32'sd{hi} : (acc_scaled >>> {SCALE_SHIFT}));")
    a(f"                        h <= 0; acc <= 0;")
    a(f"                        if (j == pos) begin state <= 2; j <= 0; m <= {lo}; end")
    a(f"                        else j <= j + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                2: begin  // softmax: per-token max (causal j <= pos)")
    a(f"                    m <= (s_mem[j] > m) ? s_mem[j] : m;")
    a(f"                    if (j == pos) begin j <= 0; state <= 3; end else j <= j + 1;")
    a(f"                end")
    a(f"                3: begin  // softmax: sum of exp")
    a(f"                    s_sum <= s_sum + pwl_exp(s_mem[j] - m);")
    a(f"                    if (j == pos) begin j <= 0; state <= 4; end else j <= j + 1;")
    a(f"                end")
    a(f"                4: begin  // softmax: normalize")
    a(f"                    p_mem[j] <= (pwl_exp(s_mem[j] - m) * pwl_recip(s_sum)) >>> {F};")
    a(f"                    if (j == pos) begin j <= 0; h <= 0; acc <= 0; state <= 5; end else j <= j + 1;")
    a(f"                end")
    a(f"                5: begin  // output: out[h] = dot(p, Vc[:,h]) >>> F")
    a(f"                    if (j <= pos) begin")
    a(f"                        acc <= acc + p_mem[j] * Vc[j*{H} + h];")
    a(f"                        j <= j + 1;")
    a(f"                    end else begin")
    a(f"                        out_mem[h] <= ((acc >>> {F}) < {lo}) ? {lo} : (((acc >>> {F}) > 32'sd{hi}) ? 32'sd{hi} : (acc >>> {F}));")
    a(f"                        j <= 0; acc <= 0;")
    a(f"                        if (h == {H-1}) begin state <= 6; done <= 1'b1; end")
    a(f"                        else h <= h + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                6: begin done <= 1'b0; state <= 0; end")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _emit_kv_attention(key: str, T: int, heads: int, head_dim: int,
                       W: int = 16, F: int = 8,
                       scale_int: Optional[int] = None) -> str:
    """Multi-head cached attention (the decode-side ``kv_attention`` node).

    One module per node (so ``emit_verilog_from_gir`` stays one-module-per-node):
    a single FSM loops over the heads and computes the causal cached attention
    ``softmax(Q_h·K_h[:pos+1]ᵀ·scale)·V_h[:pos+1]`` per head.  The K/V are read
    from the ``[2, heads, T, head_dim]`` RAM (already written by ``kv_write``).
    """
    from ..gir import ceil_log2, Fixed
    from ..luts import pwl_exp_table, geo_recip_table
    PW = max(1, ceil_log2(T))
    JW = max(1, ceil_log2(T + 1))
    HDW = max(1, ceil_log2(heads))
    DW = max(1, ceil_log2(head_dim + 1))
    QN = heads * head_dim
    CACHE_N = 2 * heads * T * head_dim
    QAW = max(1, ceil_log2(QN))
    CAW = max(1, ceil_log2(CACHE_N))
    CW = max(1, ceil_log2(QN))
    PROD_W = W + W
    ACC_W = PROD_W + ceil_log2(max(head_dim, T))
    SW = W + ceil_log2(T)
    fmt = Fixed(W, F, True)
    exp_tab = pwl_exp_table(fmt)
    recip_tab = geo_recip_table(F)
    lo = -(1 << (W - 1))
    hi = (1 << (W - 1)) - 1
    SH = T * head_dim
    if scale_int is None:
        scale_int = 1 << (2 * F)
    SCALE_SHIFT = 3 * F
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: multi-head cached attention (KV-cache), heads={heads} T={T} H={head_dim}")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire [{PW-1}:0] pos,")
    a(f"    input  wire q_we, input wire [{QAW-1}:0] q_addr, input wire signed [{W-1}:0] q_din,")
    a(f"    input  wire kv_we, input wire [{CAW-1}:0] kv_addr, input wire signed [{W-1}:0] kv_din,")
    a(f"    input  wire [{CW-1}:0] c_addr, output wire signed [{W-1}:0] c_dout,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W-1}:0] Kc [0:{heads*SH-1}];")
    a(f"    reg signed [{W-1}:0] Vc [0:{heads*SH-1}];")
    a(f"    reg signed [{W-1}:0] Q [0:{QN-1}];")
    a(f"    reg signed [{W-1}:0] s_mem [0:{heads*T-1}];")
    a(f"    reg signed [{W-1}:0] p_mem [0:{heads*T-1}];")
    a(f"    reg signed [{W-1}:0] out_mem [0:{QN-1}];")
    a(f"    always @(posedge clk) if (kv_we) begin")
    a(f"        if (kv_addr < {heads*SH}) Kc[kv_addr] <= kv_din;")
    a(f"        else Vc[kv_addr - {heads*SH}] <= kv_din;")
    a(f"    end")
    a(f"    always @(posedge clk) if (q_we) Q[q_addr] <= q_din;")
    _emit_pwl(a, "exp", exp_tab, W_in=W + 1)
    _emit_geo_pwl(a, "recip", recip_tab)
    a(f"    assign c_dout = out_mem[c_addr];")
    a(f"    reg [3:0] state;")
    a(f"    reg [{HDW-1}:0] hd;")
    a(f"    reg [{JW-1}:0] j;")
    a(f"    reg [{DW-1}:0] d;")
    a(f"    reg signed [{ACC_W-1}:0] acc;")
    a(f"    reg signed [{W-1}:0] m;")
    a(f"    reg signed [{SW-1}:0] s_sum;")
    a(f"    wire signed [{ACC_W + 15}:0] acc_scaled = acc * {scale_int};")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            state <= 0; hd <= 0; j <= 0; d <= 0; acc <= 0; m <= {lo}; s_sum <= 0; done <= 1'b0;")
    a(f"        end else begin")
    a(f"            case (state)")
    a(f"                0: begin done <= 1'b0; if (start) begin state <= 1; hd <= 0; j <= 0; d <= 0; acc <= 0; end end")
    a(f"                1: begin  // scores: s[hd][j] = dot(Q[hd], Kc[hd][j]) * scale")
    a(f"                    if (d < {head_dim}) begin")
    a(f"                        acc <= acc + Q[hd*{head_dim} + d] * Kc[hd*{SH} + j*{head_dim} + d];")
    a(f"                        d <= d + 1;")
    a(f"                    end else begin")
    a(f"                        s_mem[hd*{T} + j] <= ((acc_scaled >>> {SCALE_SHIFT}) < {lo}) ? {lo} : (((acc_scaled >>> {SCALE_SHIFT}) > 32'sd{hi}) ? 32'sd{hi} : (acc_scaled >>> {SCALE_SHIFT}));")
    a(f"                        d <= 0; acc <= 0;")
    a(f"                        if (j == pos) begin")
    a(f"                            j <= 0;")
    a(f"                            if (hd == {heads-1}) begin state <= 2; hd <= 0; m <= {lo}; end")
    a(f"                            else hd <= hd + 1;")
    a(f"                        end else j <= j + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                2: begin  // softmax: per-head max")
    a(f"                    m <= (s_mem[hd*{T} + j] > m) ? s_mem[hd*{T} + j] : m;")
    a(f"                    if (j == pos) begin j <= 0; state <= 3; end else j <= j + 1;")
    a(f"                end")
    a(f"                3: begin  // softmax: per-head sum of exp")
    a(f"                    s_sum <= s_sum + pwl_exp(s_mem[hd*{T} + j] - m);")
    a(f"                    if (j == pos) begin j <= 0; state <= 4; end else j <= j + 1;")
    a(f"                end")
    a(f"                4: begin  // softmax: per-head normalize")
    a(f"                    p_mem[hd*{T} + j] <= (pwl_exp(s_mem[hd*{T} + j] - m) * pwl_recip(s_sum)) >>> {F};")
    a(f"                    if (j == pos) begin")
    a(f"                        j <= 0; m <= {lo}; s_sum <= 0;")
    a(f"                        if (hd == {heads-1}) begin state <= 5; hd <= 0; d <= 0; acc <= 0; end")
    a(f"                        else begin hd <= hd + 1; state <= 2; end")
    a(f"                    end else j <= j + 1;")
    a(f"                end")
    a(f"                5: begin  // output: out[hd][d] = dot(p[hd], Vc[hd][:,d])")
    a(f"                    if (j <= pos) begin")
    a(f"                        acc <= acc + p_mem[hd*{T} + j] * Vc[hd*{SH} + j*{head_dim} + d];")
    a(f"                        j <= j + 1;")
    a(f"                    end else begin")
    a(f"                        out_mem[hd*{head_dim} + d] <= ((acc >>> {F}) < {lo}) ? {lo} : (((acc >>> {F}) > 32'sd{hi}) ? 32'sd{hi} : (acc >>> {F}));")
    a(f"                        j <= 0; acc <= 0;")
    a(f"                        if (d == {head_dim-1}) begin")
    a(f"                            d <= 0;")
    a(f"                            if (hd == {heads-1}) begin state <= 6; done <= 1'b1; end")
    a(f"                            else hd <= hd + 1;")
    a(f"                        end else d <= d + 1;")
    a(f"                    end")
    a(f"                end")
    a(f"                6: begin done <= 1'b0; state <= 0; end")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _emit_kv_write(key: str, T: int, heads: int, head_dim: int, W: int) -> str:
    """KV-cache write: store ``k``/``v`` into the ``[2, heads, T, head_dim]``
    RAM at position ``pos``, and pass ``k`` through as the output."""
    from ..gir import ceil_log2
    QN = heads * head_dim
    SH = T * head_dim
    CACHE_N = 2 * heads * SH
    AW = max(1, ceil_log2(2 * QN))
    PW = max(1, ceil_log2(T))
    CAW = max(1, ceil_log2(CACHE_N))
    CW = max(1, ceil_log2(QN))
    HDW = max(1, ceil_log2(heads))
    DW = max(1, ceil_log2(head_dim + 1))
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: KV-cache write (heads={heads} T={T} H={head_dim})")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire a_we, input wire [{AW-1}:0] a_addr, input wire signed [{W-1}:0] a_din,")
    a(f"    input  wire [{PW-1}:0] pos,")
    a(f"    output reg  kv_we, output reg [{CAW-1}:0] kv_addr, output reg signed [{W-1}:0] kv_din,")
    a(f"    input  wire [{CW-1}:0] c_addr, output wire signed [{W-1}:0] c_dout,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W-1}:0] kv_mem [0:{2*QN-1}];")
    a(f"    always @(posedge clk) if (a_we) kv_mem[a_addr] <= a_din;")
    a(f"    assign c_dout = kv_mem[c_addr];")
    a(f"    reg [2:0] fsm;")
    a(f"    reg [{HDW-1}:0] h;")
    a(f"    reg [{DW-1}:0] d;")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            fsm <= 0; h <= 0; d <= 0; done <= 1'b0; kv_we <= 1'b0;")
    a(f"        end else begin")
    a(f"            case (fsm)")
    a(f"                0: begin done <= 1'b0; kv_we <= 1'b0; if (start) begin fsm <= 1; h <= 0; d <= 0; end end")
    a(f"                1: begin  // write K[hd][pos][d]")
    a(f"                    kv_we <= 1'b1; kv_addr <= h*{SH} + pos*{head_dim} + d; kv_din <= kv_mem[h*{head_dim} + d];")
    a(f"                    fsm <= 2;")
    a(f"                end")
    a(f"                2: begin  // write V[hd][pos][d]")
    a(f"                    kv_we <= 1'b1; kv_addr <= {heads*SH} + h*{SH} + pos*{head_dim} + d; kv_din <= kv_mem[{QN} + h*{head_dim} + d];")
    a(f"                    fsm <= 3;")
    a(f"                end")
    a(f"                3: begin")
    a(f"                    kv_we <= 1'b0;")
    a(f"                    if (d == {head_dim-1}) begin")
    a(f"                        d <= 0;")
    a(f"                        if (h == {heads-1}) begin fsm <= 4; done <= 1'b1; end")
    a(f"                        else begin h <= h + 1; fsm <= 1; end")
    a(f"                    end else begin d <= d + 1; fsm <= 1; end")
    a(f"                end")
    a(f"                4: begin done <= 1'b0; fsm <= 0; end")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _emit_argmax(key: str, V: int, R: int, W: int) -> str:
    """Argmax (greedy-decode token selection): scan ``V`` logits per row and
    return the first index of the maximum for each of the ``R`` rows."""
    from ..gir import ceil_log2
    AW = max(1, ceil_log2(R * V))
    IW = max(1, ceil_log2(V))
    RW = max(1, ceil_log2(R))
    lo = -(1 << (W - 1))
    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: argmax over {V} logits x {R} rows")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire a_we, input wire [{AW-1}:0] a_addr, input wire signed [{W-1}:0] a_din,")
    if R == 1:
        a(f"    output reg  [{IW-1}:0] c_idx,")
    else:
        a(f"    output reg  [{IW-1}:0] c_idx [0:{R-1}],")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W-1}:0] a_mem [0:{R*V-1}];")
    a(f"    always @(posedge clk) if (a_we) a_mem[a_addr] <= a_din;")
    a(f"    reg [1:0] fsm;")
    a(f"    reg [{RW-1}:0] r;")
    a(f"    reg [{IW-1}:0] i;")
    a(f"    reg signed [{W-1}:0] m;")
    a(f"    reg [{IW-1}:0] idx;")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            fsm <= 0; r <= 0; i <= 0; m <= {lo}; idx <= 0; done <= 1'b0;")
    if R == 1:
        a(f"            c_idx <= 0;")
    a(f"        end else begin")
    a(f"            case (fsm)")
    a(f"                0: begin done <= 1'b0; if (start) begin fsm <= 1; r <= 0; i <= 0; m <= {lo}; idx <= 0; end end")
    a(f"                1: begin")
    a(f"                    if (a_mem[r*{V} + i] > m) begin m <= a_mem[r*{V} + i]; idx <= i; end")
    a(f"                    if (i == {V-1}) begin")
    if R == 1:
        a(f"                        c_idx <= (a_mem[r*{V} + i] > m) ? i : idx; fsm <= 2; done <= 1'b1;")
    else:
        a(f"                        c_idx[r] <= (a_mem[r*{V} + i] > m) ? i : idx;")
        a(f"                        i <= 0; m <= {lo}; idx <= 0;")
        a(f"                        if (r == {R-1}) begin fsm <= 2; done <= 1'b1; end")
        a(f"                        else r <= r + 1;")
    a(f"                    end else i <= i + 1;")
    a(f"                end")
    a(f"                2: begin done <= 1'b0; fsm <= 0; end")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _emit_softmax(mod: Any, node: Any, key: str) -> str:
    """Memory-based softmax (load input → reduce max/sum → normalize → read output).

    Uses the same memory interface as the systolic array (``a_*`` in, ``c_*`` out),
    so the top-level scheduler reuses the load→run→drain protocol."""
    from ..gir import width_of, ceil_log2
    from ..luts import pwl_exp_table, geo_recip_table
    t = mod.tensor_map()[node.inputs[0]]
    shape = list(t.shape)
    L = shape[-1]
    R = 1
    for d in shape[:-1]:
        R *= d
    W = width_of(t.dtype)
    F = t.dtype.frac
    S = R * L
    AW = ceil_log2(S)
    RW = ceil_log2(R)
    LW = ceil_log2(L)
    SW = W + ceil_log2(L)
    exp_tab = pwl_exp_table(t.dtype)
    recip_tab = geo_recip_table(F)
    causal = bool(node.attr("causal", False))
    lo = -(1 << (W - 1))
    xr = "x_eff" if causal else f"a_mem[r*{L}+j]"

    L_out: List[str] = []
    a = L_out.append
    a(f"// Auto-generated: memory-based softmax for '{node.name}'")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire a_we, input wire [{AW - 1}:0] a_addr, input wire signed [{W - 1}:0] a_din,")
    a(f"    input  wire [{AW - 1}:0] c_addr, output wire signed [{W - 1}:0] c_dout,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W - 1}:0] a_mem [0:{S - 1}];")
    a(f"    reg signed [{W - 1}:0] c_mem [0:{S - 1}];")
    a(f"    always @(posedge clk) if (a_we) a_mem[a_addr] <= a_din;")
    _emit_pwl(a, "exp", exp_tab, W_in=W + 1)   # wider input so x_eff - m can't overflow
    _emit_geo_pwl(a, "recip", recip_tab)
    a(f"    reg [2:0] fsm;")
    a(f"    reg [{RW - 1}:0] r;")
    a(f"    reg [{LW - 1}:0] j;")
    a(f"    reg signed [{W - 1}:0] m;")
    a(f"    reg signed [{SW - 1}:0] s_sum;")
    if causal:
        a(f"    wire signed [{W}:0] x_eff = (j > (r % {L})) ? {lo} : a_mem[r*{L}+j];")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            fsm <= 0; r <= 0; j <= 0; m <= {lo}; s_sum <= 0; done <= 1'b0;")
    a(f"        end else begin")
    a(f"            case (fsm)")
    a(f"                0: begin")
    a(f"                    done <= 1'b0;")
    a(f"                    if (start) begin fsm <= 1; r <= 0; j <= 0; m <= {lo}; s_sum <= 0; end")
    a(f"                end")
    a(f"                1: begin  // per-row max")
    a(f"                    m <= ({xr} > m) ? {xr} : m;")
    a(f"                    if (j == {L - 1}) begin j <= 0; fsm <= 2; end else j <= j + 1;")
    a(f"                end")
    a(f"                2: begin  // per-row sum of exp")
    a(f"                    s_sum <= s_sum + pwl_exp({xr} - m);")
    a(f"                    if (j == {L - 1}) begin j <= 0; fsm <= 3; end else j <= j + 1;")
    a(f"                end")
    a(f"                3: begin  // normalize")
    a(f"                    c_mem[r*{L}+j] <= (pwl_exp({xr} - m) * pwl_recip(s_sum)) >>> {F};")
    a(f"                    if (j == {L - 1}) begin")
    a(f"                        j <= 0; m <= {lo}; s_sum <= 0;")
    a(f"                        if (r == {R - 1}) begin fsm <= 4; done <= 1'b1; end")
    a(f"                        else begin r <= r + 1; fsm <= 1; end")
    a(f"                    end else j <= j + 1;")
    a(f"                end")
    a(f"                4: begin done <= 1'b0; fsm <= 0; end")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"    assign c_dout = c_mem[c_addr];")
    a(f"endmodule")
    return "\n".join(L_out) + "\n"


def _emit_norm(mod: Any, node: Any, key: str) -> str:
    """Memory-based LayerNorm / RMSNorm (reduction over the last dim, then normalize)."""
    from ..gir import width_of, ceil_log2
    from ..luts import geo_rsqrt_table
    t = mod.tensor_map()[node.inputs[0]]
    shape = list(t.shape)
    L = shape[-1]
    T = 1
    for d in shape[:-1]:
        T *= d
    S = T * L
    W = width_of(t.dtype)
    F = t.dtype.frac
    eps_int = int(round(node.attr("eps", 1e-5) * (1 << (2 * F))))
    is_rms = node.op == "rmsnorm"
    AW = ceil_log2(S)
    TW = ceil_log2(T)
    LW = ceil_log2(L + 1)   # k counter runs 0..L (L accumulate + 1 finalize)
    RW = 2 * W + ceil_log2(L) + 1   # accumulator (variance sums W-bit squared terms)
    rsqrt_tab = geo_rsqrt_table(F)

    L_out: List[str] = []
    a = L_out.append
    a(f"// Auto-generated: memory-based {node.op} for '{node.name}'")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire a_we, input wire [{AW - 1}:0] a_addr, input wire signed [{W - 1}:0] a_din,")
    a(f"    input  wire [{AW - 1}:0] c_addr, output wire signed [{W - 1}:0] c_dout,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W - 1}:0] a_mem [0:{S - 1}];")
    a(f"    reg signed [{W - 1}:0] c_mem [0:{S - 1}];")
    a(f"    reg signed [{W - 1}:0] red [0:{T - 1}];")       # mean (ln) / ms (rms) per token
    a(f"    reg signed [{2 * W - 1}:0] red2 [0:{T - 1}];")  # variance per token (ln only), F=2*frac
    a(f"    always @(posedge clk) if (a_we) a_mem[a_addr] <= a_din;")
    _emit_geo_pwl(a, "rsqrt", rsqrt_tab)
    a(f"    reg [2:0] fsm;")
    a(f"    reg [{TW - 1}:0] tk;")
    a(f"    reg [{LW - 1}:0] k;")
    a(f"    reg signed [{RW - 1}:0] acc;")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            fsm <= 0; tk <= 0; k <= 0; acc <= 0; done <= 1'b0;")
    a(f"        end else begin")
    a(f"            case (fsm)")
    a(f"                0: begin")
    a(f"                    done <= 1'b0;")
    a(f"                    if (start) begin fsm <= 1; tk <= 0; k <= 0; acc <= 0; end")
    a(f"                end")
    a(f"                1: begin  // reduce mean (ln) / mean-of-squares (rms) per token")
    a(f"                    if (k < {L}) begin")
    if is_rms:
        a(f"                        acc <= acc + (a_mem[tk*{L}+k] * a_mem[tk*{L}+k]);")
    else:
        a(f"                        acc <= acc + a_mem[tk*{L}+k];")
    a(f"                        k <= k + 1;")
    a(f"                    end else begin  // finalize: red[tk] = acc / L")
    a(f"                        red[tk] <= acc / {L}; k <= 0; acc <= 0;")
    a(f"                        if (tk == {T - 1}) begin tk <= 0; fsm <= {3 if is_rms else 2}; end")
    a(f"                        else tk <= tk + 1;")
    a(f"                    end")
    a(f"                end")
    if not is_rms:
        a(f"                2: begin  // reduce variance per token")
        a(f"                    if (k < {L}) begin")
        a(f"                        acc <= acc + ((a_mem[tk*{L}+k] - red[tk]) * (a_mem[tk*{L}+k] - red[tk]));")
        a(f"                        k <= k + 1;")
        a(f"                    end else begin  // finalize: red2[tk] = acc / L")
        a(f"                        red2[tk] <= acc / {L}; k <= 0; acc <= 0;")
        a(f"                        if (tk == {T - 1}) begin tk <= 0; fsm <= 3; end")
        a(f"                        else tk <= tk + 1;")
        a(f"                    end")
        a(f"                end")
    a(f"                3: begin  // normalize")
    lo_n = -(1 << (W - 1))
    hi_n = (1 << (W - 1)) - 1
    if is_rms:
        expr = f"(a_mem[tk*{L}+k] * pwl_rsqrt(red[tk] + {eps_int})) >>> {F}"
    else:
        expr = f"((a_mem[tk*{L}+k] - red[tk]) * pwl_rsqrt(red2[tk] + {eps_int})) >>> {F}"
    a(f"                    c_mem[tk*{L}+k] <= ({expr} < {lo_n}) ? {lo_n} : (({expr} > {hi_n}) ? {hi_n} : {expr});")
    a(f"                    if (k == {L - 1}) begin k <= 0;")
    a(f"                        if (tk == {T - 1}) begin fsm <= 4; done <= 1'b1; end")
    a(f"                        else tk <= tk + 1;")
    a(f"                    end else k <= k + 1;")
    a(f"                end")
    a(f"                4: begin done <= 1'b0; fsm <= 0; end")
    a(f"            endcase")
    a(f"        end")
    a(f"    end")
    a(f"    assign c_dout = c_mem[c_addr];")
    a(f"endmodule")
    return "\n".join(L_out) + "\n"


# Generic ISIR ops that InterScope's ``--compile --backend direct`` path now emits.
# The ``signed<bits<N>>`` type from ``backends/isir`` is stripped to ``bits<N>``
# before the call and re-added as the ``signed`` keyword (+ the truncation mask is
# dropped) afterwards, so the fixed-point datapath stays bit-exact with the signed
# ``emit_verilog`` without modifying InterScope itself.  ``concat``/``gather`` are
# excluded: their ISIR spec (``_generic_op_spec``) has no compute rule (FSM only).
_INTERSCOPE_DIRECT_OPS = {"add", "sub", "slice", "reshape", "transpose", "expand"}




def _emit_rotary(node: Any, key: str) -> str:
    """RoPE datapath: baked cos/sin LUT (per position x pair, bit-exact with
    ``ref._rotary_fixed``) + a load/rotate FSM mirroring the ISIR spec."""
    import numpy as np

    from ..luts import rope_tables
    from ..gir import width_of, ceil_log2

    shape = list(node.shape)
    H = shape[-1]
    R = 1
    for d in shape[:-1]:
        R *= d
    W = width_of(node.dtype)
    F = node.dtype.frac
    half = H // 2
    base = float(node.attr("base"))
    max_seq = int(node.attr("max_seq"))
    PW = max(1, ceil_log2(max_seq))
    cos_t, sin_t = rope_tables(max_seq, half, F, base)
    lo, hi = -(1 << (W - 1)), (1 << (W - 1)) - 1
    cos_flat = [int(np.clip(v, lo, hi) & ((1 << W) - 1)) for v in cos_t.flatten()]
    sin_flat = [int(np.clip(v, lo, hi) & ((1 << W) - 1)) for v in sin_t.flatten()]
    NP = max_seq * half

    L: List[str] = []
    a = L.append
    a(f"// Auto-generated: RoPE rotation for '{node.name}' (base={base}, LUT {max_seq}x{half})")
    a(f"module {key} (")
    a(f"    input  wire clk, rst_n, start,")
    a(f"    input  wire signed [{W - 1}:0] a,")
    a(f"    input  wire [{PW - 1}:0] pos,")
    a(f"    output reg  signed [{W - 1}:0] y,")
    a(f"    output reg  done")
    a(f");")
    a(f"    reg signed [{W - 1}:0] cos_t [0:{NP - 1}];")
    a(f"    reg signed [{W - 1}:0] sin_t [0:{NP - 1}];")
    a(f"    integer ri;")
    a(f"    initial begin")
    for i, v in enumerate(cos_flat):
        a(f"        cos_t[{i}] = {int(v) if v < (1 << (W - 1)) else int(v) - (1 << W)};")
    for i, v in enumerate(sin_flat):
        a(f"        sin_t[{i}] = {int(v) if v < (1 << (W - 1)) else int(v) - (1 << W)};")
    a(f"    end")
    a(f"    reg [2:0] fsm;")
    a(f"    reg [{max(1, ceil_log2(R)) - 1}:0] r;")
    a(f"    reg [{max(1, ceil_log2(half + 1)) - 1}:0] i;")
    a(f"    reg signed [{W - 1}:0] x0, x1, c, s;")
    a(f"    function signed [{W - 1}:0] clip_val;")
    a(f"        input signed [{2 * W + 1 - 1}:0] v;")
    a(f"        begin clip_val = (v > {hi}) ? {hi} : ((v < {lo}) ? {lo} : v); end")
    a(f"    endfunction")
    a(f"    always @(posedge clk or negedge rst_n) begin")
    a(f"        if (!rst_n) begin")
    a(f"            fsm <= 0; r <= 0; i <= 0; done <= 1'b0; y <= 0;")
    a(f"            x0 <= 0; x1 <= 0; c <= 0; s <= 0;")
    a(f"        end else begin")
    a(f"            if ((fsm == 0) && start) begin fsm <= 1; r <= 0; i <= 0; done <= 0; end")
    a(f"            if (fsm == 1) begin x0 <= a; fsm <= 2; end")
    a(f"            if (fsm == 2) begin")
    a(f"                x1 <= a;")
    a(f"                c <= cos_t[pos * {half} + i];")
    a(f"                s <= sin_t[pos * {half} + i];")
    a(f"                fsm <= 3;")
    a(f"            end")
    a(f"            if (fsm == 3) begin")
    a(f"                y <= clip_val((x0 * c - x1 * s) >>> {F});")
    a(f"                fsm <= 4;")
    a(f"            end")
    a(f"            if (fsm == 4) begin")
    a(f"                y <= clip_val((x1 * c + x0 * s) >>> {F});")
    a(f"                i <= (i == {half - 1}) ? 0 : (i + 1);")
    a(f"                if (i == {half - 1}) begin")
    a(f"                    if (r == {R - 1}) begin fsm <= 5; done <= 1; end")
    a(f"                    else begin r <= r + 1; fsm <= 1; end")
    a(f"                end else begin")
    a(f"                    fsm <= 1;")
    a(f"                end")
    a(f"            end")
    a(f"            if (fsm == 5) begin done <= 0; fsm <= 0; end")
    a(f"        end")
    a(f"    end")
    a(f"")
    a(f"endmodule")
    return "\n".join(L) + "\n"


def _signed_names_and_strip(doc: dict) -> Dict[str, int]:
    """Collect the signed io/state names (name → width) and strip the
    GateCraft-only ``signed<bits<N>>`` type to ``bits<N>``, which InterScope's
    ``direct`` path understands.  GateCraft re-adds the ``signed`` keyword to the
    emitted declarations afterwards, so the fixed-point datapath stays bit-exact
    without modifying InterScope."""
    signed: Dict[str, int] = {}
    for io in doc["module"].get("inputs", []) + doc["module"].get("outputs", []):
        t = io.get("type")
        if isinstance(t, str) and t.startswith("signed<bits<"):
            w = int(t[12:-2])
            signed[io["name"]] = w
            io["type"] = f"bits<{w}>"
    for s in doc["module"].get("state", []):
        t = s.get("type")
        if isinstance(t, str) and t.startswith("signed<bits<"):
            w = int(t[12:-2])
            signed[s["name"]] = w
            s["type"] = f"bits<{w}>"
    return signed


def _add_signed_keyword(v: str, signed: Dict[str, int]) -> str:
    """Re-add the ``signed`` keyword to the declarations of the signed names, and
    drop the wrapping ``& w'd…`` truncation mask so the assignment to the (wider)
    signed target sign-extends instead of zero-extending (which Verilator and
    iverilog would otherwise size differently)."""
    import re
    for name, w in signed.items():
        v = re.sub(rf"(input\s+logic|output\s+logic)(\s+\[{w - 1}:0\]\s+{re.escape(name)}\b)",
                   r"\1 signed\2", v)
        v = re.sub(rf"(^|\n)(\s*logic)(\s+\[{w - 1}:0\]\s+{re.escape(name)}\b)",
                   r"\1\2 signed\3", v, flags=re.M)
        v = re.sub(rf"(^|\n)(\s*logic)(\s+\[{w - 1}:0\]\s+next_{re.escape(name)}\b)",
                   r"\1\2 signed\3", v, flags=re.M)
    v = re.sub(r"\s*&\s*\d+'d\d+", "", v)
    return v


def _emit_via_interscope(doc: dict, key: str) -> str:
    """Emit one module via InterScope's ``--compile --backend direct`` path.

    InterScope is kept pristine: the GateCraft-only ``signed<bits<N>>`` type is
    stripped to ``bits<N>`` before the call and re-added as the ``signed`` keyword
    on the emitted declarations afterwards."""
    import copy
    import json
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent.parent.parent
    inter = repo / "third_party" / "interscope"
    py = repo / ".venv" / "bin" / "python"
    doc = copy.deepcopy(doc)
    signed = _signed_names_and_strip(doc)
    d = tempfile.mkdtemp()
    isir_path = os.path.join(d, f"{key}.isir")
    with open(isir_path, "w") as fh:
        fh.write(json.dumps(doc, indent=2))
    out_dir = os.path.join(d, "out")
    r = subprocess.run([str(py), "-m", "isir.cli.compile", isir_path, "--backend", "direct", "--out-dir", out_dir],
                       cwd=str(inter), env={**os.environ, "PYTHONPATH": str(inter / "src")},
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"interscope direct compile failed for '{key}': {r.stderr[-600:]}")
    import glob as _glob
    vs = _glob.glob(os.path.join(out_dir, "**", "*.v"), recursive=True)
    if not vs:
        raise RuntimeError(f"interscope direct compile produced no Verilog for '{key}'")
    return _add_signed_keyword(open(vs[0]).read(), signed)


def emit_verilog_from_gir(model: Any, auto_systolic: bool = False,
                          max_pes: int = None,
                          params: Optional[Dict[str, Any]] = None,
                          rom_files: Optional[Dict[str, str]] = None,
                          stream_weights=None,
                          burst: int = 1) -> Dict[str, str]:
    """Lower a whole GIR model to Verilog via ISIR (no Kōika/cuttlec).

    Returns ``{op_name: verilog}`` — one module per GIR node, keyed ``op_name``.
    When ``auto_systolic`` is true, every matmul without an explicit ``systolic``
    target gets a grid chosen by :func:`gatecraft.gir.auto_systolic` (capped at
    ``max_pes`` PEs).  ``params`` (the quantized weights) supplies the baked ROM
    tables for ``embedding`` nodes and constant-weight matmuls.  When ``rom_files``
    is a dict, the ROM contents are returned as ``{filename: hex_text}`` (for
    ``$readmemh``) instead of being inlined as ``initial`` blocks.

    ``stream_weights`` selects constant-weight matmuls whose weight is streamed
    from DRAM (double-buffered) instead of being baked on-chip: pass ``True``
    for all of them, or a set of node names (e.g. ``{"logits", ...}``).
    ``burst`` streams ``burst`` consecutive weight entries per cycle (must divide
    ``K*C``)."""
    import json
    from . import isir as isir_backend
    from ..gir import systolic_plan, auto_systolic as auto_systolic_grid
    from ..settings import settings

    if max_pes is None:
        max_pes = settings.max_pes

    def _stream_this(node):
        if not stream_weights:
            return False
        if stream_weights is True:
            return (params or {}).get(node.inputs[1]) is not None
        return node.name in stream_weights

    out: Dict[str, str] = {}
    specs = isir_backend.emit_isir(model)
    for mod in model.modules:
        tm = mod.tensor_map()
        for node in mod.nodes:
            orig_key = f"{node.op}_{node.name}"
            spec_key = isir_backend._safe_module_name(node.op, node.name)
            key = _sanitize(orig_key)
            doc = json.loads(specs[spec_key])
            if node.op == "matmul":
                if node.attr("systolic") is None and auto_systolic:
                    M, N = node.shape[-2], node.shape[-1]
                    K = int(node.attr("k", 1))
                    node.attrs["systolic"] = auto_systolic_grid(M, K, N, max_pes)
                if node.attr("systolic") is not None:
                    plan = systolic_plan(node)
                    if _stream_this(node):
                        out[key] = _emit_systolic_stream_db(mod, node, plan,
                                                            params=params, rom_files=rom_files,
                                                            burst=burst)
                    elif plan.dataflow == "weight_stationary":
                        out[key] = _emit_systolic_ws(mod, node, plan)
                    else:
                        out[key] = _emit_systolic(mod, node, plan,
                                                  params=params, rom_files=rom_files)
                    continue
            if node.op == "embedding":
                table = (params or {}).get(node.inputs[1]) if len(node.inputs) > 1 else None
                if table is None:
                    raise ValueError(f"embedding '{node.name}' needs table '{node.inputs[1]}' in params")
                ids_shape = tm[node.inputs[0]].shape
                if _stream_this(node):
                    out[key] = _emit_embedding_stream(node, table, ids_shape, key, rom_files)
                else:
                    out[key] = _emit_embedding(node, table, ids_shape, key, rom_files)
                continue
            if node.op == "softmax":
                out[key] = _emit_softmax(mod, node, key)
                continue
            if node.op == "kv_write":
                seq = int(node.attr("seq")); heads = int(node.attr("heads")); head_dim = int(node.attr("head_dim"))
                out[key] = _emit_kv_write(key, seq, heads, head_dim, node.dtype.width)
                continue
            if node.op == "kv_attention":
                seq = int(node.attr("seq")); heads = int(node.attr("heads")); head_dim = int(node.attr("head_dim"))
                out[key] = _emit_kv_attention(key, seq, heads, head_dim,
                                              node.dtype.width, node.dtype.frac,
                                              node.attr("scale_int"))
                continue
            if node.op == "argmax":
                xf = tm[node.inputs[0]].dtype if tm.get(node.inputs[0]) else node.dtype
                shp = tm[node.inputs[0]].shape
                V = shp[-1]; R = 1
                for d in shp[:-1]:
                    R *= d
                out[key] = _emit_argmax(key, V, R, xf.width)
                continue
            if node.op in ("layernorm", "rmsnorm"):
                out[key] = _emit_norm(mod, node, key)
                continue
            if node.op == "rotary":
                out[key] = _emit_rotary(node, key)
                continue
            tables = blackbox_tables_for(mod, node)
            doc["module"]["name"] = key
            if not tables and node.op in _INTERSCOPE_DIRECT_OPS:
                out[key] = _emit_via_interscope(doc, key)
            else:
                out[key] = emit_verilog(doc, tables)
    return out
