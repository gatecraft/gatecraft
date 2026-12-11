# src/gatecraft/backends/top.py
#
# Top-level integration: wire per-op modules into one connected datapath.

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def _prod(shape: List[int]) -> int:
    p = 1
    for d in shape:
        p *= d
    return p


def _clog2(n: int) -> int:
    return max(1, (n - 1).bit_length())


def _parse_ports(src: str) -> List[Tuple[str, str, int]]:
    end = src.index(");")
    start = src.rindex("(", 0, end)  # port list (skips any #(parameter ...) block)
    body = src[start + 1: end]
    out = []
    cur_dir = "in"
    for part in body.split(","):
        part = part.strip()
        if not part:
            continue
        if "input" in part:
            cur_dir = "in"
        elif "output" in part or "inout" in part:
            cur_dir = "out"
        tokens = part.split()
        name = tokens[-1]
        if name.startswith("[") and len(tokens) >= 2:
            name = tokens[-2]  # memory-array port: "output reg [w:0] name [0:R-1]"
        w = -1
        if "[" in part:
            w = int(part[part.index("[") + 1: part.index(":")]) + 1
        out.append((name, cur_dir, w))
    return out


def _index_map(op: str, attrs: Dict[str, Any], in_shape: List[int], out_shape: List[int]) -> List[int]:
    """Input flattened index for each output element of a shape op (numpy-probe)."""
    import numpy as np
    probe = np.arange(_prod(in_shape)).reshape(in_shape)
    if op == "reshape":
        out = probe.reshape(out_shape)
    elif op == "transpose":
        out = np.transpose(probe, attrs["perm"])
    elif op == "slice":
        sl = [slice(None)] * len(in_shape)
        for ax, s, e in zip(attrs["axes"], attrs["starts"], attrs["ends"]):
            if ax < 0:
                ax += len(in_shape)
            sl[ax] = slice(s, e)
        out = probe[tuple(sl)]
    elif op == "expand":
        out = np.broadcast_to(probe, out_shape)
    else:
        raise NotImplementedError(f"index map for op '{op}'")
    return out.reshape(-1).astype(np.int64).tolist()


def emit_top(model: Any, params: Optional[Dict[str, Any]] = None,
             auto_systolic: bool = True, max_pes: int = None,
             rom_files: Optional[Dict[str, str]] = None,
             stream_weights=None, burst: int = 1) -> str:
    from ..gir import width_of, systolic_plan, is_signed
    from ..backends import rtl_backend
    from ..backends.rtl_backend import _sanitize, baked_tensors
    from ..settings import settings

    if max_pes is None:
        max_pes = settings.max_pes

    mod = model.modules[0]
    tm = mod.tensor_map()

    tensors: Dict[str, Tuple[List[int], int]] = {}
    signed: Dict[str, bool] = {}
    for t in mod.inputs:
        tensors[t.name] = (list(t.shape), width_of(t.dtype))
        signed[t.name] = is_signed(t.dtype)
    for n in mod.nodes:
        for i in n.inputs:
            if i not in tensors:
                ti = tm.get(i)
                tensors[i] = (list(ti.shape) if ti else [1], width_of(ti.dtype) if ti else 8)
                signed[i] = is_signed(ti.dtype) if ti else True
        tensors[n.name] = (list(n.shape), width_of(n.dtype))
        signed[n.name] = is_signed(n.dtype)
    for mem in getattr(mod, "memories", []):
        tensors[mem.name] = ([mem.depth], width_of(mem.dtype))  # override the placeholder shape
        signed[mem.name] = is_signed(mem.dtype)
    sname = {k: _sanitize(k) for k in tensors}

    rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=auto_systolic,
                                            max_pes=max_pes, params=params,
                                            rom_files=rom_files,
                                            stream_weights=stream_weights,
                                            burst=burst)
    nodes = list(mod.nodes)
    N = len(nodes)
    out_names = {t.name for t in mod.outputs} if getattr(mod, "outputs", None) else set()

    L: List[str] = []
    a = L.append
    max_out_size = max((_prod(tensors[on][0]) for on in out_names), default=1)
    out_idx_w = _clog2(max_out_size)
    a("// Auto-generated top-level (gatecraft/backends/top.py)")
    a("module top (")
    a("    input  wire clk, rst_n, start,")
    a("    output reg  done,")
    a("    output reg  out_valid,")
    a(f"    output reg  [{out_idx_w - 1}:0] out_idx")
    a(");")
    a("")
    baked = baked_tensors(model, params)
    for name, (shape, w) in tensors.items():
        if name in out_names or name in baked:
            continue  # streamed out or baked as a ROM, no full memory
        sign = "signed " if signed.get(name, True) else ""
        a(f"    reg {sign}[{w - 1}:0] mem_{sname[name]} [0:{_prod(shape) - 1}];")
    for oname in sorted(out_names):
        w = tensors[oname][1]
        sz = _prod(tensors[oname][0])
        producer = next((n for n in mod.nodes if n.name == oname), None)
        is_stream_out = False
        is_mem_out = False
        if producer is not None:
            ports = _parse_ports(rtl[_sanitize(f"{producer.op}_{producer.name}")])
            is_stream_out = any(p[0] == "c_valid" for p in ports)
            is_mem_out = any(p[0].startswith("a_") or p[0] == "q_we" for p in ports)
        is_argmax = producer is not None and producer.op == "argmax"
        sign = "" if is_argmax else "signed "
        if is_stream_out or (not is_mem_out) or sz <= 1:
            a(f"    reg {sign}[{w - 1}:0] out_{sname[oname]};")
        else:
            a(f"    reg {sign}[{w - 1}:0] out_{sname[oname]} [0:{sz - 1}];")
    a("")

    meta = []
    max_tensor_size = max((_prod(shape) for shape, _ in tensors.values()), default=1)
    sys_w = _clog2(max_tensor_size + 1)
    for idx, n in enumerate(nodes):
        key = _sanitize(f"{n.op}_{n.name}")
        sn = _sanitize(n.name)
        ports = _parse_ports(rtl[key])
        in_p = [p for p in ports if p[1] == "in" and p[0] not in ("clk", "rst_n", "start")]
        out_p = [p for p in ports if p[1] == "out" and p[0] != "done"]
        has_b = any(p[0].startswith("b_") or (p[0] == "kv_we" and p[1] == "in") for p in ports)
        is_mem = any(p[0].startswith("a_") or p[0] == "q_we" for p in ports)  # memory-based
        is_sys = has_b
        stream = any(p[0] == "c_valid" for p in ports)  # streaming-output matmul
        is_stream_b = any(p[0] == "b_load" for p in ports)  # streamed (DRAM) weight
        is_emb_stream = any(p[0].startswith("emb_") for p in ports)  # streamed (DRAM) embedding
        is_kv_attn = any(p[0] == "q_we" for p in ports)  # cached attention (q_we/kv_we + c_addr)
        is_kv_write = any(p[0] == "kv_we" and p[1] == "out" for p in ports)  # cache write (kv_we output)
        is_final = n.name in out_names

        in_wires, out_wire, valid_wire, idx_wire = [], None, None, None
        b_load_wire = b_buf_wire = None
        for i, (pn, _, pw) in enumerate(in_p):
            w = pw if pw > 0 else 1  # use the actual port width
            in_wires.append(f"w_{sn}_in{i}")
            # streamed-weight b_* ports are driven by the DMA (a reg), others by assign (a wire)
            kind = "reg" if (is_stream_b and pn.startswith("b_")) else "wire"
            sign = "signed " if "din" in pn or "dram" in pn else ""
            a(f"    {kind} {sign}[{w - 1}:0] {in_wires[-1]};")
        data_ports = [p for p in out_p if p[0] not in ("c_valid", "c_out_idx", "b_load", "b_buf", "kv_we", "kv_addr", "kv_din")]
        if data_ports:
            out_wire = f"w_{sn}_out"
            if any(p[0] == "c_idx" for p in out_p) and _prod(n.shape) > 1:
                a(f"    wire [{width_of(n.dtype) - 1}:0] {out_wire} [0:{_prod(n.shape) - 1}];")
            else:
                a(f"    wire signed [{width_of(n.dtype) - 1}:0] {out_wire};")
        kv_wires = {}
        if is_kv_write:
            for pn, _, pw in out_p:
                if pn in ("kv_we", "kv_addr", "kv_din"):
                    kv_wires[pn] = f"w_{sn}_{pn}"
                    if pw <= 0:
                        a(f"    wire {kv_wires[pn]};")
                    else:
                        sign = "signed " if pn == "kv_din" else ""
                        a(f"    wire {sign}[{pw - 1}:0] {kv_wires[pn]};")
        if stream:
            valid_wire = f"v_{sn}"
            a(f"    wire {valid_wire};")
            idx_wire = f"c_{sn}"
            a(f"    wire [{sys_w - 1}:0] {idx_wire};")
        if is_stream_b:
            b_load_wire = f"bl_{sn}"
            a(f"    wire {b_load_wire};")
            b_buf_wire = f"bb_{sn}"
            a(f"    wire {b_buf_wire};")

        conns = {}
        for pn, _, _ in ports:
            if pn in ("clk", "rst_n"):
                conns[pn] = pn
            elif pn == "start":
                conns[pn] = f"start_{sn}"
            elif pn == "done":
                conns[pn] = f"done_{sn}"
        for i, (pn, _, _) in enumerate(in_p):
            conns[pn] = in_wires[i]
        for pn, _, _ in out_p:
            if pn == "c_valid":
                conns[pn] = valid_wire
            elif pn == "c_out_idx":
                conns[pn] = idx_wire
            elif pn in ("b_load", "b_buf"):
                conns[pn] = b_buf_wire if pn == "b_buf" else b_load_wire
            elif pn in kv_wires:
                conns[pn] = kv_wires[pn]
            else:
                conns[pn] = out_wire
        a(f"    wire start_{sn};")
        a(f"    wire done_{sn};")
        a(f"    {key} u_{sn} (" + ", ".join(f".{p}({conns[p]})" for p, _, _ in ports) + ");")
        if is_kv_write:
            cache_name = n.inputs[2]
            a(f"    always @(posedge clk) if ({kv_wires['kv_we']}) mem_{sname[cache_name]}[{kv_wires['kv_addr']}] <= {kv_wires['kv_din']};")

        # DRAM model + DMA for streamed-weight matmuls
        if is_stream_b:
            b_arr = (params or {}).get(n.inputs[1])
            b_shape = tensors[n.inputs[1]][0]
            K = b_shape[-2]; Nn = b_shape[-1]
            plan = systolic_plan(n)
            C = plan.cols
            tile = K * C
            n_tiles = (Nn + C - 1) // C
            B_W = width_of(tm.get(n.inputs[1]).dtype) if tm.get(n.inputs[1]) else tensors[n.inputs[1]][1]
            BUR = burst if (tile % burst == 0) else 1
            tile_b = tile // BUR
            nt_w = max(1, _clog2(n_tiles))
            bc_w = max(1, _clog2(tile_b + 1))
            a(f"    // DRAM model + DMA for streamed weight '{n.name}' (burst={BUR})")
            a(f"    reg signed [{B_W - 1}:0] dram_{sn} [0:{K * Nn - 1}];")
            a(f"    initial $readmemh(\"b_{key}.hex\", dram_{sn});")
            a(f"    reg [{nt_w - 1}:0] dma_nt_{sn} = 0; reg [{bc_w - 1}:0] dma_e_{sn} = 0;")
            a(f"    always @(posedge clk) begin")
            a(f"        if ({b_load_wire}) begin")
            a(f"            {in_wires[3]} <= 1'b1; {in_wires[4]} <= dma_e_{sn};")
            if BUR == 1:
                a(f"            {in_wires[5]} <= dram_{sn}[(dma_e_{sn} / {C}) * {Nn} + dma_nt_{sn} * {C} + (dma_e_{sn} % {C})];")
            else:
                concat = ", ".join(
                    f"dram_{sn}[((dma_e_{sn}*{BUR} + {b}) / {C}) * {Nn} + dma_nt_{sn} * {C} + ((dma_e_{sn}*{BUR} + {b}) % {C})]"
                    for b in range(BUR - 1, -1, -1))
                a(f"            {in_wires[5]} <= {{{concat}}};")
            a(f"            if (dma_e_{sn} == {tile_b - 1}) begin dma_e_{sn} <= 0; dma_nt_{sn} <= dma_nt_{sn} + 1; end")
            a(f"            else dma_e_{sn} <= dma_e_{sn} + 1;")
            a(f"        end else {in_wires[3]} <= 1'b0;")
            a(f"    end")

        # DRAM model for streamed embeddings (the row-addressed DMA is driven in the
        # operand-driving section, after the scheduler state is declared)
        if is_emb_stream:
            table = (params or {}).get(n.inputs[1])
            vocab = int(n.attr("vocab")); hidden = int(n.attr("hidden"))
            W = width_of(n.dtype)
            a(f"    // DRAM model for streamed embedding '{n.name}'")
            a(f"    reg signed [{W - 1}:0] dram_{sn} [0:{vocab * hidden - 1}];")
            a(f"    initial $readmemh(\"emb_{key}.hex\", dram_{sn});")

        meta.append({"name": n.name, "inputs": n.inputs, "systolic": is_sys, "mem": is_mem,
                     "has_b": has_b, "stream": stream, "stream_b": is_stream_b, "emb_stream": is_emb_stream,
                     "kv_attn": is_kv_attn, "kv_write": is_kv_write,
                     "c_idx_out": any(p[0] == "c_idx" for p in out_p),
                     "emb_hidden": int(n.attr("hidden", 1)),
                     "final": is_final,
                     "in_wires": in_wires, "out_wire": out_wire, "valid_wire": valid_wire,
                     "idx_wire": idx_wire, "size": _prod(n.shape)})
    a("")

    node_w = _clog2(N + 1)
    max_size = max((m["size"] for m in meta), default=1)
    sa_max = max((_prod(tensors[m["inputs"][0]][0]) for m in meta if m["mem"] and len(m["inputs"]) >= 1), default=1)
    sb_max = max((_prod(tensors[m["inputs"][1]][0]) for m in meta if m["has_b"] and len(m["inputs"]) >= 2), default=1)
    elem_w = _clog2(max_size + 1)
    size_w = max(max_size, sa_max, sb_max).bit_length()  # bits to hold a size *value*

    # scheduler state (declared before the assign blocks that reference it)
    a(f"    reg [{node_w - 1}:0] node;")
    a(f"    reg [{elem_w - 1}:0] elem;")
    a(f"    reg [{sys_w - 1}:0] sys_i;")
    a(f"    reg [3:0] phase;  // 0 idle 1 s_start 2 s_run 3 s_drain 4 decide 5 lda 6 ldb 7 run 8 waitd 9 drain")
    a("")

    # shape-op index tables (input index per output element)
    for n in nodes:
        if n.op not in ("reshape", "transpose", "slice", "expand"):
            continue
        ip = n.inputs[0]
        in_sz = _prod(tensors[ip][0])
        idx = _index_map(n.op, dict(n.attrs), list(tensors[ip][0]), list(n.shape))
        sn = sname[n.name]
        a(f"    reg [{_clog2(in_sz)}:0] idx_{sn} [0:{_prod(n.shape) - 1}];")
        a(f"    initial begin")
        for j, v in enumerate(idx):
            a(f"        idx_{sn}[{j}] = {v};")
        a(f"    end")
    a("")

    # streaming input driving (broadcast-aware; guarded against elem==size).
    # The i-th data port maps to the i-th node input (baked weights have no port).
    for m, n in zip(meta, nodes):
        if m["mem"] or m.get("emb_stream"):
            continue
        for i, wire in enumerate(m["in_wires"]):
            ip = n.inputs[i]
            isz = _prod(tensors[ip][0])
            if n.op == "embedding":
                # ids is the token index for output element elem: token = elem // hidden
                hidden = int(n.attr("hidden", 1))
                a(f"    assign {wire} = mem_{sname[ip]}[elem / {hidden}];")
            elif n.op in ("reshape", "transpose", "slice", "expand"):
                a(f"    assign {wire} = mem_{sname[ip]}[idx_{sname[n.name]}[elem]];")
            else:
                a(f"    assign {wire} = mem_{sname[ip]}[elem % {isz}];")
    a("")

    # memory-based operand driving (systolic: a+b in, c out; softmax/norm: a in, c out)
    for idx, m in enumerate(meta):
        if not m["mem"] or m.get("kv_attn") or m.get("kv_write"):
            continue
        ia = m["inputs"][0]
        sa = _prod(tensors[ia][0])
        a(f"    // memory op '{m['name']}'")
        a(f"    assign {m['in_wires'][0]} = (phase == 5) && (node == {idx}) && (sys_i < {sa});")   # a_we
        a(f"    assign {m['in_wires'][1]} = sys_i;")                                             # a_addr
        a(f"    assign {m['in_wires'][2]} = mem_{sname[ia]}[sys_i];")                            # a_din
        if m["has_b"] and not m.get("stream_b"):
            ib = m["inputs"][1]
            sb = _prod(tensors[ib][0])
            a(f"    assign {m['in_wires'][3]} = (phase == 6) && (node == {idx}) && (sys_i < {sb});")   # b_we
            a(f"    assign {m['in_wires'][4]} = sys_i;")                                             # b_addr
            a(f"    assign {m['in_wires'][5]} = mem_{sname[ib]}[sys_i];")                            # b_din
            if not m["stream"]:
                a(f"    assign {m['in_wires'][6]} = sys_i;")                                         # c_addr
        elif m["has_b"]:
            if not m["stream"]:
                a(f"    assign {m['in_wires'][6]} = sys_i;")                                         # c_addr
        else:
            if not m["stream"] and len(m["in_wires"]) > 3:
                a(f"    assign {m['in_wires'][3]} = sys_i;")                                         # c_addr

    # kv_attention operand driving (pos + q_we/kv_we loads + c_addr)
    for idx, m in enumerate(meta):
        if not m.get("kv_attn"):
            continue
        n = nodes[idx]
        q_name = n.inputs[0]; cache_name = n.inputs[1]
        pos_name = n.inputs[2] if len(n.inputs) > 2 else None
        q_size = _prod(tensors[q_name][0]); cache_size = _prod(tensors[cache_name][0])
        sn = sname[m["name"]]
        a(f"    // kv_attention '{m['name']}'")
        a(f"    assign {m['in_wires'][0]} = {(f'mem_{sname[pos_name]}[0]' if pos_name else '0')};")
        a(f"    assign {m['in_wires'][1]} = (phase == 5) && (node == {idx}) && (sys_i < {q_size});")
        a(f"    assign {m['in_wires'][2]} = sys_i;")
        a(f"    assign {m['in_wires'][3]} = mem_{sname[q_name]}[sys_i];")
        a(f"    assign {m['in_wires'][4]} = (phase == 6) && (node == {idx}) && (sys_i < {cache_size});")
        a(f"    assign {m['in_wires'][5]} = sys_i;")
        a(f"    assign {m['in_wires'][6]} = mem_{sname[cache_name]}[sys_i];")
        a(f"    assign {m['in_wires'][7]} = sys_i;")
    # kv_write operand driving (a_we/a_addr/a_din load k+v, pos, c_addr)
    for idx, m in enumerate(meta):
        if not m.get("kv_write"):
            continue
        n = nodes[idx]
        k_name = n.inputs[0]; v_name = n.inputs[1]
        pos_name = n.inputs[3] if len(n.inputs) > 3 else None
        k_size = _prod(tensors[k_name][0]); v_size = _prod(tensors[v_name][0])
        sn = sname[m["name"]]
        a(f"    // kv_write '{m['name']}'")
        a(f"    assign {m['in_wires'][0]} = (phase == 5) && (node == {idx}) && (sys_i < {k_size + v_size});")
        a(f"    assign {m['in_wires'][1]} = sys_i;")
        a(f"    assign {m['in_wires'][2]} = (sys_i < {k_size}) ? mem_{sname[k_name]}[sys_i] : mem_{sname[v_name]}[sys_i - {k_size}];")
        a(f"    assign {m['in_wires'][3]} = {(f'mem_{sname[pos_name]}[0]' if pos_name else '0')};")
        a(f"    assign {m['in_wires'][4]} = sys_i;")
    for idx, m in enumerate(meta):
        if not m.get("emb_stream"):
            continue
        hidden = m["emb_hidden"]
        SH = m["size"]
        sn = _sanitize(m["name"])
        ip = m["inputs"][0]  # the ids tensor (token ids for wte, position ids for wpe)
        a(f"    // row-addressed DMA for streamed embedding '{m['name']}'")
        a(f"    assign {m['in_wires'][0]} = (phase == 5) && (node == {idx}) && (sys_i < {SH});")
        a(f"    assign {m['in_wires'][1]} = sys_i;")
        a(f"    assign {m['in_wires'][2]} = dram_{sn}[mem_{sname[ip]}[sys_i / {hidden}] * {hidden} + (sys_i % {hidden})];")
    a("")

    # current node is a memory-based op (systolic matmul or softmax/norm)?
    mem_idxs = [i for i, m in enumerate(meta) if m["mem"]]
    if mem_idxs:
        a("    wire cur_mem = " + " || ".join(f"(node == {i})" for i in mem_idxs) + ";")
        has_b_idxs = [i for i, m in enumerate(meta) if m["has_b"]]
        if has_b_idxs:
            a("    wire cur_has_b = " + " || ".join(f"(node == {i})" for i in has_b_idxs) + ";")
        else:
            a("    wire cur_has_b = 1'b0;")
        stream_b_idxs = [i for i, m in enumerate(meta) if m.get("stream_b")]
        if stream_b_idxs:
            a("    wire cur_stream_b = " + " || ".join(f"(node == {i})" for i in stream_b_idxs) + ";")
        else:
            a("    wire cur_stream_b = 1'b0;")
    else:
        a("    wire cur_mem = 1'b0;")
        a("    wire cur_has_b = 1'b0;")
        a("    wire cur_stream_b = 1'b0;")
    emb_stream_idxs = [i for i, m in enumerate(meta) if m.get("emb_stream")]
    if emb_stream_idxs:
        a("    wire cur_emb_stream = " + " || ".join(f"(node == {i})" for i in emb_stream_idxs) + ";")
    else:
        a("    wire cur_emb_stream = 1'b0;")
    a("")

    # per-node start pulses (combinational, so the op sees them the same cycle)
    for idx, m in enumerate(meta):
        ph = 7 if m["mem"] else 1
        a(f"    assign start_{sname[m['name']]} = (phase == {ph}) && (node == {idx});")
    a("")

    a(f"    reg [{size_w - 1}:0] cur_size;")
    a(f"    reg [{size_w - 1}:0] cur_sa, cur_sb;")
    a("    always @(*) begin")
    a("        case (node)")
    for idx, m in enumerate(meta):
        if m.get("kv_write"):
            sa = _prod(tensors[m["inputs"][0]][0]) + _prod(tensors[m["inputs"][1]][0])
        elif m.get("emb_stream"):
            sa = m["size"]
        else:
            sa = _prod(tensors[m["inputs"][0]][0]) if len(m["inputs"]) >= 1 else 1
        a(f"            {idx}: begin cur_size = {m['size']}; "
          f"cur_sa = {sa}; "
          f"cur_sb = {_prod(tensors[m['inputs'][1]][0]) if len(m['inputs']) >= 2 else 1}; end")
    a(f"            default: begin cur_size = 1; cur_sa = 1; cur_sb = 1; end")
    a("        endcase")
    a("    end")
    a("")

    a("    always @(posedge clk or negedge rst_n) begin")
    a("        if (!rst_n) begin")
    a("            node <= 0; elem <= 0; sys_i <= 0; phase <= 0; done <= 1'b0; out_valid <= 1'b0;")
    a("        end else begin")
    a("            out_valid <= 1'b0;")
    a("            case (phase)")
    a("                0: begin  // idle")
    a("                    done <= 1'b0; out_valid <= 1'b0;")
    a("                    if (start) begin node <= 0; elem <= 0; sys_i <= 0; phase <= 4; end")
    a("                end")
    a("                1: begin  // streaming: pulse start (combinational)")
    a("                    phase <= 2;")
    a("                end")
    a("                2: begin  // streaming: drive (x=mem_in[elem]) + store delayed y")
    a("                    if (elem > 0) begin")
    for idx, m in enumerate(meta):
        if not m["mem"]:
            if m["final"]:
                a(f"                        if (node == {idx}) begin out_{sname[m['name']]} <= {m['out_wire']}; out_idx <= elem - 1; out_valid <= 1'b1; end")
            else:
                a(f"                        if (node == {idx}) mem_{sname[m['name']]}[elem - 1] <= {m['out_wire']};")
    a("                    end")
    a("                    if (elem == cur_size - 1) begin phase <= 3; end")
    a("                    else begin elem <= elem + 1; end")
    a("                end")
    a("                3: begin  // streaming: store the last element, advance node")
    for idx, m in enumerate(meta):
        if not m["mem"]:
            if m["final"]:
                a(f"                    if (node == {idx}) begin out_{sname[m['name']]} <= {m['out_wire']}; out_idx <= cur_size - 1; out_valid <= 1'b1; end")
            else:
                a(f"                    if (node == {idx}) mem_{sname[m['name']]}[cur_size - 1] <= {m['out_wire']};")
    a("                    node <= node + 1; elem <= 0; phase <= 4;")
    a("                end")
    a("                4: begin  // decide next node's type")
    a(f"                    if (node == {N}) begin done <= 1'b1; phase <= 0; end")
    a("                    else if (cur_mem || cur_emb_stream) begin sys_i <= 0; phase <= 5; end")
    a("                    else begin elem <= 0; phase <= 1; end")
    a("                end")
    a("                5: begin  // load operand a (systolic/softmax/norm) or embed rows")
    a("                    if (sys_i == cur_sa - 1) begin sys_i <= 0; phase <= (cur_emb_stream ? 1 : ((cur_has_b && !cur_stream_b) ? 6 : 7)); end")
    a("                    else sys_i <= sys_i + 1;")
    a("                end")
    a("                6: begin  // load operand b (systolic only)")
    a("                    if (sys_i == cur_sb - 1) begin sys_i <= 0; phase <= 7; end")
    a("                    else sys_i <= sys_i + 1;")
    a("                end")
    a("                7: begin  // run: pulse start (combinational)")
    a("                    phase <= 8;")
    a("                end")
    a("                8: begin  // consume stream (systolic) or wait done (softmax/norm)")
    a("                    out_valid <= 1'b0;")
    a("                    phase <= 8;")
    for idx, m in enumerate(meta):
        if not m["mem"]:
            continue
        a(f"                    if (node == {idx}) begin")
        if m["stream"]:
            a(f"                        if ({m['valid_wire']}) begin")
            if m["final"]:
                a(f"                            out_{sname[m['name']]} <= {m['out_wire']};")
                a(f"                            out_idx <= {m['idx_wire']};")
                a(f"                            out_valid <= 1'b1;")
            else:
                a(f"                            mem_{sname[m['name']]}[{m['idx_wire']}] <= {m['out_wire']};")
            a(f"                            if (sys_i == cur_size - 1) begin node <= node + 1; sys_i <= 0; phase <= 4; end")
            a(f"                            else sys_i <= sys_i + 1;")
            a(f"                        end")
        else:
            a(f"                        if (done_{sname[m['name']]}) begin sys_i <= 0; phase <= 9; end")
        a(f"                    end")
    a("                end")
    a("                9: begin  // drain result c (softmax/norm/argmax/kv_attention)")
    for idx, m in enumerate(meta):
        if m["mem"] and not m["stream"]:
            a(f"                    if (node == {idx}) begin")
            if m["final"]:
                if m["size"] == 1:
                    a(f"                        out_{sname[m['name']]} <= {m['out_wire']}; out_valid <= 1'b1;")
                elif m.get("c_idx_out"):
                    a(f"                        out_{sname[m['name']]}[sys_i] <= {m['out_wire']}[sys_i];")
                else:
                    a(f"                        out_{sname[m['name']]}[sys_i] <= {m['out_wire']};")
            else:
                a(f"                        mem_{sname[m['name']]}[sys_i] <= {m['out_wire']};")
            a(f"                        if (sys_i == cur_size - 1) begin node <= node + 1; sys_i <= 0; phase <= 4; end")
            a(f"                        else sys_i <= sys_i + 1;")
            a(f"                    end")
    a("                end")
    a("            endcase")
    a("        end")
    a("    end")
    a("")
    a("endmodule")
    return "\n".join(L) + "\n"
