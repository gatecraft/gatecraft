# tests/check_kv_cache.py
#
# KV-cache checks: kv_write RAM write reference + ISIR→RTL.
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

# Make the vendored OSS CAD Suite (iverilog/vvp/verilator/yosys) resolvable via
# PATH so standalone runs work even when the caller did not export PATH.
_OSS_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin")
if os.path.isdir(_OSS_BIN):
    os.environ["PATH"] = _OSS_BIN + os.pathsep + os.environ.get("PATH", "")

import numpy as np

from gatecraft.gir import Fixed, Tensor, Memory, Module, Model
from gatecraft import gir, ref
from gatecraft.backends import rtl_backend


def _build(heads=2, head_dim=4, seq=8):
    fmt = Fixed(8, 4, True)
    k = Tensor("k", [heads, head_dim], fmt)
    v = Tensor("v", [heads, head_dim], fmt)
    pos = Tensor("pos", [1], Fixed(3, 0, False))
    cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
    y = Tensor("Y", [heads, head_dim], fmt)
    node = gir.kv_write("Y", k, v, cache, fmt, seq, heads, head_dim, pos)
    mod = Module("kvw", inputs=[k, v, pos], outputs=[y], memories=[cache], nodes=[node])
    return Model("kvw", [mod])


def test_kv_write_reference():
    k = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int64)
    v = np.array([[10, 20, 30, 40], [50, 60, 70, 80]], dtype=np.int64)
    mem = {}
    out = ref.evaluate(_build(), {"k": k, "v": v, "pos": np.array([3])}, None, mem)
    assert np.array_equal(out["Y"], k)  # write-through
    assert np.array_equal(mem["kv_cache"][0, :, 3, :], k)
    assert np.array_equal(mem["kv_cache"][1, :, 3, :], v)
    assert int(mem["kv_cache"][0, :, 0, :].sum()) == 0  # other slots untouched


def test_kv_write_rtl_via_isir():
    """The dedicated `_emit_kv_write` emitter: cache write + write-through, bit-exact."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    heads, head_dim, seq = 2, 4, 6
    model = _build(heads=heads, head_dim=head_dim, seq=seq)
    rng = np.random.default_rng(1)
    kv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
    vv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
    p = 3
    mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
    exp_k = ref.evaluate(model, {'k': kv, 'v': vv, 'pos': np.array([p])}, None, mem)["Y"].flatten()
    exp_cache = mem['kv_cache']
    src = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None)["kv_write_Y"]
    CACHE_N = 2 * heads * seq * head_dim
    QN = heads * head_dim
    aload = "\n".join(f"    a_we = 1; a_addr = {i}; a_din = {int(v2)}; #1; @(posedge clk);" for i, v2 in enumerate(np.concatenate([kv, vv]).flatten()))
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg a_we=0; reg [3:0] a_addr; reg signed [7:0] a_din;
  wire kv_we; wire [6:0] kv_addr; wire signed [7:0] kv_din;
  reg [2:0] c_addr; wire signed [7:0] c_dout;
  kv_write_Y dut(.clk(clk),.rst_n(rst_n),.start(start),.a_we(a_we),.a_addr(a_addr),.a_din(a_din),.pos({p}),.kv_we(kv_we),.kv_addr(kv_addr),.kv_din(kv_din),.c_addr(c_addr),.c_dout(c_dout),.done(done));
  reg signed [7:0] cache [0:{CACHE_N-1}];
  integer i;
  always @(posedge clk) if (kv_we) cache[kv_addr] <= kv_din;
  always #5 clk=~clk;
  initial begin
    for (i = 0; i < {CACHE_N}; i = i + 1) cache[i] = 0;
    rst_n=0; #20; rst_n=1; @(posedge clk);
{aload}
    a_we = 0;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk); @(posedge clk);
    for (i = 0; i < {QN}; i = i + 1)
      $display("K%0d %0d", i, dut.kv_mem[i]);
    for (i = 0; i < {CACHE_N}; i = i + 1)
      $display("C%0d %0d", i, cache[i]);
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "mod.v"), "w").write(src)
        open(os.path.join(d, "tb.v"), "w").write(tb)
        r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"),
                            os.path.join(d, "mod.v"), os.path.join(d, "tb.v")],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
        o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=60)
    got_k = [int(m.group(1)) for m in re.finditer(r"K\s*-?\d+\s+(-?\d+)", o.stdout)]
    cache = np.zeros(CACHE_N, dtype=np.int64)
    for m in re.finditer(r"C\s*(\d+)\s+(-?\d+)", o.stdout):
        cache[int(m.group(1))] = int(m.group(2))
    assert got_k == exp_k.tolist(), f"write-through got {got_k} exp {exp_k.tolist()}"
    assert np.array_equal(cache, exp_cache.flatten()), f"cache write mismatch\ncache={cache.tolist()}\nexp={exp_cache.flatten().tolist()}"
    print("KV-WRITE RTL OK")


def _attention_golden(q, cache, pos, heads, head_dim, W=8, F=4, scale_int=None):
    """Direct numpy cached attention (matches ref.py's kv_attention)."""
    from gatecraft.luts import pwl_exp_table, geo_recip_table, pwl_exp_eval, geo_pwl_eval
    if scale_int is None:
        scale_int = 1 << (2 * F)
    lo = -(1 << (W - 1)); hi = (1 << (W - 1)) - 1
    exp_tab = pwl_exp_table(Fixed(W, F, True))
    recip_tab = geo_recip_table(F)
    out = np.zeros((heads, head_dim), dtype=np.int64)
    for h in range(heads):
        qh = q[h].astype(object)
        Kh = cache[0, h]; Vh = cache[1, h]
        scores = [int(max(lo, min(hi, (sum(int(qh[d]) * int(Kh[j][d]) for d in range(head_dim)) * scale_int) >> (3 * F))))
                  for j in range(pos + 1)]
        m = max(scores)
        e = [int(pwl_exp_eval(s - m, exp_tab)) for s in scores]
        S = sum(e)
        inv = int(geo_pwl_eval(S, recip_tab, 0, 1 << (2 * F)))
        p = [int(max(0, min(hi, (ee * inv) >> F))) for ee in e]
        for d in range(head_dim):
            acc = sum(int(p[j]) * int(Vh[j][d]) for j in range(pos + 1))
            out[h][d] = int(max(lo, min(hi, acc >> F)))
    return out


def test_kv_attention_reference():
    heads, head_dim, seq = 2, 4, 8
    fmt = Fixed(8, 4, True)
    q = Tensor("q", [heads, head_dim], fmt)
    k = Tensor("k", [heads, head_dim], fmt)
    v = Tensor("v", [heads, head_dim], fmt)
    pos = Tensor("pos", [1], Fixed(3, 0, False))
    cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
    w = gir.kv_write("W", k, v, cache, fmt, seq, heads, head_dim, pos)
    a = gir.kv_attention("A", q, cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
    mod = Module("kva", inputs=[q, k, v, pos], outputs=[Tensor("A", [heads, head_dim], fmt)],
                 memories=[cache], nodes=[w, a])
    rng = np.random.default_rng(7)
    qv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
    kv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
    vv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
    p = 3
    mem = {}
    out = ref.evaluate(Model("kva", [mod]), {"q": qv, "k": kv, "v": vv, "pos": np.array([p])}, None, mem)
    golden = _attention_golden(qv, mem["kv_cache"], p, heads, head_dim, 8, 4, scale_int=1 << 6)
    assert np.array_equal(out["A"], golden), f"got {out['A']} exp {golden}"
    # the cache must have the K/V written at pos
    assert np.array_equal(mem["kv_cache"][0, :, p, :], kv)
    assert np.array_equal(mem["kv_cache"][1, :, p, :], vv)


def test_kv_attention_rtl():
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    for (heads, head_dim, seq, seed) in ((2, 4, 8, 1), (3, 4, 6, 2)):
        fmt = Fixed(8, 4, True)
        q = Tensor("q", [heads, head_dim], fmt)
        k = Tensor("k", [heads, head_dim], fmt)
        v = Tensor("v", [heads, head_dim], fmt)
        pos = Tensor("pos", [1], Fixed(3, 0, False))
        cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
        w = gir.kv_write("W", k, v, cache, fmt, seq, heads, head_dim, pos)
        a = gir.kv_attention("A", q, cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        mod = Module("kva", inputs=[q, k, v, pos], outputs=[Tensor("A", [heads, head_dim], fmt)],
                     memories=[cache], nodes=[w, a])
        model = Model("kva", [mod])
        rng = np.random.default_rng(seed)
        qv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        kv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        vv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        p = seq - 1
        mem = {}
        exp = ref.evaluate(model, {"q": qv, "k": kv, "v": vv, "pos": np.array([p])}, None, mem)["A"].flatten()
        rtl = rtl_backend.emit_verilog_from_gir(model)
        key = [k_ for k_ in rtl if k_.startswith("kv_attention")][0]
        src = rtl[key]
        W = fmt.width; QN = heads * head_dim; CACHE_N = 2 * heads * seq * head_dim
        PW = max(1, (seq - 1).bit_length()); QAW = max(1, (QN - 1).bit_length())
        CAW = max(1, (CACHE_N - 1).bit_length()); CW = max(1, (QN - 1).bit_length())
        kvl = "\n".join(f"    @(posedge clk); kv_we<=1; kv_addr<={i}; kv_din<={int(x)};"
                        for i, x in enumerate(mem["kv_cache"].flatten()))
        ql = "\n".join(f"    @(posedge clk); q_we<=1; q_addr<={i}; q_din<={int(x)};"
                       for i, x in enumerate(qv.flatten()))
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg [{PW-1}:0] pos={p};
  reg q_we=0; reg [{QAW-1}:0] q_addr=0; reg signed [{W-1}:0] q_din=0;
  reg kv_we=0; reg [{CAW-1}:0] kv_addr=0; reg signed [{W-1}:0] kv_din=0;
  reg [{CW-1}:0] c_addr=0; wire signed [{W-1}:0] c_dout;
  {key} dut(.clk(clk),.rst_n(rst_n),.start(start),.pos(pos),
    .q_we(q_we),.q_addr(q_addr),.q_din(q_din),
    .kv_we(kv_we),.kv_addr(kv_addr),.kv_din(kv_din),
    .c_addr(c_addr),.c_dout(c_dout),.done(done));
  always #5 clk=~clk;
  initial begin
    rst_n=0; #20; rst_n=1;
{kvl}
    @(posedge clk); kv_we<=0;
{ql}
    @(posedge clk); q_we<=0;
    @(posedge clk); start<=1; @(posedge clk); start<=0;
    wait(done);
    @(posedge clk);
    for (int i=0;i<{QN};i=i+1) begin c_addr<=i; #1; $display("S %0d %0d", i, c_dout); end
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            dv, tv = os.path.join(d, "d.v"), os.path.join(d, "tb.v")
            open(dv, "w").write(src)
            open(tv, "w").write(tb)
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"), dv, tv],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=120)
        vals = {}
        for mm in re.finditer(r"S\s+(-?\d+)\s+(-?\d+)", o.stdout):
            vals[int(mm.group(1))] = int(mm.group(2))
        got = np.array([vals.get(i) for i in range(QN)], dtype=np.int64)
        assert np.array_equal(got, exp), f"heads={heads} H={head_dim}: got {got} exp {exp}"
    print("KV-ATTENTION RTL OK")


def test_kv_attention_via_top():
    """The kv_attention node driven through the generic `emit_top` scheduler."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.backends.top import emit_top
    for (heads, head_dim, seq, seed) in ((2, 4, 6, 5), (3, 4, 6, 7)):
        fmt = Fixed(8, 4, True)
        q = Tensor("q", [heads, head_dim], fmt)
        pos = Tensor("pos", [1], Fixed(3, 0, False))
        cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
        a = gir.kv_attention("A", q, cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        mod = Module("kva", inputs=[q, pos], outputs=[Tensor("A", [heads, head_dim], fmt)],
                     memories=[cache], nodes=[a])
        model = Model("kva", [mod])
        rng = np.random.default_rng(seed)
        qv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        p = seq - 1
        cache_arr = np.zeros((2, heads, seq, head_dim), dtype=np.int64)
        cache_arr[0] = rng.integers(-8, 9, size=(heads, seq, head_dim)).astype(np.int64)
        cache_arr[1] = rng.integers(-8, 9, size=(heads, seq, head_dim)).astype(np.int64)
        mem = {"kv_cache": cache_arr}
        exp = ref.evaluate(model, {"q": qv, "pos": np.array([p])}, None, mem)["A"].flatten()
        rom_files = {}
        top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
        qload = "\n".join(f"    dut.mem_q[{i}] = {int(v)};" for i, v in enumerate(qv.flatten()))
        cload = "\n".join(f"    dut.mem_kv_cache[{i}] = {int(v)};" for i, v in enumerate(cache_arr.flatten()))
        disp = "\n".join(f'    $display("S{i} %0d", dut.out_A[{i}]);' for i in range(heads * head_dim))
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{qload}
    dut.mem_pos[0] = {p};
{cload}
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done);
    @(posedge clk);
{disp}
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            for name, c in rom_files.items():
                open(os.path.join(d, name), "w").write(c)
            open(os.path.join(d, "top.v"), "w").write(top)
            files = [os.path.join(d, "top.v")]
            for i, (k, v) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(v); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=120)
        vals = {}
        for mm in re.finditer(r"S(\d+) (-?\d+)", o.stdout):
            vals[int(mm.group(1))] = int(mm.group(2))
        got = [vals.get(i) for i in range(heads * head_dim)]
        assert got == exp.tolist(), f"heads={heads} H={head_dim}: got {got} exp {exp.tolist()}"
    print("KV-ATTENTION VIA TOP OK")


def test_kv_write_attention_chain():
    """kv_write -> kv_attention through emit_top, sharing the top-level cache RAM."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.backends.top import emit_top
    for (heads, head_dim, seq, seed) in ((2, 4, 6, 3), (1, 4, 6, 9)):
        fmt = Fixed(8, 4, True)
        k = Tensor("k", [heads, head_dim], fmt)
        v = Tensor("v", [heads, head_dim], fmt)
        q = Tensor("q", [heads, head_dim], fmt)
        pos = Tensor("pos", [1], Fixed(3, 0, False))
        cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
        kw = gir.kv_write("kw", k, v, cache, fmt, seq, heads, head_dim, pos)
        a = gir.kv_attention("A", q, cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        mod = Module("kva", inputs=[k, v, q, pos], outputs=[Tensor("A", [heads, head_dim], fmt)],
                     memories=[cache], nodes=[kw, a])
        model = Model("kva", [mod])
        rng = np.random.default_rng(seed)
        kv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        vv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        qv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        p = seq - 1
        mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
        exp = ref.evaluate(model, {'k': kv, 'v': vv, 'q': qv, 'pos': np.array([p])}, None, mem)["A"].flatten()
        rom_files = {}
        top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
        loads = ""
        for nm, arr in (("k", kv), ("v", vv), ("q", qv)):
            loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
        CACHE_N = 2 * heads * seq * head_dim
        QN = heads * head_dim
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{loads}    dut.mem_pos[0] = {p};
    for (integer i = 0; i < {CACHE_N}; i = i + 1) dut.mem_kv_cache[i] = 0;
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk); @(posedge clk);
    for (integer i = 0; i < {QN}; i = i + 1)
      $display("A%0d %0d", i, dut.out_A[i]);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            for name, c in rom_files.items():
                open(os.path.join(d, name), "w").write(c)
            open(os.path.join(d, "top.v"), "w").write(top)
            files = [os.path.join(d, "top.v")]
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=120)
        got = [int(m.group(1)) for m in re.finditer(r"A\s*-?\d+\s+(-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"heads={heads}: got {got} exp {exp.tolist()}"
    print("KV-WRITE + ATTENTION CHAIN OK")


def test_attention_block():
    """The attention block: kv_write -> kv_attention -> c_proj(matmul), via emit_top."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import matmul, Systolic, fixed_accumulator, fixed_product
    from gatecraft.backends.top import emit_top
    for (heads, head_dim, seq, seed) in ((2, 4, 6, 3), (1, 4, 6, 9)):
        fmt = Fixed(8, 4, True)
        acc = fixed_accumulator(fixed_product(fmt, fmt), head_dim)
        q = Tensor("q", [heads, head_dim], fmt)
        k = Tensor("k", [heads, head_dim], fmt)
        v = Tensor("v", [heads, head_dim], fmt)
        W = Tensor("W", [head_dim, head_dim], fmt)
        pos = Tensor("pos", [1], Fixed(3, 0, False))
        cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
        kw = gir.kv_write("kw", k, v, cache, fmt, seq, heads, head_dim, pos)
        a = gir.kv_attention("A", q, cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        cp = matmul("cp", Tensor("A", [heads, head_dim], fmt), W, acc, attrs={"k": head_dim}, systolic=Systolic(1, 4))
        mod = Module("attn", inputs=[q, k, v, W, pos], outputs=[Tensor("cp", [heads, head_dim], acc)],
                     memories=[cache], nodes=[kw, a, cp])
        model = Model("attn", [mod])
        rng = np.random.default_rng(seed)
        qv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        kv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        vv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
        Wv = rng.integers(-4, 5, size=(head_dim, head_dim)).astype(np.int64)
        p = seq - 1
        mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
        exp = ref.evaluate(model, {'q': qv, 'k': kv, 'v': vv, 'W': Wv, 'pos': np.array([p])}, None, mem)["cp"].flatten()
        rom_files = {}
        top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
        loads = ""
        for nm, arr in (("q", qv), ("k", kv), ("v", vv), ("W", Wv)):
            loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
        CACHE_N = 2 * heads * seq * head_dim
        QN = heads * head_dim
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{loads}    dut.mem_pos[0] = {p};
    for (integer i = 0; i < {CACHE_N}; i = i + 1) dut.mem_kv_cache[i] = 0;
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk); @(posedge clk);
    for (integer i = 0; i < {QN}; i = i + 1)
      $display("C%0d %0d", i, dut.out_cp[i]);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            for name, c in rom_files.items():
                open(os.path.join(d, name), "w").write(c)
            open(os.path.join(d, "top.v"), "w").write(top)
            files = [os.path.join(d, "top.v")]
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=120)
        got = [int(m.group(1)) for m in re.finditer(r"C\s*-?\d+\s+(-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"heads={heads}: got {got} exp {exp.tolist()}"
    print("ATTENTION BLOCK OK")


def test_qkv_split_attention():
    """QKV split + reshape -> kv_write -> kv_attention through emit_top (prefill core)."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import slice as gslice, reshape
    from gatecraft.backends.top import emit_top
    for (heads, head_dim, seq, seed) in ((2, 4, 6, 3), (1, 4, 6, 9)):
        H = heads * head_dim
        fmt = Fixed(8, 4, True)
        qkv = Tensor("qkv", [1, 3 * H], fmt)
        pos = Tensor("pos", [1], Fixed(3, 0, False))
        q = gslice("q", qkv, fmt, [0], [H], [1])
        k = gslice("k", qkv, fmt, [H], [2 * H], [1])
        v = gslice("v", qkv, fmt, [2 * H], [3 * H], [1])
        q_r = reshape("q_r", Tensor("q", [1, H], fmt), fmt, [heads, head_dim])
        k_r = reshape("k_r", Tensor("k", [1, H], fmt), fmt, [heads, head_dim])
        v_r = reshape("v_r", Tensor("v", [1, H], fmt), fmt, [heads, head_dim])
        cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
        kw = gir.kv_write("kw", Tensor("k_r", [heads, head_dim], fmt), Tensor("v_r", [heads, head_dim], fmt),
                          cache, fmt, seq, heads, head_dim, pos)
        a = gir.kv_attention("A", Tensor("q_r", [heads, head_dim], fmt), cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        mod = Module("attn", inputs=[qkv, pos], outputs=[Tensor("A", [heads, head_dim], fmt)],
                     memories=[cache], nodes=[q, k, v, q_r, k_r, v_r, kw, a])
        model = Model("attn", [mod])
        rng = np.random.default_rng(seed)
        qkvv = rng.integers(-8, 9, size=(1, 3 * H)).astype(np.int64)
        p = seq - 1
        mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
        exp = ref.evaluate(model, {'qkv': qkvv, 'pos': np.array([p])}, None, mem)['A'].flatten()
        rom_files = {}
        top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
        qload = "\n".join(f"    dut.mem_qkv[{i}] = {int(v2)};" for i, v2 in enumerate(qkvv.flatten()))
        CACHE_N = 2 * heads * seq * head_dim
        QN = heads * head_dim
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{qload}
    dut.mem_pos[0] = {p};
    for (integer i = 0; i < {CACHE_N}; i = i + 1) dut.mem_kv_cache[i] = 0;
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk); @(posedge clk);
    for (integer i = 0; i < {QN}; i = i + 1)
      $display("A%0d %0d", i, dut.out_A[i]);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            for name, c in rom_files.items():
                open(os.path.join(d, name), "w").write(c)
            open(os.path.join(d, "top.v"), "w").write(top)
            files = [os.path.join(d, "top.v")]
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=120)
        got = [int(m.group(1)) for m in re.finditer(r"A\s*-?\d+\s+(-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"heads={heads}: got {got} exp {exp.tolist()}"
    print("QKV-SPLIT ATTENTION OK")


def test_c_attn_attention():
    """c_attn -> QKV split -> requantize -> reshape -> kv_write -> kv_attention."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import (slice as gslice, reshape, requantize, matmul, Systolic,
                               fixed_accumulator, fixed_product)
    from gatecraft.backends.top import emit_top
    for (heads, head_dim, seq, seed) in ((2, 4, 6, 3), (1, 4, 6, 9)):
        H = heads * head_dim
        fmt = Fixed(8, 4, True)
        acc = fixed_accumulator(fixed_product(fmt, fmt), H)
        x = Tensor("x", [1, H], fmt)
        Wqkv = Tensor("Wqkv", [H, 3 * H], fmt)
        pos = Tensor("pos", [1], Fixed(3, 0, False))
        qkv = matmul("qkv", x, Wqkv, acc, attrs={"k": H}, systolic=Systolic(1, 4))
        q = gslice("q", Tensor("qkv", [1, 3 * H], acc), acc, [0], [H], [1])
        k = gslice("k", Tensor("qkv", [1, 3 * H], acc), acc, [H], [2 * H], [1])
        v = gslice("v", Tensor("qkv", [1, 3 * H], acc), acc, [2 * H], [3 * H], [1])
        q_f = requantize("q_f", Tensor("q", [1, H], acc), fmt)
        k_f = requantize("k_f", Tensor("k", [1, H], acc), fmt)
        v_f = requantize("v_f", Tensor("v", [1, H], acc), fmt)
        q_r = reshape("q_r", Tensor("q_f", [1, H], fmt), fmt, [heads, head_dim])
        k_r = reshape("k_r", Tensor("k_f", [1, H], fmt), fmt, [heads, head_dim])
        v_r = reshape("v_r", Tensor("v_f", [1, H], fmt), fmt, [heads, head_dim])
        cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
        kw = gir.kv_write("kw", Tensor("k_r", [heads, head_dim], fmt), Tensor("v_r", [heads, head_dim], fmt),
                          cache, fmt, seq, heads, head_dim, pos)
        a = gir.kv_attention("A", Tensor("q_r", [heads, head_dim], fmt), cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        mod = Module("attn", inputs=[x, Wqkv, pos], outputs=[Tensor("A", [heads, head_dim], fmt)],
                     memories=[cache], nodes=[qkv, q, k, v, q_f, k_f, v_f, q_r, k_r, v_r, kw, a])
        model = Model("attn", [mod])
        rng = np.random.default_rng(seed)
        xv = rng.integers(-8, 9, size=(1, H)).astype(np.int64)
        Wqkv_ = rng.integers(-4, 5, size=(H, 3 * H)).astype(np.int64)
        p = seq - 1
        mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
        exp = ref.evaluate(model, {'x': xv, 'Wqkv': Wqkv_, 'pos': np.array([p])}, None, mem)["A"].flatten()
        rom_files = {}
        top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
        loads = ""
        for nm, arr in (("x", xv), ("Wqkv", Wqkv_)):
            loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
        CACHE_N = 2 * heads * seq * head_dim
        QN = heads * head_dim
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{loads}    dut.mem_pos[0] = {p};
    for (integer i = 0; i < {CACHE_N}; i = i + 1) dut.mem_kv_cache[i] = 0;
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk); @(posedge clk);
    for (integer i = 0; i < {QN}; i = i + 1)
      $display("A%0d %0d", i, dut.out_A[i]);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            for name, c in rom_files.items():
                open(os.path.join(d, name), "w").write(c)
            open(os.path.join(d, "top.v"), "w").write(top)
            files = [os.path.join(d, "top.v")]
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=180)
        got = [int(m.group(1)) for m in re.finditer(r"A\s*-?\d+\s+(-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"heads={heads}: got {got} exp {exp.tolist()}"
    print("C-ATTN + ATTENTION OK")


def test_mlp_block():
    """The MLP block: c_fc -> requantize -> GELU -> c_proj -> requantize -> residual."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import (matmul, Systolic, requantize, gelu, residual,
                               fixed_accumulator, fixed_product)
    from gatecraft.backends.top import emit_top
    for (H, seed) in ((8, 3), (8, 7)):
        fmt = Fixed(8, 4, True)
        acc = fixed_accumulator(fixed_product(fmt, fmt), H)
        x = Tensor("x", [1, H], fmt)
        Wfc = Tensor("Wfc", [H, 4 * H], fmt)
        Wproj = Tensor("Wproj", [4 * H, H], fmt)
        fc = matmul("fc", x, Wfc, acc, attrs={"k": H}, systolic=Systolic(1, 4))
        fc_q = requantize("fc_q", Tensor("fc", [1, 4 * H], acc), fmt)
        g = gelu("g", Tensor("fc_q", [1, 4 * H], fmt), fmt)
        proj = matmul("proj", Tensor("g", [1, 4 * H], fmt), Wproj, acc, attrs={"k": 4 * H}, systolic=Systolic(1, 4))
        proj_q = requantize("proj_q", Tensor("proj", [1, H], acc), fmt)
        res = residual("res", Tensor("proj_q", [1, H], fmt), x, fmt)
        mod = Module("mlp", inputs=[x, Wfc, Wproj], outputs=[Tensor("res", [1, H], fmt)],
                     nodes=[fc, fc_q, g, proj, proj_q, res])
        model = Model("mlp", [mod])
        rng = np.random.default_rng(seed)
        xv = rng.integers(-8, 9, size=(1, H)).astype(np.int64)
        Wfc_ = rng.integers(-4, 5, size=(H, 4 * H)).astype(np.int64)
        Wproj_ = rng.integers(-4, 5, size=(4 * H, H)).astype(np.int64)
        exp = ref.evaluate(model, {"x": xv, "Wfc": Wfc_, "Wproj": Wproj_}, None)["res"].flatten()
        rom_files = {}
        top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
        loads = ""
        for nm, arr in (("x", xv), ("Wfc", Wfc_), ("Wproj", Wproj_)):
            loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  reg signed [7:0] result [0:{H-1}];
  always #5 clk=~clk;
  always @(posedge clk) if (out_valid) result[out_idx] = dut.out_res;
  initial begin
{loads}    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk);
    for (integer i = 0; i < {H}; i = i + 1)
      $display("R%0d %0d", i, result[i]);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            for name, c in rom_files.items():
                open(os.path.join(d, name), "w").write(c)
            open(os.path.join(d, "top.v"), "w").write(top)
            files = [os.path.join(d, "top.v")]
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=180)
        got = [int(m.group(1)) for m in re.finditer(r"R\s*-?\d+\s+(-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"H={H}: got {got} exp {exp.tolist()}"
    print("MLP BLOCK OK")


def test_full_gpt2_block():
    """A complete GPT-2 block: ln1 -> attention -> residual -> ln2 -> MLP -> residual."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import (matmul, Systolic, requantize, gelu, residual, layernorm,
                               slice as gslice, reshape, fixed_accumulator, fixed_product)
    from gatecraft.backends.top import emit_top
    for (heads, head_dim, seq, seed) in ((2, 4, 6, 3), (1, 4, 6, 9)):
        H = heads * head_dim
        fmt = Fixed(8, 4, True)
        acc = fixed_accumulator(fixed_product(fmt, fmt), H)
        x = Tensor("x", [1, H], fmt)
        Wqkv = Tensor("Wqkv", [H, 3 * H], fmt)
        Wo = Tensor("Wo", [H, H], fmt)
        Wfc = Tensor("Wfc", [H, 4 * H], fmt)
        Wproj = Tensor("Wproj", [4 * H, H], fmt)
        pos = Tensor("pos", [1], Fixed(3, 0, False))
        cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
        ln1 = layernorm("ln1", x, fmt)
        qkv = matmul("qkv", Tensor("ln1", [1, H], fmt), Wqkv, acc, attrs={"k": H}, systolic=Systolic(1, 4))
        q = gslice("q", Tensor("qkv", [1, 3 * H], acc), acc, [0], [H], [1])
        k = gslice("k", Tensor("qkv", [1, 3 * H], acc), acc, [H], [2 * H], [1])
        v = gslice("v", Tensor("qkv", [1, 3 * H], acc), acc, [2 * H], [3 * H], [1])
        q_f = requantize("q_f", Tensor("q", [1, H], acc), fmt)
        k_f = requantize("k_f", Tensor("k", [1, H], acc), fmt)
        v_f = requantize("v_f", Tensor("v", [1, H], acc), fmt)
        q_r = reshape("q_r", Tensor("q_f", [1, H], fmt), fmt, [heads, head_dim])
        k_r = reshape("k_r", Tensor("k_f", [1, H], fmt), fmt, [heads, head_dim])
        v_r = reshape("v_r", Tensor("v_f", [1, H], fmt), fmt, [heads, head_dim])
        kw = gir.kv_write("kw", Tensor("k_r", [heads, head_dim], fmt), Tensor("v_r", [heads, head_dim], fmt),
                          cache, fmt, seq, heads, head_dim, pos)
        a = gir.kv_attention("A", Tensor("q_r", [heads, head_dim], fmt), cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        a_flat = reshape("a_flat", Tensor("A", [heads, head_dim], fmt), fmt, [1, H])
        proj = matmul("proj", Tensor("a_flat", [1, H], fmt), Wo, acc, attrs={"k": H}, systolic=Systolic(1, 4))
        proj_q = requantize("proj_q", Tensor("proj", [1, H], acc), fmt)
        attn_res = residual("attn_res", Tensor("proj_q", [1, H], fmt), x, fmt)
        ln2 = layernorm("ln2", Tensor("attn_res", [1, H], fmt), fmt)
        fc = matmul("fc", Tensor("ln2", [1, H], fmt), Wfc, acc, attrs={"k": H}, systolic=Systolic(1, 4))
        fc_q = requantize("fc_q", Tensor("fc", [1, 4 * H], acc), fmt)
        g = gelu("g", Tensor("fc_q", [1, 4 * H], fmt), fmt)
        proj2 = matmul("proj2", Tensor("g", [1, 4 * H], fmt), Wproj, acc, attrs={"k": 4 * H}, systolic=Systolic(1, 4))
        proj2_q = requantize("proj2_q", Tensor("proj2", [1, H], acc), fmt)
        out = residual("out", Tensor("proj2_q", [1, H], fmt), Tensor("attn_res", [1, H], fmt), fmt)
        nodes = [ln1, qkv, q, k, v, q_f, k_f, v_f, q_r, k_r, v_r, kw, a, a_flat, proj, proj_q,
                 attn_res, ln2, fc, fc_q, g, proj2, proj2_q, out]
        mod = Module("blk", inputs=[x, Wqkv, Wo, Wfc, Wproj, pos], outputs=[Tensor("out", [1, H], fmt)],
                     memories=[cache], nodes=nodes)
        model = Model("blk", [mod])
        rng = np.random.default_rng(seed)
        xv = rng.integers(-8, 9, size=(1, H)).astype(np.int64)
        Wqkv_ = rng.integers(-4, 5, size=(H, 3 * H)).astype(np.int64)
        Wo_ = rng.integers(-4, 5, size=(H, H)).astype(np.int64)
        Wfc_ = rng.integers(-4, 5, size=(H, 4 * H)).astype(np.int64)
        Wproj_ = rng.integers(-4, 5, size=(4 * H, H)).astype(np.int64)
        p = seq - 1
        mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
        exp = ref.evaluate(model, {'x': xv, 'Wqkv': Wqkv_, 'Wo': Wo_, 'Wfc': Wfc_, 'Wproj': Wproj_, 'pos': np.array([p])},
                           None, mem)["out"].flatten()
        rom_files = {}
        top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
        loads = ""
        for nm, arr in (("x", xv), ("Wqkv", Wqkv_), ("Wo", Wo_), ("Wfc", Wfc_), ("Wproj", Wproj_)):
            loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
        CACHE_N = 2 * heads * seq * head_dim
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  reg signed [7:0] result [0:{H-1}];
  always #5 clk=~clk;
  always @(posedge clk) if (out_valid) result[out_idx] = dut.out_out;
  initial begin
{loads}    dut.mem_pos[0] = {p};
    for (integer i = 0; i < {CACHE_N}; i = i + 1) dut.mem_kv_cache[i] = 0;
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk);
    for (integer i = 0; i < {H}; i = i + 1)
      $display("O%0d %0d", i, result[i]);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            for name, c in rom_files.items():
                open(os.path.join(d, name), "w").write(c)
            open(os.path.join(d, "top.v"), "w").write(top)
            files = [os.path.join(d, "top.v")]
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=300)
        got = [int(m.group(1)) for m in re.finditer(r"O\s*-?\d+\s+(-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"heads={heads}: got {got} exp {exp.tolist()}"
    print("FULL GPT-2 BLOCK OK")


if __name__ == "__main__":
    test_kv_write_reference()
    print("test_kv_write_reference OK")
    test_kv_write_rtl_via_isir()
    print("test_kv_write_rtl_via_isir OK")
    test_kv_attention_reference()
    print("test_kv_attention_reference OK")
    test_kv_attention_rtl()
    test_kv_attention_via_top()
    test_kv_write_attention_chain()
    test_attention_block()
    test_qkv_split_attention()
    test_c_attn_attention()
    test_mlp_block()
    test_full_gpt2_block()
    print("ALL CHECKS PASSED")
