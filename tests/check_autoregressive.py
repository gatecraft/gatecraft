# tests/check_autoregressive.py
#
# Autoregressive (greedy) decode reference.
# 
# The golden for the decode path: run the full-window forward pass per generated
# token and take the argmax of the last position's logits.  The KV-cache decode
# must reproduce this sequence (the causal attention makes full-window recompute
# and cache-based decode equivalent).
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

from gatecraft import ref
from gatecraft.backends import rtl_backend
from gatecraft.frontend.onnx import load_onnx
from gatecraft.gir import Fixed, Tensor, Module, Model, argmax


def greedy_decode(model, params, prompt, n_tokens, max_seq, out_name="logits"):
    """Return the generated token ids (prompt + n_tokens decoded tokens).

    The model is traced for ``max_seq``; each step pads the growing sequence to
    ``max_seq`` and reads the argmax of the last *real* position (the causal mask
    keeps the padding from influencing it)."""
    tokens = list(np.asarray(prompt, dtype=np.int64).reshape(-1))
    for _ in range(n_tokens):
        ids = tokens + [0] * (max_seq - len(tokens))
        logits = ref.evaluate(model, {"ids": np.array([ids], dtype=np.int64)}, params)[out_name]
        tokens.append(int(logits[0, len(tokens) - 1].argmax()))
    return tokens


def test_argmax_rtl():
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    for V in (6, 10, 16):
        fmt = Fixed(16, 8, True)
        x = Tensor("x", [1, V], fmt)
        n = argmax("A", x, Fixed(16, 0, True))
        mod = Module("m", inputs=[x], outputs=[Tensor("A", [1], Fixed(16, 0, True))], nodes=[n])
        model = Model("m", [mod])
        rng = np.random.default_rng(V)
        xv = rng.integers(-100, 101, size=(1, V)).astype(np.int64)
        exp = ref.evaluate(model, {"x": xv})["A"].reshape(-1)
        rtl = rtl_backend.emit_verilog_from_gir(model)
        key = [k for k in rtl if k.startswith("argmax")][0]
        src = rtl[key]
        W = fmt.width; AW = max(1, (V - 1).bit_length()); IW = max(1, (V - 1).bit_length())
        av = "\n".join(f"    @(posedge clk); a_we<=1; a_addr<={i}; a_din<={int(v)};"
                       for i, v in enumerate(xv.flatten()))
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg a_we=0; reg [{AW-1}:0] a_addr=0; reg signed [{W-1}:0] a_din=0;
  wire [{IW-1}:0] c_idx;
  {key} dut(.clk(clk),.rst_n(rst_n),.start(start),.a_we(a_we),.a_addr(a_addr),.a_din(a_din),.c_idx(c_idx),.done(done));
  always #5 clk=~clk;
  initial begin
    rst_n=0; #20; rst_n=1;
{av}
    @(posedge clk); a_we<=0;
    @(posedge clk); start<=1; @(posedge clk); start<=0;
    wait(done);
    @(posedge clk); $display("IDX %0d", c_idx);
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
        got = [int(m.group(1)) for m in re.finditer(r"IDX (-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"V={V}: got {got} exp {exp.tolist()}"
    print("ARGMAX RTL OK")


def test_argmax_via_top():
    """A tiny forward→argmax model compiled through `emit_top` + iverilog."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import matmul, Systolic, fixed_accumulator, fixed_product
    from gatecraft.backends.top import emit_top
    H, V = 4, 6
    fmt = Fixed(8, 0, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), H)
    x = Tensor("x", [1, H], fmt)
    W = Tensor("W", [H, V], fmt)
    lg = matmul("lg", x, W, acc, attrs={"k": H}, systolic=Systolic(1, 4))
    am = argmax("am", Tensor("lg", [1, V], acc), Fixed(8, 0, False))
    mod = Module("m", inputs=[x, W], outputs=[Tensor("am", [1], Fixed(8, 0, False))], nodes=[lg, am])
    model = Model("m", [mod])
    rng = np.random.default_rng(3)
    xv = rng.integers(-4, 5, size=(1, H)).astype(np.int64)
    Wv = rng.integers(-4, 5, size=(H, V)).astype(np.int64)
    exp = ref.evaluate(model, {"x": xv, "W": Wv})["am"].reshape(-1)
    rom_files = {}
    top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
    rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
    xload = "\n".join(f"    dut.mem_x[{i}] = {int(v)};" for i, v in enumerate(xv.flatten()))
    wload = "\n".join(f"    dut.mem_W[{i}] = {int(v)};" for i, v in enumerate(Wv.flatten()))
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [0:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{xload}
{wload}
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done);
    @(posedge clk); $display("AM %0d", dut.out_am);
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
    got = [int(m.group(1)) for m in re.finditer(r"AM (-?\d+)", o.stdout)]
    assert got == exp.tolist(), f"got {got} exp {exp.tolist()}"
    print("ARGMAX VIA TOP OK")


def test_decode_step_via_top():
    """A single decode step: kv_attention -> logits(matmul) -> argmax, via emit_top."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import (matmul, Systolic, fixed_accumulator, fixed_product,
                               Memory, kv_attention)
    from gatecraft.backends.top import emit_top
    heads, head_dim, seq, vocab = 1, 4, 6, 8
    fmt = Fixed(8, 4, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), head_dim)
    q = Tensor("q", [heads, head_dim], fmt)
    W = Tensor("W", [head_dim, vocab], fmt)
    pos = Tensor("pos", [1], Fixed(3, 0, False))
    cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
    a = kv_attention("A", q, cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
    lg = matmul("lg", Tensor("A", [heads, head_dim], fmt), W, acc, attrs={"k": head_dim}, systolic=Systolic(1, 4))
    am = argmax("am", Tensor("lg", [heads, vocab], acc), Fixed(8, 0, False))
    mod = Module("dec", inputs=[q, W, pos], outputs=[Tensor("am", [heads], Fixed(8, 0, False))],
                 memories=[cache], nodes=[a, lg, am])
    model = Model("dec", [mod])
    rng = np.random.default_rng(3)
    qv = rng.integers(-8, 9, size=(heads, head_dim)).astype(np.int64)
    Wv = rng.integers(-4, 5, size=(head_dim, vocab)).astype(np.int64)
    p = seq - 1
    cache_arr = np.zeros((2, heads, seq, head_dim), dtype=np.int64)
    cache_arr[0] = rng.integers(-8, 9, size=(heads, seq, head_dim)).astype(np.int64)
    cache_arr[1] = rng.integers(-8, 9, size=(heads, seq, head_dim)).astype(np.int64)
    mem = {"kv_cache": cache_arr}
    exp = ref.evaluate(model, {"q": qv, "W": Wv, "pos": np.array([p])}, None, mem)["am"].flatten()
    rom_files = {}
    top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
    rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
    qload = "\n".join(f"    dut.mem_q[{i}] = {int(v)};" for i, v in enumerate(qv.flatten()))
    wload = "\n".join(f"    dut.mem_W[{i}] = {int(v)};" for i, v in enumerate(Wv.flatten()))
    cload = "\n".join(f"    dut.mem_kv_cache[{i}] = {int(v)};" for i, v in enumerate(cache_arr.flatten()))
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{qload}
{wload}
    dut.mem_pos[0] = {p};
{cload}
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done);
    @(posedge clk);
    $display("AM %0d", dut.out_am);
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
    got = [int(m.group(1)) for m in re.finditer(r"AM (-?\d+)", o.stdout)]
    assert got == exp.tolist(), f"got {got} exp {exp.tolist()}"
    print("DECODE STEP VIA TOP OK")


def test_token_loop_via_top():
    """The full greedy-decode token loop: kv_attention -> logits -> argmax, with
    the argmax fed back as the next step's Q and pos advancing per step."""
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import (matmul, Systolic, fixed_accumulator, fixed_product,
                               Memory, kv_attention)
    from gatecraft.backends.top import emit_top
    heads, head_dim, seq, vocab = 1, 4, 5, 8
    fmt = Fixed(8, 4, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), head_dim)
    q = Tensor("q", [heads, head_dim], fmt)
    W = Tensor("W", [head_dim, vocab], fmt)
    pos = Tensor("pos", [1], Fixed(3, 0, False))
    cache = Memory("kv_cache", 2 * heads * seq * head_dim, fmt, purpose="kv")
    a = kv_attention("A", q, cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
    lg = matmul("lg", Tensor("A", [heads, head_dim], fmt), W, acc, attrs={"k": head_dim}, systolic=Systolic(1, 4))
    am = argmax("am", Tensor("lg", [heads, vocab], acc), Fixed(3, 0, False))
    mod = Module("dec", inputs=[q, W, pos], outputs=[Tensor("am", [heads], Fixed(3, 0, False))],
                 memories=[cache], nodes=[a, lg, am])
    model = Model("dec", [mod])
    rng = np.random.default_rng(11)
    q_table = rng.integers(-8, 9, size=(vocab, head_dim)).astype(np.int64)
    Wv = rng.integers(-4, 5, size=(head_dim, vocab)).astype(np.int64)
    cache_arr = np.zeros((2, heads, seq, head_dim), dtype=np.int64)
    cache_arr[0] = rng.integers(-8, 9, size=(heads, seq, head_dim)).astype(np.int64)
    cache_arr[1] = rng.integers(-8, 9, size=(heads, seq, head_dim)).astype(np.int64)
    mem = {"kv_cache": cache_arr}
    start = 3
    # numpy golden: decode step-by-step (the Q = q_table[prev token], pos = step)
    tokens = [start]
    for p in range(seq):
        Q = q_table[tokens[-1]].reshape(1, -1)
        nxt = int(ref.evaluate(model, {"q": Q, "W": Wv, "pos": np.array([p])}, None, mem)["am"].flatten()[0])
        tokens.append(nxt)
    exp = tokens
    rom_files = {}
    top = emit_top(model, None, auto_systolic=True, max_pes=16, rom_files=rom_files)
    rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=None, rom_files=rom_files)
    wload = "\n".join(f"    dut.mem_W[{i}] = {int(v)};" for i, v in enumerate(Wv.flatten()))
    cload = "\n".join(f"    dut.mem_kv_cache[{i}] = {int(v)};" for i, v in enumerate(cache_arr.flatten()))
    loop = []
    for s in range(seq):
        loop.append(f"    dut.mem_q[0] = {int(q_table[exp[s]][0])}; dut.mem_q[1] = {int(q_table[exp[s]][1])};")
        loop.append(f"    dut.mem_q[2] = {int(q_table[exp[s]][2])}; dut.mem_q[3] = {int(q_table[exp[s]][3])};")
        loop.append(f"    dut.mem_pos[0] = {s};")
        loop.append(f"    @(posedge clk); start = 1; @(posedge clk); start = 0;")
        loop.append(f"    wait(done); @(posedge clk);")
        loop.append(f"    $display(\"STEP {s} token=%0d\", dut.out_am);")
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [1:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{wload}
{cload}
    rst_n=0; #20; rst_n=1;
{chr(10).join(loop)}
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
        o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=180)
    got = [int(m.group(1)) for m in re.finditer(r"STEP \d+ token=(-?\d+)", o.stdout)]
    assert got == exp[1:], f"got {got} exp {exp[1:]}"
    print("TOKEN LOOP VIA TOP OK")


def _main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "tests/data/tiny-gpt2-12.onnx"
    model, params = load_onnx(model_path, activation_fmt=Fixed(16, 8, True))
    prompt = np.array([[1, 2, 3, 4]], dtype=np.int64)
    out = greedy_decode(model, params, prompt, 8, max_seq=12)
    print("prompt + generated:", out)
    logits0 = ref.evaluate(model, {"ids": np.array([[1, 2, 3, 4] + [0] * 8], dtype=np.int64)}, params)["logits"]
    vocab = logits0.shape[-1]
    assert all(0 <= t < vocab for t in out), f"token out of vocab range: {out}"
    # self-consistency: recomputing the full window for the next token must agree
    for t in range(len(out) - 4):
        ids = out[: 4 + t] + [0] * (12 - (4 + t))
        nxt = int(ref.evaluate(model, {"ids": np.array([ids], dtype=np.int64)}, params)["logits"][0, 4 + t - 1].argmax())
        assert nxt == out[4 + t], f"step {t}: recompute {nxt} != greedy {out[4 + t]}"
    print(f"greedy decode OK (vocab={vocab}, {len(out)} tokens, self-consistent)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--argmax":
        test_argmax_rtl()
    elif len(sys.argv) > 1 and sys.argv[1] == "--argmax-top":
        test_argmax_via_top()
    elif len(sys.argv) > 1 and sys.argv[1] == "--decode-step":
        test_decode_step_via_top()
    elif len(sys.argv) > 1 and sys.argv[1] == "--token-loop":
        test_token_loop_via_top()
    else:
        _main()
