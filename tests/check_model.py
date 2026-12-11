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
from gatecraft.backends.top import emit_top
from gatecraft.gir import (Fixed, Tensor, Memory, Module, Model, matmul, Systolic, requantize,
                           gelu, residual, layernorm, slice as gslice, reshape, kv_write,
                           kv_attention, embedding, argmax, fixed_accumulator, fixed_product)


def _single_layer(heads, head_dim, seq, V, seed):
    H = heads * head_dim
    fmt = Fixed(8, 4, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), H)
    ids = Tensor('ids', [1, 1], Fixed(3, 0, False))
    wte = Memory('wte', V * H, fmt, purpose='embedding')
    Wqkv = Tensor('Wqkv', [H, 3 * H], fmt)
    Wo = Tensor('Wo', [H, H], fmt)
    Wfc = Tensor('Wfc', [H, 4 * H], fmt)
    Wproj = Tensor('Wproj', [4 * H, H], fmt)
    Wlm = Tensor('Wlm', [H, V], fmt)
    pos = Tensor('pos', [1], Fixed(3, 0, False))
    cache = Memory('kv_cache', 2 * heads * seq * head_dim, fmt, purpose='kv')

    emb = embedding('emb', ids, wte, fmt, V, H)
    x = Tensor('emb', [1, H], fmt)
    ln1 = layernorm('ln1', x, fmt)
    qkv = matmul('qkv', Tensor('ln1', [1, H], fmt), Wqkv, acc, attrs={'k': H}, systolic=Systolic(1, 4))
    q = gslice('q', Tensor('qkv', [1, 3 * H], acc), acc, [0], [H], [1])
    k = gslice('k', Tensor('qkv', [1, 3 * H], acc), acc, [H], [2 * H], [1])
    v = gslice('v', Tensor('qkv', [1, 3 * H], acc), acc, [2 * H], [3 * H], [1])
    q_f = requantize('q_f', Tensor('q', [1, H], acc), fmt)
    k_f = requantize('k_f', Tensor('k', [1, H], acc), fmt)
    v_f = requantize('v_f', Tensor('v', [1, H], acc), fmt)
    q_r = reshape('q_r', Tensor('q_f', [1, H], fmt), fmt, [heads, head_dim])
    k_r = reshape('k_r', Tensor('k_f', [1, H], fmt), fmt, [heads, head_dim])
    v_r = reshape('v_r', Tensor('v_f', [1, H], fmt), fmt, [heads, head_dim])
    kw = kv_write('kw', Tensor('k_r', [heads, head_dim], fmt), Tensor('v_r', [heads, head_dim], fmt),
                  cache, fmt, seq, heads, head_dim, pos)
    a = kv_attention('A', Tensor('q_r', [heads, head_dim], fmt), cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
    a_flat = reshape('a_flat', Tensor('A', [heads, head_dim], fmt), fmt, [1, H])
    proj = matmul('proj', Tensor('a_flat', [1, H], fmt), Wo, acc, attrs={'k': H}, systolic=Systolic(1, 4))
    proj_q = requantize('proj_q', Tensor('proj', [1, H], acc), fmt)
    attn_res = residual('attn_res', Tensor('proj_q', [1, H], fmt), x, fmt)
    ln2 = layernorm('ln2', Tensor('attn_res', [1, H], fmt), fmt)
    fc = matmul('fc', Tensor('ln2', [1, H], fmt), Wfc, acc, attrs={'k': H}, systolic=Systolic(1, 4))
    fc_q = requantize('fc_q', Tensor('fc', [1, 4 * H], acc), fmt)
    g = gelu('g', Tensor('fc_q', [1, 4 * H], fmt), fmt)
    proj2 = matmul('proj2', Tensor('g', [1, 4 * H], fmt), Wproj, acc, attrs={'k': 4 * H}, systolic=Systolic(1, 4))
    proj2_q = requantize('proj2_q', Tensor('proj2', [1, H], acc), fmt)
    out = residual('out', Tensor('proj2_q', [1, H], fmt), Tensor('attn_res', [1, H], fmt), fmt)
    logits = matmul('logits', Tensor('out', [1, H], fmt), Wlm, acc, attrs={'k': H}, systolic=Systolic(1, 4))
    am = argmax('am', Tensor('logits', [1, V], acc), Fixed(3, 0, False))

    nodes = [emb, ln1, qkv, q, k, v, q_f, k_f, v_f, q_r, k_r, v_r, kw, a, a_flat, proj, proj_q,
             attn_res, ln2, fc, fc_q, g, proj2, proj2_q, out, logits, am]
    mod = Module('m', inputs=[ids, Wqkv, Wo, Wfc, Wproj, Wlm, pos], outputs=[Tensor('am', [1], Fixed(3, 0, False))],
                 memories=[wte, cache], nodes=nodes)
    return Model('m', [mod]), H, V, heads, seq, head_dim


def test_single_layer_model():
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    for (heads, head_dim, seq, V, seed) in ((2, 4, 6, 8, 3), (1, 4, 6, 8, 9)):
        model, H, VV, hd, sq, hdim = _single_layer(heads, head_dim, seq, V, seed)
        rng = np.random.default_rng(seed)
        wte_arr = rng.integers(-8, 9, size=(V, H)).astype(np.int64)
        Wqkv_ = rng.integers(-4, 5, size=(H, 3 * H)).astype(np.int64)
        Wo_ = rng.integers(-4, 5, size=(H, H)).astype(np.int64)
        Wfc_ = rng.integers(-4, 5, size=(H, 4 * H)).astype(np.int64)
        Wproj_ = rng.integers(-4, 5, size=(4 * H, H)).astype(np.int64)
        Wlm_ = rng.integers(-4, 5, size=(H, V)).astype(np.int64)
        tok, p = 3, seq - 1
        params = {'wte': wte_arr}
        mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
        exp = ref.evaluate(model, {'ids': np.array([[tok]]), 'Wqkv': Wqkv_, 'Wo': Wo_, 'Wfc': Wfc_,
                                   'Wproj': Wproj_, 'Wlm': Wlm_, 'pos': np.array([p])}, params, mem)['am'].flatten()
        rom_files = {}
        top = emit_top(model, params, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=params, rom_files=rom_files)
        loads = ""
        for nm, arr in (("Wqkv", Wqkv_), ("Wo", Wo_), ("Wfc", Wfc_), ("Wproj", Wproj_), ("Wlm", Wlm_)):
            loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
        CACHE_N = 2 * heads * seq * head_dim
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{loads}    dut.mem_ids[0] = {tok};
    dut.mem_pos[0] = {p};
    for (integer i = 0; i < {CACHE_N}; i = i + 1) dut.mem_kv_cache[i] = 0;
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk); @(posedge clk);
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
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=300, cwd=d)
        got = [int(m.group(1)) for m in re.finditer(r"AM (-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"heads={heads}: got {got} exp {exp.tolist()}"
    print("SINGLE-LAYER MODEL OK")


def test_token_loop_model():
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    heads, head_dim, seq, V, seed = 2, 4, 6, 8, 3
    model, H, VV, hd, sq, hdim = _single_layer(heads, head_dim, seq, V, seed)
    rng = np.random.default_rng(seed)
    wte_arr = rng.integers(-8, 9, size=(V, H)).astype(np.int64)
    Wqkv_ = rng.integers(-4, 5, size=(H, 3 * H)).astype(np.int64)
    Wo_ = rng.integers(-4, 5, size=(H, H)).astype(np.int64)
    Wfc_ = rng.integers(-4, 5, size=(H, 4 * H)).astype(np.int64)
    Wproj_ = rng.integers(-4, 5, size=(4 * H, H)).astype(np.int64)
    Wlm_ = rng.integers(-4, 5, size=(H, V)).astype(np.int64)
    tok0 = 3
    NTOK = 2
    # numpy golden: run the model NTOK times, persisting the KV cache + advancing pos
    params = {'wte': wte_arr}
    mem = {'kv_cache': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
    toks = [tok0]
    inps = {'Wqkv': Wqkv_, 'Wo': Wo_, 'Wfc': Wfc_, 'Wproj': Wproj_, 'Wlm': Wlm_}
    for t in range(NTOK):
        inps['ids'] = np.array([[toks[-1]]])
        inps['pos'] = np.array([t])
        toks.append(int(ref.evaluate(model, inps, params, mem)['am'][0]))
    exp = toks  # [tok0, tok1, tok2]
    rom_files = {}
    top = emit_top(model, params, auto_systolic=True, max_pes=16, rom_files=rom_files)
    rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=params, rom_files=rom_files)
    loads = ""
    for nm, arr in (("Wqkv", Wqkv_), ("Wo", Wo_), ("Wfc", Wfc_), ("Wproj", Wproj_), ("Wlm", Wlm_)):
        loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
    CACHE_N = 2 * heads * seq * head_dim
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{loads}    dut.mem_ids[0] = {tok0};
    dut.mem_pos[0] = 0;
    for (integer i = 0; i < {CACHE_N}; i = i + 1) dut.mem_kv_cache[i] = 0;
    rst_n=0; #20; rst_n=1;
    for (integer t = 0; t < {NTOK}; t = t + 1) begin
      @(posedge clk); start=1; @(posedge clk); start=0;
      wait(done); @(posedge clk);
      dut.mem_ids[0] = dut.out_am;
      dut.mem_pos[0] = dut.mem_pos[0] + 1;
      $display("TOK%0d %0d", t, dut.out_am);
    end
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
        o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=300, cwd=d)
    got = [int(m.group(1)) for m in re.finditer(r"TOK\d+ (-?\d+)", o.stdout)]
    assert got == exp[1:], f"got {got} exp {exp[1:]}"
    print("TOKEN-LOOP MODEL OK")


def test_two_layer_model():
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    from gatecraft.gir import matmul, Systolic, requantize, gelu, residual, layernorm, embedding, argmax, fixed_accumulator, fixed_product
    from gatecraft.backends.top import emit_top

    def block(prefix, x, heads, head_dim, seq, fmt, acc, pos, cache, Wqkv, Wo, Wfc, Wproj):
        H = heads * head_dim
        ln1 = layernorm(f'{prefix}_ln1', x, fmt)
        qkv = matmul(f'{prefix}_qkv', Tensor(f'{prefix}_ln1', [1, H], fmt), Wqkv, acc, attrs={'k': H}, systolic=Systolic(1, 4))
        q = gslice(f'{prefix}_q', Tensor(f'{prefix}_qkv', [1, 3*H], acc), acc, [0], [H], [1])
        k = gslice(f'{prefix}_k', Tensor(f'{prefix}_qkv', [1, 3*H], acc), acc, [H], [2*H], [1])
        v = gslice(f'{prefix}_v', Tensor(f'{prefix}_qkv', [1, 3*H], acc), acc, [2*H], [3*H], [1])
        q_f = requantize(f'{prefix}_q_f', Tensor(f'{prefix}_q', [1, H], acc), fmt)
        k_f = requantize(f'{prefix}_k_f', Tensor(f'{prefix}_k', [1, H], acc), fmt)
        v_f = requantize(f'{prefix}_v_f', Tensor(f'{prefix}_v', [1, H], acc), fmt)
        q_r = reshape(f'{prefix}_q_r', Tensor(f'{prefix}_q_f', [1, H], fmt), fmt, [heads, head_dim])
        k_r = reshape(f'{prefix}_k_r', Tensor(f'{prefix}_k_f', [1, H], fmt), fmt, [heads, head_dim])
        v_r = reshape(f'{prefix}_v_r', Tensor(f'{prefix}_v_f', [1, H], fmt), fmt, [heads, head_dim])
        kw = kv_write(f'{prefix}_kw', Tensor(f'{prefix}_k_r', [heads, head_dim], fmt), Tensor(f'{prefix}_v_r', [heads, head_dim], fmt),
                      cache, fmt, seq, heads, head_dim, pos)
        a = kv_attention(f'{prefix}_A', Tensor(f'{prefix}_q_r', [heads, head_dim], fmt), cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 6)
        a_flat = reshape(f'{prefix}_a_flat', Tensor(f'{prefix}_A', [heads, head_dim], fmt), fmt, [1, H])
        proj = matmul(f'{prefix}_proj', Tensor(f'{prefix}_a_flat', [1, H], fmt), Wo, acc, attrs={'k': H}, systolic=Systolic(1, 4))
        proj_q = requantize(f'{prefix}_proj_q', Tensor(f'{prefix}_proj', [1, H], acc), fmt)
        attn_res = residual(f'{prefix}_attn_res', Tensor(f'{prefix}_proj_q', [1, H], fmt), x, fmt)
        ln2 = layernorm(f'{prefix}_ln2', Tensor(f'{prefix}_attn_res', [1, H], fmt), fmt)
        fc = matmul(f'{prefix}_fc', Tensor(f'{prefix}_ln2', [1, H], fmt), Wfc, acc, attrs={'k': H}, systolic=Systolic(1, 4))
        fc_q = requantize(f'{prefix}_fc_q', Tensor(f'{prefix}_fc', [1, 4*H], acc), fmt)
        g = gelu(f'{prefix}_g', Tensor(f'{prefix}_fc_q', [1, 4*H], fmt), fmt)
        proj2 = matmul(f'{prefix}_proj2', Tensor(f'{prefix}_g', [1, 4*H], fmt), Wproj, acc, attrs={'k': 4*H}, systolic=Systolic(1, 4))
        proj2_q = requantize(f'{prefix}_proj2_q', Tensor(f'{prefix}_proj2', [1, H], acc), fmt)
        out = residual(f'{prefix}_out', Tensor(f'{prefix}_proj2_q', [1, H], fmt), Tensor(f'{prefix}_attn_res', [1, H], fmt), fmt)
        return [ln1, qkv, q, k, v, q_f, k_f, v_f, q_r, k_r, v_r, kw, a, a_flat, proj, proj_q,
                attn_res, ln2, fc, fc_q, g, proj2, proj2_q, out], Tensor(f'{prefix}_out', [1, H], fmt)

    for (heads, head_dim, seq, V, seed) in ((2, 4, 6, 8, 3), (1, 4, 6, 8, 9)):
        H = heads * head_dim
        fmt = Fixed(8, 4, True)
        acc = fixed_accumulator(fixed_product(fmt, fmt), H)
        ids = Tensor('ids', [1, 1], Fixed(3, 0, False))
        wte = Memory('wte', V * H, fmt, purpose='embedding')
        pos = Tensor('pos', [1], Fixed(3, 0, False))
        cache0 = Memory('kv_cache0', 2 * heads * seq * head_dim, fmt, purpose='kv')
        cache1 = Memory('kv_cache1', 2 * heads * seq * head_dim, fmt, purpose='kv')
        Wqkv0 = Tensor('Wqkv0', [H, 3*H], fmt); Wo0 = Tensor('Wo0', [H, H], fmt)
        Wfc0 = Tensor('Wfc0', [H, 4*H], fmt); Wproj0 = Tensor('Wproj0', [4*H, H], fmt)
        Wqkv1 = Tensor('Wqkv1', [H, 3*H], fmt); Wo1 = Tensor('Wo1', [H, H], fmt)
        Wfc1 = Tensor('Wfc1', [H, 4*H], fmt); Wproj1 = Tensor('Wproj1', [4*H, H], fmt)
        Wlm = Tensor('Wlm', [H, V], fmt)
        emb = embedding('emb', ids, wte, fmt, V, H)
        n0, o0 = block('b0', Tensor('emb', [1, H], fmt), heads, head_dim, seq, fmt, acc, pos, cache0, Wqkv0, Wo0, Wfc0, Wproj0)
        n1, o1 = block('b1', o0, heads, head_dim, seq, fmt, acc, pos, cache1, Wqkv1, Wo1, Wfc1, Wproj1)
        logits = matmul('logits', o1, Wlm, acc, attrs={'k': H}, systolic=Systolic(1, 4))
        am = argmax('am', Tensor('logits', [1, V], acc), Fixed(3, 0, False))
        nodes = [emb] + n0 + n1 + [logits, am]
        mod = Module('m', inputs=[ids, Wqkv0, Wo0, Wfc0, Wproj0, Wqkv1, Wo1, Wfc1, Wproj1, Wlm, pos],
                     outputs=[Tensor('am', [1], Fixed(3, 0, False))], memories=[wte, cache0, cache1], nodes=nodes)
        model = Model('m', [mod])
        rng = np.random.default_rng(seed)
        wte_arr = rng.integers(-8, 9, size=(V, H)).astype(np.int64)
        W = {}
        for nm, shp in (('Wqkv0', (H, 3*H)), ('Wo0', (H, H)), ('Wfc0', (H, 4*H)), ('Wproj0', (4*H, H)),
                        ('Wqkv1', (H, 3*H)), ('Wo1', (H, H)), ('Wfc1', (H, 4*H)), ('Wproj1', (4*H, H)), ('Wlm', (H, V))):
            W[nm] = rng.integers(-4, 5, size=shp).astype(np.int64)
        tok, p = 3, seq - 1
        params = {'wte': wte_arr}
        mem = {'kv_cache0': np.zeros((2, heads, seq, head_dim), dtype=np.int64),
               'kv_cache1': np.zeros((2, heads, seq, head_dim), dtype=np.int64)}
        inps = {'ids': np.array([[tok]]), 'pos': np.array([p])}
        inps.update(W)
        exp = ref.evaluate(model, inps, params, mem)['am'].flatten()
        rom_files = {}
        top = emit_top(model, params, auto_systolic=True, max_pes=16, rom_files=rom_files)
        rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=params, rom_files=rom_files)
        loads = ""
        for nm, arr in W.items():
            loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(arr.flatten())) + "\n"
        CACHE_N = 2 * heads * seq * head_dim
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [2:0] out_idx;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  initial begin
{loads}    dut.mem_ids[0] = {tok};
    dut.mem_pos[0] = {p};
    for (integer i = 0; i < {CACHE_N}; i = i + 1) begin dut.mem_kv_cache0[i] = 0; dut.mem_kv_cache1[i] = 0; end
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1; @(posedge clk); start=0;
    wait(done); @(posedge clk); @(posedge clk);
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
            for i, (kk, vv2) in enumerate(rtl.items()):
                p = os.path.join(d, f"mod_{i}.v"); open(p, "w").write(vv2); files.append(p)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            files.append(os.path.join(d, "tb.v"))
            r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
            o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=300, cwd=d)
        got = [int(m.group(1)) for m in re.finditer(r"AM (-?\d+)", o.stdout)]
        assert got == exp.tolist(), f"heads={heads}: got {got} exp {exp.tolist()}"
    print("TWO-LAYER MODEL OK")


if __name__ == "__main__":
    test_single_layer_model()
    test_token_loop_model()
    test_two_layer_model()
    print("ALL CHECKS PASSED")
