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
from gatecraft.frontend.onnx import load_onnx
from gatecraft.gir import (Fixed, Tensor, Memory, Module, Model, matmul, Systolic, requantize,
                           gelu, residual, layernorm, slice as gslice, reshape, kv_write,
                           kv_attention, embedding, argmax, add, fixed_accumulator, fixed_product)


def _block(prefix, x, heads, head_dim, seq, fmt, acc, pos, cache, Wqkv, bqkv, Wo, Wfc, bfc, Wproj):
    H = heads * head_dim
    ln1 = layernorm(f'{prefix}_ln1', x, fmt)
    qkv = matmul(f'{prefix}_qkv', Tensor(f'{prefix}_ln1', [1, H], fmt), Wqkv, acc, attrs={'k': H}, systolic=Systolic(1, 1))
    qkv_b = add(f'{prefix}_qkv_b', Tensor(f'{prefix}_qkv', [1, 3*H], acc), bqkv, acc)
    q = gslice(f'{prefix}_q', Tensor(f'{prefix}_qkv_b', [1, 3*H], acc), acc, [0], [H], [1])
    k = gslice(f'{prefix}_k', Tensor(f'{prefix}_qkv_b', [1, 3*H], acc), acc, [H], [2*H], [1])
    v = gslice(f'{prefix}_v', Tensor(f'{prefix}_qkv_b', [1, 3*H], acc), acc, [2*H], [3*H], [1])
    q_f = requantize(f'{prefix}_q_f', Tensor(f'{prefix}_q', [1, H], acc), fmt)
    k_f = requantize(f'{prefix}_k_f', Tensor(f'{prefix}_k', [1, H], acc), fmt)
    v_f = requantize(f'{prefix}_v_f', Tensor(f'{prefix}_v', [1, H], acc), fmt)
    q_r = reshape(f'{prefix}_q_r', Tensor(f'{prefix}_q_f', [1, H], fmt), fmt, [heads, head_dim])
    k_r = reshape(f'{prefix}_k_r', Tensor(f'{prefix}_k_f', [1, H], fmt), fmt, [heads, head_dim])
    v_r = reshape(f'{prefix}_v_r', Tensor(f'{prefix}_v_f', [1, H], fmt), fmt, [heads, head_dim])
    kw = kv_write(f'{prefix}_kw', Tensor(f'{prefix}_k_r', [heads, head_dim], fmt), Tensor(f'{prefix}_v_r', [heads, head_dim], fmt),
                  cache, fmt, seq, heads, head_dim, pos)
    a = kv_attention(f'{prefix}_A', Tensor(f'{prefix}_q_r', [heads, head_dim], fmt), cache, fmt, seq, heads, head_dim, pos, scale_int=1 << 16)
    a_flat = reshape(f'{prefix}_a_flat', Tensor(f'{prefix}_A', [heads, head_dim], fmt), fmt, [1, H])
    proj = matmul(f'{prefix}_proj', Tensor(f'{prefix}_a_flat', [1, H], fmt), Wo, acc, attrs={'k': H}, systolic=Systolic(1, 1))
    proj_q = requantize(f'{prefix}_proj_q', Tensor(f'{prefix}_proj', [1, H], acc), fmt)
    attn_res = residual(f'{prefix}_attn_res', Tensor(f'{prefix}_proj_q', [1, H], fmt), x, fmt)
    ln2 = layernorm(f'{prefix}_ln2', Tensor(f'{prefix}_attn_res', [1, H], fmt), fmt)
    fc = matmul(f'{prefix}_fc', Tensor(f'{prefix}_ln2', [1, H], fmt), Wfc, acc, attrs={'k': H}, systolic=Systolic(1, 1))
    fc_b = add(f'{prefix}_fc_b', Tensor(f'{prefix}_fc', [1, 4*H], acc), bfc, acc)
    fc_q = requantize(f'{prefix}_fc_q', Tensor(f'{prefix}_fc_b', [1, 4*H], acc), fmt)
    g = gelu(f'{prefix}_g', Tensor(f'{prefix}_fc_q', [1, 4*H], fmt), fmt)
    proj2 = matmul(f'{prefix}_proj2', Tensor(f'{prefix}_g', [1, 4*H], fmt), Wproj, acc, attrs={'k': 4*H}, systolic=Systolic(1, 1))
    proj2_q = requantize(f'{prefix}_proj2_q', Tensor(f'{prefix}_proj2', [1, H], acc), fmt)
    out = residual(f'{prefix}_out', Tensor(f'{prefix}_proj2_q', [1, H], fmt), Tensor(f'{prefix}_attn_res', [1, H], fmt), fmt)
    return [ln1, qkv, qkv_b, q, k, v, q_f, k_f, v_f, q_r, k_r, v_r, kw, a, a_flat, proj, proj_q,
            attn_res, ln2, fc, fc_b, fc_q, g, proj2, proj2_q, out], Tensor(f'{prefix}_out', [1, H], fmt)


def _build(seq):
    H = 2; heads = 2; head_dim = 1; V = 50257; P = 1024
    fmt = Fixed(16, 8, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), H)
    ids = Tensor('ids', [1, 1], Fixed(16, 0, False))
    pos = Tensor('pos', [1], Fixed(11, 0, False))
    wte = Memory('wte', V * H, fmt, purpose='embedding')
    wpe = Memory('wpe', P * H, fmt, purpose='embedding')
    cache0 = Memory('kv_cache0', 2 * heads * seq * head_dim, fmt, purpose='kv')
    cache1 = Memory('kv_cache1', 2 * heads * seq * head_dim, fmt, purpose='kv')
    Wqkv0 = Tensor('Wqkv0', [H, 3*H], fmt); bqkv0 = Tensor('bqkv0', [1, 3*H], acc)
    Wo0 = Tensor('Wo0', [H, H], fmt)
    Wfc0 = Tensor('Wfc0', [H, 4*H], fmt); bfc0 = Tensor('bfc0', [1, 4*H], acc)
    Wproj0 = Tensor('Wproj0', [4*H, H], fmt)
    Wqkv1 = Tensor('Wqkv1', [H, 3*H], fmt); bqkv1 = Tensor('bqkv1', [1, 3*H], acc)
    Wo1 = Tensor('Wo1', [H, H], fmt)
    Wfc1 = Tensor('Wfc1', [H, 4*H], fmt); bfc1 = Tensor('bfc1', [1, 4*H], acc)
    Wproj1 = Tensor('Wproj1', [4*H, H], fmt)
    Wlm = Tensor('Wlm', [H, V], fmt)
    emb_wte = embedding('emb_wte', ids, wte, fmt, V, H)
    emb_wpe = embedding('emb_wpe', pos, wpe, fmt, P, H)
    emb = add('emb', Tensor('emb_wte', [1, H], fmt), Tensor('emb_wpe', [1, H], fmt), fmt)
    n0, o0 = _block('b0', Tensor('emb', [1, H], fmt), heads, head_dim, seq, fmt, acc, pos, cache0, Wqkv0, bqkv0, Wo0, Wfc0, bfc0, Wproj0)
    n1, o1 = _block('b1', o0, heads, head_dim, seq, fmt, acc, pos, cache1, Wqkv1, bqkv1, Wo1, Wfc1, bfc1, Wproj1)
    lnf = layernorm('lnf', o1, fmt)
    logits = matmul('logits', Tensor('lnf', [1, H], fmt), Wlm, acc, attrs={'k': H}, systolic=Systolic(1, 1))
    am = argmax('am', Tensor('logits', [1, V], acc), Fixed(16, 0, False))
    nodes = [emb_wte, emb_wpe, emb] + n0 + n1 + [lnf, logits, am]
    mod = Module('m', inputs=[ids, pos, Wqkv0, bqkv0, Wo0, Wfc0, bfc0, Wproj0, Wqkv1, bqkv1, Wo1, Wfc1, bfc1, Wproj1, Wlm],
                 outputs=[Tensor('am', [1], Fixed(16, 0, False))],
                 memories=[wte, wpe, cache0, cache1], nodes=nodes)
    return Model('m', [mod]), H, heads, head_dim, V


def _weights(params):
    return {
        'Wqkv0': params['transformer.h.0.attn.c_attn.weight'],
        'bqkv0': params['transformer.h.0.attn.c_attn.bias'].reshape(1, -1),
        'Wo0': params['transformer.h.0.attn.c_proj.weight'],
        'Wfc0': params['transformer.h.0.mlp.c_fc.weight'],
        'bfc0': params['transformer.h.0.mlp.c_fc.bias'].reshape(1, -1),
        'Wproj0': params['transformer.h.0.mlp.c_proj.weight'],
        'Wqkv1': params['transformer.h.1.attn.c_attn.weight'],
        'bqkv1': params['transformer.h.0.attn.c_attn.bias'].reshape(1, -1),
        'Wo1': params['transformer.h.1.attn.c_proj.weight'],
        'Wfc1': params['transformer.h.1.mlp.c_fc.weight'],
        'bfc1': params['transformer.h.0.mlp.c_fc.bias'].reshape(1, -1),
        'Wproj1': params['transformer.h.1.mlp.c_proj.weight'],
        'Wlm': params['onnx::MatMul_530'],
    }


def test_real_kv_first_token():
    iverilog = shutil.which("iverilog")
    if not iverilog:
        return
    onnx_path = '/tmp/tiny-gpt2.onnx'
    if not os.path.exists(onnx_path):
        print("SKIP: /tmp/tiny-gpt2.onnx not found (re-export via scripts/export_hf_model.py)")
        return
    model_full, params = load_onnx(onnx_path, activation_fmt=Fixed(16, 8, True))
    model, H, heads, head_dim, V = _build(4)
    wmap = _weights(params)
    params_real = {'wte': params['transformer.wte.weight'], 'wpe': params['transformer.wpe.weight']}
    tok, p = 1, 0
    mem = {'kv_cache0': np.zeros((2, heads, 4, head_dim), dtype=np.int64),
           'kv_cache1': np.zeros((2, heads, 4, head_dim), dtype=np.int64)}
    inps = {'ids': np.array([[tok]]), 'pos': np.array([p])}
    inps.update(wmap)
    exp = ref.evaluate(model, inps, params_real, mem)['am'].flatten()
    logits_full = ref.evaluate(model_full, {'ids': np.array([[1, 2, 3, 4]], dtype=np.int64)}, params)['logits']
    exp_full = int(logits_full[0, 0].argmax())
    assert exp.tolist() == [exp_full], f'kv {exp.tolist()} vs full {exp_full}'

    rom_files = {}
    top = emit_top(model, params_real, auto_systolic=True, max_pes=16, rom_files=rom_files)
    rtl = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=16, params=params_real, rom_files=rom_files)
    loads = ""
    for nm, arr in wmap.items():
        loads += "\n".join(f"    dut.mem_{nm}[{i}] = {int(v2)};" for i, v2 in enumerate(np.asarray(arr).reshape(-1).astype(np.int64))) + "\n"
    CACHE_N = 2 * heads * 4 * head_dim
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [15:0] out_idx;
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
        o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=600, cwd=d)
    got = [int(m.group(1)) for m in re.finditer(r"AM (-?\d+)", o.stdout)]
    assert got == exp.tolist(), f"got {got} exp {exp.tolist()}"
    print("REAL tiny-gpt2 KV-DECODE FIRST TOKEN OK")


if __name__ == "__main__":
    test_real_kv_first_token()
    print("ALL CHECKS PASSED")
