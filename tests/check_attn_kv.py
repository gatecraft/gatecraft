# tests/check_attn_kv.py
#
# Cached-attention (KV-cache) primitive.
# 
# The unit-level module :func:`gatecraft.backends.rtl_backend._emit_attn_kv`
# holds a persistent ``K``/``V`` cache and computes the causal attention of a
# single new token over the growing window (vector dot products + PWL softmax +
# weighted sum).  Verified bit-exact against the numpy reference under iverilog.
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

from gatecraft.backends.rtl_backend import _emit_attn_kv
from gatecraft.gir import Fixed, ceil_log2
from gatecraft.luts import pwl_exp_table, geo_recip_table, pwl_exp_eval, geo_pwl_eval


def _iverilog():
    c = shutil.which("iverilog")
    if c:
        return c
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", "iverilog")
    return cand if os.path.isfile(cand) else None


def kv_attn_ref(Q, K, V, pos, Kc, Vc, W=16, F=8, scale_int=None):
    """numpy golden: append K/V at pos, then causal attention over 0..pos."""
    H = len(Q)
    lo = -(1 << (W - 1)); hi = (1 << (W - 1)) - 1
    if scale_int is None:
        scale_int = 1 << (2 * F)
    Kc = [list(r) for r in Kc]; Vc = [list(r) for r in Vc]
    Kc[pos] = list(K); Vc[pos] = list(V)
    scores = []
    for j in range(pos + 1):
        acc = sum(int(Q[h]) * int(Kc[j][h]) for h in range(H))
        scores.append(max(lo, min(hi, (acc * scale_int) >> (3 * F))))
    m = max(scores)
    exp_tab = pwl_exp_table(Fixed(W, F, True))
    e = [int(pwl_exp_eval(s - m, exp_tab)) for s in scores]
    S = sum(e)
    recip_tab = geo_recip_table(F)
    inv = int(geo_pwl_eval(S, recip_tab, 0, 1 << (2 * F)))
    p = [max(0, min(hi, (ee * inv) >> F)) for ee in e]
    out = []
    for h in range(H):
        acc = sum(int(p[j]) * int(Vc[j][h]) for j in range(pos + 1))
        out.append(max(lo, min(hi, acc >> F)))
    return out


def _simulate(src, Q, K, V, pos, Kc, Vc, T, H, W=16):
    iverilog = _iverilog()
    if not iverilog:
        return None
    TH = T * H
    PW = max(1, ceil_log2(T)); KW = max(1, ceil_log2(2 * TH))
    AW = max(1, ceil_log2(3 * H)); CW = max(1, ceil_log2(H))
    qk = "\n".join(f"    @(posedge clk); qk_we<=1; qk_addr<={i}; qk_din<={int(v)};"
                   for i, v in enumerate(list(Q) + list(K) + list(V)))
    kv = "\n".join(f"    @(posedge clk); kv_we<=1; kv_addr<={i}; kv_din<={int(v)};"
                   for i, v in enumerate(list(np.asarray(Kc).flatten()) + list(np.asarray(Vc).flatten())))
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg [{PW-1}:0] pos={pos};
  reg qk_we=0; reg [{AW-1}:0] qk_addr=0; reg signed [{W-1}:0] qk_din=0;
  reg kv_we=0; reg [{KW-1}:0] kv_addr=0; reg signed [{W-1}:0] kv_din=0;
  reg [{CW-1}:0] c_addr=0; wire signed [{W-1}:0] c_dout;
  attn_kv dut(.clk(clk),.rst_n(rst_n),.start(start),.pos(pos),
    .qk_we(qk_we),.qk_addr(qk_addr),.qk_din(qk_din),
    .kv_we(kv_we),.kv_addr(kv_addr),.kv_din(kv_din),
    .c_addr(c_addr),.c_dout(c_dout),.done(done));
  always #5 clk=~clk;
  initial begin
    rst_n=0; #20; rst_n=1;
{kv}
    @(posedge clk); kv_we<=0;
{qk}
    @(posedge clk); qk_we<=0;
    @(posedge clk); start<=1; @(posedge clk); start<=0;
    wait(done);
    @(posedge clk);
    for (int i=0;i<{H};i=i+1) begin c_addr<=i; #1; $display("S %0d %0d", i, c_dout); end
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        v, t = os.path.join(d, "d.v"), os.path.join(d, "tb.v")
        open(v, "w").write(src)
        open(t, "w").write(tb)
        r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"), v, t],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("iverilog failed:\n" + r.stderr[-1500:])
        o = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=120)
    vals = {}
    for m in re.finditer(r"S\s+(-?\d+)\s+(-?\d+)", o.stdout):
        vals[int(m.group(1))] = int(m.group(2))
    return [vals.get(i) for i in range(H)]


def test_kv_cache_bit_exact():
    for (T, H, seed, scale_int) in ((4, 4, 1, None), (4, 8, 2, None),
                                    (6, 4, 3, 1 << 11), (8, 8, 4, 1 << 10)):
        rng = np.random.default_rng(seed)
        Q = rng.integers(-16, 17, size=(H,)).astype(np.int64)
        K = rng.integers(-16, 17, size=(H,)).astype(np.int64)
        V = rng.integers(-16, 17, size=(H,)).astype(np.int64)
        Kc = rng.integers(-16, 17, size=(T, H)).astype(np.int64)
        Vc = rng.integers(-16, 17, size=(T, H)).astype(np.int64)
        pos = T - 1
        expected = kv_attn_ref(Q, K, V, pos, Kc, Vc, scale_int=scale_int)
        src = _emit_attn_kv("attn_kv", T, H, scale_int=scale_int)
        got = _simulate(src, Q, K, V, pos, Kc, Vc, T, H)
        if got is None:
            print("test_kv_cache_bit_exact SKIPPED (iverilog not found)")
            return
        assert got == expected, f"T={T} H={H} scale={scale_int}: got {got} expected {expected}"
    print("ALL KV-CACHE (cached attention) CHECKS PASSED")


if __name__ == "__main__":
    test_kv_cache_bit_exact()
