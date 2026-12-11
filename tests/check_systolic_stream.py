# tests/check_systolic_stream.py
#
# Streamed-weight systolic array: the ``b`` weight is served tile-by-tile from
# a DRAM model (off-chip) through a ``K*C`` on-chip tile buffer instead of being
# baked as a full ``K*N`` ROM.
# 
# Exercises :func:`gatecraft.backends.rtl_backend._emit_systolic_stream` end to
# end under iverilog and checks bit-exactness against the numpy reference.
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
from gatecraft.gir import (Systolic, systolic_plan, Tensor, Fixed, matmul,
                           Module, Model, fixed_accumulator, fixed_product)


def _iverilog():
    c = shutil.which("iverilog")
    if c:
        return c
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", "iverilog")
    return cand if os.path.isfile(cand) else None


def _simulate(src, A, Bmat, M, K, N, R, C, acc_w):
    iverilog = _iverilog()
    if not iverilog:
        return None
    aN = M * K
    bN = K * N
    cN = M * N
    tile = K * C
    n_tiles = (N + C - 1) // C
    aaw = max(1, (aN - 1).bit_length())
    baw = max(1, (tile - 1).bit_length())
    caw = max(1, (cN - 1).bit_length())
    ntw = max(1, (n_tiles - 1).bit_length())
    bcw = max(1, tile.bit_length())

    av = "\n".join(f"    av[{i}]={int(v)};" for i, v in enumerate(A.flatten()))
    dr = "\n".join(f"    dram[{i}]={int(v)};" for i, v in enumerate(Bmat.flatten()))

    # the double-buffered emitter adds a b_buf port; wire it if present
    has_bbuf = "b_buf" in src
    bbuf_decl = " wire b_buf;" if has_bbuf else ""
    bbuf_conn = ",.b_buf(b_buf)" if has_bbuf else ""

    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg a_we=0; reg [{aaw-1}:0] a_addr=0; reg signed [7:0] a_din=0;
  reg b_we=0; reg [{baw-1}:0] b_addr=0; reg signed [7:0] b_din=0;
  wire signed [{acc_w-1}:0] c_dout; wire c_valid; wire [{caw-1}:0] c_out_idx; wire b_load;{bbuf_decl}
  matmul_C dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),
    .a_we(a_we),.a_addr(a_addr),.a_din(a_din),
    .b_we(b_we),.b_addr(b_addr),.b_din(b_din),
    .c_dout(c_dout),.c_valid(c_valid),.c_out_idx(c_out_idx),.b_load(b_load){bbuf_conn});
  always #5 clk=~clk;
  always @(posedge clk) if (c_valid) $display("S %0d %0d", c_out_idx, c_dout);

  // DRAM model: the full weight, off-chip.
  reg signed [7:0] dram [0:{bN-1}];

  // DMA: serve one K*C tile per b_load window.
  reg [{ntw-1}:0] dma_nt=0; reg [{bcw-1}:0] dma_e=0;
  always @(posedge clk) begin
    if (b_load) begin
      b_we <= 1; b_addr <= dma_e;
      b_din <= dram[(dma_e / {C}) * {N} + dma_nt * {C} + (dma_e % {C})];
      if (dma_e == {tile-1}) begin dma_e <= 0; dma_nt <= dma_nt + 1; end
      else dma_e <= dma_e + 1;
    end else b_we <= 0;
  end

  reg signed [7:0] av [0:{aN-1}]; integer i;
  initial begin
{av}
{dr}
    rst_n=0; #20; rst_n=1;
    for (i=0;i<{aN};i=i+1) begin @(posedge clk); a_we<=1; a_addr<=i; a_din<=av[i]; end
    @(posedge clk); a_we<=0; start<=1; @(posedge clk); start<=0;
    wait(done);
    @(posedge clk);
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
    return [vals.get(i) for i in range(cN)]


def _simulate_burst(src, A, Bmat, M, K, N, R, C, acc_w, burst):
    """Like :func:`_simulate` but drives ``burst`` weight entries per cycle."""
    iverilog = _iverilog()
    if not iverilog:
        return None
    aN = M * K
    bN = K * N
    cN = M * N
    tile = K * C
    tile_b = tile // burst
    n_tiles = (N + C - 1) // C
    aaw = max(1, (aN - 1).bit_length())
    baw = max(1, (tile_b - 1).bit_length())
    caw = max(1, (cN - 1).bit_length())
    ntw = max(1, (n_tiles - 1).bit_length())
    bcw = max(1, tile_b.bit_length())
    dw = burst * 8

    av = "\n".join(f"    av[{i}]={int(v)};" for i, v in enumerate(A.flatten()))
    dr = "\n".join(f"    dram[{i}]={int(v)};" for i, v in enumerate(Bmat.flatten()))
    has_bbuf = "b_buf" in src
    bbuf_decl = " wire b_buf;" if has_bbuf else ""
    bbuf_conn = ",.b_buf(b_buf)" if has_bbuf else ""
    concat = ", ".join(
        f"dram[((dma_e*{burst}+{b})/{C})*{N} + dma_nt*{C} + ((dma_e*{burst}+{b})%{C})]"
        for b in range(burst - 1, -1, -1))

    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg a_we=0; reg [{aaw-1}:0] a_addr=0; reg signed [7:0] a_din=0;
  reg b_we=0; reg [{baw-1}:0] b_addr=0; reg signed [{dw-1}:0] b_din=0;
  wire signed [{acc_w-1}:0] c_dout; wire c_valid; wire [{caw-1}:0] c_out_idx; wire b_load;{bbuf_decl}
  matmul_C dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),
    .a_we(a_we),.a_addr(a_addr),.a_din(a_din),
    .b_we(b_we),.b_addr(b_addr),.b_din(b_din),
    .c_dout(c_dout),.c_valid(c_valid),.c_out_idx(c_out_idx),.b_load(b_load){bbuf_conn});
  always #5 clk=~clk;
  always @(posedge clk) if (c_valid) $display("S %0d %0d", c_out_idx, c_dout);

  reg signed [7:0] dram [0:{bN-1}];
  reg [{ntw-1}:0] dma_nt=0; reg [{bcw-1}:0] dma_e=0;
  always @(posedge clk) begin
    if (b_load) begin
      b_we <= 1; b_addr <= dma_e;
      b_din <= {{{concat}}};
      if (dma_e == {tile_b-1}) begin dma_e <= 0; dma_nt <= dma_nt + 1; end
      else dma_e <= dma_e + 1;
    end else b_we <= 0;
  end

  reg signed [7:0] av [0:{aN-1}]; integer i;
  initial begin
{av}
{dr}
    rst_n=0; #20; rst_n=1;
    for (i=0;i<{aN};i=i+1) begin @(posedge clk); a_we<=1; a_addr<=i; a_din<=av[i]; end
    @(posedge clk); a_we<=0; start<=1; @(posedge clk); start<=0;
    wait(done);
    @(posedge clk);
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
    return [vals.get(i) for i in range(cN)]


def test_systolic_stream_bit_exact():
    for (M, K, N, R, C) in ((2, 4, 6, 2, 2), (3, 5, 4, 3, 2), (2, 6, 9, 2, 2)):
        fmt = Fixed(8, 0, True)
        acc = fixed_accumulator(fixed_product(fmt, fmt), K)
        a = Tensor("A", [M, K], fmt)
        b = Tensor("B", [K, N], fmt)
        n = matmul("C", a, b, acc, attrs={"k": K}, systolic=Systolic(R, C))
        mod = Module("mm", inputs=[a, b], outputs=[Tensor("C", [M, N], acc)], nodes=[n])
        model = Model("mm", [mod])
        rng = np.random.default_rng(200 + M + N + K)
        A = rng.integers(-4, 5, size=(M, K)).astype(np.int64)
        Bmat = rng.integers(-4, 5, size=(K, N)).astype(np.int64)
        expected = ref.evaluate(model, {"A": A, "B": Bmat})["C"].flatten().tolist()
        plan = systolic_plan(n)
        for emitter, label in ((rtl_backend._emit_systolic_stream, "single"),
                               (rtl_backend._emit_systolic_stream_db, "double")):
            src = emitter(mod, n, plan, params={"B": Bmat})
            got = _simulate(src, A, Bmat, M, K, N, R, C, acc.width)
            if got is None:
                print("test_systolic_stream_bit_exact SKIPPED (iverilog not found)")
                return
            assert got == expected, f"[{label}] M={M} K={K} N={N} R={R} C={C}: got {got} expected {expected}"
    print("ALL STREAMED-WEIGHT SYSTOLIC CHECKS PASSED (single + double buffered)")


def test_systolic_stream_burst():
    for (M, K, N, R, C) in ((2, 8, 6, 2, 2), (3, 8, 4, 3, 2)):
        fmt = Fixed(8, 0, True)
        acc = fixed_accumulator(fixed_product(fmt, fmt), K)
        a = Tensor("A", [M, K], fmt)
        b = Tensor("B", [K, N], fmt)
        n = matmul("C", a, b, acc, attrs={"k": K}, systolic=Systolic(R, C))
        mod = Module("mm", inputs=[a, b], outputs=[Tensor("C", [M, N], acc)], nodes=[n])
        model = Model("mm", [mod])
        rng = np.random.default_rng(500 + M + N + K)
        A = rng.integers(-4, 5, size=(M, K)).astype(np.int64)
        Bmat = rng.integers(-4, 5, size=(K, N)).astype(np.int64)
        expected = ref.evaluate(model, {"A": A, "B": Bmat})["C"].flatten().tolist()
        plan = systolic_plan(n)
        for burst in (2, 4):
            src = rtl_backend._emit_systolic_stream_db(mod, n, plan, params={"B": Bmat}, burst=burst)
            got = _simulate_burst(src, A, Bmat, M, K, N, R, C, acc.width, burst)
            if got is None:
                print("test_systolic_stream_burst SKIPPED (iverilog not found)")
                return
            assert got == expected, f"[burst={burst}] M={M} K={K} N={N}: got {got} expected {expected}"
    print("ALL BURST (multi-entry) STREAMED-WEIGHT SYSTOLIC CHECKS PASSED")


if __name__ == "__main__":
    test_systolic_stream_bit_exact()
    test_systolic_stream_burst()
