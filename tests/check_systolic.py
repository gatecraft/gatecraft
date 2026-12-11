# tests/check_systolic.py
#
# Systolic-array target: GIR ``Systolic`` hint + automated GEMM tiling.
# 
# ``Systolic(rows, cols, dataflow)`` is a declarative target; the compiler
# automates the mapping of ``C[M,N]=A[M,K]@B[K,N]`` onto the array (tile counts,
# per-tile latency, total cycles, PE utilization) and surfaces the plan in the
# ISIR spec metadata.
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

# Make the vendored OSS CAD Suite (iverilog/vvp/verilator/yosys) resolvable via
# PATH so standalone runs work even when the caller did not export PATH.
_OSS_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin")
if os.path.isdir(_OSS_BIN):
    os.environ["PATH"] = _OSS_BIN + os.pathsep + os.environ.get("PATH", "")

import numpy as np

from gatecraft.gir import (Systolic, systolic_plan, Tensor, Fixed, matmul,
                           Module, Model, fixed_accumulator, fixed_product)
from gatecraft.backends import isir as isir_backend
from gatecraft.frontend.graph import load_graph


def test_systolic_plan_divisible():
    p = Systolic(16, 16, "weight_stationary").plan(128, 256, 64)
    assert (p.m_tiles, p.n_tiles, p.k_steps) == (8, 4, 256)
    assert p.tile_latency == 256 + 32
    assert p.cycles == 8 * 4 * 288
    assert abs(p.pe_utilization - 1.0) < 1e-9


def test_systolic_plan_padded_edges():
    p = Systolic(16, 16).plan(100, 128, 50)
    assert p.m_tiles == 7 and p.n_tiles == 4
    assert abs(p.pe_utilization - (100 * 50) / (7 * 16 * 4 * 16)) < 1e-9


def test_systolic_plan_via_node():
    fmt = Fixed(8, 0, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), 256)
    a = Tensor("A", [128, 256], fmt)
    b = Tensor("B", [256, 64], fmt)
    n = matmul("C", a, b, acc, attrs={"k": 256}, systolic=Systolic(16, 16))
    p = systolic_plan(n)
    assert p.m_tiles == 8 and p.n_tiles == 4 and p.cycles == 9216


def test_systolic_reaches_isir_metadata():
    # direct Systolic object
    fmt = Fixed(8, 0, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), 256)
    a = Tensor("A", [128, 256], fmt)
    b = Tensor("B", [256, 64], fmt)
    n = matmul("C", a, b, acc, attrs={"k": 256}, systolic=Systolic(16, 16, "weight_stationary"))
    mod = Module("mm", inputs=[a, b], outputs=[Tensor("C", [128, 64], acc)], nodes=[n])
    meta = json.loads(isir_backend.emit_isir(Model("mm", [mod]))["matmul_C"])["module"]["metadata"]["gatecraft"]
    assert meta["systolic"]["grid"] == [16, 16]
    assert meta["systolic"]["tiles"] == {"m": 8, "n": 4, "k_steps": 256}
    assert meta["systolic"]["cycles"] == 9216

    # JSON frontend (dict attrs -> Systolic)
    spec = {
        "name": "mm",
        "inputs": [{"name": "A", "shape": [128, 256], "dtype": "int8"},
                   {"name": "B", "shape": [256, 64], "dtype": "int8"}],
        "outputs": ["C"],
        "nodes": [{"op": "matmul", "name": "C", "inputs": ["A", "B"],
                   "attrs": {"k": 256, "systolic": {"rows": 16, "cols": 16, "dataflow": "output_stationary"}}}],
    }
    model, _ = load_graph(spec)
    meta2 = json.loads(isir_backend.emit_isir(model)["matmul_C"])["module"]["metadata"]["gatecraft"]
    assert meta2["systolic"]["dataflow"] == "output_stationary"


def _simulate(src, A, B, M, K, N, B_batch, acc_w):
    import shutil, subprocess, tempfile, re
    iverilog = shutil.which("iverilog")
    if not iverilog:
        cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "third_party", "oss-cad-suite", "bin", "iverilog")
        if os.path.isfile(cand):
            iverilog = cand
    if not iverilog:
        return None
    aa = "\n".join(f"    av[{i}]={int(v)};" for i, v in enumerate(A.flatten()))
    bb = "\n".join(f"    bv[{i}]={int(v)};" for i, v in enumerate(B.flatten()))
    aN, bN = B_batch * M * K, B_batch * K * N
    cN = B_batch * M * N
    aaw = max(1, (aN - 1).bit_length())
    baw = max(1, (bN - 1).bit_length())
    caw = max(1, (cN - 1).bit_length())
    streaming = "c_valid" in src
    if streaming:
        # output-stationary: streams c_dout/c_valid/c_out_idx
        conns = (".clk(clk),.rst_n(rst_n),.start(start),.done(done),"
                 ".a_we(a_we),.a_addr(a_addr),.a_din(a_din),.b_we(b_we),.b_addr(b_addr),.b_din(b_din),"
                 ".c_dout(c_dout),.c_valid(c_valid),.c_out_idx(c_out_idx)")
        decl = (f"  reg a_we=0; reg [{aaw-1}:0] a_addr=0; reg signed [7:0] a_din=0;\n"
                f"  reg b_we=0; reg [{baw-1}:0] b_addr=0; reg signed [7:0] b_din=0;\n"
                f"  wire signed [{acc_w-1}:0] c_dout; wire c_valid; wire [{caw-1}:0] c_out_idx;")
        collect = (f"  always @(posedge clk) if (c_valid) $display(\"S %0d %0d\", c_out_idx, c_dout);")
        dump = ""
    else:
        conns = (".clk(clk),.rst_n(rst_n),.start(start),.done(done),"
                 ".a_we(a_we),.a_addr(a_addr),.a_din(a_din),.b_we(b_we),.b_addr(b_addr),.b_din(b_din),"
                 ".c_addr(c_addr),.c_dout(c_dout)")
        decl = (f"  reg a_we=0; reg [{aaw-1}:0] a_addr=0; reg signed [7:0] a_din=0;\n"
                f"  reg b_we=0; reg [{baw-1}:0] b_addr=0; reg signed [7:0] b_din=0;\n"
                f"  reg [{caw-1}:0] c_addr=0; wire signed [{acc_w-1}:0] c_dout;")
        collect = ""
        dump = "\n".join(f"    c_addr={i}; #1; $display(\"C %0d\", c_dout);" for i in range(cN))
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
{decl}
  matmul_C dut({conns});
  always #5 clk=~clk;
{collect}
  reg signed [7:0] av [0:{aN-1}]; reg signed [7:0] bv [0:{bN-1}]; integer i;
  initial begin
{aa}
{bb}
    rst_n=0; #20; rst_n=1;
    for (i=0;i<{aN};i=i+1) begin @(posedge clk); a_we<=1; a_addr<=i; a_din<=av[i]; end
    for (i=0;i<{bN};i=i+1) begin @(posedge clk); b_we<=1; b_addr<=i; b_din<=bv[i]; end
    @(posedge clk); a_we<=0; b_we<=0; start<=1; @(posedge clk); start<=0;
    wait(done);
    @(posedge clk);  // let the final streamed element settle
{dump}
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        v, t = os.path.join(d, "d.v"), os.path.join(d, "tb.v")
        open(v, "w").write(src)
        open(t, "w").write(tb)
        subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"), v, t],
                       check=True, capture_output=True, text=True)
        r = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True, text=True, timeout=60)
    if streaming:
        vals = {}
        for m in re.finditer(r"S\s+(-?\d+)\s+(-?\d+)", r.stdout):
            vals[int(m.group(1))] = int(m.group(2))
        return [vals.get(i) for i in range(cN)]
    return [int(m.group(1)) for m in re.finditer(r"C\s+(-?\d+)", r.stdout)]


def test_systolic_rtl_bit_exact():
    from gatecraft import ref
    from gatecraft.backends import rtl_backend
    # (B, M, K, N, R, C): 2D, outer-tiled, and batched (B>1) GEMMs.
    for (B, M, K, N, R, C) in ((1, 2, 4, 2, 2, 2), (1, 3, 5, 2, 3, 2),
                               (1, 5, 6, 4, 2, 2), (2, 3, 4, 2, 2, 2)):
        for df in ("output_stationary", "weight_stationary"):
            fmt = Fixed(8, 0, True)
            acc = fixed_accumulator(fixed_product(fmt, fmt), K)
            a_shape = [M, K] if B == 1 else [B, M, K]
            b_shape = [K, N] if B == 1 else [B, K, N]
            out_shape = [M, N] if B == 1 else [B, M, N]
            a = Tensor("A", a_shape, fmt)
            b = Tensor("B", b_shape, fmt)
            n = matmul("C", a, b, acc, attrs={"k": K}, systolic=Systolic(R, C, df))
            mod = Module("mm", inputs=[a, b], outputs=[Tensor("C", out_shape, acc)], nodes=[n])
            model = Model("mm", [mod])
            rng = np.random.default_rng(100 + B + M + N + K + R + C + (0 if df == "output_stationary" else 1000))
            A = rng.integers(-4, 5, size=a_shape).astype(np.int64)
            Bmat = rng.integers(-4, 5, size=b_shape).astype(np.int64)
            expected = ref.evaluate(model, {"A": A, "B": Bmat})["C"].flatten().tolist()
            src = rtl_backend.emit_verilog_from_gir(model)["matmul_C"]
            got = _simulate(src, A, Bmat, M, K, N, B, acc.width)
            if got is None:
                print(f"test_systolic_rtl_bit_exact SKIPPED for {df} B={B} {M}x{N}x{K} on {R}x{C} (iverilog not found)")
                continue
            assert got == expected, f"{df} B={B} {M}x{N}x{K} on {R}x{C}: RTL {got} != ref {expected}"


def test_auto_systolic_grid():
    from gatecraft.gir import auto_systolic
    # small GEMM -> grid matches the output (no wasted PEs)
    s = auto_systolic(4, 2, 6, 256)
    assert (s.rows, s.cols) == (4, 6)
    # large GEMM -> capped at sqrt(256)=16 per dim
    s = auto_systolic(128, 768, 128, 256)
    assert (s.rows, s.cols) == (16, 16)
    # huge N (LM head) -> capped at 16
    s = auto_systolic(4, 2, 50257, 256)
    assert (s.rows, s.cols) == (4, 16)


if __name__ == "__main__":
    test_systolic_plan_divisible()
    print("test_systolic_plan_divisible OK")
    test_systolic_plan_padded_edges()
    print("test_systolic_plan_padded_edges OK")
    test_systolic_plan_via_node()
    print("test_systolic_plan_via_node OK")
    test_systolic_reaches_isir_metadata()
    print("test_systolic_reaches_isir_metadata OK")
    test_auto_systolic_grid()
    print("test_auto_systolic_grid OK")
    test_systolic_rtl_bit_exact()
    print("test_systolic_rtl_bit_exact OK")
    print("ALL SYSTOLIC CHECKS PASSED")
