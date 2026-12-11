# tests/check_rotary.py
#
# RoPE (rotary), eq, and where datapath checks: the emitted RTL must compute
# the real datapath (not a control skeleton) and match the bit-exact
# reference, and the ISIR specs must carry the datapath properties.
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

_OSS_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin")
if os.path.isdir(_OSS_BIN):
    os.environ["PATH"] = _OSS_BIN + os.pathsep + os.environ.get("PATH", "")

import numpy as np

from gatecraft import ref
from gatecraft.backends import isir as isir_backend
from gatecraft.backends import rtl_backend
from gatecraft.gir import Fixed, Tensor, Module, Model, eq, where, rotary


def _iverilog():
    c = shutil.which("iverilog") or os.path.join(_OSS_BIN, "iverilog")
    return c if os.path.isfile(c) else None


def test_eq_where_specs_carry_datapath():
    fmt = Fixed(8, 0, True)
    a = Tensor("a", [3], fmt)
    b = Tensor("b", [3], fmt)
    c = Tensor("c", [3], Fixed(1, 0, False))
    m = Module("m", inputs=[a, b, c], nodes=[eq("E", a, b, Fixed(1, 0, False)),
                                             where("W", c, a, b, fmt)])
    model = Model("m", [m])
    specs = isir_backend.emit_isir(model)
    eq_doc = json.loads(specs["eq_E"])["module"]
    assert "(eq a b)" in " ".join(x for r in eq_doc["rules"] for x in r["action"]), \
        "eq spec must carry the (eq a b) datapath"
    wh_doc = json.loads(specs["where_W"])["module"]
    assert "(ite c a b)" in " ".join(x for r in wh_doc["rules"] for x in r["action"]), \
        "where spec must carry the (ite c a b) datapath"
    print("test_eq_where_specs_carry_datapath OK")


def test_eq_where_rtl_vs_reference():
    iv = _iverilog()
    if iv is None:
        print("test_eq_where_rtl_vs_reference SKIPPED (iverilog not found)")
        return
    fmt = Fixed(8, 0, True)
    a = Tensor("a", [3], fmt)
    b = Tensor("b", [3], fmt)
    c = Tensor("c", [3], Fixed(1, 0, False))
    m = Module("m", inputs=[a, b, c], nodes=[eq("E", a, b, Fixed(1, 0, False)),
                                             where("W", c, a, b, fmt)],
               outputs=[Tensor("E", [3], Fixed(1, 0, False)), Tensor("W", [3], fmt)])
    model = Model("m", [m])
    av = np.array([5, -3, 7], dtype=np.int64)
    bv = np.array([5, 4, -7], dtype=np.int64)
    cv = np.array([1, 0, 1], dtype=np.int64)
    exp = ref.evaluate(model, {"a": av, "b": bv, "c": cv})
    ev, wv = exp["E"], exp["W"]

    for key, vals, exp_vals, port in (("eq_E", bv, ev, "b"),
                                      ("where_W", av, wv, "a")):
        src = rtl_backend.emit_verilog_from_gir(model)[key]
        assert ("==" in src) if key == "eq_E" else ("?" in src and ":" in src), f"{key} datapath missing"
        inst = f"{key} dut(.clk(clk),.rst_n(rst_n),.start(start),.a(a),.b(b),.y(y),.done(done));" \
            if key == "eq_E" else \
            f"{key} dut(.clk(clk),.rst_n(rst_n),.start(start),.c(c),.a(a),.b(b),.y(y),.done(done));"
        y_decl = "wire [0:0] y;" if key == "eq_E" else "wire signed [7:0] y;"
        y_cmp = "y[0]" if key == "eq_E" else "y"
        tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg [0:0] c=0; reg signed [7:0] a=0, b=0; {y_decl}
  {inst}
  always #5 clk=~clk;
  integer i, mism;
  reg signed [7:0] av [0:2], bv [0:2], cvv [0:2], ev [0:2];
  initial begin
    av[0]={int(av[0])}; av[1]={int(av[1])}; av[2]={int(av[2])};
    bv[0]={int(bv[0])}; bv[1]={int(bv[1])}; bv[2]={int(bv[2])};
    cvv[0]={int(cv[0])}; cvv[1]={int(cv[1])}; cvv[2]={int(cv[2])};
    ev[0]={int(exp_vals[0])}; ev[1]={int(exp_vals[1])}; ev[2]={int(exp_vals[2])};
    mism=0; rst_n=0; a=0; b=0; c=0; start=0;
    #20; rst_n=1;
    @(negedge clk); start=1;
    @(negedge clk); start=0;
    for (i=0; i<3; i=i+1) begin
      @(negedge clk); a=av[i]; b=bv[i]; c=cvv[i];
      @(posedge clk); #1;
      if ({y_cmp} !== ev[i]) begin mism=mism+1; $display("MISMATCH i=%0d y=%h exp=%h", i, {y_cmp}, ev[i]); end
    end
    if (mism==0) $display("EQ_WHERE OK"); else $display("FAIL %0d", mism);
    $finish;
  end
endmodule
"""
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "d.v"), "w").write(src)
            open(os.path.join(d, "tb.v"), "w").write(tb)
            subprocess.run([iv, "-g2012", "-o", os.path.join(d, "s"),
                            os.path.join(d, "d.v"), os.path.join(d, "tb.v")],
                           check=True, capture_output=True, text=True)
            out = subprocess.run(["vvp", os.path.join(d, "s")],
                                 capture_output=True, text=True, timeout=60)
        assert "EQ_WHERE OK" in out.stdout, out.stdout + out.stderr
    print("test_eq_where_rtl_vs_reference OK")


def test_rotary_rtl_vs_reference():
    iv = _iverilog()
    if iv is None:
        print("test_rotary_rtl_vs_reference SKIPPED (iverilog not found)")
        return
    fmt = Fixed(8, 4, True)
    x = Tensor("X", [1, 4], fmt)
    pos = Tensor("pos", [1], Fixed(3, 0, False))
    m = Module("m", inputs=[x, pos], nodes=[rotary("R", x, x.dtype, pos=pos, base=2.0, max_seq=8)],
               outputs=[Tensor("R", [1, 4], fmt)])
    model = Model("m", [m])
    xv = np.array([[64, -48, 32, -16]], dtype=np.int64)     # Q4.4, rotates strongly at base=2
    expected = ref.evaluate(model, {"X": xv, "pos": np.array([[3]], dtype=np.int64)})["R"][0]

    src = rtl_backend.emit_verilog_from_gir(model)["rotary_R"]
    assert "cos_t" in src and "sin_t" in src and "clip_val" in src, "rotary datapath (LUT+clip) missing"

    exp_flat = [int(v) for v in expected]
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg signed [7:0] a=0; reg [2:0] pos=0; wire signed [7:0] y;
  rotary_R dut(.clk(clk),.rst_n(rst_n),.start(start),.a(a),.pos(pos),.y(y),.done(done));
  always #5 clk=~clk;
  integer i, k, j, mism;
  reg saw4;
  reg signed [7:0] xs [0:3]; reg signed [7:0] ev [0:3]; reg signed [7:0] got [0:3];
  initial begin
    xs[0]={int(xv[0][0])}; xs[1]={int(xv[0][1])}; xs[2]={int(xv[0][2])}; xs[3]={int(xv[0][3])};
    ev[0]={exp_flat[0]}; ev[1]={exp_flat[1]}; ev[2]={exp_flat[2]}; ev[3]={exp_flat[3]};
    mism=0; k=0; j=0; saw4=0; rst_n=0; a=0; pos=3; start=0;
    #20; rst_n=1;
    @(negedge clk); start=1;
    for (i=0; i<12; i=i+1) begin
      @(negedge clk);
      start=0;              // deassert as the load pipeline begins
      if (dut.fsm == 1 || dut.fsm == 2) begin a = xs[j]; j = j+1; end
      else a = 0;
      @(posedge clk); #1;
      if (dut.fsm == 4) begin got[k] = y; k = k+1; saw4 = 1; end        // y0 written (pre-fsm 3)
      else if (dut.fsm == 1 && saw4) begin got[k] = y; k = k+1; saw4 = 0; end // y1 written (pre-fsm 4)
      else if (dut.fsm == 5) begin got[k] = y; k = k+1; end             // final y1
    end
    for (i=0; i<4; i=i+1) if (got[i] !== ev[i]) begin mism=mism+1; $display("MISMATCH i=%0d y=%h exp=%h", i, got[i], ev[i]); end
    if (mism==0) $display("ROTARY OK"); else $display("FAIL %0d", mism);
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "d.v"), "w").write(src)
        open(os.path.join(d, "tb.v"), "w").write(tb)
        subprocess.run([iv, "-g2012", "-o", os.path.join(d, "s"),
                        os.path.join(d, "d.v"), os.path.join(d, "tb.v")],
                       check=True, capture_output=True, text=True)
        out = subprocess.run(["vvp", os.path.join(d, "s")],
                             capture_output=True, text=True, timeout=60)
    assert "ROTARY OK" in out.stdout, out.stdout + out.stderr
    print("test_rotary_rtl_vs_reference OK")


if __name__ == "__main__":
    test_eq_where_specs_carry_datapath()
    print("test_eq_where_specs_carry_datapath OK")
    test_eq_where_rtl_vs_reference()
    print("test_eq_where_rtl_vs_reference OK")
    test_rotary_rtl_vs_reference()
    print("test_rotary_rtl_vs_reference OK")
    print("ALL ROTARY/EQ/WHERE CHECKS PASSED")
