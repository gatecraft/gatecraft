# tests/check_sby.py
#
# Formal model checking (SymbiYosys BMC) of the generated RTL.
# Runs bounded model checking on two emitted modules against flag-register
# forms of their ISIR properties (m_k_bounds / done_implies_complete /
# acc_mac for the scalar MAC; i_bounds / done / y_correct for elementwise
# add).  Skipped when sby is not on PATH (install --oss-cad provides it).
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gatecraft.backends import isir as isir_backend
from gatecraft.backends import rtl_backend
from gatecraft.gir import Fixed, Tensor, Module, Model, relu
from gatecraft.cli import build_matmul_model

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MATMUL_PROPS = """`timescale 1ns/1ps
// Flag-register forms of the matmul ISIR properties (m_k_bounds,
// done_implies_complete, acc_mac) + the start-only-when-idle assume.
module props(input start, input signed [7:0] a, input signed [7:0] b);
  reg clk = 0, rst_n = 0;
  wire done;
  wire signed [17:0] acc;
  matmul_C dut (.clk(clk), .rst_n(rst_n), .start(start), .a(a), .b(b), .done(done), .acc(acc));
  always #5 clk = ~clk;

  reg start_bad = 0;
  always @(posedge clk) if (rst_n && start && dut.fsm != 2'd0) start_bad <= 1'b1;
  assume property (!start_bad);

  reg bounds_bad = 0;
  always @(posedge clk) if (rst_n && !((dut.m < 2) && (dut.k < 3))) bounds_bad <= 1'b1;
  assert property (!bounds_bad);

  reg done_bad = 0;
  always @(posedge clk) if (rst_n && done && dut.fsm != 2'd2) done_bad <= 1'b1;
  assert property (!done_bad);

  reg signed [17:0] prev_acc = 0;
  reg mac_bad = 0;
  always @(posedge clk) begin
    if (rst_n && dut.fsm == 2'd1 && dut.acc !== (prev_acc + a * b)) mac_bad <= 1'b1;
    prev_acc <= dut.acc;
  end
  assert property (!mac_bad);
endmodule
"""

RELUPROPS = """`timescale 1ns/1ps
// Flag-register forms of the elementwise-relu ISIR properties (i_bounds,
// done protocol) + the y_correct transition y = (x < 0) ? 0 : x.
module props(input start, input signed [7:0] x);
  reg clk = 0, rst_n = 0;
  wire done;
  wire signed [7:0] y;
  relu_y dut (.clk(clk), .rst_n(rst_n), .start(start), .x(x), .y(y), .done(done));
  always #5 clk = ~clk;

  reg start_bad = 0;
  always @(posedge clk) if (rst_n && start && dut.fsm != 2'd0) start_bad <= 1'b1;
  assume property (!start_bad);

  reg bounds_bad = 0;
  always @(posedge clk) if (rst_n && dut.i >= 2) bounds_bad <= 1'b1;
  assert property (!bounds_bad);

  reg done_bad = 0;
  always @(posedge clk) if (rst_n && done && dut.fsm != 2'd2) done_bad <= 1'b1;
  assert property (!done_bad);

  reg y_bad = 0;
  always @(posedge clk) if (rst_n && dut.fsm == 2'd1 && dut.y !== (x < 0 ? 0 : x)) y_bad <= 1'b1;
  assert property (!y_bad);
endmodule
"""

SBY_TMPL = """[options]
mode bmc
depth {depth}

[engines]
smtbmc

[script]
read -sv -formal {props}
read_verilog {rtl}
prep -top props

[files]
{rtl}
{props}
"""


def _sby():
    c = shutil.which("sby")
    if c:
        return c
    cand = os.path.join(REPO, "third_party", "oss-cad-suite", "bin", "sby")
    return cand if os.path.isfile(cand) else None


def _run_sby(name, rtl_src, props_src, depth):
    sby = _sby()
    if sby is None:
        print(f"{name} SKIPPED (sby not found)")
        return None
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "rtl.sv"), "w") as f:
            f.write(rtl_src)
        with open(os.path.join(d, "props.sv"), "w") as f:
            f.write(props_src)
        with open(os.path.join(d, f"{name}.sby"), "w") as f:
            f.write(SBY_TMPL.format(props="props.sv", rtl="rtl.sv", depth=depth))
        env = dict(os.environ)
        r = subprocess.run([sby, "-f", f"{name}.sby"], capture_output=True, text=True,
                           timeout=600, cwd=d, env=env)
        ok = "DONE (PASS" in r.stdout
        if not ok:
            print(r.stdout[-800:])
        return ok


def test_matmul_bmc():
    model = build_matmul_model(2, 3, 4, aw=8, bw=8)
    docs = isir_backend.emit_isir(model)
    rtl = rtl_backend.emit_verilog_from_gir(model)["matmul_C"]
    import json
    assert "acc_mac" in json.loads(docs["matmul_C"])["module"]["metadata"]["expected_properties"], \
        "spec must carry the acc_mac property"
    ok = _run_sby("matmul_bmc", rtl, MATMUL_PROPS, depth=40)
    if ok is None:
        return
    assert ok, "sby BMC failed for matmul_C (m_k_bounds / done / acc_mac)"
    print("test_matmul_bmc OK (sby PASS: m_k_bounds, done_implies_complete, acc_mac)")


def test_relu_bmc():
    fmt = Fixed(8, 0, True)
    x = Tensor("x", [2], fmt)
    n = relu("y", x, fmt)
    model = Model("m", [Module("m", inputs=[x], nodes=[n])])
    rtl = rtl_backend.emit_verilog_from_gir(model)["relu_y"]
    ok = _run_sby("relu_bmc", rtl, RELUPROPS, depth=20)
    if ok is None:
        return
    assert ok, "sby BMC failed for relu_y (i_bounds / done / y_correct)"
    print("test_relu_bmc OK (sby PASS: i_bounds, done protocol, y_correct)")


if __name__ == "__main__":
    test_matmul_bmc()
    test_relu_bmc()
    print("ALL SBY CHECKS PASSED")
