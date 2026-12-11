# tests/check_activations.py
#
# Activation checks: gelu/silu/sigmoid (PWL) reference + attention decomposition.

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

from gatecraft import ref
from gatecraft.backends import rtl_backend
from gatecraft.frontend.graph import load_graph
from gatecraft.gir import Fixed, Model, Module, Tensor, gelu, silu, sigmoid


def test_activation_lut_rtl_and_reference():
    x = Tensor("x", [5], Fixed(8, 0, True))
    m = Module("act", inputs=[x], nodes=[
        gelu("g", x, x.dtype), silu("s", x, x.dtype), sigmoid("sg", x, x.dtype),
    ], outputs=[Tensor("g", [5], x.dtype), Tensor("s", [5], x.dtype), Tensor("sg", [5], x.dtype)])
    model = Model("act", [m])

    # RTL (from ISIR) emits one blackbox-LUT module per activation.
    v = rtl_backend.emit_verilog_from_gir(model)
    for k in ("gelu_g", "silu_s", "sigmoid_sg"):
        assert k in v and f"module {k}" in v[k], k
    assert "endmodule" in v["gelu_g"]

    # Reference is bit-identical to the PWL approximation (which the RTL emits).
    # (Uniform PWL segments are coarse at the F=0 knee, so we check bit-exactness
    # against pwl_eval rather than the exact float activation.)
    xq = np.array([-3, -1, 0, 1, 3], dtype=np.int64)
    out = ref.evaluate(model, {"x": xq})
    from gatecraft.luts import pwl_table, pwl_eval
    for k, op in (("g", "gelu"), ("s", "silu"), ("sg", "sigmoid")):
        exp = pwl_eval(xq, pwl_table(op, x.dtype), x.dtype)
        assert np.array_equal(out[k], exp), f"{k}: {out[k]} != {exp}"
    print("test_activation_lut_rtl_and_reference OK")


def test_streaming_rtl_y_driven():
    """The streaming op modules must drive their `y` output port (regression: the
    output port was undriven, so the RTL produced nothing)."""
    import shutil, subprocess, tempfile
    from gatecraft.luts import pwl_table, pwl_eval
    fmt = Fixed(16, 8, True)
    x = Tensor("X", [4], fmt)
    m = Module("m", inputs=[x], nodes=[gelu("G", x, x.dtype)],
               outputs=[Tensor("G", [4], x.dtype)])
    src = rtl_backend.emit_verilog_from_gir(Model("m", [m]))["gelu_G"]

    iverilog = shutil.which("iverilog")
    if not iverilog:
        cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "third_party", "oss-cad-suite", "bin", "iverilog")
        if os.path.isfile(cand):
            iverilog = cand
    if not iverilog:
        print("test_streaming_rtl_y_driven SKIPPED (iverilog not found)")
        return

    xv = np.array([512, -256, 0, 1024], dtype=np.int64)   # stream 4 elements
    ev = pwl_eval(xv, pwl_table("gelu", fmt), fmt)
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg signed [15:0] x=0; wire signed [15:0] y;
  gelu_G dut(.clk(clk),.rst_n(rst_n),.start(start),.x(x),.y(y),.done(done));
  always #5 clk=~clk;
  integer i, mism;
  reg signed [15:0] xv [0:3]; reg signed [15:0] ev [0:3];
  initial begin
    xv[0]={int(xv[0])}; xv[1]={int(xv[1])}; xv[2]={int(xv[2])}; xv[3]={int(xv[3])};
    ev[0]={int(ev[0])}; ev[1]={int(ev[1])}; ev[2]={int(ev[2])}; ev[3]={int(ev[3])};
    mism=0; rst_n=0; x=0; start=0;
    #20; rst_n=1;
    @(negedge clk); start=1;
    @(negedge clk); start=0;
    for (i=0; i<4; i=i+1) begin
      @(negedge clk); x = xv[i];
      @(posedge clk); #1;
      if (y !== ev[i]) begin mism=mism+1; $display("MISMATCH i=%0d y=%h exp=%h", i, y, ev[i]); end
    end
    if (mism==0) $display("STREAMING Y DRIVEN OK"); else $display("FAIL %0d", mism);
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "d.v"), "w").write(src)
        open(os.path.join(d, "tb.v"), "w").write(tb)
        subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"),
                        os.path.join(d, "d.v"), os.path.join(d, "tb.v")],
                       check=True, capture_output=True, text=True)
        out = subprocess.run(["vvp", os.path.join(d, "s")],
                             capture_output=True, text=True, timeout=60)
    assert "STREAMING Y DRIVEN OK" in out.stdout, out.stdout + out.stderr
    print("test_streaming_rtl_y_driven OK")


def test_attention_decomposition():
    qd = {"kind": "fixed", "width": 8, "frac": 4, "signed": True}
    spec = {
        "name": "attn",
        "inputs": [
            {"name": "q", "shape": [3, 4], "dtype": qd},
            {"name": "kt", "shape": [4, 3], "dtype": qd},
            {"name": "v", "shape": [3, 4], "dtype": qd},
        ],
        "outputs": ["out"],
        "nodes": [{"op": "attention", "name": "out", "inputs": ["q", "kt", "v"]}],
    }
    model, params = load_graph(spec)
    assert params == {}
    ops = [n.op for n in model.modules[0].nodes]
    assert ops == ["matmul", "scale", "requantize", "softmax", "matmul"], ops
    names = [n.name for n in model.modules[0].nodes]
    assert names == ["out_scores", "out_scaled", "out_scaled_rq", "out_probs", "out"], names

    q = np.array([[16, -8, 4, 0], [0, 16, -8, 4], [8, 0, 0, 16]], dtype=np.int64)   # Q3.4
    kt = np.array([[16, 0, 8], [-8, 16, 0], [4, -8, 0], [0, 4, 16]], dtype=np.int64)
    v = np.array([[16, 0, 0, 8], [0, 16, -8, 0], [8, 0, 16, 0]], dtype=np.int64)

    got = ref.evaluate(model, {"q": q, "kt": kt, "v": v})["out"]
    assert got.shape == (3, 4)

    # loose numeric check against a float (un-quantized-intermediate) reference
    f = 16.0
    qf, ktf, vf = q / f, kt / f, v / f
    scores = qf @ ktf
    p = np.exp(scores * 0.5 - (scores * 0.5).max(-1, keepdims=True))
    p = p / p.sum(-1, keepdims=True)
    out_f = p @ vf
    out_frac = model.modules[0].nodes[-1].dtype.frac
    got_f = got.astype(np.float64) / (2.0 ** out_frac)
    assert np.allclose(got_f, out_f, atol=0.5), (got_f, out_f)
    print("test_attention_decomposition OK")


if __name__ == "__main__":
    test_activation_lut_rtl_and_reference()
    test_attention_decomposition()
    test_streaming_rtl_y_driven()
    print("ALL CHECKS PASSED")
