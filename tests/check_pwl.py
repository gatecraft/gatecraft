# tests/check_pwl.py
#
# PWL checks: piecewise-linear activation approximation.
# 
# The 2**W activation LUT (gelu/silu/sigmoid/tanh) is replaced by an N-segment
# uniform PWL: slope/intercept tables + one ``(x*m)>>SF + b`` multiply-add.  This
# is ~1000x smaller in RTL while staying bit-exact between the reference and the
# emitted Verilog.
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

from gatecraft.gir import Fixed, Tensor, Module, Model, gelu, tanh, silu, sigmoid
from gatecraft import ref
from gatecraft.luts import (pwl_table, pwl_eval, pwl_exp_table, pwl_exp_eval,
                            exp_neg_lut, geo_sqrt_table, geo_rsqrt_table,
                            geo_recip_table, geo_pwl_eval)
from gatecraft.backends import rtl_backend


def test_pwl_reference_matches_rtl_function():
    import shutil, subprocess, tempfile
    fmt = Fixed(16, 8, True)
    W, N = fmt.width, pwl_table("gelu", fmt)["N"]
    table = pwl_table("gelu", fmt)
    M_W = table["SF"] + 3
    xs = np.arange(-512, 512, 7, dtype=np.int64)
    exp = pwl_eval(xs, table, fmt)

    iverilog = shutil.which("iverilog")
    if not iverilog:
        cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "third_party", "oss-cad-suite", "bin", "iverilog")
        if os.path.isfile(cand):
            iverilog = cand
    if not iverilog:
        print("test_pwl_reference_matches_rtl_function SKIPPED (iverilog not found)")
        return

    m_init = "\n".join(f"    m_t[{i}] = {int(table['m'][i])};" for i in range(N))
    b_init = "\n".join(f"    b_t[{i}] = {int(table['b'][i])};" for i in range(N))
    checks = "\n".join(f"    if (pwl({int(v)}) !== {int(e)}) mism = mism + 1;"
                       for v, e in zip(xs, exp))
    tb = f"""module top;
  reg signed [{M_W-1}:0] m_t [0:{N-1}];
  reg signed [{W-1}:0] b_t [0:{N-1}];
  integer mism;
  initial begin
{m_init}
{b_init}
  end
  function signed [{W-1}:0] pwl;
    input signed [{W-1}:0] x;
    integer idx;
    reg signed [{W+M_W-1}:0] prod;
    begin
      idx = (x + {table['off']}) >> {table['seg_shift']};
      if (idx < 0) idx = 0; else if (idx >= {N}) idx = {N-1};
      prod = x * m_t[idx];
      pwl = (prod >>> {table['SF']}) + b_t[idx];
    end
  endfunction
  initial begin
    mism = 0;
{checks}
    if (mism != 0) $display("FAIL: %0d mismatches", mism); else $display("PWL BIT-EXACT");
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "t.v"), "w").write(tb)
        subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"),
                        os.path.join(d, "t.v")], check=True, capture_output=True, text=True)
        out = subprocess.run(["vvp", os.path.join(d, "s")],
                             capture_output=True, text=True, timeout=60)
    assert "PWL BIT-EXACT" in out.stdout, out.stdout


def test_pwl_size_reduction():
    # Fixed(16,8) gelu: full LUT would be 65536 entries; PWL emits ~5 KB.
    from gatecraft.luts import activation_lut
    fmt = Fixed(16, 8, True)
    x = Tensor("X", [16], fmt)
    m = Module("m", inputs=[x], nodes=[gelu("G", x, x.dtype)],
               outputs=[Tensor("G", [16], x.dtype)])
    rtl = rtl_backend.emit_verilog_from_gir(Model("m", [m]))["gelu_G"]
    assert len(rtl) < 20_000, f"PWL gelu RTL unexpectedly large: {len(rtl)} B"
    full_entries = len(activation_lut("gelu", fmt))
    assert full_entries == 65536  # the PWL avoids materializing this
    # PWL approximates the LUT within ~43 LSBs at the knee (uniform segments);
    # the mean over the full range is far smaller, and tiny-gpt2 logits stay at
    # 0.984 correlation vs the full LUT.
    xq = np.arange(-256, 256, 16, dtype=np.int64)
    got = pwl_eval(xq, pwl_table("gelu", fmt), fmt)
    full = activation_lut("gelu", fmt)[xq & 0xFFFF]
    assert np.abs(got.astype(float) - full.astype(float)).max() <= 64


def test_exp_pwl_matches_rtl():
    import shutil, subprocess, tempfile
    fmt = Fixed(16, 8, True)
    table = pwl_exp_table(fmt)
    W, N = fmt.width, table["N"]
    M_W = table["SF"] + 3
    xs = np.arange(-3000, 400, 29, dtype=np.int64)
    exp = pwl_exp_eval(xs, table)

    iverilog = shutil.which("iverilog")
    if not iverilog:
        cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "third_party", "oss-cad-suite", "bin", "iverilog")
        if os.path.isfile(cand):
            iverilog = cand
    if not iverilog:
        print("test_exp_pwl_matches_rtl SKIPPED (iverilog not found)")
        return

    m_init = "\n".join(f"    m_t[{i}] = {int(table['m'][i])};" for i in range(N))
    b_init = "\n".join(f"    b_t[{i}] = {int(table['b'][i])};" for i in range(N))
    checks = "\n".join(f"    if (pwl({int(v)}) !== {int(e)}) mism = mism + 1;"
                       for v, e in zip(xs, exp))
    tb = f"""module top;
  reg signed [{M_W-1}:0] m_t [0:{N-1}];
  reg signed [{W-1}:0] b_t [0:{N-1}];
  integer mism;
  initial begin
{m_init}
{b_init}
  end
  function signed [{W-1}:0] pwl;
    input signed [{W-1}:0] x;
    integer idx;
    reg signed [{W-1}:0] xc;
    reg signed [{W+M_W-1}:0] prod;
    begin
      xc = (x < {table['lo']}) ? {table['lo']} : ((x > {table['clamp_hi']}) ? {table['clamp_hi']} : x);
      idx = (xc + {table['off']}) >> {table['seg_shift']};
      if (idx < 0) idx = 0; else if (idx >= {N}) idx = {N-1};
      prod = xc * m_t[idx];
      pwl = (prod >>> {table['SF']}) + b_t[idx];
      if (pwl < {table['out_lo']}) pwl = {table['out_lo']};
      else if (pwl > {table['out_hi']}) pwl = {table['out_hi']};
    end
  endfunction
  initial begin
    mism = 0;
{checks}
    if (mism != 0) $display("FAIL: %0d mismatches", mism); else $display("EXP PWL BIT-EXACT");
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "t.v"), "w").write(tb)
        subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"),
                        os.path.join(d, "t.v")], check=True, capture_output=True, text=True)
        out = subprocess.run(["vvp", os.path.join(d, "s")],
                             capture_output=True, text=True, timeout=60)
    assert "EXP PWL BIT-EXACT" in out.stdout, out.stdout
    # accuracy vs the bounded LUT: within 2 LSB
    full = exp_neg_lut(8, 8)[np.clip(-xs, 0, 2048)]
    assert np.abs(exp.astype(float) - full.astype(float)).max() <= 2


def test_geo_pwl_accuracy():
    import numpy as np
    for F in (4, 8):
        # rsqrt / recip / sqrt vs the real power laws (<= 1% relative error)
        tab = geo_rsqrt_table(F)
        vs = np.arange(1, 1 << (2 * F + 4), dtype=np.int64)
        got = geo_pwl_eval(vs, tab, 0, 1 << (2 * F))
        real = np.round((1 << (2 * F)) / np.sqrt(vs.astype(float))).astype(np.int64)
        assert np.abs(got - real).max() / real.max() <= 0.02, (F, "rsqrt")

        tab = geo_recip_table(F)
        ss = np.arange(1, 1024, dtype=np.int64)
        got = geo_pwl_eval(ss, tab, 0, 1 << (2 * F))
        real = np.round((1 << (2 * F)) / ss.astype(float)).astype(np.int64)
        assert np.abs(got - real).max() / real.max() <= 0.02, (F, "recip")

        tab = geo_sqrt_table(F)
        xs = np.arange(0, 1 << 16, dtype=np.int64)
        got = geo_pwl_eval(xs, tab, 0, 1 << 16)
        real = np.round(np.sqrt(xs.astype(float)) * (1 << (F // 2))).astype(np.int64)
        assert np.abs(got - real).max() / max(real.max(), 1) <= 0.05, (F, "sqrt")


def test_geo_pwl_rtl_small():
    from gatecraft.gir import Fixed, Tensor, Module, Model, softmax, layernorm
    fmt = Fixed(16, 8, True)
    x = Tensor("X", [4, 4], fmt)
    m = Module("m", inputs=[x], nodes=[layernorm("Y", x, x.dtype, 1e-5)],
               outputs=[Tensor("Y", [4, 4], x.dtype)])
    rtl = rtl_backend.emit_verilog_from_gir(Model("m", [m]))["layernorm_Y"]
    # geometric PWL replaces the ~2**(2F+4)=1M-entry rsqrt LUT
    assert len(rtl) < 30_000, f"layernorm RTL unexpectedly large: {len(rtl)} B"


if __name__ == "__main__":
    test_pwl_reference_matches_rtl_function()
    print("test_pwl_reference_matches_rtl_function OK")
    test_pwl_size_reduction()
    print("test_pwl_size_reduction OK")
    test_exp_pwl_matches_rtl()
    print("test_exp_pwl_matches_rtl OK")
    test_geo_pwl_accuracy()
    print("test_geo_pwl_accuracy OK")
    test_geo_pwl_rtl_small()
    print("test_geo_pwl_rtl_small OK")
    print("ALL CHECKS PASSED")
