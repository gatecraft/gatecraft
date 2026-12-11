# tests/check_top.py
#
# End-to-end top-level simulation test: compile a model to a connected datapath
# and verify it bit-exactly against the numpy reference via iverilog.
import json
import os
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
from gatecraft.backends.rtl_backend import _sanitize, baked_tensors
from gatecraft.frontend.graph import load_graph
from gatecraft.gir import width_of


def _iverilog():
    c = shutil.which("iverilog")
    if c:
        return c
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", "iverilog")
    return cand if os.path.isfile(cand) else None


def run_top(spec_path, inputs, params, checks):
    spec = json.load(open(spec_path))
    model, params = load_graph(spec)
    rom_files = {}
    top = emit_top(model, params, rom_files=rom_files)
    per_op = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=256,
                                               params=params, rom_files=rom_files)

    # expected values from the numpy reference
    got = ref.evaluate(model, inputs, params)
    mod = model.modules[0]
    out_name = mod.outputs[-1].name if hasattr(mod, "outputs") else None
    out_key = [k for k in got if k not in inputs][-1] if got else None
    expected = got[out_key] if out_key else None
    exp_flat = np.asarray(expected).reshape(-1).astype(np.int64)
    out_w = width_of(mod.outputs[-1].dtype) if getattr(mod, "outputs", None) else 16
    out_reg = f"out_{_sanitize(out_name)}"
    size = len(exp_flat)
    out_idx_w = max(1, (size - 1).bit_length())

    # testbench: load memories + run + collect the streamed output + check
    load_lines = []
    baked = baked_tensors(model, params)
    for name, arr in list(inputs.items()) + list(params.items()):
        if name in baked:
            continue  # baked as a ROM, no top-level memory
        flat = np.asarray(arr).reshape(-1).astype(np.int64)
        for i, v in enumerate(flat):
            load_lines.append(f"    dut.mem_{name}[{i}] = {int(v)};")
    check_lines = []
    for i, v in enumerate(exp_flat):
        check_lines.append(f"    if (result[{i}] !== {int(v)}) mism = mism + 1;")

    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [{out_idx_w}-1:0] out_idx;
  integer mism, count;
  reg signed [{out_w-1}:0] result [0:{size-1}];
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  always @(posedge clk) begin
    if (out_valid) begin
      result[out_idx] = dut.{out_reg};
      count = count + 1;
    end
  end
  initial begin
{chr(10).join(load_lines)}
    mism=0; count=0; rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1;
    @(posedge clk); start=0;
    wait(done);
{chr(10).join(check_lines)}
    if (mism==0) $display("END-TO-END OK (out={out_name})");
    else begin
        $display("FAIL %0d mismatches (count=%0d)", mism, count);
        $display("out[0..3]: %0d %0d %0d %0d", result[0], result[1], result[2], result[3]);
    end
    $finish;
  end
endmodule
"""

    iverilog = _iverilog()
    if not iverilog:
        print("SKIP: iverilog not found")
        return
    with tempfile.TemporaryDirectory() as d:
        for name, content in rom_files.items():
            open(os.path.join(d, name), "w").write(content)
        open(os.path.join(d, "top.v"), "w").write(top)
        for k, v in per_op.items():
            open(os.path.join(d, f"{k}.v"), "w").write(v)
        open(os.path.join(d, "tb.v"), "w").write(tb)
        r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s"),
                            os.path.join(d, "top.v"), os.path.join(d, "tb.v")] +
                           [os.path.join(d, f"{k}.v") for k in per_op],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("IVERILOG ERROR:")
            print(r.stderr[-4000:])
            return
        out = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True,
                             text=True, timeout=120, cwd=d)
        print(out.stdout.strip())
        if out.stderr.strip():
            print(out.stderr.strip())


if __name__ == "__main__":
    x = np.array([1, 2, 3, 4], dtype=np.int64)
    run_top("examples/tiny_block/tiny_block.json", {"x": x}, {}, None)
