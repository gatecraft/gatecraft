# tests/check_top_full.py
#
# Full-model end-to-end RTL simulation: compile ``sshleifer/tiny-gpt2`` to one
# connected datapath and check the logits argmax against the numpy reference.
# 
# This is the whole pipeline: ONNX -> GIR -> ISIR -> Verilog (per-op modules +
# a top-level scheduler) -> iverilog simulation -> compare to ``ref.py``.
import os
import shutil
import subprocess
import sys
import tempfile
import time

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
from gatecraft.gir import Fixed
from gatecraft.backends.rtl_backend import _sanitize, baked_tensors


def _iverilog():
    c = shutil.which("iverilog")
    if c:
        return c
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", "iverilog")
    return cand if os.path.isfile(cand) else None


def main():
    ids = np.array([[1, 2, 3, 4] + [0] * 8], dtype=np.int64)
    model, params = load_onnx("tests/data/tiny-gpt2-12.onnx", activation_fmt=Fixed(16, 8, True))

    # reference logits (numpy golden)
    got = ref.evaluate(model, {"ids": ids}, params)
    logits = got["logits"].astype(np.int64)          # [1, 4, 50257] in Q.8
    vocab = logits.shape[-1]
    argmax = logits.reshape(-1, vocab).argmax(-1)    # 4 tokens
    print(f"reference argmax: {argmax.tolist()}")

    rom_files = {}
    top = emit_top(model, params, auto_systolic=True, max_pes=256, rom_files=rom_files)
    per_op = rtl_backend.emit_verilog_from_gir(model, auto_systolic=True, max_pes=256,
                                               params=params, rom_files=rom_files)

    loads = []
    for i, v in enumerate(ids.reshape(-1)):
        loads.append(f"    dut.mem_ids[{i}] = {int(v)};")
    baked = baked_tensors(model, params)
    for name, arr in params.items():
        if name in baked:
            continue  # baked as a ROM, no top-level memory
        sn = _sanitize(name)
        for i, v in enumerate(np.asarray(arr).reshape(-1).astype(np.int64)):
            loads.append(f"    dut.mem_{sn}[{i}] = {int(v)};")

    # check the argmax token for each position as the logits stream out
    checks = []
    flat = logits.reshape(-1, vocab)
    for p in range(flat.shape[0]):
        v = int(argmax[p])
        exp = int(flat[p, v])
        idx = p * vocab + v
        checks.append(
            f"      if (out_idx == {idx}) begin if (dut.out_logits !== {exp}) begin mism = mism + 1; "
            f"$display(\"pos %0d argmax logits mismatch: got %0d exp %0d\", "
            f"{p}, dut.out_logits, {exp}); end end")

    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [19:0] out_idx;
  integer mism=0, count=0;
  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));
  always #5 clk=~clk;
  always @(posedge clk) begin
    if (out_valid) begin
{chr(10).join(checks)}
      count = count + 1;
    end
  end
  initial begin
{chr(10).join(loads)}
    rst_n=0; #20; rst_n=1;
    @(posedge clk); start=1;
    @(posedge clk); start=0;
    wait(done);
    if (mism==0) $display("FULL tiny-gpt2 END-TO-END OK");
    else $display("FAIL %0d (count=%0d)", mism, count);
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
        files = [os.path.join(d, "top.v"), os.path.join(d, "tb.v")]
        open(os.path.join(d, "tb.v"), "w").write(tb)
        for i, (k, v) in enumerate(per_op.items()):
            p = os.path.join(d, f"mod_{i}.v")
            open(p, "w").write(v)
            files.append(p)
        t0 = time.time()
        r = subprocess.run([iverilog, "-g2012", "-o", os.path.join(d, "s")] + files,
                           capture_output=True, text=True, timeout=600)
        print(f"iverilog: {time.time() - t0:.0f}s")
        if r.returncode != 0:
            print("COMPILE ERROR:")
            print(r.stderr[-3000:])
            return
        t0 = time.time()
        out = subprocess.run(["vvp", os.path.join(d, "s")], capture_output=True,
                             text=True, timeout=600, cwd=d)
        print(f"vvp: {time.time() - t0:.0f}s")
        print(out.stdout.strip())
        if out.stderr.strip():
            print(out.stderr.strip()[:3000])


if __name__ == "__main__":
    main()
