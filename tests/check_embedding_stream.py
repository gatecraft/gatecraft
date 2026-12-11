# tests/check_embedding_stream.py
#
# Streamed embedding lookup: the ``[vocab, hidden]`` table stays in a DRAM model
# and the needed token rows are fetched through a small ``seq*hidden`` row buffer
# via a row-addressed DMA, instead of baking the full table as a ROM.
# 
# Exercises :func:`gatecraft.backends.rtl_backend._emit_embedding_stream` under
# iverilog and checks bit-exactness against the numpy reference.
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
from gatecraft.backends.rtl_backend import _emit_embedding_stream, _sanitize
from gatecraft.gir import Tensor, Fixed, Module, Model, embedding


def _iverilog():
    c = shutil.which("iverilog")
    if c:
        return c
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", "iverilog")
    return cand if os.path.isfile(cand) else None


def _simulate(src, ids, table, vocab, hidden, seq, W):
    iverilog = _iverilog()
    if not iverilog:
        return None
    SH = seq * hidden
    IW = max(1, (SH - 1).bit_length())
    av = "\n".join(f"    idv[{i}]={int(v)};" for i, v in enumerate(ids.reshape(-1)))
    dr = "\n".join(f"    dram[{i}]={int(v)};" for i, v in enumerate(table.reshape(-1)))
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0; wire done;
  reg emb_we=0; reg [{IW-1}:0] emb_addr=0; reg signed [{W-1}:0] emb_din=0;
  wire signed [{W-1}:0] out;
  {_sanitize('embedding_emb')} dut(.clk(clk),.rst_n(rst_n),.start(start),.emb_we(emb_we),.emb_addr(emb_addr),.emb_din(emb_din),.out(out),.done(done));
  always #5 clk=~clk;
  reg signed [{W-1}:0] dram [0:{vocab*hidden-1}];
  reg [31:0] idv [0:{seq-1}]; integer i; integer cnt;
  initial begin
{av}
{dr}
    rst_n=0; #20; rst_n=1;
    for (i=0;i<{SH};i=i+1) begin @(posedge clk); emb_we<=1; emb_addr<=i; emb_din<=dram[idv[i/{hidden}]*{hidden} + (i%{hidden})]; end
    @(posedge clk); emb_we<=0;
    @(posedge clk); start<=1;
    @(posedge clk); start<=0;
    @(posedge clk);
    cnt = 0;
    repeat({SH}) begin
      @(posedge clk);
      $display("S %0d %0d", cnt, out);
      cnt = cnt + 1;
    end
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
    return [vals.get(i) for i in range(SH)]


def test_embedding_stream_bit_exact():
    for (vocab, hidden, seq) in ((8, 4, 2), (16, 3, 4), (32, 5, 3)):
        fmt = Fixed(16, 8, True)
        ids_t = Tensor("ids", [1, seq], Fixed(16, 0, True))
        table_t = Tensor("wte", [vocab, hidden], fmt)
        n = embedding("emb", ids_t, table_t, fmt, vocab, hidden)
        mod = Module("m", inputs=[ids_t], outputs=[Tensor("emb", [1, seq, hidden], fmt)], nodes=[n])
        model = Model("m", [mod])
        rng = np.random.default_rng(100 + vocab + hidden + seq)
        ids = rng.integers(0, vocab, size=(1, seq)).astype(np.int64)
        table = rng.integers(-8, 9, size=(vocab, hidden)).astype(np.int64)
        expected = ref.evaluate(model, {"ids": ids}, {"wte": table})["emb"].reshape(-1).astype(np.int64).tolist()
        key = _sanitize(f"embedding_{n.name}")
        src = _emit_embedding_stream(n, table, [1, seq], key)
        got = _simulate(src, ids, table, vocab, hidden, seq, fmt.width)
        if got is None:
            print("test_embedding_stream_bit_exact SKIPPED (iverilog not found)")
            return
        assert got == expected, f"vocab={vocab} hidden={hidden} seq={seq}: got {got} expected {expected}"
    print("ALL STREAMED EMBEDDING CHECKS PASSED")


if __name__ == "__main__":
    test_embedding_stream_bit_exact()
