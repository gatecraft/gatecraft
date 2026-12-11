# src/gatecraft/backends/sim.py
#
# Simulation backends for the generated Verilog.

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from gatecraft.backends import rtl_backend
from gatecraft.backends.rtl_backend import _sanitize, baked_tensors
from gatecraft.backends.top import emit_top
from gatecraft.frontend.onnx import load_onnx
from gatecraft.gir import Fixed
from gatecraft.settings import settings


def _vlt_flat(sig: str) -> str:
    """Map a top-level ``mem_<sanitized>`` signal to Verilator's flat name."""
    rest = sig[len("mem_"):]
    if rest.startswith("_"):
        rest = "__05F" + rest[1:]
    return "top__DOT__mem_" + rest


def run_verilator(
    model_path: str,
    ids: np.ndarray,
    out_name: str = "logits",
    max_pes: int = None,
    tag: str = "",
    timeout: int = None,
    workdir: Optional[str] = None,
    stream_weights=None,
    burst: int = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Compile and run ``model_path`` under Verilator; return (logits, argmax, ok).

    ``ids`` is a ``[1, T]`` int64 array.  The full streamed ``out_logits`` is
    written to ``logits.out`` in the build dir and compared element-by-element
    against the numpy reference.  ``stream_weights`` (``True`` or a set of
    matmul names) streams those constant weights from DRAM instead of baking
    them on-chip.  ``burst`` streams ``burst`` weight entries per cycle.
    """
    ids = np.asarray(ids, dtype=np.int64)
    if max_pes is None:
        max_pes = settings.max_pes
    if timeout is None:
        timeout = settings.sim_timeouts["verilator"]
    if burst is None:
        burst = settings.stream["burst"]
    if stream_weights is None:
        stream_weights = settings.stream["weights"]
    model, params = load_onnx(model_path, activation_fmt=settings.activation_format())
    result = _evaluate(model, params, ids)
    logits = result[out_name].astype(np.int64)
    flat = logits.reshape(-1)
    vocab = logits.shape[-1]
    argmax = logits.reshape(-1, vocab).argmax(-1)
    out_w = 33
    for node in model.modules[0].nodes:
        if node.name.endswith(out_name):
            if isinstance(node.dtype, Fixed):
                out_w = node.dtype.width
            break

    rom_files: Dict[str, str] = {}
    top = emit_top(model, params, auto_systolic=True, max_pes=max_pes, rom_files=rom_files,
                   stream_weights=stream_weights, burst=burst)
    rtl = rtl_backend.emit_verilog_from_gir(
        model, auto_systolic=True, max_pes=max_pes, params=params, rom_files=rom_files,
        stream_weights=stream_weights, burst=burst
    )

    baked = baked_tensors(model, params)
    loads: Dict[str, List[Tuple[int, int]]] = {
        "mem_ids": [(i, int(v)) for i, v in enumerate(ids.reshape(-1))]
    }
    for name, arr in params.items():
        if name in baked:
            continue
        sn = _sanitize(name)
        loads["mem_" + sn] = [
            (i, int(v)) for i, v in enumerate(np.asarray(arr).reshape(-1).astype(np.int64))
        ]

    cpp = [
        '#include "Vtop.h"',
        '#include "Vtop___024root.h"',
        '#include "verilated.h"',
        '#include <cstdio>',
        'int main(int argc, char** argv) {',
        '  VerilatedContext* ctx = new VerilatedContext;',
        '  ctx->commandArgs(argc, argv);',
        '  Vtop* top = new Vtop{ctx};',
        '  FILE* f = fopen("logits.out", "w");',
        '  long long count = 0;',
    ]
    for sig, items in loads.items():
        nm = _vlt_flat(sig)
        for i, v in items:
            cpp.append(f"  top->rootp->{nm}[{i}] = {v};")
    cpp += [
        '  top->rst_n = 0; top->start = 0; top->clk = 0;',
        '  top->eval(); top->clk = 1; top->eval(); top->clk = 0; top->eval();',
        '  top->rst_n = 1;',
        '  top->start = 1; top->eval();',
        '  top->clk = 1; top->eval(); top->clk = 0; top->eval();',
        '  top->start = 0;',
        '  while (!top->done) {',
        '    top->clk = 1; top->eval();',
        '    if (top->out_valid) {',
        '      long long idx = top->out_idx;',
        '      long long v = top->rootp->top__DOT__out_logits;',
        '      if (v & (1LL << %d)) v -= (1LL << %d);  // sign-extend out_logits' % (out_w - 1, out_w),
        '      fprintf(f, "%lld %lld\\n", idx, v);',
        '      count++;',
        '    }',
        '    top->clk = 0; top->eval();',
        '  }',
        '  fclose(f);',
        '  fprintf(stderr, "count=%lld\\n", count);',
        '  delete top; delete ctx; return 0;',
        '}',
    ]

    with tempfile.TemporaryDirectory() as d:
        for name, content in rom_files.items():
            with open(os.path.join(d, name), "w") as fh:
                fh.write(content)
        with open(os.path.join(d, "top.v"), "w") as fh:
            fh.write(top)
        with open(os.path.join(d, "main.cpp"), "w") as fh:
            fh.write("\n".join(cpp))
        files = ["top.v", "main.cpp"]
        for i, (_, v) in enumerate(rtl.items()):
            p = os.path.join(d, f"mod_{i}.v")
            with open(p, "w") as fh:
                fh.write(v)
            files.append(f"mod_{i}.v")

        t0 = time.time()
        r = subprocess.run(
            ["verilator", "--cc", "--exe", "--build", "--public",
             "--top-module", "top"] + list(settings.verilator_flags) + ["-o", "sim"] + files,
            capture_output=True, text=True, cwd=d,
            timeout=settings.sim_build_timeouts["verilator"],
        )
        compile_s = time.time() - t0
        if r.returncode != 0:
            raise RuntimeError(f"verilator failed:\n{r.stderr[-3000:]}")

        t0 = time.time()
        out = subprocess.run(
            [os.path.join(d, "obj_dir", "sim")],
            capture_output=True, text=True, cwd=d, timeout=timeout,
        )
        sim_s = time.time() - t0

        # read the streamed logits back
        got = np.full(flat.shape, 0, dtype=np.int64)
        seen = 0
        with open(os.path.join(d, "logits.out")) as fh:
            for line in fh:
                idx_s, val_s = line.split()
                got[int(idx_s)] = int(val_s)
                seen += 1
        mism = int((got != flat).sum())
        ok = seen == flat.size and mism == 0
        print(
            f"[{tag or model_path}] verilator={compile_s:.0f}s sim={sim_s:.0f}s "
            f"streamed={seen}/{flat.size} mismatches={mism} -> "
            f"{'OK' if ok else 'FAIL'}"
        )
        if workdir:
            os.makedirs(workdir, exist_ok=True)
            for name, content in rom_files.items():
                with open(os.path.join(workdir, name), "w") as fh:
                    fh.write(content)
            with open(os.path.join(workdir, "top.v"), "w") as fh:
                fh.write(top)
        return got.reshape(logits.shape), argmax, ok


def _evaluate(model, params, ids):
    from gatecraft import ref

    return ref.evaluate(model, {"ids": ids}, params)


def run_iverilog(
    model_path: str,
    ids: np.ndarray,
    out_name: str = "logits",
    max_pes: int = None,
    tag: str = "",
    timeout: int = None,
    stream_weights=None,
    burst: int = None,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Reference (vvp) backend, kept for the 4-state regression checks."""
    ids = np.asarray(ids, dtype=np.int64)
    if max_pes is None:
        max_pes = settings.max_pes
    if timeout is None:
        timeout = settings.sim_timeouts["iverilog"]
    if burst is None:
        burst = settings.stream["burst"]
    if stream_weights is None:
        stream_weights = settings.stream["weights"]
    model, params = load_onnx(model_path, activation_fmt=settings.activation_format())
    result = _evaluate(model, params, ids)
    logits = result[out_name].astype(np.int64)
    flat = logits.reshape(-1)
    vocab = logits.shape[-1]
    argmax = logits.reshape(-1, vocab).argmax(-1)
    out_w = 33
    for node in model.modules[0].nodes:
        if node.name.endswith(out_name):
            if isinstance(node.dtype, Fixed):
                out_w = node.dtype.width
            break

    rom_files: Dict[str, str] = {}
    top = emit_top(model, params, auto_systolic=True, max_pes=max_pes, rom_files=rom_files,
                   stream_weights=stream_weights, burst=burst)
    rtl = rtl_backend.emit_verilog_from_gir(
        model, auto_systolic=True, max_pes=max_pes, params=params, rom_files=rom_files,
        stream_weights=stream_weights, burst=burst
    )

    baked = baked_tensors(model, params)
    loads = ["    dut.mem_ids[%d] = %d;" % (i, int(v)) for i, v in enumerate(ids.reshape(-1))]
    for name, arr in params.items():
        if name in baked:
            continue
        sn = _sanitize(name)
        for i, v in enumerate(np.asarray(arr).reshape(-1).astype(np.int64)):
            loads.append("    dut.mem_%s[%d] = %d;" % (sn, i, int(v)))

    # The top's out_idx is ceil_log2(max output elements) wide; size the tb
    # wire from flat.size so large outputs (e.g. 12x50257 logits = 603084,
    # 20 bits) are not truncated (an 18-bit wire breaks >262144 elements).
    out_idx_w = max(1, (flat.size - 1).bit_length())
    tb = (
        "`timescale 1ns/1ps\n"
        "module tb;\n"
        f"  reg clk=0, rst_n=0, start=0; wire done; wire out_valid; wire [{out_idx_w - 1}:0] out_idx;\n"
        "  integer mism=0, count=0;\n"
        "  top dut(.clk(clk),.rst_n(rst_n),.start(start),.done(done),.out_valid(out_valid),.out_idx(out_idx));\n"
        "  always #5 clk=~clk;\n"
        "  always @(posedge clk) begin\n"
        "    if (out_valid) begin\n"
        '      if (dut.out_logits !== mem_ref[out_idx]) begin mism = mism + 1; $display("mismatch %0d: got %0d exp %0d", out_idx, dut.out_logits, mem_ref[out_idx]); end\n'
        "      count = count + 1;\n"
        "    end\n"
        "  end\n"
        "  initial begin\n"
        + "\n".join(loads)
        + "\n    rst_n=0; #20; rst_n=1;\n"
        "    @(posedge clk); start=1;\n"
        "    @(posedge clk); start=0;\n"
        "    wait(done);\n"
        '    if (mism==0) $display("__TAG__ END-TO-END OK (count=%0d)");\n'
        '    else $display("FAIL %0d (count=%0d)", mism, count);\n'
        "    $finish;\n"
        "  end\n"
        "endmodule\n"
    ).replace("__TAG__", tag)

    # add a reference memory holding the golden logits
    ref_decl = "  reg signed [32:0] mem_ref [0:%d];\n" % (flat.size - 1)
    ref_init = "\n".join(
        "    mem_ref[%d] = %d;" % (i, int(v)) for i, v in enumerate(flat)
    )
    tb = tb.replace("  integer mism=0, count=0;\n",
                    ref_decl + "  integer mism=0, count=0;\n")
    tb = tb.replace("    rst_n=0;", ref_init + "\n    rst_n=0;")

    with tempfile.TemporaryDirectory() as d:
        for name, content in rom_files.items():
            with open(os.path.join(d, name), "w") as fh:
                fh.write(content)
        with open(os.path.join(d, "top.v"), "w") as fh:
            fh.write(top)
        with open(os.path.join(d, "tb.v"), "w") as fh:
            fh.write(tb)
        files = [os.path.join(d, "top.v"), os.path.join(d, "tb.v")]
        for i, (_, v) in enumerate(rtl.items()):
            p = os.path.join(d, f"mod_{i}.v")
            with open(p, "w") as fh:
                fh.write(v)
            files.append(p)
        r = subprocess.run(
            ["iverilog", "-g2012", "-o", os.path.join(d, "s")] + files,
            capture_output=True, text=True,
            timeout=settings.sim_build_timeouts["iverilog"],
        )
        if r.returncode != 0:
            raise RuntimeError(f"iverilog failed:\n{r.stderr[-2000:]}")
        out = subprocess.run(
            ["vvp", os.path.join(d, "s")], capture_output=True, text=True, cwd=d, timeout=timeout
        )
        ok = "END-TO-END OK" in out.stdout
        print(f"[{tag or model_path}] iverilog {'OK' if ok else 'FAIL'}")
        return logits, argmax, ok


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-gpt2.onnx"
    backend = sys.argv[2] if len(sys.argv) > 2 else "verilator"
    fn = run_verilator if backend == "verilator" else run_iverilog
    fn(path, [[1, 2, 3, 4]], tag=os.path.basename(path).replace(".onnx", ""))
