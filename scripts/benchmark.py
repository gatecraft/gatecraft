# scripts/benchmark.py
#
# Benchmark the GateCraft flow (GIR -> ISIR -> RTL) for a JSON or ONNX graph.
# 
# Reports the things that drive FPGA cost: op coverage, dtype widths, LUT sizes
# (the 2**width explosion), ISIR/RTL artifact sizes, compile time, and systolic
# plans.  Usage (from the repo root)::
# 
#     PYTHONPATH=. python scripts/benchmark.py --spec examples/attention/attention.json
#     PYTHONPATH=. python scripts/benchmark.py --onnx /tmp/tiny_llm.onnx
#!/usr/bin/env python
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gatecraft.frontend.graph import load_graph
from gatecraft.backends import isir as isir_backend
from gatecraft.backends import isir_to_rtl
from gatecraft.gir import Fixed, Systolic, systolic_plan
from gatecraft.luts import activation_lut, exp_lut, rsqrt_lut


def _lut_entries(node, t) -> int:
    """Estimate the LUT entry count a node's blackbox would need (2**width)."""
    if node.op in ("gelu", "silu", "sigmoid"):
        return 1 << t.dtype.width
    if node.op == "softmax":
        return 1 << t.dtype.width  # exp LUT
    if node.op in ("layernorm", "rmsnorm"):
        return 1 << (2 * t.dtype.frac + 4)  # rsqrt LUT
    return 0


DESCRIPTION = """Benchmark the GateCraft flow (GIR -> ISIR -> RTL) for a JSON or ONNX graph.

Reports the things that drive FPGA cost: op coverage, dtype widths, LUT sizes
(the 2**width explosion), ISIR/RTL artifact sizes, compile time, and systolic
plans.  Usage (from the repo root)::

    PYTHONPATH=. python scripts/benchmark.py --spec examples/attention/attention.json
    PYTHONPATH=. python scripts/benchmark.py --onnx /tmp/tiny_llm.onnx
"""


def main() -> None:
    p = argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("--spec", help="normalized JSON graph to compile")
    p.add_argument("--onnx", help="ONNX model file to compile")
    args = p.parse_args()

    if args.onnx:
        # Report the ONNX op coverage first (the frontend supports a subset).
        import onnx
        from collections import Counter as _C
        m = onnx.load(args.onnx)
        supported_ops = {"MatMul", "Gemm", "Add", "Sub", "Mul", "Div", "Relu",
                         "Sigmoid", "Gelu", "Silu", "Tanh", "Sqrt", "Pow", "Softmax",
                         "LayerNormalization", "RMSNormalization", "RotaryEmbedding",
                         "Transpose", "Reshape", "Gather", "Identity", "Cast", "Constant",
                         "Equal", "Where", "Slice", "Split", "Expand", "Shape",
                         "ConstantOfShape"}
        ops = _C(n.op_type for n in m.graph.node)
        gap = sorted({o for o in ops if o not in supported_ops})
        n_ok = sum(c for o, c in ops.items() if o in supported_ops)
        print(f"ONNX '{args.onnx}': {len(m.graph.node)} nodes, {len(ops)} op types")
        print(f"  supported: {n_ok}/{len(m.graph.node)} nodes; "
              f"gap op types ({len(gap)}): {gap}")
        print()
        from gatecraft.frontend.onnx import load_onnx
        try:
            model, params = load_onnx(args.onnx)
        except NotImplementedError as e:
            print(f"\nfrontend does not lower this graph yet: {e}")
            print("(add the gap ops to gatecraft/frontend/onnx.py, or extend GIR with shape ops)")
            return
        src = args.onnx
    elif args.spec:
        model, params = load_graph(json.load(open(args.spec)))
        src = args.spec
    else:
        p.error("provide --spec or --onnx")

    nodes = model.modules[0].nodes
    tm = model.modules[0].tensor_map()

    print(f"design '{model.name}'  ({src})")
    print(f"nodes: {len(nodes)}   params: {len(params)}")
    print()
    print(f"{'op':12s} {'name':16s} {'dtype':>10s} {'lut':>9s}  shape")
    print("-" * 72)
    total_lut = 0
    for n in nodes:
        t = tm.get(n.name) or (n if hasattr(n, "dtype") else None)
        dtype = n.dtype
        lut = _lut_entries(n, t) if t is not None else 0
        total_lut += lut
        w = dtype.width if isinstance(dtype, Fixed) else "-"
        print(f"{n.op:12s} {n.name:16s} {str(dtype):>10s} {lut:>9,}  {n.shape}  (W={w})")

    # systolic plans (if any)
    for n in nodes:
        if n.op == "matmul" and n.attr("systolic"):
            pl = systolic_plan(n)
            print(f"\n  systolic {n.name}: grid {pl.rows}x{pl.cols}, "
                  f"tiles {pl.m_tiles}x{pl.n_tiles}, cycles {pl.cycles}, "
                  f"PE util {pl.pe_utilization:.2%}")

    print("-" * 72)
    print(f"total blackbox LUT entries: {total_lut:,}  (~{total_lut * 16:,} bytes of Verilog if 2-byte/line)")

    t0 = time.time()
    specs = isir_backend.emit_isir(model)
    t_isir = time.time() - t0
    t0 = time.time()
    rtl = isir_to_rtl.emit_verilog_from_gir(model)
    t_rtl = time.time() - t0

    print()
    print("=== artifacts ===")
    for k, s in sorted(specs.items(), key=lambda x: -len(x[1])):
        print(f"  isir {k:22s} {len(s):>9,} B")
    for k, s in sorted(rtl.items(), key=lambda x: -len(x[1])):
        print(f"  rtl  {k:22s} {len(s):>9,} B")
    print(f"ISIR total: {sum(len(s) for s in specs.values()):,} B   "
          f"RTL total: {sum(len(s) for s in rtl.values()):,} B")
    print(f"compile: ISIR {t_isir*1000:.0f} ms, RTL {t_rtl*1000:.0f} ms")


if __name__ == "__main__":
    main()
