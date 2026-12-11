# examples/attention/show_flow.py
#
# Print the full GateCraft lowering flow for the attention example.
# 
# Run:  PYTHONPATH=. python examples/attention/show_flow.py

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import numpy as np

from gatecraft import ref
from gatecraft.backends import isir as isir_backend
from gatecraft.backends import isir_to_rtl
from gatecraft.frontend.graph import load_graph

SPEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attention.json")


def main() -> None:
    with open(SPEC) as f:
        spec = json.load(f)

    print("=" * 78)
    print("STAGE 0 — INPUT GRAPH (normalized JSON, i.e. HF/ONNX reduces to this)")
    print("=" * 78)
    for n in spec["nodes"]:
        print(f"  {n['op']:9s} {n['name']:12s} inputs={n['inputs']}")

    model, params = load_graph(spec)

    print()
    print("=" * 78)
    print("STAGE 1 — GIR (GateCraft IR): one Node per op, with explicit dtype/shape")
    print("=" * 78)
    for n in model.modules[0].nodes:
        print(f"  {n.op:9s} {n.name:16s} in={str(n.inputs):32s} -> {str(n.dtype):8s} {n.shape}")

    print()
    print("=" * 78)
    print("STAGE 2a — GIR -> ISIR spec  (schema-conformant .isir, one spec/op)")
    print("=" * 78)
    specs = isir_backend.emit_isir(model)
    for name, txt in specs.items():
        d = json.loads(txt)["module"]
        rules = [r["name"] for r in d["rules"]]
        fns = [f["name"] for f in d.get("functions", [])]
        axs = [a["name"] for a in d.get("axioms", [])]
        print(f"  {name:22s} rules={rules}  functions={fns}  axioms={axs}")

    print()
    print("=" * 78)
    print("STAGE 2b — ISIR -> RTL  (vendor-agnostic SystemVerilog, one module/op)")
    print("=" * 78)
    verilog = isir_to_rtl.emit_verilog_from_gir(model)
    for name, src in verilog.items():
        mod_line = next((l for l in src.splitlines() if l.startswith("module ")), "")
        print(f"  {name:22s} -> {mod_line.strip()}")

    print()
    print("=" * 78)
    print("STAGE 3 — GOLDEN REFERENCE (numpy bit-accurate model) — 'attention' output")
    print("=" * 78)
    q = np.array([[16, -8, 4, 0], [0, 16, -8, 4], [8, 0, 0, 16]], dtype=np.int64)  # Q3.4
    kt = np.array([[16, 0, 8], [-8, 16, 0], [4, -8, 0], [0, 4, 16]], dtype=np.int64)
    v = np.array([[16, 0, 0, 8], [0, 16, -8, 0], [8, 0, 16, 0]], dtype=np.int64)
    out = ref.evaluate(model, {"q": q, "kt": kt, "v": v})["out"]
    frac = model.modules[0].nodes[-1].dtype.frac
    print(f"  out (fixed Q3.4 -> shown dequantized):")
    print(np.round(out.astype(np.float64) / (2.0 ** frac), 3))
    print()
    print("NOTE: RTL (.sv) is generated from the ISIR spec via gatecraft.backends.isir_to_rtl;")
    print("      .isir is the InterScope spec for verification (control + blackbox math).")


if __name__ == "__main__":
    main()
