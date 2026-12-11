# src/gatecraft/cli.py
#
# Command-line interface for GateCraft.

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

import numpy as np

from . import gir
from .backends import isir as isir_backend
from .backends import rtl_backend
from .gir import Fixed, Model, Module, Tensor, fixed_accumulator, fixed_product
from . import ref as reference


def build_matmul_model(M: int, K: int, N: int, aw: int = 8, bw: int = 8,
                       signed: bool = True, name: str = "matmul0") -> Model:
    af = Fixed(aw, 0, signed)
    bf = Fixed(bw, 0, signed)
    acc = fixed_accumulator(fixed_product(af, bf), K)
    a = Tensor("A", [M, K], af)
    b = Tensor("B", [K, N], bf)
    c = Tensor("C", [M, N], acc)
    node = gir.matmul("C", a, b, acc, attrs={"tile": (M, K, N), "pipeline": 1})
    mod = Module(name, inputs=[a, b], outputs=[c], nodes=[node])
    return Model(name, [mod])


def sample_inputs(M: int, K: int, N: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "A": rng.integers(-4, 5, size=(M, K)).astype(np.int64),
        "B": rng.integers(-4, 5, size=(K, N)).astype(np.int64),
    }


def _emit_rtl(model: Model, params: dict = None) -> dict:
    """Lower GIR -> ISIR -> Verilog.  RTL always comes from the ISIR spec
    (``gatecraft.backends.rtl``), never directly from GIR."""
    return rtl_backend.emit_verilog_from_gir(model)


def compile_matmul(args) -> int:
    M, K, N = (int(x) for x in args.matmul.split(","))
    model = build_matmul_model(M, K, N, args.aw, args.bw)
    inputs = sample_inputs(M, K, N, args.seed)

    os.makedirs(args.out, exist_ok=True)

    verilog = _emit_rtl(model)
    specs = isir_backend.emit_isir(model)

    for rtl_name, src in verilog.items():
        with open(os.path.join(args.out, f"{rtl_name}.sv"), "w") as f:
            f.write(src)
    for mod_name, src in specs.items():
        with open(os.path.join(args.out, f"{mod_name}.isir"), "w") as f:
            f.write(src)

    reference.emit_vectors(model, inputs, args.out)
    expected = reference.evaluate(model, inputs)

    summary = {
        "design": model.name,
        "shape": {"M": M, "K": K, "N": N},
        "formats": {"A": str(model.modules[0].inputs[0].dtype),
                    "B": str(model.modules[0].inputs[1].dtype),
                    "C": str(model.modules[0].outputs[0].dtype)},
        "artifacts": {
            "rtl": sorted(verilog.keys()),
            "isir": sorted(specs.keys()),
            "vectors": ["a.hex", "b.hex", "c_exp.hex"],
        },
        "expected_c": expected["C"].tolist(),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[gatecraft] generated {len(verilog)} RTL + {len(specs)} ISIR spec(s) in {args.out}")
    print(f"[gatecraft] expected C:\n{expected['C']}")
    return 0


def compile_spec(args) -> int:
    """Compile a normalized JSON graph or ONNX model through the generic flow."""
    from .flow import run
    from .backends.rtl_backend import _sanitize

    result = run(spec=args.spec, onnx=args.onnx)
    model = result.model
    params = result.params or {}

    os.makedirs(args.out, exist_ok=True)
    for rtl_name, src in result.rtl.items():
        with open(os.path.join(args.out, f"{_sanitize(rtl_name)}.sv"), "w") as f:
            f.write(src)
    for mod_name, src in result.isir.items():
        with open(os.path.join(args.out, f"{_sanitize(mod_name)}.isir"), "w") as f:
            f.write(src)
    if result.top:
        with open(os.path.join(args.out, "top.sv"), "w") as f:
            f.write(result.top)

    summary = {
        "design": model.name,
        "nodes": [{"op": n.op, "name": n.name, "dtype": str(n.dtype), "shape": n.shape} for n in model.modules[0].nodes],
        "rtl_modules": sorted(result.rtl.keys()),
        "isir_specs": sorted(result.isir.keys()),
        "top": result.top is not None,
        "params": sorted(params.keys()),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[gatecraft] compiled graph '{model.name}' -> {len(result.rtl)} RTL module(s) + {len(result.isir)} ISIR spec(s) in {args.out}")
    print(f"[gatecraft] nodes: {[n['op'] for n in summary['nodes']]}")
    return 0


def _find_interscope() -> Optional[str]:
    """Locate a vendored InterScope checkout (for skeleton RTL + proof runs)."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidates = [
        os.environ.get("INTERSCOPE_DIR"),
        os.path.join(repo, "third_party", "interscope"),
    ]
    for c in candidates:
        if c and os.path.isdir(c) and os.path.exists(os.path.join(c, "run.sh")):
            return c
    return None


def _interscope_env() -> dict:
    """Env for InterScope subprocesses: keep uv's Python/cache inside the repo
    (so `uv run` works without writing to ~/.local / ~/.cache) and put the in-tree
    Kōika opam switch + opam binary on PATH (so coqc/cuttlec resolve)."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ)
    env.setdefault("UV_CACHE_DIR", os.path.join(repo, ".uv-cache"))
    env.setdefault("UV_PYTHON_INSTALL_DIR", os.path.join(repo, ".uv-python"))
    env.setdefault("OPAMROOT", os.path.join(repo, ".opam"))

    # Prepend the Kōika opam switch bin + in-tree opam shim + OSS CAD Suite so
    # coqc/cuttlec/dune and yosys/sby are found by InterScope's subprocesses.
    # The OSS CAD Suite lives at third_party/oss-cad-suite (legacy repo-root
    # copies are still recognized).
    prepend = []
    switch_bin = os.path.join(repo, ".opam", "coq-8.18-ocaml-4.14", "bin")
    for d in (switch_bin, os.path.join(repo, ".opam-bin"),
              os.path.join(repo, "third_party", "oss-cad-suite", "bin"),
              os.path.join(repo, "oss-cad-suite", "bin")):
        if os.path.isdir(d):
            prepend.append(d)
    if prepend:
        env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])
    # Point InterScope at the GateCraft-side Kōika checkout (its model
    # checking path requires the Kōika source tree, not just the installed
    # switch libraries; install.sh --full clones it here).
    koika_dir = os.path.join(repo, "third_party", "koika")
    if os.path.isdir(koika_dir):
        env.setdefault("KOIKA_DIR", koika_dir)
    return env


def verify_spec(args) -> int:
    """Lower GIR -> per-op ISIR, then (if InterScope is present) generate the
    control-RTL skeleton and attempt proofs via InterScope."""
    from .frontend.graph import load_graph

    with open(args.spec) as f:
        spec = json.load(f)
    model, _ = load_graph(spec)

    os.makedirs(args.out, exist_ok=True)
    specs = isir_backend.emit_isir(model)
    isir_files = []
    for key, src in specs.items():
        path = os.path.join(args.out, f"{key}.isir")
        with open(path, "w") as f:
            f.write(src)
        isir_files.append(path)

    inter = _find_interscope()
    if inter is None:
        print(f"[gatecraft] lowered GIR -> {len(isir_files)} ISIR spec(s) in {args.out}")
        print("[gatecraft] InterScope not found (run ./install.sh, or set INTERSCOPE_DIR).")
        print("           To generate the control-RTL skeleton + prove correctness:")
        for p in isir_files:
            print(f"           ./run.sh --compile {os.path.abspath(p)} --backend koika")
            print(f"           ./run.sh --verify  {os.path.abspath(p)}")
        return 0

    import subprocess
    run = os.path.join(inter, "run.sh")
    env = _interscope_env()
    results = []
    for p in isir_files:
        for cmd in (["--compile", os.path.abspath(p)], ["--verify", os.path.abspath(p)]):
            r = subprocess.run([run] + cmd, capture_output=True, text=True, env=env)
            results.append({"file": os.path.basename(p), "cmd": cmd[0],
                            "code": r.returncode, "out": r.stdout[-400:], "err": r.stderr[-400:]})
    with open(os.path.join(args.out, "verify_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    for r in results:
        print(f"[gatecraft] {r['cmd']:8s} {r['file']}: {'OK' if r['code'] == 0 else 'FAIL(' + str(r['code']) + ')'}")
    return 0


def test_isir(args) -> int:
    """Run InterScope's own test suite as a post-install health check."""
    inter = _find_interscope()
    if inter is None:
        print("[gatecraft] InterScope not found — run ./install.sh first.")
        return 1
    import subprocess
    run = os.path.join(inter, "run.sh")
    print(f"[gatecraft] running InterScope test suite (scope={args.scope}) via {run} ...")
    r = subprocess.run([run, "--test", args.scope], env=_interscope_env())
    return r.returncode


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="gatecraft", description="Compile LLM graphs to FPGA RTL + ISIR")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compile", help="compile a model to RTL + ISIR")
    c.add_argument("--matmul", help="M,K,N of a single matmul engine (demo)", default="2,3,4")
    c.add_argument("--spec", help="path to a normalized JSON graph to compile")
    c.add_argument("--onnx", help="path to an ONNX model to compile")
    c.add_argument("--aw", type=int, default=8, help="A operand width")
    c.add_argument("--bw", type=int, default=8, help="B operand width")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", default="build/gatecraft")

    v = sub.add_parser("verify", help="lower GIR -> ISIR and run InterScope skeleton/proofs")
    v.add_argument("--spec", required=True, help="path to a normalized JSON graph")
    v.add_argument("--out", default="build/verify")

    t = sub.add_parser("test-isir", help="run InterScope's own test suite (post-install health check)")
    t.add_argument("--scope", choices=["unit", "integration", "all"], default="unit",
                   help="which InterScope suite to run (unit needs no external tools)")
    t.set_defaults(func=test_isir)

    args = p.parse_args(argv)
    if args.cmd == "verify":
        return verify_spec(args)
    if args.cmd == "test-isir":
        return test_isir(args)
    if args.spec or args.onnx:
        return compile_spec(args)
    return compile_matmul(args)


if __name__ == "__main__":
    sys.exit(main())
