# tests/run_all.py
#
# Run every GateCraft check script and report a summary.
# 
# Categories
# ----------
# unit   fast pure-Python checks (reference/emission/install/layout; no simulators)
# sim    bit-exact RTL checks under iverilog/vvp (vendored OSS CAD Suite or PATH)
# heavy  full-model end-to-end simulations (iverilog / Verilator) — minutes each
# 
# Usage
# -----
#     python tests/run_all.py [--scope unit|sim|heavy|all] [--fail-fast] [--list]
# 
# The runner puts ``src/`` on PYTHONPATH and prepends the vendored
# ``third_party/oss-cad-suite/bin`` to PATH (when present), so the check scripts
# work regardless of the caller's environment.  Exit code is 0 when nothing
# FAILs, 1 otherwise.
#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from gatecraft.settings import settings  # noqa: E402

UNIT = [
    "check_fixed_point.py",
    "check_softmax_attention.py",
    "check_embedding.py",
    "check_causal_mask.py",
    "check_shape_ops.py",
    "check_sparse.py",
    "check_requantize.py",
    "check_rope.py",
    "check_onnx_frontend.py",
    "check_frontend.py",
    "check_norms.py",
    "check_install.py",
    "check_layout.py",
    "check_isir_fidelity.py",
    "test_matmul.py",
    "check_autoregressive.py",
]
SIM = [
    "check_activations.py",
    "check_pwl.py",
    "check_systolic.py",
    "check_interscope.py",
    "check_attn_kv.py",
    "check_kv_cache.py",
    "check_top.py",
    "check_model.py",
    "check_systolic_stream.py",
    "check_embedding_stream.py",
    "check_rotary.py",
    "check_smt_route.py",
    "check_sby.py",
    "check_autoregressive.py --argmax",
    "check_autoregressive.py --argmax-top",
    "check_autoregressive.py --decode-step",
    "check_autoregressive.py --token-loop",
]
HEAVY = [
    "check_top_full.py",    # full tiny-gpt2, 104 modules, iverilog (~1 min)
    "check_real_model.py",  # real tiny-gpt2 KV-cache decode first token
    "check_verilator.py",   # Verilator, 201,028 logits bit-exact
    "check_sim_harness.py", # sim.py harness: iverilog seq-12, plain + streamed
]

TIMEOUTS = {"unit": settings.sim_timeouts["unit"],
            "sim": settings.sim_timeouts["sim"],
            "heavy": settings.sim_timeouts["heavy"]}


def _python() -> str:
    venv_py = os.path.join(REPO, ".venv", "bin", "python")
    return venv_py if os.path.exists(venv_py) else sys.executable


def _env() -> dict:
    env = dict(os.environ)
    oss_bin = os.path.join(REPO, "third_party", "oss-cad-suite", "bin")
    if os.path.isdir(oss_bin):
        env["PATH"] = oss_bin + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = os.path.join(REPO, "src") + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return env


def _tools_present() -> bool:
    return shutil.which("iverilog", path=_env()["PATH"]) is not None


def run_one(cmd: str, timeout: int) -> tuple:
    """Run one check command; return (status, detail)."""
    script, _, extra = cmd.partition(" ")
    args = [os.path.join("tests", script)] + (extra.split() if extra else [])
    r = subprocess.run([_python()] + args,
                       capture_output=True, text=True, timeout=timeout,
                       cwd=REPO, env=_env())
    out = (r.stdout + r.stderr).strip()
    tail = "\n".join(out.splitlines()[-4:])
    n_skip = out.count("SKIPPED")
    if r.returncode != 0:
        return "FAIL", f"rc={r.returncode}\n{tail}"
    if "PASSED" in out or "END-TO-END OK" in out or " OK" in out:
        return "PASS", f"{n_skip} skip(s)" if n_skip else "ok"
    if n_skip:
        return "SKIP", f"{n_skip} skip(s)"
    return "PASS", tail[:60].replace("\n", " | ")


DESCRIPTION = """Run every GateCraft check script and report a summary.

Categories
----------
unit   fast pure-Python checks (reference/emission/install/layout; no simulators)
sim    bit-exact RTL checks under iverilog/vvp (vendored OSS CAD Suite or PATH)
heavy  full-model end-to-end simulations (iverilog / Verilator) — minutes each

Usage
-----
    python tests/run_all.py [--scope unit|sim|heavy|all] [--fail-fast] [--list]

The runner puts ``src/`` on PYTHONPATH and prepends the vendored
``third_party/oss-cad-suite/bin`` to PATH (when present), so the check scripts
work regardless of the caller's environment.  Exit code is 0 when nothing
FAILs, 1 otherwise.
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=DESCRIPTION,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scope", choices=["unit", "sim", "heavy", "all"], default="all")
    p.add_argument("--fail-fast", action="store_true")
    p.add_argument("--list", action="store_true", help="list the suite, don't run it")
    args = p.parse_args(argv)

    if args.list:
        print("unit :", ", ".join(UNIT))
        print("sim  :", ", ".join(SIM))
        print("heavy:", ", ".join(HEAVY))
        return 0

    scopes = {
        "unit": UNIT,
        "sim": SIM,
        "heavy": HEAVY,
        "all": UNIT + SIM + HEAVY,
    }[args.scope]
    have_tools = _tools_present()
    if not have_tools and args.scope in ("sim", "heavy", "all"):
        print("NOTE: iverilog not found (no OSS CAD Suite, not on PATH) — "
              "sim/heavy checks will SKIP.")
    if not os.path.isdir(os.path.join(REPO, "third_party", "interscope")):
        print("NOTE: third_party/interscope missing — run ./install.sh first.")

    results = []
    fails = 0
    for spec in scopes:
        cmd, kind = spec.split(" ", 1)[0], spec
        cat = "unit" if spec in UNIT else ("sim" if spec in SIM else "heavy")
        if cat in ("sim", "heavy") and not have_tools:
            results.append((kind, "SKIP", "tools missing"))
            continue
        try:
            status, detail = run_one(kind, TIMEOUTS[cat])
        except subprocess.TimeoutExpired:
            status, detail = "FAIL", "timeout"
        results.append((kind, status, detail))
        print(f"[{status:4s}] {kind}  {detail}")
        if status == "FAIL":
            fails += 1
            if args.fail_fast:
                break

    n_pass = sum(1 for _, s, _ in results if s == "PASS")
    n_skip = sum(1 for _, s, _ in results if s == "SKIP")
    print(f"\n==== {len(results)} checks: {n_pass} pass, {n_skip} skip, {fails} fail ====")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
