# scripts/verify_isir.py
#
# Emit the ISIR spec for a model and run InterScope's ``verify`` on each design.

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def _load_env(repo: str, env: dict) -> dict:
    """Load the optional ``.env`` (LLM keys) into ``env`` (setdefault)."""
    env_file = os.path.join(repo, ".env")
    if os.path.isfile(env_file):
        for line in open(env_file):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


DESCRIPTION = """Emit the ISIR spec for a model and run InterScope's ``verify`` on each design.

The ISIR spec already carries the verification properties + proof obligations
emitted by ``gatecraft.backends.isir`` (``y_correct``/``i_bounds``/...), so
InterScope's ``--verify`` can check them with SymbiYosys (model checking),
Kōika/Coq, or ACL2 — optionally assisted by an LLM (PERF / LLMProofSkill) via the
``.env`` credentials (see ``.env.example``).

Usage (from the repo root)::

    PYTHONPATH=. python scripts/verify_isir.py tests/data/tiny-gpt2.onnx --backend model_checking --dry-run

Note: InterScope's ``verify`` needs its full Python deps (``mcp``, ``fastmcp``,
and the optional ``openai``/``anthropic``/``requests``/``httpx``) plus the
SymbiYosys/Coq/ACL2 tools for the real proofs — see InterScope's ``install.sh``.
"""


def main() -> int:
    p = argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("onnx", help="ONNX model path")
    p.add_argument("--backend", "-b", choices=["koika", "acl2", "model_checking"], default=None,
                   help="override the backend for all obligations (default: the obligation's backend)")
    p.add_argument("--out-dir", "-o", default=None,
                   help="where to write the .isir files (default: build/isir)")
    p.add_argument("--activation-width", type=int, default=16)
    p.add_argument("--activation-frac", type=int, default=8)
    p.add_argument("--max-pes", type=int, default=256)
    p.add_argument("--no-llm", action="store_true", help="disable LLM assistance")
    p.add_argument("--dry-run", action="store_true", help="parse + validate only (no tools)")
    args = p.parse_args()

    from gatecraft.frontend.onnx import load_onnx
    from gatecraft.gir import Fixed
    from gatecraft.backends import isir as isir_backend

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    inter = os.path.join(repo, "third_party", "interscope")
    out_dir = args.out_dir or os.path.join(repo, "build", "isir")
    os.makedirs(out_dir, exist_ok=True)

    model, _params = load_onnx(args.onnx, activation_fmt=Fixed(args.activation_width, args.activation_frac, True))
    specs = isir_backend.emit_isir(model)
    import re
    files = []
    for key, doc in specs.items():
        safe = re.sub(r"[^A-Za-z0-9_]", "_", key)
        pth = os.path.join(out_dir, f"{safe}.isir")
        with open(pth, "w") as fh:
            fh.write(json.dumps(json.loads(doc), indent=2))
        files.append(pth)
    print(f"[verify-isir] emitted {len(files)} .isir files to {out_dir}")

    cmd = [sys.executable, "-m", "isir.cli.verify"]
    if args.backend:
        cmd += ["--backend", args.backend]
    if args.no_llm:
        cmd += ["--no-llm"]
    if args.dry_run:
        cmd += ["--dry-run"]
    cmd += ["--output-format", "text"]

    env = _load_env(repo, {**os.environ, "PYTHONPATH": os.path.join(inter, "src")})
    ok = True
    for pth in files:
        r = subprocess.run(cmd + [pth], cwd=inter, env=env)
        ok = ok and r.returncode == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
