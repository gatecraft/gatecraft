# tests/check_smt_route.py
#
# Full-design SMT model checking (InterScope's --mc-route sat) over GateCraft
# specs.  Asserts the inductive proofs of the memory/PWL softmax spec's
# j_bounds and the matmul spec's control properties — the capability that
# replaced the reduced-design sby fallback.  Skipped when InterScope's venv,
# z3, or the Koika checkout is absent.
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INTER = os.path.join(REPO, "third_party", "interscope")
OSS_BIN = os.path.join(REPO, "third_party", "oss-cad-suite", "bin")
SWITCH_BIN = os.path.join(REPO, ".opam", "coq-8.18-ocaml-4.14", "bin")


def _run_sat_verify(spec_text: str) -> str:
    """Run InterScope's verify on a spec with --mc-route sat; return stdout."""
    py = os.path.join(INTER, ".venv", "bin", "python")
    if not (os.path.isfile(py) and shutil.which("z3")
            and os.path.isdir(os.path.join(REPO, "third_party", "koika"))):
        return "SKIP"
    with tempfile.TemporaryDirectory() as d:
        spec = os.path.join(d, "spec.isir")
        with open(spec, "w") as f:
            f.write(spec_text)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(INTER, "src")
        env["OPAMROOT"] = os.path.join(REPO, ".opam")
        env["KOIKA_DIR"] = os.path.join(REPO, "third_party", "koika")
        prepend = [p for p in (SWITCH_BIN, os.path.join(REPO, ".opam-bin"), OSS_BIN)
                   if os.path.isdir(p)]
        env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])
        r = subprocess.run([py, "-m", "isir.cli.verify", spec,
                            "--backend", "model_checking", "--mc-route", "sat"],
                           capture_output=True, text=True, timeout=900, env=env,
                           cwd=INTER)
        return r.stdout + r.stderr


def test_softmax_smt_full_design():
    from gatecraft.backends import isir as isir_backend
    from gatecraft.frontend.onnx import load_onnx
    from gatecraft.gir import Fixed

    model, _ = load_onnx("tests/data/tiny-gpt2-12.onnx", activation_fmt=Fixed(16, 8, True))
    specs = isir_backend.emit_isir(model)
    key = [k for k in specs if k.startswith("softmax")][0]
    out = _run_sat_verify(specs[key])
    if out == "SKIP":
        print("test_softmax_smt_full_design SKIPPED (interScope venv/z3/koika missing)")
        return
    assert "PASS: j_bounds (model checking, sat)" in out, out[-1200:]
    assert "inductive invariant of the full design" in out, out[-1200:]
    print("test_softmax_smt_full_design OK (j_bounds proved on the full design)")


def test_matmul_smt_full_design():
    from gatecraft.backends import isir as isir_backend
    from gatecraft.cli import build_matmul_model

    model = build_matmul_model(2, 3, 4, aw=8, bw=8)
    spec = isir_backend.emit_isir(model)["matmul_C"]
    out = _run_sat_verify(spec)
    if out == "SKIP":
        print("test_matmul_smt_full_design SKIPPED (interScope venv/z3/koika missing)")
        return
    for prop in ("done_implies_complete", "m_k_bounds"):
        assert f"PASS: {prop} (model checking, sat)" in out, out[-1200:]
    print("test_matmul_smt_full_design OK (both properties proved on the full design)")


def test_norm_smt_full_design():
    from gatecraft.backends import isir as isir_backend
    from gatecraft.frontend.onnx import load_onnx
    from gatecraft.gir import Fixed

    model, _ = load_onnx("tests/data/tiny-gpt2-12.onnx", activation_fmt=Fixed(16, 8, True))
    specs = isir_backend.emit_isir(model)
    key = [k for k in specs if k.startswith("layernorm")][0]
    out = _run_sat_verify(specs[key])
    if out == "SKIP":
        print("test_norm_smt_full_design SKIPPED (interScope venv/z3/koika missing)")
        return
    assert "PASS: k_bounds (model checking, sat)" in out, out[-1200:]
    assert "inductive invariant of the full design" in out, out[-1200:]
    print("test_norm_smt_full_design OK (layernorm k_bounds proved on the full design)")


if __name__ == "__main__":
    test_softmax_smt_full_design()
    test_matmul_smt_full_design()
    test_norm_smt_full_design()
    print("ALL SMT-ROUTE CHECKS PASSED")
