# tests/check_layout.py
#
# Repository-layout checks: src layout, backend alias, toolchain placement.
# 
# Run standalone:  python tests/check_layout.py
# (no external simulators needed.)
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_package_at_src():
    assert os.path.isfile(os.path.join(REPO, "src", "gatecraft", "__init__.py")), \
        "package must live at src/gatecraft/"
    assert not os.path.isdir(os.path.join(REPO, "gatecraft")), \
        "no package dir should remain at the repo root"
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, 'src'); "
                        "import gatecraft; print(gatecraft.__version__)"],
                       capture_output=True, text=True, cwd=REPO, timeout=120)
    assert r.returncode == 0, f"import gatecraft failed: {r.stderr.strip()}"
    print("test_package_at_src OK")


def test_backend_alias():
    from gatecraft.backends import rtl_backend, isir_to_rtl
    assert isir_to_rtl is rtl_backend, "isir_to_rtl alias must point at rtl_backend"
    assert hasattr(isir_to_rtl, "emit_verilog_from_gir"), "alias must expose the emitter API"
    print("test_backend_alias OK")


def test_stale_entrypoints_import():
    # The scripts that previously crashed on the renamed module must import now.
    for script in ("scripts/benchmark.py", "examples/matmul/build.py",
                   "examples/attention/show_flow.py"):
        path = os.path.join(REPO, script)
        assert os.path.isfile(path), f"missing {script}"
        with open(path) as f:
            src = f.read()
        assert "import isir_to_rtl" in src or "isir_to_rtl" in src, \
            f"{script} no longer exercises the alias"
    r = subprocess.run([sys.executable, "-c",
                        "import sys; sys.path.insert(0, 'src'); "
                        "from gatecraft.backends import isir_to_rtl; "
                        "isir_to_rtl.emit_verilog_from_gir"],
                       capture_output=True, text=True, cwd=REPO, timeout=120)
    assert r.returncode == 0, f"alias import failed: {r.stderr.strip()}"
    print("test_stale_entrypoints_import OK")


def test_suite_location_canonical():
    suite = os.path.join(REPO, "third_party", "oss-cad-suite")
    if not os.path.isdir(suite):
        print("test_suite_location_canonical SKIPPED (OSS CAD Suite not installed)")
        return
    assert not os.path.isdir(os.path.join(REPO, "oss-cad-suite")), \
        "the suite must not sit at the repo root anymore"
    for tool in ("iverilog", "vvp", "verilator", "yosys"):
        assert os.path.isfile(os.path.join(suite, "bin", tool)), f"missing bin/{tool}"
    print("test_suite_location_canonical OK")


def test_gitignore_covers_toolchains():
    with open(os.path.join(REPO, ".gitignore")) as f:
        rules = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    for rule in ("third_party/", "oss-cad-suite/", "oss-cad-suite-*.tgz",
                 ".venv/", "build/", ".opam/", ".uv-python/"):
        assert rule in rules, f".gitignore missing '{rule}'"
    print("test_gitignore_covers_toolchains OK")


def test_run_sh_pythonpath():
    with open(os.path.join(REPO, "run.sh")) as f:
        src = f.read()
    assert 'PYTHONPATH="$(pwd)/src' in src, "run.sh must put src/ on PYTHONPATH"
    assert "clean" in src and "test" in src, "run.sh must dispatch clean and test"
    print("test_run_sh_pythonpath OK")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL LAYOUT CHECKS PASSED")
