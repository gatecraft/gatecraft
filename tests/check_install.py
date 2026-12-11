# tests/check_install.py
#
# Installer / tooling checks: install.sh, scripts/oss_cad.py, run.sh clean.
# 
# Run standalone:  python tests/check_install.py
# (no external simulators needed; network is never used — the release picker is
# tested against a local fixture.)
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bash(*args):
    return subprocess.run(["bash", *args], capture_output=True, text=True,
                          timeout=120, cwd=REPO)


def test_install_script_syntax():
    for script in ("install.sh", "run.sh", "scripts/common.sh", "scripts/install_opam.sh"):
        r = _bash("-n", script)
        assert r.returncode == 0, f"{script} failed bash -n: {r.stderr.strip()}"
    print("test_install_script_syntax OK")


def test_install_help_lists_flags():
    r = _bash("install.sh", "--help")
    assert r.returncode == 0, f"install.sh --help failed: {r.stderr.strip()}"
    for flag in ("--full", "--koika", "--no-external", "--ml", "--oss-cad"):
        assert flag in r.stdout, f"install.sh --help missing '{flag}'"
    print("test_install_help_lists_flags OK")


def test_oss_cad_platform_tokens():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import oss_cad
    assert oss_cad.platform_token("Darwin", "arm64") == "darwin-arm64"
    assert oss_cad.platform_token("Darwin", "x86_64") == "darwin-x64"
    assert oss_cad.platform_token("Linux", "x86_64") == "linux-x64"
    assert oss_cad.platform_token("Windows", "arm64") == ""
    print("test_oss_cad_platform_tokens OK")


def test_oss_cad_pick_asset():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import oss_cad
    releases = [
        {"assets": [{"name": "oss-cad-suite-darwin-x64-20261124.tgz",
                     "browser_download_url": "https://example.com/x64.tgz"}]},
        {"assets": [{"name": "oss-cad-suite-darwin-arm64-20261123.tgz",
                     "browser_download_url": "https://example.com/arm64.tgz"}]},
    ]
    # newest release that matches the token wins
    assert oss_cad.pick_asset(releases, "darwin-arm64") == "https://example.com/arm64.tgz"
    assert oss_cad.pick_asset(releases, "darwin-x64") == "https://example.com/x64.tgz"
    try:
        oss_cad.pick_asset(releases, "linux-x64")
        raise AssertionError("pick_asset should raise when no asset matches")
    except ValueError as e:
        assert "linux-x64" in str(e)
    print("test_oss_cad_pick_asset OK")


def test_oss_cad_picker_cli():
    fixture = os.path.join(REPO, "build", "fake_releases.json")
    os.makedirs(os.path.dirname(fixture), exist_ok=True)
    with open(fixture, "w") as f:
        f.write('[{"assets": [{"name": "oss-cad-suite-darwin-arm64-20261123.tgz",'
                ' "browser_download_url": "https://example.com/arm64.tgz"}]}]')
    env = dict(os.environ, OSS_CAD_RELEASES_URL="file://" + fixture, OSS_CAD_ASSET="darwin-arm64")
    py = os.path.join(REPO, ".venv", "bin", "python")
    if not os.path.exists(py):
        py = sys.executable
    r = subprocess.run([py, os.path.join(REPO, "scripts", "oss_cad.py")],
                       capture_output=True, text=True, env=env, cwd=REPO, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "https://example.com/arm64.tgz", \
        f"picker CLI failed: {r.stdout} {r.stderr}"
    env["OSS_CAD_ASSET"] = "linux-x64"
    r = subprocess.run([py, os.path.join(REPO, "scripts", "oss_cad.py")],
                       capture_output=True, text=True, env=env, cwd=REPO, timeout=120)
    assert r.returncode != 0, "picker CLI should fail when no asset matches"
    print("test_oss_cad_picker_cli OK")


def test_clean_refuses_noninteractive_and_lists_targets():
    # Non-interactive clean must refuse (exit 1) and must NOT delete anything.
    r = _bash("run.sh", "clean")
    assert r.returncode != 0, "non-interactive clean without --yes must refuse"
    assert "third_party" in r.stdout, "clean listing should mention third_party"
    assert os.path.isdir(os.path.join(REPO, "third_party")), \
        "clean must not delete anything when it refuses"
    print("test_clean_refuses_noninteractive_and_lists_targets OK")


def test_core_deps_available():
    venv_py = os.path.join(REPO, ".venv", "bin", "python")
    if not os.path.exists(venv_py):
        print("test_core_deps_available SKIPPED (.venv not present — run ./install.sh)")
        return
    r = subprocess.run([venv_py, "-c", "import yaml, jsonschema, onnx"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"core deps missing from .venv: {r.stderr.strip()}"
    print("test_core_deps_available OK")


def test_settings_load_from_conf():
    # conf/gatecraft.yaml must exist and override the built-in defaults.
    yaml_path = os.path.join(REPO, "conf", "gatecraft.yaml")
    assert os.path.isfile(yaml_path), "conf/gatecraft.yaml missing"
    from gatecraft.settings import settings, load_settings
    for key in ("activation", "default_quant", "max_pes", "auto_systolic",
                "pwl", "scale_shift", "clock_period", "norm_eps", "rope",
                "stream", "sim_timeouts", "sim_build_timeouts",
                "verilator_flags", "verbose"):
        assert key in settings.as_dict(), f"missing setting '{key}'"
    assert settings.max_pes == 256 and settings.activation == {"width": 16, "frac": 8}
    assert settings.clock_period == "10ns" and abs(settings.norm_eps - 1e-5) < 1e-12
    # explicit config path + env override still work
    assert load_settings(config_path=yaml_path).max_pes == 256
    print("test_settings_load_from_conf OK")


def test_installer_mentions_suite_location():
    with open(os.path.join(REPO, "install.sh")) as f:
        src = f.read()
    assert "third_party/oss-cad-suite" in src, "install.sh must reference the canonical suite location"
    assert "scripts/oss_cad.py" in src, "install.sh must use scripts/oss_cad.py"
    assert "pyyaml" in src and "jsonschema" in src, "install.sh must install the bridge deps"
    print("test_installer_mentions_suite_location OK")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ALL INSTALLER CHECKS PASSED")
