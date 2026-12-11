#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source scripts/common.sh

case "${1:-}" in
  --help|-h)
    cat <<'EOF'
GateCraft installer — Python + numpy + vendored InterScope (ISIR) + ISIR schema.

Usage:
  ./install.sh          light install (InterScope Python deps only)
  ./install.sh --full   full external toolchain (Kōika + ACL2 + SymbiYosys)
  ./install.sh --koika  alias for --full
  ./install.sh --no-external   light install (explicit)
  ./install.sh --ml     light install + ML deps (onnx/torch/transformers/hf-hub)
  ./install.sh --oss-cad   also download the OSS CAD Suite (yosys/sby/
                        iverilog/verilator) into third_party/oss-cad-suite
                        (platform-aware; ~500 MB; skips when already present)

The light install also adds the Python deps the InterScope "direct" RTL
bridge needs (pyyaml + jsonschema).  `--full`/`--koika` translate to
InterScope's `--install-koika-switch`; other flags are forwarded verbatim.
Default (no flags) is `--no-external`.
EOF
    exit 0
    ;;
esac

ML_DEPS=0
OSS_CAD_DL=0
for arg in "$@"; do
  [[ "$arg" == "--ml" ]] && ML_DEPS=1
  [[ "$arg" == "--oss-cad" ]] && OSS_CAD_DL=1
done

MODE="light install"
FORWARD_ARGS=()
case "${1:-}" in
  --full|--koika)
    MODE="full external toolchain"
    FORWARD_ARGS=(--install-koika-switch); shift ;;
  --no-external|--ml|--oss-cad)
    MODE="light install"
    FORWARD_ARGS=(--no-external); shift ;;
esac
for arg in "$@"; do
  case "$arg" in
    --ml|--oss-cad) ;;
    *) FORWARD_ARGS+=("$arg") ;;
  esac
done
if [[ ${#FORWARD_ARGS[@]} -eq 0 ]]; then
  FORWARD_ARGS=(--no-external)
fi

PY=python3
if [ -x .venv/bin/python ]; then
  PY=.venv/bin/python
fi

if ! "$PY" -c "import numpy" >/dev/null 2>&1; then
  log_info "numpy not found for '$PY'; creating .venv and installing numpy ..."
  python3 -m venv .venv
  .venv/bin/pip install --quiet numpy
  PY=.venv/bin/python
fi
"$PY" - <<'PY'
import sys
if sys.version_info < (3, 9):
    raise SystemExit("GateCraft requires Python 3.9+ (found %d.%d)." % sys.version_info[:2])
import numpy
print("Python %d.%d, numpy %s" % (sys.version_info[0], sys.version_info[1], numpy.__version__))
PY

if [ "$ML_DEPS" = 1 ]; then
  log_info "installing ML deps (torch, transformers, huggingface_hub) ..."
  "$PY" -m pip install --quiet torch transformers huggingface_hub \
    || log_warning "ML deps install failed (offline?); HF export will need them later."
else
  log_info "skipping ML deps (pass --ml to install torch/transformers/huggingface_hub)."
fi

if "$PY" -c "import yaml, jsonschema, onnx" >/dev/null 2>&1; then
  log_info "core deps (pyyaml + jsonschema + onnx) already present."
else
  log_info "installing core deps (pyyaml + jsonschema + onnx) ..."
  "$PY" -m pip install --quiet pyyaml jsonschema onnx \
    || log_warning "core deps install failed (offline?); shape-op RTL emission and the test suite will need them."
fi

mkdir -p third_party
if command -v curl >/dev/null 2>&1; then
  if curl -sS --max-time 30 -o third_party/isir_schema.yaml \
      https://raw.githubusercontent.com/ywci/interscope/main/conf/schemas/isir_schema.yaml; then
    log_info "vendored ISIR schema -> third_party/isir_schema.yaml"
  else
    log_warning "could not fetch ISIR schema (offline?) — using any local copy."
  fi
fi

INTERSCOPE=third_party/interscope
if [ -d "$INTERSCOPE" ] && [ -f "$INTERSCOPE/install.sh" ]; then
  log_info "InterScope already present at $INTERSCOPE"
else
  ok=0
  github_reachable=0
  if command -v curl >/dev/null 2>&1; then
    curl -sS --max-time 6 -o /dev/null https://github.com 2>/dev/null && github_reachable=1
  fi
  if [ "$github_reachable" = 1 ] && command -v git >/dev/null 2>&1; then
    log_info "cloning InterScope into $INTERSCOPE ..."
    if git -c http.connectTimeout=15 -c http.lowSpeedLimit=1 -c http.lowSpeedTime=15 \
         clone --depth 1 https://github.com/ywci/interscope.git "$INTERSCOPE"; then
      ok=1
    else
      log_warning "git clone failed; falling back to the codeload tarball ..."
    fi
  else
    log_info "github.com unreachable; using the codeload tarball ..."
  fi
  if [ "$ok" != 1 ]; then
    if curl -sSL --max-time 90 -o /tmp/interscope.tar.gz \
        https://codeload.github.com/ywci/interscope/tar.gz/refs/heads/main; then
      mkdir -p "$INTERSCOPE"
      tar xzf /tmp/interscope.tar.gz -C "$INTERSCOPE" --strip-components=1
      rm -f /tmp/interscope.tar.gz
      chmod +x "$INTERSCOPE/install.sh" 2>/dev/null || true
      ok=1
      log_success "InterScope extracted from tarball."
    else
      log_warning "both git clone and codeload tarball download failed."
      log_warning "Install InterScope manually into $INTERSCOPE, then re-run ./install.sh."
    fi
  fi
fi

if [ "$OSS_CAD_DL" = 1 ]; then
  OSS_CAD_DIR=third_party/oss-cad-suite
  if [ -x "$OSS_CAD_DIR/bin/iverilog" ] && [ -x "$OSS_CAD_DIR/bin/sby" ]; then
    log_info "OSS CAD Suite already present at $OSS_CAD_DIR"
  elif ! command -v curl >/dev/null 2>&1; then
    log_warning "curl not found — cannot download the OSS CAD Suite; install it manually into $OSS_CAD_DIR."
  else
    TOKEN=""
    case "$(uname -s)-$(uname -m)" in
      Darwin-arm64)   TOKEN=darwin-arm64 ;;
      Darwin-x86_64)  TOKEN=darwin-x64 ;;
      Linux-x86_64)   TOKEN=linux-x64 ;;
      *) log_warning "no OSS CAD Suite asset for $(uname -s)-$(uname -m); install it manually into $OSS_CAD_DIR." ;;
    esac
    if [ -n "$TOKEN" ]; then
      log_info "looking up the newest OSS CAD Suite release asset ($TOKEN) ..."
      ASSET_URL=""
      if ! ASSET_URL=$(OSS_CAD_ASSET="$TOKEN" "$PY" scripts/oss_cad.py); then
        log_warning "no downloadable OSS CAD Suite asset found (offline/rate-limited?);"
        log_warning "install it manually into $OSS_CAD_DIR (see https://github.com/YosysHQ/oss-cad-suite-build)."
      fi
      if [ -n "$ASSET_URL" ]; then
        log_info "downloading $ASSET_URL ..."
        if curl -sSL --max-time 2400 -o "$OSS_CAD_DIR.tgz" "$ASSET_URL"; then
          mkdir -p "$OSS_CAD_DIR"
          tar xzf "$OSS_CAD_DIR.tgz" -C "$OSS_CAD_DIR" --strip-components=1
          rm -f "$OSS_CAD_DIR.tgz"
          if [ -x "$OSS_CAD_DIR/bin/iverilog" ]; then
            log_success "OSS CAD Suite installed at $OSS_CAD_DIR"
          else
            log_warning "OSS CAD Suite archive did not contain bin/iverilog — check $OSS_CAD_DIR."
          fi
        else
          rm -f "$OSS_CAD_DIR.tgz"
          log_warning "OSS CAD Suite download failed (offline?); install it manually into $OSS_CAD_DIR."
        fi
      fi
    fi
  fi
fi

if [ -x "$INTERSCOPE/install.sh" ]; then
  export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$(pwd)/.uv-python}"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$(pwd)/.uv-cache}"
  mkdir -p "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR"
  if [ -x "$(pwd)/.opam-bin/opam" ]; then
    export PATH="$(pwd)/.opam-bin:$PATH"
    export OPAMROOT="${OPAMROOT:-$(pwd)/.opam}"
    log_info "using in-tree opam: $(command -v opam) (OPAMROOT=$OPAMROOT)"
  fi
  OSS_CAD="$(pwd)/third_party/oss-cad-suite/bin"
  [ -x "$OSS_CAD/sby" ] || OSS_CAD="$(pwd)/oss-cad-suite/bin"
  if [ -x "$OSS_CAD/sby" ]; then
    export PATH="$OSS_CAD:$PATH"
    log_info "using OSS CAD Suite: $(command -v sby)"
  fi
  log_info "$MODE → forwarding '${FORWARD_ARGS[*]:-<none>}' to InterScope's install.sh ..."
  log_info "UV_PYTHON_INSTALL_DIR=$UV_PYTHON_INSTALL_DIR"
  if ( cd "$INTERSCOPE" && ./install.sh "${FORWARD_ARGS[@]}" ); then
    log_success "InterScope toolchain installed."
    SWITCH_BIN="$(pwd)/.opam/coq-8.18-ocaml-4.14/bin"
    if [ -x "$SWITCH_BIN/cuttlec" ] && [ ! -e "$SWITCH_BIN/koika" ]; then
      ln -sf cuttlec "$SWITCH_BIN/koika"
      log_info "symlinked koika -> cuttlec (InterScope's lowering expects the 'koika' name)."
    fi
    # GateCraft-side Kōika completion: InterScope's installer stops at the
    # cuttlec build, which needs the generated tests/examples dune.inc stubs
    # (the koika Makefile's `make configure` uses modern GNU make syntax that
    # macOS' make 3.81 rejects).  Build + install the OCaml/Coq libraries and
    # link the compiler into the opam switch bin.  The current InterScope
    # upstream resolves the Kōika source tree via KOIKA_DIR (see cli.py); the
    # checkout lives under GateCraft's third_party/ so the vendored
    # InterScope repo stays pristine.
    KOIKA_DIR="$(pwd)/third_party/koika"
    if [ ! -d "$KOIKA_DIR" ] && command -v git >/dev/null; then
      git clone --depth 1 https://github.com/mit-plv/koika.git "$KOIKA_DIR" 2>/dev/null || true
    fi
    if [ -d "$KOIKA_DIR" ] && [ -x .opam-bin/opam ]; then
      export OPAMROOT="$(pwd)/.opam"
      if eval "$(.opam-bin/opam env --switch=coq-8.18-ocaml-4.14 --set-switch)" 2>/dev/null; then
        ( cd "$KOIKA_DIR" \
          && touch tests/dune.inc examples/dune.inc \
          && dune build ocaml/cuttlec.exe \
          && dune build @install \
          && dune install ) \
          && ln -sf "$KOIKA_DIR/_build/default/ocaml/cuttlec.exe" "$SWITCH_BIN/cuttlec" \
          && ln -sf "$KOIKA_DIR/_build/default/ocaml/cuttlec.exe" "$SWITCH_BIN/koika" \
          && log_success "Kōika compiler + libraries installed (cuttlec in $SWITCH_BIN, source in $KOIKA_DIR)." \
          || log_warning "Kōika completion failed (check dune/opam logs); re-run manually."
      else
        log_warning "opam switch 'coq-8.18-ocaml-4.14' not available; Kōika completion skipped."
      fi
    fi
  else
    log_warning "InterScope's install.sh failed (external tools need network/opam)."
    log_warning "Re-run it manually:  cd $INTERSCOPE && ./install.sh"
  fi
else
  log_warning "InterScope not present — skipping its install.sh."
  log_warning "(re-run ./install.sh after InterScope is present)"
fi

echo ""
log_success "GateCraft is ready."
echo "  ./run.sh compile --matmul 2,3,4 --out build/matmul"
echo "  ./run.sh compile --spec examples/attention/attention.json --out build/attention"
echo "  ./run.sh verify  --spec examples/attention/attention.json --out build/verify"
