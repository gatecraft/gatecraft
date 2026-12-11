#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source scripts/common.sh
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

show_help() {
  cat <<EOF
${BOLD}GateCraft run.sh${RESET} — compile LLM graphs to FPGA RTL + ISIR

${BOLD}Commands:${RESET}
  compile [flags]        Compile a matmul demo (--matmul) or a JSON graph (--spec)
  verify  --spec FILE    Lower GIR -> .isir and drive InterScope proofs
  test-isir [--scope ..] Run InterScope's test suite (unit|integration|all)
  benchmark [flags]      Measure the GIR->ISIR->RTL flow (op coverage, LUT sizes,
                         artifact sizes, systolic plans).  --spec / --onnx.
  export-model ID [OUT]  Download a HuggingFace model (mirror-aware) + export ONNX
  test [--scope ..]      Run GateCraft's own check suite (unit|sim|heavy|all;
                         see tests/run_all.py).  Needs .venv (./install.sh).

${BOLD}Maintenance:${RESET}
  clean [--yes]          Remove ALL generated/downloaded artifacts
                         (build/, third_party/ incl. the OSS CAD Suite,
                         .venv/, .opam*, .uv-*, caches, the HF downloads
                         under tests/data/hf-*/, stray
                         .sv/.isir/.hex/summary.json, and any legacy
                         root oss-cad-suite/).  Prompts unless --yes.
  --help                 Show this help
  --version              Show version

Any other command/flag is forwarded to \`python -m gatecraft.cli\` (see
\`./run.sh compile --help\`).
EOF
}

clean() {
  local assume_yes=0
  [[ "${2:-}" == "--yes" || "${2:-}" == "-y" ]] && assume_yes=1

  local targets=(build examples/*/build third_party .venv .uv-python .uv-cache \
                 .xdg-cache .opam .opam-bin .pytest_cache \
                 tests/data/hf-tiny tests/data/hf-cache \
                 oss-cad-suite oss-cad-suite-*.tgz)
  log_warning "This removes the toolchain (incl. OSS CAD Suite) + vendored InterScope + compiler output:"
  for t in "${targets[@]}"; do
    [[ -e "$t" ]] && echo "    $t"
  done

  if [[ $assume_yes -eq 0 ]]; then
    if [[ -t 0 ]]; then
      read -r -p "Proceed? [y/N] " reply
      case "$reply" in
        [yY]|[yY][eE][sS]) ;;
        *) log_info "Aborted."; return 0 ;;
      esac
    else
      log_error "refusing to clean non-interactively without --yes"
    fi
  fi

  log_info "Cleaning generated artifacts ..."
  rm -rf "${targets[@]}"
  find . -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
  find . -name '*.pyc' -delete 2>/dev/null || true
  find . \( -name '*.sv' -o -name '*.isir' -o -name '*.hex' -o -name 'summary.json' \) -delete 2>/dev/null || true
  log_success "Cleaned. Re-run ./install.sh to rebuild the toolchain + vendored InterScope"
  log_info "        (the OSS CAD Suite is not fetched by install.sh — re-download it separately)."
}

case "${1:-}" in
  clean|--clean)
    clean "$@"
    exit 0
    ;;
  test)
    shift
    if [ ! -x .venv/bin/python ]; then
      log_error ".venv not found — run ./install.sh first (it creates the Python env)."
      exit 1
    fi
    exec .venv/bin/python tests/run_all.py "$@"
    ;;
  benchmark)
    shift
    exec .venv/bin/python scripts/benchmark.py "$@"
    ;;
  export-model)
    shift
    if [ "$#" -lt 1 ]; then
      log_error "usage: ./run.sh export-model MODEL_ID [OUT.onnx]"
      exit 1
    fi
    exec .venv/bin/python scripts/export_hf_model.py "$@"
    ;;
  --help|-h)
    show_help
    exit 0
    ;;
  --version|-V)
    echo "GateCraft 0.1"
    exit 0
    ;;
esac

if [ ! -x .venv/bin/python ]; then
  log_error ".venv not found — run ./install.sh first (it creates the Python env)."
fi
exec .venv/bin/python -m gatecraft.cli "$@"
