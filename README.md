# GateCraft: an LLM-to-RTL compiler

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

GateCraft compiles an LLM inference graph (HuggingFace / ONNX) into
**synthesizable RTL**, using **ISIR**
([InterScope](https://github.com/ywci/interscope)) as the
specification and verification IR.

```
HF / ONNX model ──frontend──► GIR ──► ISIR ──► synthesizable RTL
```

## 🧭 Two IRs, two jobs

* **GIR** (GateCraft IR), the *datapath* IR: tensors, fixed-point formats,
  matmul / attention / norms / activations.
* **ISIR** ([InterScope](https://github.com/ywci/interscope) IR), the *specification + verification* IR.
  Every GIR module lowers to a `.isir` spec for SymbiYosys / Kōika / ACL2.

> **Note on RTL generation:** RTL is emitted **from the ISIR spec**, never
> from GIR directly.  Kōika's lowering skips `mul`/`div`/`slice`/`mem_*` ops,
> so the wide datapath uses GateCraft's own direct ISIR → Verilog path (PWL
> nonlinearities); Kōika remains the verification path.

## ✨ What works today

* **GIR**: the datapath IR with fixed-point formats and ops for the whole
  transformer stack (matmul, attention, softmax, norms, activations,
  embeddings, RoPE, KV-cache).
* **Systolic GEMMs**: `Systolic` targets auto-tile onto output/weight-stationary
  PE arrays, bit-identical to the dense reference.
* **Sparsity (2:4)**: compressed `sparse_matmul`, bit-identical to the dense
  matmul.
* **Frontends**: JSON graphs and ONNX with **100% coverage of
  `sshleifer/tiny-gpt2`**, causal-mask folding, and auto-requantize.
* **RTL backend**: direct ISIR → synthesizable RTL with PWL nonlinearities
  (LUTs ~100–1000× smaller), bit-exact.
* **ISIR specs**: one `.isir` spec per op with safety properties + proof
  obligations (Kōika/ACL2/SymbiYosys).
* **Golden reference + top-level**: a bit-exact numpy reference and a
  scheduler that wire ops into one datapath; full tiny-gpt2 runs end-to-end
  bit-exactly under iverilog and Verilator.

## 🚀 Quick start

### Install

All commands run as `./install.sh [flags]`:

| Flags | What it does |
|:---|:---|
| *(none)* | Light install: Python + numpy + InterScope + ISIR schema |
| `--full` | Full external toolchain (Kōika + ACL2 + SymbiYosys) |
| `--koika` | Alias for `--full` |
| `--no-external` | Light install (explicit) |
| `--ml` | Add ML deps for HF export (torch/transformers/hf-hub) |
| `--oss-cad` | Add OSS CAD Suite into `third_party/oss-cad-suite` |

`install.sh` **delegates to InterScope's own installer** and adds the core
deps the compiler and its test suite need.

### Run

All commands run as `./run.sh <command>`:

| Command | What it does |
|:---|:---|
| `compile --matmul 2,3,4 --out build/matmul` | Compile a matmul demo to RTL + ISIR |
| `compile --spec examples/tiny_block/tiny_block.json --out build/tiny_block` | Compile a JSON graph demo |
| `compile --spec examples/attention/attention.json --out build/attention` | Compile the attention example |
| `verify --spec examples/attention/attention.json --out build/verify` | Lower GIR → `.isir` and drive InterScope's `--compile`/`--verify` (Kōika/ACL2/model-checking) |
| `benchmark --spec examples/attention/attention.json` | Flow + LUT-size metrics |
| `export-model sshleifer/tiny-gpt2 /tmp/tiny-gpt2.onnx` | HF model → ONNX (mirror-aware; needs `--ml`) |
| `benchmark --onnx /tmp/tiny-gpt2.onnx` | Op-coverage report for a real HF export |
| `test` | GateCraft's own check suite (unit, sim, heavy); the runner manages `PYTHONPATH`/`PATH` and skips sim checks when tools are absent |
| `test-isir --scope unit` | InterScope's own suite (`unit` needs no external tools; `integration`/`all` need the full toolchain) |
| `clean` | Remove everything downloaded or generated |

## 📄 License

GateCraft is released under the **MIT License**. See [LICENSE](LICENSE) for the full text.
