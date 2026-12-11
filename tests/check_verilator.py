# tests/check_verilator.py
#
# Compiled-simulation backend check: run the generated Verilog under Verilator
# and confirm the full streamed logits are bit-exact against the numpy reference.
# 
# Uses ``sshleifer/tiny-gpt2`` (``/tmp/tiny-gpt2.onnx``) if present; otherwise it
# skips.  This exercises :mod:`gatecraft.backends.sim` (Verilator path), including
# the wide signed-literal lowering required for Verilator's self-determined
# product sizing.
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.backends.sim import run_verilator


def _tool(name):
    c = shutil.which(name)
    if c:
        return c
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", name)
    return cand if os.path.isfile(cand) else None


def main():
    if _tool("verilator") is None:
        print("verilator not found — SKIP")
        return
    if not os.path.isfile("tests/data/tiny-gpt2.onnx"):
        print("/tmp/tiny-gpt2.onnx not found — SKIP (export it first)")
        return

    ids = np.array([[1, 2, 3, 4]], dtype=np.int64)
    logits, argmax, ok = run_verilator("tests/data/tiny-gpt2.onnx", ids, tag="tiny-gpt2")
    assert ok, "Verilator logits do not match the reference"
    print("VERILATOR tiny-gpt2 END-TO-END OK (%d logits bit-exact)" % logits.size)


if __name__ == "__main__":
    main()
