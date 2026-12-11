# tests/check_sim_harness.py
#
# Regression guard for gatecraft.backends.sim's testbench harness.
# The run_iverilog testbench used to hard-code an 18-bit out_idx wire, which
# truncated any model with more than 262144 output elements (seq-12 tiny-gpt2
# = 603084 logits -> needs 20 bits).  check_top_full and run_verilator use
# their own harnesses, so the bug only surfaced via sim.run_iverilog itself.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

_OSS_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin")
if os.path.isdir(_OSS_BIN):
    os.environ["PATH"] = _OSS_BIN + os.pathsep + os.environ.get("PATH", "")

import numpy as np

from gatecraft.backends import sim


def _check(tag, stream, burst):
    ids = np.array([[1, 2, 3, 4] + [0] * 8], dtype=np.int64)
    logits, argmax, ok = sim.run_iverilog("tests/data/tiny-gpt2-12.onnx", ids,
                                          stream_weights=stream, burst=burst, tag=tag)
    assert ok, f"{tag} failed (bit-exactness broken)"
    print(f"{tag} OK")


def main():
    _check("harness-iverilog-plain", False, 1)
    _check("harness-iverilog-streamed-b4", True, 4)
    print("ALL SIM-HARNESS CHECKS PASSED")


if __name__ == "__main__":
    main()
