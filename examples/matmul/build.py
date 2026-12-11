# examples/matmul/build.py
#
# Demo: compile a fixed-point matrix-multiply engine to RTL + ISIR.
# 
# Run from the repo root::
# 
#     PYTHONPATH=. python examples/matmul/build.py

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from gatecraft.cli import build_matmul_model, sample_inputs, compile_matmul  # noqa: E402
from gatecraft.backends import isir, isir_to_rtl  # noqa: E402
from gatecraft import ref  # noqa: E402


def main() -> None:
    M, K, N = 2, 3, 4
    model = build_matmul_model(M, K, N, aw=8, bw=8)
    inputs = sample_inputs(M, K, N, seed=0)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")
    os.makedirs(out, exist_ok=True)

    # RTL is generated from the ISIR spec (GIR -> ISIR -> Verilog).
    specs = isir.emit_isir(model)
    verilog = isir_to_rtl.emit_verilog_from_gir(model)

    for key, src in verilog.items():
        with open(os.path.join(out, f"{key}.sv"), "w") as f:
            f.write(src)
    for key, src in specs.items():
        with open(os.path.join(out, f"{key}.isir"), "w") as f:
            f.write(src)

    ref.emit_vectors(model, inputs, out)
    expected = ref.evaluate(model, inputs)

    print("Generated in", out)
    print("Expected C =")
    print(expected["C"])


if __name__ == "__main__":
    main()
