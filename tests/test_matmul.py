import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.backends import isir as isir_backend
from gatecraft.backends import rtl_backend
from gatecraft.cli import build_matmul_model, sample_inputs
from gatecraft import ref


def test_matmul_reference_matches_numpy():
    M, K, N = 2, 3, 4
    model = build_matmul_model(M, K, N, aw=8, bw=8)
    inputs = sample_inputs(M, K, N, seed=0)
    got = ref.evaluate(model, inputs)["C"]
    exp = np.matmul(inputs["A"].astype(np.int64), inputs["B"].astype(np.int64))
    assert np.array_equal(got, exp), f"{got} != {exp}"


def test_rtl_generation_via_isir():
    model = build_matmul_model(2, 3, 4)
    verilog = rtl_backend.emit_verilog_from_gir(model)
    src = verilog["matmul_C"]
    assert "module matmul_C" in src
    assert "always @(posedge clk" in src
    assert "endmodule" in src


def test_isir_generation_schema_keys():
    model = build_matmul_model(2, 3, 4)
    specs = isir_backend.emit_isir(model)
    doc = json.loads(specs["matmul_C"])
    assert doc["isir_version"] == "0.1"
    m = doc["module"]
    for req in ("name", "clocks", "resets", "state", "rules"):
        assert req in m, f"missing required key {req}"
    assert m["name"] == "matmul_C"
    assert any(r["name"] == "mac" for r in m["rules"])
    assert any(d["type"] == "assume" for d in m["directives"])
    assert any(s["name"] == "fsm" for s in m["state"])
    assert any(s["name"] == "acc" for s in m["state"])
    assert len(m["proof_obligations"]) >= 1


def test_vectors_generated(tmp_path):
    model = build_matmul_model(2, 3, 4)
    inputs = sample_inputs(2, 3, 4, seed=1)
    written = ref.emit_vectors(model, inputs, str(tmp_path))
    for name in ("a.hex", "b.hex", "c_exp.hex"):
        p = written[name]
        assert os.path.exists(p)
        assert os.path.getsize(p) > 0


if __name__ == "__main__":
    import tempfile

    test_matmul_reference_matches_numpy()
    print("test_matmul_reference_matches_numpy OK")
    test_rtl_generation_via_isir()
    print("test_rtl_generation_via_isir OK")
    test_isir_generation_schema_keys()
    print("test_isir_generation_schema_keys OK")
    with tempfile.TemporaryDirectory() as tmp:
        test_vectors_generated(tmp)
    print("test_vectors_generated OK")
    print("ALL MATMUL CHECKS PASSED")
