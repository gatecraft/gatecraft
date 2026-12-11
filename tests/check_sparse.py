# tests/check_sparse.py
#
# 2:4 sparse matmul slice: GIR op, bit-exact reference, and HF→GIR→ISIR→RTL path.
# 
# ``sparse_matmul`` multiplies a dense activation by a 2:4-sparse weight compressed
# as ``(w_val, w_idx)`` (two non-zeros per group of four).  The reference is
# bit-identical to the dense matmul; the compressed weight flows through the
# JSON/ONNX frontend into GIR, then ISIR, then RTL.
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.gir import Fixed, Tensor, Module, Model, sparse_matmul, fixed_accumulator, fixed_product
from gatecraft import ref
from gatecraft.luts import compress_2_4
from gatecraft.backends import isir as isir_backend
from gatecraft.backends import rtl_backend
from gatecraft.frontend.graph import load_graph


def _dense_2_4(K=8, N=3, seed=0):
    rng = np.random.default_rng(seed)
    W = np.zeros((K, N), dtype=np.int64)
    for n in range(N):
        for g in range(K // 4):
            pos = rng.choice(4, size=2, replace=False)
            W[g * 4 + pos, n] = rng.integers(-8, 9, size=2)
    return W


def test_compress_2_4_roundtrip():
    W = _dense_2_4()
    w_val, w_idx = compress_2_4(W)
    assert w_val.shape == (4, 3) and w_idx.shape == (4, 3)
    # every index is a valid 2-bit position, and decompression recovers W
    assert (w_idx >= 0).all() and (w_idx <= 3).all()
    Wr = np.zeros_like(W)
    for n in range(3):
        for g in range(2):
            for j in range(2):
                Wr[g * 4 + w_idx[g * 2 + j, n], n] = w_val[g * 2 + j, n]
    assert np.array_equal(Wr, W)


def test_sparse_matmul_reference_matches_dense():
    K, N, M = 8, 3, 2
    W = _dense_2_4(K, N)
    w_val, w_idx = compress_2_4(W)
    fmt = Fixed(8, 0, True)
    acc = fixed_accumulator(fixed_product(fmt, fmt), K)
    a = Tensor("A", [M, K], fmt)
    n = sparse_matmul("C", a, Tensor("Wv", [K // 2, N], fmt), Tensor("Wi", [K // 2, N], Fixed(2, 0, False)), acc, K)
    mod = Module("sm", inputs=[a, Tensor("Wv", [K // 2, N], fmt), Tensor("Wi", [K // 2, N], Fixed(2, 0, False))],
                 outputs=[Tensor("C", [M, N], acc)], nodes=[n])
    model = Model("sm", [mod])
    rng = np.random.default_rng(1)
    Av = rng.integers(-8, 9, size=(M, K)).astype(np.int64)
    got = ref.evaluate(model, {"A": Av, "Wv": w_val, "Wi": w_idx})["C"]
    assert np.array_equal(got, Av @ W), f"{got} != {Av @ W}"


def test_hf_to_gir_to_rtl():
    K, N, M = 8, 3, 2
    W = _dense_2_4(K, N)
    w_val, w_idx = compress_2_4(W)
    spec = {
        "name": "sparse_fc",
        "inputs": [{"name": "a", "shape": [M, K], "dtype": "int8"}],
        "outputs": ["y"],
        "nodes": [{"op": "sparse_matmul", "name": "y", "inputs": ["a", "w_val", "w_idx"], "attrs": {"k": K}}],
        "constants": {
            "w_val": {"shape": [K // 2, N], "dtype": "int8", "values": w_val.tolist()},
            "w_idx": {"shape": [K // 2, N], "dtype": "uint8", "values": w_idx.tolist()},
        },
    }
    model, params = load_graph(spec)                                    # JSON -> GIR
    assert [n.op for n in model.modules[0].nodes] == ["sparse_matmul"]
    specs = isir_backend.emit_isir(model)                               # GIR -> ISIR
    assert "sparse_matmul_y" in specs
    rtl = rtl_backend.emit_verilog_from_gir(model)                      # ISIR -> RTL
    assert "module sparse_matmul_y" in rtl["sparse_matmul_y"]
    rng = np.random.default_rng(2)
    Av = rng.integers(-8, 9, size=(M, K)).astype(np.int64)
    got = ref.evaluate(model, {"a": Av}, params)["y"]                   # reference
    assert np.array_equal(got, Av @ W)


def test_sparse_isir_properties_consistent():
    # Every proof obligation must reference a defined property (the sparse spec
    # used to carry a dangling 'acc_bounds' PO — regression guard).
    import json
    from gatecraft.backends import isir as isir_backend
    spec = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "examples", "sparse", "sparse_matmul.json")))
    model, _ = load_graph(spec)
    doc = json.loads(isir_backend.emit_isir(model)["sparse_matmul_y"])["module"]
    prop_names = {p["name"] for p in doc["properties"]}
    assert "acc_bounds" in prop_names, "sparse spec must define acc_bounds"
    for po in doc["proof_obligations"]:
        assert po["property"] in prop_names, f"dangling PO: {po['property']}"
    print("test_sparse_isir_properties_consistent OK")


def test_onnx_sparse_weight_is_compressible():
    try:
        import onnx
        from onnx import helper, TensorProto, numpy_helper
        from gatecraft.frontend.onnx import load_onnx
    except ImportError:
        print("test_onnx_sparse_weight_is_compressible SKIPPED (onnx not installed)")
        return
    K, N, M = 8, 3, 2
    W = _dense_2_4(K, N).astype(np.float32)
    w = numpy_helper.from_array(W, name="W")
    mm = helper.make_node("MatMul", ["x", "W"], ["y"])
    g = helper.make_graph([mm], "fc",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [M, K])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])],
                          initializer=[w])
    model, params = load_onnx(helper.make_model(g))                     # ONNX -> GIR (dense)
    assert [n.op for n in model.modules[0].nodes] == ["matmul"]
    w_val, w_idx = compress_2_4(params["W"])                            # 2:4 compression
    rng = np.random.default_rng(3)
    Av = rng.integers(-8, 9, size=(M, K)).astype(np.int64)
    acc = np.zeros((M, N), dtype=np.int64)
    for j in range(K // 2):
        kk = (j // 2) * 4 + w_idx[j]
        acc += Av[:, kk] * w_val[j]
    assert np.array_equal(acc, Av @ params["W"])                        # sparse == dense


if __name__ == "__main__":
    test_compress_2_4_roundtrip()
    print("test_compress_2_4_roundtrip OK")
    test_sparse_matmul_reference_matches_dense()
    print("test_sparse_matmul_reference_matches_dense OK")
    test_hf_to_gir_to_rtl()
    print("test_hf_to_gir_to_rtl OK")
    test_onnx_sparse_weight_is_compressible()
    print("test_onnx_sparse_weight_is_compressible OK")
    test_sparse_isir_properties_consistent()
    print("test_sparse_isir_properties_consistent OK")
    print("ALL SPARSE (2:4) CHECKS PASSED")
