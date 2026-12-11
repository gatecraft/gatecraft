# src/gatecraft/frontend/graph.py
#
# Normalized model-graph frontend (JSON) -> ``gatecraft.gir.Model``.
# 
# A normalized graph is the common denominator the ONNX and (future) HuggingFace
# importers reduce to.  It is a flat, topologically-ordered list of compute nodes
# with named tensors and explicit constants (weights).
# 
# Example::
# 
#     {
#       "name": "tiny_block",
#       "inputs": [{"name": "x", "shape": [1, 16]}],
#       "outputs": ["out"],
#       "nodes": [
#         {"op": "matmul", "name": "qkv", "inputs": ["x", "W"]},
#         {"op": "add",    "name": "bias", "inputs": ["qkv", "b"]},
#         {"op": "relu",   "name": "act",  "inputs": ["bias"]}
#       ],
#       "constants": {
#         "W": {"shape": [16, 16], "dtype": "int8", "values": [[...]]},
#         "b": {"shape": [16],     "dtype": "int8", "values": [...]}
#       }
#     }
# 
# Floating-point constants are quantized to fixed-point integers on import (so the
# whole graph is RTL-emittable).  Returns ``(Model, params)`` where ``params`` maps
# constant names to integer (fixed-point) arrays.

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from .. import gir
from ..gir import Fixed, FloatT, Model, Module, Tensor, fixed_accumulator, fixed_product
from ..settings import settings

# string dtype -> (IR dtype).  Floats are mapped to fixed-point via ``quant``.
_INT_DTYPES = {
    "int8": Fixed(8, 0, True),
    "uint8": Fixed(8, 0, False),
    "int16": Fixed(16, 0, True),
    "uint16": Fixed(16, 0, False),
    "int32": Fixed(32, 0, True),
    "int64": Fixed(64, 0, True),
    "bool": Fixed(1, 0, False),
}
_FLOAT_DTYPES = {
    "fp16": FloatT(5, 10),
    "bf16": FloatT(8, 7),
    "fp32": FloatT(8, 23),
    "float16": FloatT(5, 10),
    "float32": FloatT(8, 23),
}

DEFAULT_QUANT = settings.quant_fmts()


def resolve_dtype(dtype: Any, quant: Optional[Dict[str, Fixed]] = None) -> Any:
    quant = {**DEFAULT_QUANT, **(quant or {})}
    if isinstance(dtype, dict):
        kind = dtype.get("kind")
        if kind == "fixed":
            return Fixed(int(dtype["width"]), int(dtype.get("frac", 0)), bool(dtype.get("signed", True)))
        if kind == "float":
            return FloatT(int(dtype["exp"]), int(dtype["man"]))
        raise ValueError(f"unknown dtype dict {dtype!r}")
    if dtype in _INT_DTYPES:
        return _INT_DTYPES[dtype]
    if dtype in _FLOAT_DTYPES:
        return quant.get(dtype, _FLOAT_DTYPES[dtype])
    raise ValueError(f"unknown dtype string {dtype!r}")


def _infer_output_dtype(op: str, in_dtypes: List[Any], attrs: Dict[str, Any]) -> Any:
    a, b = in_dtypes[0], in_dtypes[1] if len(in_dtypes) > 1 else None
    if op == "matmul":
        if not isinstance(a, Fixed) or not isinstance(b, Fixed):
            raise TypeError(f"matmul requires fixed-point inputs, got {a!r}/{b!r}")
        k = int(attrs.get("k")) if attrs.get("k") is not None else None
        # K is taken from the producing shapes at build time; caller supplies attrs['k'].
        return fixed_accumulator(fixed_product(a, b), k or 1)
    if op == "sparse_matmul":
        # a @ W with 2:4-compressed W (w_val is operand 2); accumulator over K.
        w = in_dtypes[1]
        if not isinstance(a, Fixed) or not isinstance(w, Fixed):
            raise TypeError(f"sparse_matmul requires fixed-point inputs, got {a!r}/{w!r}")
        k = int(attrs.get("k"))
        return fixed_accumulator(fixed_product(a, w), k or 1)
    if op == "add" or op == "sub":
        wa, wb = a.width, b.width
        fa, fb = a.frac, b.frac
        return Fixed(max(wa, wb) + 1, max(fa, fb), a.signed or b.signed)
    if op == "mul":
        return Fixed(a.width + b.width, a.frac + b.frac, a.signed or b.signed)
    if op == "pow":
        e = float(attrs.get("exponent", 2.0))
        if isinstance(a, Fixed):
            return Fixed(int(round(a.width * e)), int(round(a.frac * e)), a.signed)
        return a
    if op == "embedding":
        # output is a table row -> the table's (weight) format, not the id format
        return b if b is not None else a
    if op in ("relu", "gelu", "silu", "sigmoid", "softmax", "layernorm", "rmsnorm", "attention", "scale", "rotary", "transpose", "reshape", "tanh", "sqrt", "pow", "div", "eq", "where", "slice", "expand"):
        return a
    raise NotImplementedError(f"output dtype inference for op '{op}'")


def _lower_attention(name: str, inames: List[str], attrs: Dict[str, Any],
                     tensor_shapes: Dict[str, List[int]], tensor_dtypes: Dict[str, Any],
                     nodes: List[gir.Node]) -> None:
    """Lower ``attention(q, k^T, v)`` into matmul -> scale -> softmax -> matmul.

    Assumes ``k`` is already provided transposed as ``[D, S]`` (the IR has no
    explicit transpose pass yet).  ``q``/``v`` are ``[S, D]``.
    """
    q, kt, v = inames[0], inames[1], inames[2]
    S, D = tensor_shapes[q][0], tensor_shapes[q][1]
    factor = float(attrs.get("scale", 0.0)) or float(D) ** -0.5

    s_node = gir.Node("matmul", f"{name}_scores", [q, kt],
                     _infer_output_dtype("matmul", [tensor_dtypes[q], tensor_dtypes[kt]], {"k": D}),
                     [S, S], {"k": D})
    s2_node = gir.Node("scale", f"{name}_scaled", [s_node.name], s_node.dtype, [S, S], {"factor": factor})
    p_node = gir.Node("softmax", f"{name}_probs", [s2_node.name], s2_node.dtype, [S, S], {"dim": -1})
    o_node = gir.Node("matmul", name, [p_node.name, v],
                     _infer_output_dtype("matmul", [p_node.dtype, tensor_dtypes[v]], {"k": S}),
                     [S, D], {"k": S})

    for nd in (s_node, s2_node, p_node, o_node):
        nodes.append(nd)
        tensor_shapes[nd.name] = nd.shape
        tensor_dtypes[nd.name] = nd.dtype


def load_graph(spec: Dict[str, Any], quant: Optional[Dict[str, Fixed]] = None,
               activation_fmt: Optional[Fixed] = None) -> Tuple[Model, Dict[str, np.ndarray]]:
    """Build a GIR model from a normalized graph.

    ``activation_fmt`` is the fixed-point format used for activations (the
    requantize target before LUT-backed ops).  Defaults to ``Fixed(16, 8)``
    (wider => better accuracy, larger LUTs); pass ``Fixed(8, 4)`` for smaller
    LUTs at the cost of precision."""
    name = spec["name"]
    graph_inputs: List[Tensor] = []
    constants: Dict[str, Dict[str, Any]] = spec.get("constants", {})
    const_names = set(constants.keys())

    inputs: List[Tensor] = []
    for i in spec.get("inputs", []):
        if i["name"] in const_names:
            continue
        inputs.append(Tensor(i["name"], list(i["shape"]), resolve_dtype(i.get("dtype", "fp32"), quant)))

    for cname, cspec in constants.items():
        inputs.append(Tensor(cname, list(cspec["shape"]), resolve_dtype(cspec["dtype"], quant), const=True))

    # Build nodes with shape/dtype inference.
    tensor_shapes: Dict[str, List[int]] = {t.name: t.shape for t in inputs}
    tensor_dtypes: Dict[str, Any] = {t.name: t.dtype for t in inputs}
    nodes: List[gir.Node] = []

    for n in spec.get("nodes", []):
        op = n["op"]
        nname = n["name"]
        inames = list(n["inputs"])
        attrs = dict(n.get("attrs", {}))

        if op == "attention":
            _lower_attention(nname, inames, attrs, tensor_shapes, tensor_dtypes, nodes)
            continue

        if op == "matmul":
            ash = tensor_shapes[inames[0]]
            bsh = tensor_shapes[inames[1]]
            attrs["k"] = ash[-1]
            shape = ash[:-1] + [bsh[-1]]
        elif op == "sparse_matmul":
            ash = tensor_shapes[inames[0]]
            wsh = tensor_shapes[inames[1]]
            attrs["k"] = ash[-1]          # full reduction dim K
            shape = ash[:-1] + [wsh[-1]]
        elif op in ("add", "sub", "mul", "div", "eq", "where"):
            shape = list(tensor_shapes[inames[0]])
        elif op == "slice":
            shape = list(tensor_shapes[inames[0]])
            for ax, s, e in zip(attrs["axes"], attrs["starts"], attrs["ends"]):
                if ax < 0:
                    ax += len(shape)
                shape[ax] = (e if e >= 0 else shape[ax] + e) - s
        elif op == "expand":
            shape = list(attrs["shape"])
        elif op in ("relu", "gelu", "silu", "sigmoid", "softmax", "layernorm", "rmsnorm", "scale", "rotary", "tanh", "sqrt", "pow"):
            shape = list(tensor_shapes[inames[0]])
        elif op == "transpose":
            shape = [tensor_shapes[inames[0]][p] for p in attrs["perm"]]
        elif op == "reshape":
            shape = list(attrs["shape"])
            if -1 in shape:
                total = 1
                for d in tensor_shapes[inames[0]]:
                    total *= d
                known = 1
                for d in shape:
                    if d != -1:
                        known *= d
                shape[shape.index(-1)] = total // known
        elif op == "embedding":
            shape = list(tensor_shapes[inames[0]]) + [int(attrs["hidden"])]
        else:
            raise NotImplementedError(f"frontend: unknown op '{op}'")

        dtype = _infer_output_dtype(op, [tensor_dtypes[i] for i in inames], attrs)
        node = gir.Node(op, nname, inames, dtype, shape, attrs)
        nodes.append(node)
        tensor_shapes[nname] = shape
        tensor_dtypes[nname] = dtype

    # Requantize the input of every LUT-backed op (gelu/silu/sigmoid/softmax/
    # layernorm/rmsnorm) to a narrow activation format: a 2**W LUT explodes for
    # wide matmul accumulators (W=18 -> 262144 entries -> ~4 MB of Verilog).
    # This also covers indirect chains like matmul -> scale -> softmax.
    rq_fmt = activation_fmt if activation_fmt is not None else settings.activation_format()
    lut_acts = {"gelu", "silu", "sigmoid", "tanh", "sqrt", "softmax", "layernorm", "rmsnorm"}
    expanded: List[gir.Node] = []
    for n in nodes:
        for idx, i in enumerate(n.inputs):
            dt = tensor_dtypes.get(i)
            if n.op in lut_acts and isinstance(dt, Fixed) and dt.width > rq_fmt.width:
                rq_name = i + "_rq"
                if rq_name not in tensor_dtypes:  # insert once (shared inputs)
                    expanded.append(gir.Node("requantize", rq_name, [i], rq_fmt,
                                             list(tensor_shapes[i]), {}))
                    tensor_shapes[rq_name] = list(tensor_shapes[i])
                    tensor_dtypes[rq_name] = rq_fmt
                n.inputs[idx] = rq_name
        expanded.append(n)
    nodes = expanded
    # recompute dtypes (the LUT op now sees the narrow requantized input)
    for n in nodes:
        if n.op == "requantize":
            continue
        n.dtype = _infer_output_dtype(n.op, [tensor_dtypes[i] for i in n.inputs], n.attrs)
        tensor_dtypes[n.name] = n.dtype

    outputs: List[Tensor] = []
    for oname in spec.get("outputs", []):
        outputs.append(Tensor(oname, tensor_shapes[oname], tensor_dtypes[oname]))

    module = Module(name, inputs=inputs, outputs=outputs, nodes=nodes)
    model = Model(name, [module])

    params: Dict[str, np.ndarray] = {}
    const_dtypes: Dict[str, Any] = {}
    for cname, cspec in constants.items():
        arr = np.asarray(cspec["values"], dtype=np.float64)
        dt = resolve_dtype(cspec["dtype"], quant)
        const_dtypes[cname] = dt
        if isinstance(dt, Fixed):
            from .. import ref
            params[cname] = ref.quantize(arr, dt)
        else:
            params[cname] = arr
    model.attrs["constant_dtypes"] = const_dtypes
    return model, params
