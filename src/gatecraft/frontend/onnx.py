# src/gatecraft/frontend/onnx.py
#
# ONNX frontend -> normalized graph -> ``gatecraft.gir.Model``.

from __future__ import annotations

import numpy as np
from typing import Any, Dict, Optional, Tuple
from .graph import load_graph
from ..settings import settings
from ..gir import Model


_ONNX_DTYPE = None  # filled lazily


def _dtype_string(tensor_type) -> str:
    import onnx
    m = {
        onnx.TensorProto.FLOAT: "fp32",
        onnx.TensorProto.FLOAT16: "fp16",
        onnx.TensorProto.BFLOAT16: "bf16",
        onnx.TensorProto.INT8: "int8",
        onnx.TensorProto.UINT8: "uint8",
        onnx.TensorProto.INT16: "int16",
        onnx.TensorProto.INT32: "int32",
        onnx.TensorProto.INT64: "int32",
    }
    return m.get(tensor_type, "fp32")


def load_onnx(model_or_path, quant: Optional[Dict[str, Any]] = None,
              activation_fmt: Optional[Any] = None) -> Tuple[Model, Dict[str, np.ndarray]]:
    import onnx
    from onnx import numpy_helper

    proto = onnx.load(model_or_path) if isinstance(model_or_path, str) else model_or_path
    g = proto.graph

    constants: Dict[str, Dict[str, Any]] = {}
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        constants[init.name] = {
            "shape": list(arr.shape),
            "dtype": _dtype_string(init.data_type),
            "values": arr.tolist(),
        }

    init_names = {i.name for i in g.initializer}
    inputs = []
    for vi in g.input:
        if vi.name in init_names:
            continue
        dims = [d.dim_value if d.dim_value else (d.dim_param if d.dim_param else -1) for d in vi.type.tensor_type.shape.dim]
        inputs.append({"name": vi.name, "shape": dims or [-1], "dtype": _dtype_string(vi.type.tensor_type.elem_type)})

    def norm_op(op_type: str) -> str:
        return {
            "MatMul": "matmul", "Gemm": "matmul", "Add": "add", "Sub": "sub", "Mul": "mul",
            "Div": "div",
            "Relu": "relu", "Sigmoid": "sigmoid", "Gelu": "gelu", "Silu": "silu",
            "Softmax": "softmax", "LayerNormalization": "layernorm", "RMSNormalization": "rmsnorm",
            "RotaryEmbedding": "rotary", "Transpose": "transpose", "Reshape": "reshape",
            "Tanh": "tanh", "Sqrt": "sqrt",
        }.get(op_type)

    # Static shapes (via ONNX shape inference) + a constant folder for the
    # data-independent ops (Shape/ConstantOfShape/Equal/Where/Expand/Slice on
    # constants) that make up the causal mask.
    from onnx import shape_inference
    mi = shape_inference.infer_shapes(proto, strict_mode=False)
    shape_map = {}
    for vi in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output):
        shape_map[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]

    vals: Dict[str, Any] = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            for a in n.attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t)
                    vals[n.output[0]] = arr
                    # scalar/vector constants become params (referenced by div/scale/embedding)
                    if a.t.data_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
                                         onnx.TensorProto.DOUBLE, onnx.TensorProto.INT64,
                                         onnx.TensorProto.INT32):
                        constants[n.output[0]] = {"shape": list(arr.shape),
                                                  "dtype": _dtype_string(a.t.data_type),
                                                  "values": arr.tolist()}
    for _ in range(5):  # iterate: Shape -> ConstantOfShape -> Equal -> Where -> Expand
        for n in g.node:
            if n.output[0] in vals:
                continue
            if n.op_type == "Shape" and n.input[0] in shape_map:
                vals[n.output[0]] = np.array(shape_map[n.input[0]], dtype=np.int64)
            elif n.op_type == "ConstantOfShape" and n.input[0] in vals:
                shp = tuple(int(v) for v in vals[n.input[0]].flatten())
                value = 0
                for a in n.attribute:
                    if a.name == "value":
                        value = float(np.asarray(numpy_helper.to_array(a.t)).flatten()[0])
                vals[n.output[0]] = np.full(shp, value)
            elif n.op_type == "Slice" and all(i in vals for i in n.input if i):
                x = vals[n.input[0]]
                starts = [int(v) for v in vals[n.input[1]].flatten()]
                ends = [int(v) for v in vals[n.input[2]].flatten()]
                axes = ([int(v) for v in vals[n.input[3]].flatten()]
                        if len(n.input) > 3 and n.input[3] in vals else list(range(len(starts))))
                sl = [slice(None)] * x.ndim
                for ax, s, e in zip(axes, starts, ends):
                    if ax < 0:
                        ax += x.ndim
                    sl[ax] = slice(s, e)
                vals[n.output[0]] = x[tuple(sl)]
            elif n.op_type == "Equal" and all(i in vals for i in n.input if i):
                vals[n.output[0]] = (vals[n.input[0]] == vals[n.input[1]]).astype(np.int64)
            elif n.op_type == "Where" and all(i in vals for i in n.input if i):
                vals[n.output[0]] = np.where(vals[n.input[0]] != 0, vals[n.input[1]], vals[n.input[2]])
            elif n.op_type == "Expand" and n.input[1] in vals:
                shp = tuple(int(v) for v in vals[n.input[1]].flatten())
                vals[n.output[0]] = np.broadcast_to(vals[n.input[0]], shp)
            elif n.op_type in ("Add", "Sub", "Mul", "Div", "Pow", "Sqrt", "Cast", "Neg", "Abs") \
                    and all(i in vals for i in n.input if i):
                # Generic constant folding: fold elementwise math on constants
                # (e.g. the attention scale Add(zeros, Pow(1.0, 0.5)) == 1.0),
                # so Div/Pow-by-scalar lowering and DCE can absorb such chains.
                xs = [np.asarray(vals[i], dtype=np.float64) for i in n.input if i]
                if n.op_type == "Add":
                    v = xs[0] + xs[1]
                elif n.op_type == "Sub":
                    v = xs[0] - xs[1]
                elif n.op_type == "Mul":
                    v = xs[0] * xs[1]
                elif n.op_type == "Div":
                    v = xs[0] / xs[1]
                elif n.op_type == "Pow":
                    v = xs[0] ** xs[1]
                elif n.op_type == "Sqrt":
                    v = np.sqrt(xs[0])
                elif n.op_type == "Cast":
                    v = xs[0]
                elif n.op_type == "Neg":
                    v = -xs[0]
                else:
                    v = np.abs(xs[0])
                vals[n.output[0]] = v

    # Detect the causal attention mask: Add(scores, mask) where the mask traces
    # back to a folded constant carrying -inf in the upper triangle (GPT-2's
    # `Expand(lower_triangular_mask, shape)`).  Fold the Add away (alias its
    # output to the scores) and mark the downstream softmax causal.
    causal_adds: Dict[str, str] = {}
    producer = {o: n for n in g.node for o in n.output}
    for n in g.node:
        if n.op_type != "Add" or len(n.input) != 2:
            continue
        m = producer.get(n.input[1])
        mask_val = vals.get(n.input[1])
        if m is not None and m.op_type == "Expand" and m.input[0] in vals:
            mask_val = vals[m.input[0]]
        if mask_val is not None:
            arr = np.asarray(mask_val, dtype=np.float64)
            if arr.ndim >= 2 and bool(np.isneginf(arr).any() or (arr < -1e30).any()):
                causal_adds[n.output[0]] = n.input[0]

    # Detect the Where-based causal mask (transformers eager attention):
    # Softmax(Where(triu_bool, scores, -inf/min)).  Fold the Where away (alias
    # its output to the scores branch) and mark the downstream softmax causal.
    causal_wheres: Dict[str, str] = {}
    for n in g.node:
        if n.op_type != "Where" or len(n.input) != 3:
            continue
        cond, xb, yb = n.input
        cond_val = vals.get(cond)
        if cond_val is None or np.asarray(cond_val).dtype != np.bool_:
            continue
        t = np.asarray(cond_val)
        if t.ndim < 2 or t.shape[-1] != t.shape[-2]:
            continue
        core = t[tuple([0] * (t.ndim - 2))]  # [seq, seq] mask core
        seq = core.shape[0]
        i = np.arange(seq)
        if not bool(np.all(core == (i[None, :] <= i[:, None]))):
            continue
        min_val = vals.get(yb)
        if min_val is None or not bool(np.any(np.asarray(min_val, dtype=np.float64) < -1e30)):
            continue
        causal_wheres[n.output[0]] = xb

    # Skip shape/value constants (not data); Identity/Cast are passthroughs.
    alias: Dict[str, str] = {}

    def _resolve(name: str) -> str:
        """Resolve an alias chain transitively (Where -> Cast -> scores)."""
        seen = set()
        while name in alias and name not in seen:
            seen.add(name)
            name = alias[name]
        return name

    nodes = []
    for n in g.node:
        if n.op_type == "Constant":
            continue
        # Fold the causal-mask Add: its output aliases the (unmasked) scores.
        if n.op_type == "Add" and n.output[0] in causal_adds:
            alias[n.output[0]] = causal_adds[n.output[0]]
            continue
        # Fold the causal-mask Where: its output aliases the scores branch.
        if n.op_type == "Where" and n.output[0] in causal_wheres:
            alias[n.output[0]] = causal_wheres[n.output[0]]
            continue
        if n.op_type in ("Identity", "Cast"):
            # Cast(int -> float) of a constant: convert to a float constant
            # (e.g. the head_dim int -> float before sqrt/div).
            if n.op_type == "Cast" and n.input[0] in vals:
                to = next((a.i for a in n.attribute if a.name == "to"), None)
                if to in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE):
                    arr = np.asarray(vals[n.input[0]], dtype=np.float64)
                    constants[n.output[0]] = {"shape": list(arr.shape), "dtype": "fp32",
                                              "values": arr.tolist()}
                    vals[n.output[0]] = arr
                    continue
            alias[n.output[0]] = alias.get(n.input[0], n.input[0])
            continue
        # Folded constant: register it as a param and skip (consumers read it by name).
        if n.op_type in ("Shape", "ConstantOfShape") or (
                n.op_type in ("Equal", "Where", "Expand", "Slice",
                              "Add", "Sub", "Mul", "Div", "Pow", "Sqrt",
                              "Cast", "Neg", "Abs")
                and n.output[0] in vals):
            if n.output[0] in vals:
                arr = np.asarray(vals[n.output[0]])
                if np.issubdtype(arr.dtype, np.integer):
                    constants[n.output[0]] = {"shape": list(arr.shape), "dtype": "int64",
                                              "values": arr.astype(np.int64).tolist()}
                else:
                    constants[n.output[0]] = {"shape": list(arr.shape), "dtype": "fp32",
                                              "values": arr.tolist()}
            continue
        # Gather(table, ids) -> embedding(ids, table).
        if n.op_type == "Gather":
            dshape = constants[n.input[0]]["shape"]
            nodes.append({"op": "embedding", "name": n.output[0],
                          "inputs": [n.input[1], n.input[0]],
                          "attrs": {"vocab": dshape[0], "hidden": dshape[1]}})
            continue
        # Div/Pow by a scalar constant.
        if n.op_type == "Div" and n.input[1] in vals:
            c = float(np.asarray(vals[n.input[1]]).flatten()[0])
            nodes.append({"op": "scale", "name": n.output[0],
                          "inputs": [n.input[0]], "attrs": {"factor": 1.0 / c}})
            continue
        if n.op_type == "Pow" and n.input[1] in vals:
            e = float(np.asarray(vals[n.input[1]]).flatten()[0])
            nodes.append({"op": "pow", "name": n.output[0],
                          "inputs": [n.input[0]], "attrs": {"exponent": e}})
            continue
        # Split(x, axis, split) -> one slice node per chunk.
        if n.op_type == "Split":
            axis = next((a.i for a in n.attribute if a.name == "axis"), 0)
            splits = (list(numpy_helper.to_array(n.attribute[0].t).flatten())
                      if len(n.input) > 1 and n.input[1] in vals and False else None)
            # read split sizes from attribute or second input
            sizes = None
            for a in n.attribute:
                if a.name == "split":
                    sizes = list(a.ints)
            if sizes is None and len(n.input) > 1 and n.input[1] in vals:
                sizes = [int(v) for v in vals[n.input[1]].flatten()]
            offset = 0
            for oi, out in enumerate(n.output):
                sz = sizes[oi] if sizes else None
                attrs = {"starts": [offset], "ends": [offset + sz] if sz else [2**31 - 1],
                         "axes": [axis]}
                nodes.append({"op": "slice", "name": out, "inputs": [n.input[0]], "attrs": attrs})
                if sz:
                    offset += sz
            continue
        # Elementwise/shape ops with special operand handling.
        inames = [_resolve(i) for i in n.input if i]
        if n.op_type == "Equal":
            nodes.append({"op": "eq", "name": n.output[0], "inputs": inames, "attrs": {}})
            continue
        if n.op_type == "Where":
            nodes.append({"op": "where", "name": n.output[0], "inputs": inames, "attrs": {}})
            continue
        if n.op_type == "Slice":
            starts = [int(v) for v in vals[n.input[1]].flatten()]
            ends = [int(v) for v in vals[n.input[2]].flatten()]
            axes = ([int(v) for v in vals[n.input[3]].flatten()]
                    if len(n.input) > 3 and n.input[3] in vals else list(range(len(starts))))
            nodes.append({"op": "slice", "name": n.output[0], "inputs": [inames[0]],
                          "attrs": {"starts": starts, "ends": ends, "axes": axes}})
            continue
        if n.op_type == "Expand":
            shp = ([int(v) for v in vals[n.input[1]].flatten()] if n.input[1] in vals
                   else shape_map.get(n.output[0]))
            nodes.append({"op": "expand", "name": n.output[0], "inputs": [inames[0]],
                          "attrs": {"shape": shp or []}})
            continue
        op = norm_op(n.op_type)
        if op is None:
            raise NotImplementedError(f"ONNX op '{n.op_type}' not yet lowered by the GateCraft frontend")
        attrs = {}
        for a in n.attribute:
            if a.name in ("axis", "epsilon", "dim"):
                attrs[a.name] = a.f if a.type == a.FLOAT else a.i
            if a.name == "perm":
                attrs["perm"] = list(a.ints)
        if op == "softmax":
            attrs["dim"] = attrs.get("axis", -1)
            if n.input and (n.input[0] in causal_adds or n.input[0] in causal_wheres):
                attrs["causal"] = True
        if op in ("layernorm", "rmsnorm"):
            attrs["eps"] = attrs.get("epsilon", settings.norm_eps)
        if op == "reshape" and len(n.input) > 1:
            shp = vals.get(n.input[1])
            if shp is not None:
                attrs["shape"] = [int(v) for v in np.asarray(shp).flatten()]
        if n.op_type == "Gemm":
            inames = inames[:2]
        if n.op_type == "RotaryEmbedding":
            inames = inames[:1]
        if n.op_type == "Reshape":
            inames = inames[:1]
        nodes.append({"op": op, "name": n.output[0], "inputs": inames, "attrs": attrs})

    outputs = [_resolve(o.name) for o in g.output]

    # Dead-node elimination: drop nodes (e.g. the folded causal-mask subgraph)
    # whose output isn't reachable from a graph output.
    live = set(outputs)
    changed = True
    while changed:
        changed = False
        for n in nodes:
            if n["name"] in live:
                for i in n["inputs"]:
                    if i not in live:
                        live.add(i)
                        changed = True
    nodes = [n for n in nodes if n["name"] in live]

    spec = {
        "name": g.name or "onnx_model",
        "inputs": inputs,
        "outputs": outputs,
        "nodes": nodes,
        "constants": constants,
    }
    return load_graph(spec, quant, activation_fmt)
