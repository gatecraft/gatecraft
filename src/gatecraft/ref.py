# src/gatecraft/ref.py
#
# Numpy golden-reference model.
# 
# Used to (a) compute bit-accurate expected outputs for the generated testbench and
# (b) sanity-check the fixed-point formats before synthesis.

from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np

from . import gir
from .gir import Fixed, Model, Node, fixed_accumulator, fixed_product
from .settings import settings
from .luts import activation_lut, exp_neg_lut, reciprocal_lut, rsqrt_lut, scale_const, sqrt_lut, pwl_table, pwl_eval, pwl_exp_table, pwl_exp_eval, geo_sqrt_table, geo_rsqrt_table, geo_recip_table, geo_pwl_eval


def quantize(arr: np.ndarray, fmt: Fixed) -> np.ndarray:
    """Convert a real-valued array to fixed-point integer representation."""
    arr = np.asarray(arr, dtype=np.float64)
    scale = float(2 ** fmt.frac)
    q = np.round(arr * scale)
    lo = -(1 << (fmt.width - 1)) if fmt.signed else 0
    hi = (1 << (fmt.width - 1)) - 1 if fmt.signed else (1 << fmt.width) - 1
    q = np.clip(q, lo, hi)
    return q.astype(np.int64)


def dequantize(q: np.ndarray, fmt: Fixed) -> np.ndarray:
    q = np.asarray(q, dtype=np.int64)
    return q.astype(np.float64) / float(2 ** fmt.frac)


def _to_twos_complement(x: int, width: int) -> int:
    x = int(x)
    if x < 0:
        x += 1 << width
    return x & ((1 << width) - 1)


def evaluate(model: Model, inputs: Dict[str, np.ndarray],
            params: Dict[str, np.ndarray] = None,
            memories: Dict[str, np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Evaluate every module output.

    Integer-exact ops (``matmul``/``add``/``sub``/``mul``/``relu``) return the
    exact fixed-point integer result.  Nonlinear/reduction ops (``gelu``,
    ``silu``, ``sigmoid``, ``softmax``, ``layernorm``, ``rmsnorm``) return the
    mathematically-correct float value (the numeric spec; their fixed-point RTL
    mapping is a later stage).  ``embedding`` gathers rows from ``params``;
    ``kv_write`` writes into ``memories`` (mutated in place).
    """
    results: Dict[str, np.ndarray] = {}
    mem_state: Dict[str, np.ndarray] = memories if memories is not None else {}
    const_dtypes: Dict[str, Any] = getattr(model, "attrs", {}).get("constant_dtypes", {})
    for mod in model.modules:
        results.update(_eval_module(mod, inputs, params, mem_state, const_dtypes))
    return results


def _eval_module(mod: gir.Module, inputs: Dict[str, np.ndarray],
                 params: Dict[str, np.ndarray] = None,
                 memories: Dict[str, np.ndarray] = None,
                 const_dtypes: Dict[str, Any] = None) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    env: Dict[str, np.ndarray] = {t.name: inputs[t.name] for t in mod.inputs if t.name in inputs}
    fmts: Dict[str, Any] = {t.name: t.dtype for t in mod.inputs + mod.outputs}
    for node in mod.nodes:
        env[node.name] = _eval_node(node, env, fmts, params, memories, const_dtypes)
        fmts[node.name] = node.dtype
    for t in mod.outputs:
        if t.name in env:
            out[t.name] = env[t.name]
    return out


def _as_int(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr).astype(np.int64)


def _as_float(arr: np.ndarray, fmt: Any) -> np.ndarray:
    a = np.asarray(arr).astype(np.float64)
    if isinstance(fmt, Fixed):
        return a / float(2 ** fmt.frac)
    return a


def _check_range(name: str, c: np.ndarray, fmt: Fixed) -> None:
    hi = (1 << (fmt.width - 1)) - 1 if fmt.signed else (1 << fmt.width) - 1
    lo = -(1 << (fmt.width - 1)) if fmt.signed else 0
    c = np.atleast_1d(np.asarray(c, dtype=np.int64))  # scalar (0-d) results OK
    if int(c.min()) < lo or int(c.max()) > hi:
        raise OverflowError(f"op '{name}' overflows format {fmt}")


def _as_output(y: np.ndarray, fmt: Any) -> np.ndarray:
    """Quantize a float result into the node's declared output format."""
    y = np.asarray(y, dtype=np.float64)
    if isinstance(fmt, Fixed):
        return quantize(y, fmt)
    return y


def _softmax_fixed(x: np.ndarray, fmt: Fixed, axis: int) -> np.ndarray:
    """Bit-exact fixed-point softmax: max-subtract -> exp LUT -> sum -> reciprocal LUT."""
    W, F = fmt.width, fmt.frac
    if W < F + 2:
        raise ValueError(f"softmax output format {fmt} cannot hold 2**F")
    exp_tab = pwl_exp_table(fmt)
    m = x.max(axis=axis, keepdims=True)
    d = x - m                                   # <= 0
    e = pwl_exp_eval(d, exp_tab)
    S = e.sum(axis=axis, keepdims=True)
    L = x.shape[axis]
    recip_tab = geo_recip_table(F)
    inv = geo_pwl_eval(S, recip_tab, 0, 1 << (2 * F))
    y = np.right_shift(e * inv, F)
    hi = (1 << (W - 1)) - 1
    return np.clip(y, 0, hi)


def _rsqrt_index_width(F: int) -> int:
    """Bit width of the rsqrt LUT index.  We cap mean-of-squares at ``4 * 2**(2F)``
    (input RMS up to 2.0); larger means saturate the rsqrt.  Keeps the LUT at
    ``2**(2F+2)`` entries instead of ``2**(2W)``."""
    return 2 * F + 4


def _rmsnorm_fixed(x: np.ndarray, fmt: Fixed, eps: float) -> np.ndarray:
    """Bit-exact fixed-point RMSNorm: y = x / sqrt(mean(x^2) + eps).

    ``ms = round(sum(x^2)/L)`` is the mean of squares in 2*frac fractional, fed
    to ``rsqrt_lut`` (whose output is also 2*frac fractional); ``y = x*rs >> F``.
    """
    W, F = fmt.width, fmt.frac
    L = x.shape[-1]
    xi = x.astype(np.int64)
    S = (xi ** 2).sum(axis=-1, keepdims=True)
    ms = S // L                                 # mean of squares (trunc = Verilog /)
    eps_int = int(round(eps * (1 << (2 * F))))
    idx_width = _rsqrt_index_width(F)
    rsqrt_tab = geo_rsqrt_table(F)
    ms = np.clip(ms + eps_int, 0, (1 << idx_width) - 1)
    rs = geo_pwl_eval(ms, rsqrt_tab, 0, 1 << (2 * F))
    y = np.right_shift(xi * rs, F)
    lo = -(1 << (W - 1))
    hi = (1 << (W - 1)) - 1
    return np.clip(y, lo, hi)


def _layernorm_fixed(x: np.ndarray, fmt: Fixed, eps: float) -> np.ndarray:
    """Bit-exact fixed-point LayerNorm: y = (x - mean) / sqrt(var + eps)."""
    W, F = fmt.width, fmt.frac
    L = x.shape[-1]
    xi = x.astype(np.int64)
    mu = np.trunc(xi.sum(axis=-1, keepdims=True) / L).astype(np.int64)  # trunc = Verilog /
    d = xi - mu
    S = (d ** 2).sum(axis=-1, keepdims=True)
    var = S // L
    eps_int = int(round(eps * (1 << (2 * F))))
    idx_width = _rsqrt_index_width(F)
    rsqrt_tab = geo_rsqrt_table(F)
    ms = np.clip(var + eps_int, 0, (1 << idx_width) - 1)
    rs = geo_pwl_eval(ms, rsqrt_tab, 0, 1 << (2 * F))
    y = np.right_shift(d * rs, F)
    lo = -(1 << (W - 1))
    hi = (1 << (W - 1)) - 1
    return np.clip(y, lo, hi)


def _rotary_fixed(x: np.ndarray, fmt: Fixed, pos: int, base: float) -> np.ndarray:
    """Bit-exact fixed-point RoPE over the last axis (pairs 2i/2i+1)."""
    W, F = fmt.width, fmt.frac
    head_dim = x.shape[-1]
    half = head_dim // 2
    xi = x.astype(np.int64)
    y = np.zeros_like(xi)
    scale = 1 << F
    lo, hi = -(1 << (W - 1)), (1 << (W - 1)) - 1
    for i in range(half):
        theta = float(pos) / (base ** (2.0 * i / head_dim))
        c = int(round(np.cos(theta) * scale))
        s = int(round(np.sin(theta) * scale))
        x0 = xi[..., 2 * i]
        x1 = xi[..., 2 * i + 1]
        y[..., 2 * i] = np.right_shift(x0 * c - x1 * s, F)
        y[..., 2 * i + 1] = np.right_shift(x1 * c + x0 * s, F)
    return np.clip(y, lo, hi)


def _eval_node(node: Node, env: Dict[str, np.ndarray], fmts: Dict[str, Any],
               params: Dict[str, np.ndarray] = None,
               memories: Dict[str, np.ndarray] = None,
               const_dtypes: Dict[str, Any] = None) -> np.ndarray:
    op = node.op

    def _lookup(name: str) -> np.ndarray:
        """Resolve an operand from the tensor env or the constant params."""
        if name in env:
            return env[name]
        if params and name in params:
            return params[name]
        raise KeyError(name)

    def _lookup_fmt(name: str) -> Any:
        if name in fmts:
            return fmts[name]
        if const_dtypes and name in const_dtypes:
            return const_dtypes[name]
        raise KeyError(name)

    if op == "matmul":
        a = _as_int(_lookup(node.inputs[0]))
        b = _as_int(_lookup(node.inputs[1]))
        a_fmt, b_fmt = _lookup_fmt(node.inputs[0]), _lookup_fmt(node.inputs[1])
        if not isinstance(a_fmt, Fixed) or not isinstance(b_fmt, Fixed):
            raise TypeError(f"matmul reference requires Fixed dtypes, got {a_fmt!r}/{b_fmt!r}")
        c = np.matmul(a, b)
        _check_range(node.name, c, fixed_accumulator(fixed_product(a_fmt, b_fmt), a.shape[-1]))
        return c

    if op == "sparse_matmul":
        a = _as_int(_lookup(node.inputs[0]))        # [M, K]
        w_val = _as_int(_lookup(node.inputs[1]))    # [K/2, N]
        w_idx = _as_int(_lookup(node.inputs[2]))    # [K/2, N] (2-bit, 0..3)
        M, K = a.shape
        _, N = w_val.shape
        acc = np.zeros((M, N), dtype=np.int64)
        for j in range(K // 2):                     # two non-zeros per 4-group
            kk = (j // 2) * 4 + w_idx[j]            # [N] gather positions along K
            acc += a[:, kk] * w_val[j]
        return acc

    if op in ("add", "sub", "mul", "div"):
        a = _as_int(_lookup(node.inputs[0]))
        b = _as_int(_lookup(node.inputs[1]))
        af = _lookup_fmt(node.inputs[0])
        bf = _lookup_fmt(node.inputs[1])
        of = node.dtype
        if op == "add" or op == "sub":
            # align both operands to the output (max) frac before combining
            if isinstance(af, Fixed) and isinstance(bf, Fixed) and isinstance(of, Fixed):
                a = a.astype(object) * (1 << (of.frac - af.frac))
                b = b.astype(object) * (1 << (of.frac - bf.frac))
                c = (a + b) if op == "add" else (a - b)
            else:
                c = a + b if op == "add" else a - b
        elif op == "mul":
            c = a.astype(object) * b.astype(object)
        else:  # div: fixed-point a/b -> a * 2^(Fb - Fa + Fo) / b
            if isinstance(af, Fixed) and isinstance(bf, Fixed) and isinstance(of, Fixed):
                scale = 1 << (bf.frac - af.frac + of.frac)
                c = np.round(a.astype(np.float64) * scale / b).astype(np.int64)
            else:
                c = np.trunc(a / b).astype(np.int64)
        if isinstance(of, Fixed):
            _check_range(node.name, c, of)
        return c

    if op == "relu":
        a = _as_int(_lookup(node.inputs[0]))
        return np.maximum(a, 0)

    if op in ("gelu", "silu", "sigmoid", "tanh"):
        x = _as_int(_lookup(node.inputs[0]))
        fmt = _lookup_fmt(node.inputs[0])
        if not isinstance(fmt, Fixed):
            raise TypeError(f"{op} reference requires a Fixed input, got {fmt!r}")
        table = pwl_table(op, fmt)
        return pwl_eval(x, table, fmt).astype(np.int64)

    if op == "sqrt":
        x = _as_int(_lookup(node.inputs[0]))
        fmt = _lookup_fmt(node.inputs[0])
        if not isinstance(fmt, Fixed):
            raise TypeError(f"sqrt reference requires a Fixed input, got {fmt!r}")
        u = np.asarray(x, dtype=np.int64) & ((1 << fmt.width) - 1)
        tab = geo_sqrt_table(fmt.frac)
        return geo_pwl_eval(u, tab, 0, 1 << fmt.width).astype(np.int64)

    if op == "pow":
        x = _as_int(_lookup(node.inputs[0]))
        e = node.attr("exponent", 2.0)
        y = np.round(x.astype(np.float64) ** e).astype(np.int64)
        of = node.dtype
        if isinstance(of, Fixed):
            _check_range(node.name, y, of)
        return y

    if op == "eq":
        a = _as_int(_lookup(node.inputs[0]))
        b = _as_int(_lookup(node.inputs[1]))
        return (a == b).astype(np.int64)

    if op == "where":
        c = _as_int(_lookup(node.inputs[0]))
        a = _as_int(_lookup(node.inputs[1]))
        b = _as_int(_lookup(node.inputs[2]))
        return np.where(c != 0, a, b).astype(np.int64)

    if op == "slice":
        x = _as_int(_lookup(node.inputs[0]))
        sl = [slice(None)] * x.ndim
        for ax, s, e in zip(node.attr("axes"), node.attr("starts"), node.attr("ends")):
            if ax < 0:
                ax += x.ndim
            sl[ax] = slice(s, e)
        return x[tuple(sl)].astype(np.int64)

    if op == "expand":
        return np.broadcast_to(_as_int(_lookup(node.inputs[0])), node.attr("shape")).astype(np.int64)

    if op == "scale":
        x = _as_int(_lookup(node.inputs[0]))
        c, s = scale_const(node.attr("factor", 1.0))
        y = np.right_shift(x * c, s)
        of = node.dtype
        if isinstance(of, Fixed):
            # np.clip needs int64-compatible bounds (wide formats like Qs34.32
            # have 66-bit ranges that overflow C longs); clamp them first.
            hi = min((1 << (of.width - 1)) - 1, (1 << 63) - 1) if of.signed else min((1 << of.width) - 1, (1 << 63) - 1)
            lo = max(-(1 << (of.width - 1)), -(1 << 63)) if of.signed else 0
            y = np.clip(y, lo, hi)
        return y

    if op == "softmax":
        x = _as_int(_lookup(node.inputs[0]))
        fmt = _lookup_fmt(node.inputs[0])
        if not isinstance(fmt, Fixed):
            raise TypeError(f"softmax reference requires a Fixed input, got {fmt!r}")
        if node.attr("causal", False):
            # mask the upper triangle (query i attends only to keys j <= i) before softmax
            dim = node.attr("dim", -1)
            seq = x.shape[dim]
            i = np.arange(seq)
            mask = (i[None, :] > i[:, None])  # [q, k]: k > q -> masked (future keys)
            lo = -(1 << (fmt.width - 1))
            x = x.copy()
            x = np.where(mask, lo, x)
        return _softmax_fixed(x, fmt, node.attr("dim", -1))

    if op == "layernorm":
        x = _as_int(_lookup(node.inputs[0]))
        fmt = _lookup_fmt(node.inputs[0])
        if not isinstance(fmt, Fixed):
            raise TypeError(f"layernorm reference requires a Fixed input, got {fmt!r}")
        return _layernorm_fixed(x, fmt, node.attr("eps", settings.norm_eps))

    if op == "rmsnorm":
        x = _as_int(_lookup(node.inputs[0]))
        fmt = _lookup_fmt(node.inputs[0])
        if not isinstance(fmt, Fixed):
            raise TypeError(f"rmsnorm reference requires a Fixed input, got {fmt!r}")
        return _rmsnorm_fixed(x, fmt, node.attr("eps", settings.norm_eps))

    if op == "embedding":
        ids = _as_int(_lookup(node.inputs[0]))
        if not params or node.inputs[1] not in params:
            raise ValueError(f"embedding '{node.name}' needs table '{node.inputs[1]}' in params")
        table = np.asarray(params[node.inputs[1]], dtype=np.int64)
        return table[ids].reshape(-1, int(node.attr("hidden"))).astype(np.int64)

    if op == "kv_write":
        k = _as_int(_lookup(node.inputs[0]))
        v = _as_int(_lookup(node.inputs[1]))
        cache_name = node.inputs[2]
        heads = int(node.attr("heads"))
        head_dim = int(node.attr("head_dim"))
        seq = int(node.attr("seq"))
        pos = int(np.asarray(_lookup(node.inputs[3])).item()) if len(node.inputs) > 3 else 0
        mem = memories if memories is not None else {}
        cache = mem.get(cache_name)
        if cache is None:
            cache = np.zeros((2, heads, seq, head_dim), dtype=np.int64)
            mem[cache_name] = cache
        cache[0, :, pos, :] = k
        cache[1, :, pos, :] = v
        return k  # write-through

    if op == "kv_attention":
        q = _as_int(_lookup(node.inputs[0]))
        cache_name = node.inputs[1]
        heads = int(node.attr("heads"))
        head_dim = int(node.attr("head_dim"))
        seq = int(node.attr("seq"))
        scale_int = node.attr("scale_int")
        pos = int(np.asarray(_lookup(node.inputs[2])).item()) if len(node.inputs) > 2 else seq - 1
        mem = memories if memories is not None else {}
        cache = mem.get(cache_name)
        if cache is None:
            cache = np.zeros((2, heads, seq, head_dim), dtype=np.int64)
            mem[cache_name] = cache
        W, F = node.dtype.width, node.dtype.frac
        if scale_int is None:
            scale_int = 1 << (2 * F)
        lo = -(1 << (W - 1)); hi = (1 << (W - 1)) - 1
        exp_tab = pwl_exp_table(node.dtype)
        recip_tab = geo_recip_table(F)
        out = np.zeros((heads, head_dim), dtype=np.int64)
        for h in range(heads):
            qh = np.asarray(q[h]).astype(object)
            Kh = cache[0, h, :, :]; Vh = cache[1, h, :, :]
            scores = []
            for j in range(pos + 1):
                acc = sum(int(qh[d]) * int(Kh[j][d]) for d in range(head_dim))
                scores.append(int(max(lo, min(hi, (acc * scale_int) >> (3 * F)))))
            m = max(scores)
            e = [int(pwl_exp_eval(s - m, exp_tab)) for s in scores]
            S = sum(e)
            inv = int(geo_pwl_eval(S, recip_tab, 0, 1 << (2 * F)))
            p = [int(max(0, min(hi, (ee * inv) >> F))) for ee in e]
            for d in range(head_dim):
                acc = sum(int(p[j]) * int(Vh[j][d]) for j in range(pos + 1))
                out[h][d] = int(max(lo, min(hi, acc >> F)))
        return out

    if op == "argmax":
        x = np.asarray(_lookup(node.inputs[0])).astype(np.int64)
        axis = int(node.attr("dim", -1))
        return np.argmax(x, axis=axis).astype(np.int64)

    if op == "requantize":
        x = np.asarray(_lookup(node.inputs[0])).astype(object)
        xf = _lookup_fmt(node.inputs[0])
        of = node.dtype
        if not isinstance(xf, Fixed) or not isinstance(of, Fixed):
            raise TypeError(f"requantize needs Fixed in/out, got {xf!r}/{of!r}")
        shift = xf.frac - of.frac
        lo, hi = -(1 << (of.width - 1)), (1 << (of.width - 1)) - 1
        if shift > 0:
            y = np.frompyfunc(lambda v: v >> shift, 1, 1)(x)
        else:
            y = x
        return np.frompyfunc(lambda v: int(max(lo, min(hi, int(v)))), 1, 1)(y).astype(np.int64)

    if op == "transpose":
        return np.transpose(_as_int(_lookup(node.inputs[0])), node.attr("perm"))

    if op == "reshape":
        return np.reshape(_as_int(_lookup(node.inputs[0])), node.attr("shape"))

    if op == "rotary":
        x = _as_int(_lookup(node.inputs[0]))
        fmt = _lookup_fmt(node.inputs[0])
        if not isinstance(fmt, Fixed):
            raise TypeError(f"rotary reference requires a Fixed input, got {fmt!r}")
        pos = int(np.asarray(_lookup(node.inputs[1])).item()) if len(node.inputs) > 1 else 0
        return _rotary_fixed(x, fmt, pos, node.attr("base", settings.rope["base"]))

    raise NotImplementedError(f"reference model for op '{op}' not implemented yet")


def emit_vectors(model: Model, inputs: Dict[str, np.ndarray], out_dir: str) -> Dict[str, str]:
    """Write ``a.hex``, ``b.hex``, ``c_exp.hex`` (two's-complement) and return their paths."""
    os.makedirs(out_dir, exist_ok=True)
    written: Dict[str, str] = {}
    for mod in model.modules:
        matmul = next((n for n in mod.nodes if n.op == "matmul"), None)
        if matmul is None:
            continue
        a_t = mod.tensor_map()[matmul.inputs[0]]
        b_t = mod.tensor_map()[matmul.inputs[1]]
        a_fmt = a_t.dtype
        b_fmt = b_t.dtype
        if not isinstance(a_fmt, Fixed) or not isinstance(b_fmt, Fixed):
            raise TypeError("vector emission requires Fixed dtypes")
        a = np.asarray(inputs[a_t.name], dtype=np.int64)
        b = np.asarray(inputs[b_t.name], dtype=np.int64)
        c = np.matmul(a, b)
        K = a.shape[-1]
        acc = fixed_accumulator(fixed_product(a_fmt, b_fmt), K)

        paths = {
            "a.hex": _write_hex(os.path.join(out_dir, "a.hex"), a.reshape(-1), a_fmt.width),
            "b.hex": _write_hex(os.path.join(out_dir, "b.hex"), b.reshape(-1), b_fmt.width),
            "c_exp.hex": _write_hex(os.path.join(out_dir, "c_exp.hex"), c.reshape(-1), acc.width),
        }
        written.update(paths)
    return written


def _write_hex(path: str, values: np.ndarray, width: int) -> str:
    with open(path, "w") as f:
        for v in values:
            f.write(f"{_to_twos_complement(int(v), width):X}\n")
    return path
