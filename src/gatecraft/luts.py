# src/gatecraft/luts.py
#
# Fixed-point lookup tables for nonlinearities.

from __future__ import annotations

import numpy as np
from .gir import Fixed
from .settings import settings


def activation_lut(op: str, fmt: Fixed) -> np.ndarray:
    """Return an integer LUT mapping every ``W``-bit fixed-point input to an output
    in the same format, for ``gelu`` / ``silu`` / ``sigmoid``."""
    if not isinstance(fmt, Fixed) or not fmt.signed:
        raise ValueError(f"activation LUT requires a signed Fixed format, got {fmt!r}")
    W = fmt.width
    n = 1 << W
    lo = -(1 << (W - 1))
    hi = (1 << (W - 1)) - 1
    scale = float(2 ** fmt.frac)

    q = np.arange(lo, hi + 1, dtype=np.int64)
    x = q.astype(np.float64) / scale

    if op == "gelu":
        y = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
    elif op == "sigmoid":
        y = 1.0 / (1.0 + np.exp(-x))
    elif op == "silu":
        y = x / (1.0 + np.exp(-x))
    elif op == "tanh":
        y = np.tanh(x)
    else:
        raise ValueError(f"no activation LUT for '{op}'")

    yq = np.round(y * scale).astype(np.int64)
    np.clip(yq, lo, hi, out=yq)

    lut = np.zeros(n, dtype=np.int64)
    lut[q & (n - 1)] = yq
    return lut


def exp_lut(fmt: Fixed) -> np.ndarray:
    """``exp(x)`` over the signed fixed-point input range, clipped to the format.

    Used by the (future) softmax datapath.  Output is quantized to ``fmt``.
    """
    W = fmt.width
    n = 1 << W
    lo = -(1 << (W - 1)) if fmt.signed else 0
    hi = (1 << (W - 1)) - 1 if fmt.signed else (1 << W) - 1
    scale = float(2 ** fmt.frac)
    q = np.arange(lo, hi + 1, dtype=np.int64)
    x = q.astype(np.float64) / scale
    yq = np.round(np.exp(x) * scale).astype(np.int64)
    np.clip(yq, lo, hi, out=yq)
    lut = np.zeros(n, dtype=np.int64)
    lut[q & (n - 1)] = yq
    return lut


def exp_neg_lut(frac: int, thresh: int = None) -> np.ndarray:
    """``exp(d)`` for ``d <= 0``, quantized to ``2**frac`` per unit, clamped to
    ``d >= -thresh`` (values beyond are ~0).  Indexed by ``k = clamp(-d, 0, thresh*2**frac)``.

    ``lut[k] = round(exp(-k / 2**frac) * 2**frac)``, clipped to ``[0, 2**frac]``.
    """
    if thresh is None:
        thresh = settings.pwl["exp_clamp"]
    n = (thresh << frac) + 1
    k = np.arange(n, dtype=np.int64)
    x = -k.astype(np.float64) / float(2 ** frac)
    yq = np.round(np.exp(x) * float(2 ** frac)).astype(np.int64)
    np.clip(yq, 0, 1 << frac, out=yq)
    return yq


def reciprocal_lut(max_sum: int, frac: int) -> np.ndarray:
    """``inv[S] = floor(2**(2*frac) / S)`` for ``S in [1, max_sum]``."""
    out = np.zeros(max_sum + 1, dtype=np.int64)
    q = np.arange(1, max_sum + 1, dtype=np.int64)
    out[1:] = (1 << (2 * frac)) // q
    return out


def scale_const(factor: float, s: int = None) -> tuple:
    """Approximate ``factor`` as ``c / 2**s`` so ``round(x*factor) ≈ (x*c) >> s``."""
    if s is None:
        s = settings.scale_shift
    return int(round(factor * (1 << s))), s


def exp_lut(fmt: Fixed, thresh: int = None) -> np.ndarray:
    """Full-range ``exp(x)`` LUT indexed by the two's-complement bit pattern of a
    ``Fixed`` input.  ``exp`` is clamped to ``x in [-thresh, 0]`` (for softmax the
    argument is ``x - max <= 0``).  Output clipped to ``[0, 2**frac]``."""
    W, F = fmt.width, fmt.frac
    if thresh is None:
        thresh = settings.pwl["exp_clamp"]
    n = 1 << W
    lo = -(1 << (W - 1))
    hi = (1 << (W - 1)) - 1
    q = np.arange(lo, hi + 1, dtype=np.int64)
    x = q.astype(np.float64) / float(2 ** F)
    xc = np.clip(x, float(-thresh), 0.0)
    yq = np.round(np.exp(xc) * float(2 ** F)).astype(np.int64)
    np.clip(yq, 0, 1 << F, out=yq)
    lut = np.zeros(n, dtype=np.int64)
    lut[q & (n - 1)] = yq
    return lut


def rsqrt_lut(frac: int, width: int) -> np.ndarray:
    """Full-range ``1/sqrt(v)`` LUT indexed by a ``width``-bit unsigned ``v``.
    ``lut[v] = round(2**(2*frac) / isqrt(v))``, clipped to the signed-positive
    range; ``lut[0]`` clamps to the max (``rsqrt`` input is ``>= 1`` in use)."""
    import math
    n = 1 << width
    hi = (1 << (width - 1)) - 1
    out = np.zeros(n, dtype=np.int64)
    for v in range(1, n):
        out[v] = min(round((1 << (2 * frac)) / math.isqrt(v)), hi)
    out[0] = hi
    return out


def sqrt_lut(fmt: Fixed) -> np.ndarray:
    """``sqrt(x)`` LUT over the unsigned ``W``-bit range (input is a variance, so
    ``x >= 0``): ``lut[v] = round(sqrt(v / 2**F) * 2**F)``."""
    W, F = fmt.width, fmt.frac
    scale = 1 << F
    q = np.arange(1 << W, dtype=np.int64)
    y = np.sqrt(q.astype(np.float64) / scale) * scale
    return np.round(y).astype(np.int64)


_PWL_SEGMENTS = settings.pwl["segments"]
_PWL_SF = settings.pwl["slope_frac"]  # slope fractional bits (slope ~ [-1.2, 1.2] -> Q0.16)


def _activation_fn(op: str):
    if op == "gelu":
        return lambda x: 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
    if op == "sigmoid":
        return lambda x: 1.0 / (1.0 + np.exp(-x))
    if op == "silu":
        return lambda x: x / (1.0 + np.exp(-x))
    if op == "tanh":
        return np.tanh
    raise ValueError(f"no PWL activation for '{op}'")


def pwl_table(op: str, fmt: Fixed, N: int = _PWL_SEGMENTS) -> dict:
    """Uniform piecewise-linear approximation of an activation over ``fmt``'s range.

    Returns ``{op, W, F, N, seg_shift, off, SF, m, b}`` where ``m``/``b`` are the
    quantized per-segment slope (Q0.``SF``) and intercept (Q``F``).  The segment
    index is ``(x - lo) >> seg_shift`` (uniform power-of-2 segments)."""
    if not isinstance(fmt, Fixed) or not fmt.signed:
        raise ValueError(f"PWL requires a signed Fixed format, got {fmt!r}")
    W, F = fmt.width, fmt.frac
    scale = float(1 << F)
    lo = -(1 << (W - 1))
    hi = (1 << (W - 1)) - 1
    seg_w = (1 << W) // N
    if (1 << W) % N != 0 or (seg_w & (seg_w - 1)) != 0:
        raise ValueError(f"PWL needs power-of-2 segments (W={W}, N={N})")
    seg_shift = seg_w.bit_length() - 1
    fn = _activation_fn(op)
    m = np.zeros(N, dtype=np.int64)
    b = np.zeros(N, dtype=np.int64)
    for i in range(N):
        x0 = lo + i * seg_w
        x1 = x0 + seg_w
        x0r, x1r = x0 / scale, x1 / scale
        y0, y1 = fn(x0r), fn(x1r)
        m_real = (y1 - y0) / (x1r - x0r)
        b_real = y0 - m_real * x0r
        m[i] = int(round(m_real * (1 << _PWL_SF)))
        b[i] = int(round(b_real * scale))
    return {"op": op, "W": W, "F": F, "N": N, "seg_shift": seg_shift,
            "lo": lo, "off": -lo, "SF": _PWL_SF, "m": m, "b": b}


def pwl_eval(x: np.ndarray, table: dict, fmt: Fixed) -> np.ndarray:
    """Bit-exact PWL evaluation, matching the emitted RTL (``(x*m)>>SF + b``)."""
    x = np.asarray(x, dtype=np.int64)
    idx = (x - table["lo"]) >> table["seg_shift"]
    idx = np.clip(idx, 0, table["N"] - 1)
    y = ((x * table["m"][idx]) >> table["SF"]) + table["b"][idx]
    hi = (1 << (fmt.width - 1)) - 1
    lo = -(1 << (fmt.width - 1))
    return np.clip(y, lo, hi)


def pwl_exp_table(fmt: Fixed, thresh: int = None, N: int = None) -> dict:
    """Uniform PWL for ``exp(x)`` over ``x in [-thresh, 0]`` (softmax's max-subtracted
    argument), indexed by the signed fixed-point input ``x``.  Inputs below/above the
    clamped range saturate to the first/last segment (exp(-thresh)~0 / exp(0)=1)."""
    if not isinstance(fmt, Fixed) or not fmt.signed:
        raise ValueError(f"exp PWL requires a signed Fixed format, got {fmt!r}")
    if thresh is None:
        thresh = settings.pwl["exp_clamp"]
    if N is None:
        N = _PWL_SEGMENTS
    W, F = fmt.width, fmt.frac
    scale = float(1 << F)
    lo = -(thresh << F)
    n = thresh << F
    seg_w = n // N
    if n % N != 0 or (seg_w & (seg_w - 1)) != 0:
        raise ValueError(f"exp PWL needs power-of-2 segments (F={F}, thresh={thresh}, N={N})")
    seg_shift = seg_w.bit_length() - 1
    m = np.zeros(N, dtype=np.int64)
    b = np.zeros(N, dtype=np.int64)
    for i in range(N):
        x0 = lo + i * seg_w
        x1 = x0 + seg_w
        t0, t1 = x0 / scale, x1 / scale
        y0, y1 = np.exp(t0), np.exp(t1)
        m_real = (y1 - y0) / (t1 - t0)
        b_real = y0 - m_real * t0
        m[i] = int(round(m_real * (1 << _PWL_SF)))
        b[i] = int(round(b_real * scale))
    return {"op": "exp", "W": W, "F": F, "N": N, "seg_shift": seg_shift,
            "lo": lo, "off": -lo, "SF": _PWL_SF, "m": m, "b": b, "clamp_hi": 0,
            "out_lo": 0, "out_hi": 1 << F}


def pwl_exp_eval(x: np.ndarray, table: dict) -> np.ndarray:
    """Bit-exact exp PWL evaluation (input clamped to ``[lo, 0]``, output to ``[0, 2**F]``)."""
    x = np.asarray(x, dtype=np.int64)
    x = np.clip(x, table["lo"], table.get("clamp_hi", 0))
    idx = (x - table["lo"]) >> table["seg_shift"]
    idx = np.clip(idx, 0, table["N"] - 1)
    y = ((x * table["m"][idx]) >> table["SF"]) + table["b"][idx]
    return np.clip(y, 0, 1 << table["F"])


_GEO_SF = settings.pwl["slope_frac"]  # slope fractional bits
_GEO_MF = settings.pwl["geo_mantissa"]  # mantissa fractional bits (fixed, so small-F formats stay accurate)


def _mantissa_pwl(fn, N: int = None) -> dict:
    """PWL for ``fn(w)`` over ``w in [2**MF, 4*2**MF)`` (2 octaves, Q.MF mantissa).
    ``fn`` maps the *real* mantissa ``w`` to the *real* mantissa output."""
    if N is None:
        N = _PWL_SEGMENTS
    M_F = _GEO_MF
    lo = 1 << M_F
    hi = 4 << M_F
    n = hi - lo  # 3 * 2**M_F
    # choose the largest power-of-2 segment width <= n/N (so ~N segments)
    seg_w = 1 << max(1, (n // N).bit_length() - 1)
    N = n // seg_w
    seg_shift = seg_w.bit_length() - 1
    m = np.zeros(N, dtype=np.int64)
    b = np.zeros(N, dtype=np.int64)
    scale = float(1 << M_F)
    for i in range(N):
        w0 = lo + i * seg_w
        w1 = w0 + seg_w
        x0, x1 = w0 / scale, w1 / scale
        y0, y1 = fn(x0), fn(x1)
        m_real = (y1 - y0) / (x1 - x0)
        b_real = y0 - m_real * x0
        m[i] = int(round(m_real * (1 << (_GEO_SF - M_F))))
        b[i] = int(round(b_real))
    m_w = int(np.abs(m).max()).bit_length() + 1
    return {"MF": M_F, "N": N, "seg_shift": seg_shift, "lo": lo, "SF": _GEO_SF,
            "m_w": m_w, "m": m, "b": b}


def geo_sqrt_table(F: int, N: int = None) -> dict:
    """Geometric PWL for ``sqrt(q) * 2**(F/2)`` (the fixed-point sqrt).  The mantissa
    is ``sqrt(w) * 2**F`` (Q.F, high precision) and the final ``>> F//2`` restores the
    ``2**(F/2)`` output scale."""
    t = _mantissa_pwl(lambda w: np.sqrt(w) * (1 << F), N)
    t.update(op="sqrt", scale=1, scale_sign=+1, post_shift=F // 2)
    return t


def geo_rsqrt_table(F: int, N: int = None) -> dict:
    """Geometric PWL for ``2**(2F) / sqrt(v)`` (the norm's rsqrt)."""
    t = _mantissa_pwl(lambda w: (1 << (2 * F)) / np.sqrt(w), N)
    t.update(op="rsqrt", scale=1, scale_sign=-1, post_shift=0)
    return t


def geo_recip_table(F: int, N: int = None) -> dict:
    """Geometric PWL for ``2**(2F) / S`` (the softmax reciprocal)."""
    t = _mantissa_pwl(lambda w: (1 << (2 * F)) / w, N)
    t.update(op="recip", scale=2, scale_sign=-1, post_shift=0)
    return t


def _floor_log2(x: np.ndarray) -> np.ndarray:
    """``floor(log2(x))`` elementwise (the leading-1 bit position; ``0 -> 0``)."""
    x = np.asarray(x, dtype=np.int64)
    out = np.zeros(x.shape, dtype=np.int64)
    for k in range(1, 64):
        out = np.where(x >= (1 << k), k, out)
    return out


def geo_pwl_eval(x: np.ndarray, table: dict, out_lo: int, out_hi: int) -> np.ndarray:
    """Bit-exact geometric PWL: ``i=floor(log2(x))``, normalize ``x`` to the Q.F
    mantissa ``[2**F, 4*2**F)``, PWL the mantissa, shift by ``scale*(i>>1)``."""
    x = np.asarray(x, dtype=np.int64)
    i = _floor_log2(x)
    j = i >> 1
    M_F = table["MF"]
    shift = 2 * j - M_F
    w_fp = np.where(shift >= 0, x >> shift, x << (-shift))   # keep M_F frac bits
    idx = (w_fp - table["lo"]) >> table["seg_shift"]
    idx = np.clip(idx, 0, table["N"] - 1)
    mant = ((w_fp * table["m"][idx]) >> table["SF"]) + table["b"][idx]
    sh = table["scale"] * j
    if table["scale_sign"] > 0:
        out = np.left_shift(mant, sh)
    else:
        # round (not floor) the right shift, matching the LUT's round()
        out = np.where(sh > 0, (mant + (1 << (sh - 1))) >> sh, mant)
    out = out >> table.get("post_shift", 0)
    return np.clip(out, out_lo, out_hi)


def compress_2_4(W: np.ndarray) -> tuple:
    """Compress a dense 2:4-sparse weight ``W`` (``[K, N]``, exactly two non-zeros
    per group of four along ``K``) into ``(w_val, w_idx)``.

    Returns ``w_val`` ``[K/2, N]`` (the two non-zero values per group, flattened)
    and ``w_idx`` ``[K/2, N]`` (their 2-bit positions 0..3 within each group).
    Raises ``ValueError`` if a group does not have exactly two non-zeros."""
    K, N = W.shape
    if K % 4:
        raise ValueError(f"2:4 compression needs K divisible by 4, got K={K}")
    w_val = np.zeros((K // 2, N), dtype=np.int64)
    w_idx = np.zeros((K // 2, N), dtype=np.int64)
    for n in range(N):
        for g in range(K // 4):
            group = W[g * 4:g * 4 + 4, n]
            nz = np.nonzero(group)[0]
            if nz.size != 2:
                raise ValueError(f"group {g} col {n} has {nz.size} non-zeros (need 2)")
            w_val[g * 2:g * 2 + 2, n] = group[nz]
            w_idx[g * 2:g * 2 + 2, n] = nz
    return w_val, w_idx

def rope_tables(max_seq: int, half: int, F: int, base: float = 10000.0):
    """Quantized RoPE cos/sin tables, bit-exact with ref._rotary_fixed.

    Returns (cos, sin) as int arrays of shape (max_seq, half): the per-pair
    rotation constants c = round(cos(pos / base**(2i/head_dim)) * 2**F) and
    s = round(sin(...) * 2**F), clipped to the signed range of the data width.
    """
    import numpy as np

    head_dim = 2 * half
    scale = 1 << F
    lo, hi = -(1 << (2 * F)), (1 << (2 * F)) - 1
    cos = np.zeros((max_seq, half), dtype=np.int64)
    sin = np.zeros((max_seq, half), dtype=np.int64)
    for pos in range(max_seq):
        for i in range(half):
            theta = float(pos) / (base ** (2.0 * i / head_dim))
            cos[pos, i] = np.clip(int(round(np.cos(theta) * scale)), lo, hi)
            sin[pos, i] = np.clip(int(round(np.sin(theta) * scale)), lo, hi)
    return cos, sin
