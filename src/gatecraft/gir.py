# src/gatecraft/gir.py
#
# GIR — the GateCraft (datapath) IR.
# 
# GIR is the tensor datapath IR that sits between a HuggingFace/ONNX model graph and
# the RTL + ISIR backends.  It is a dataflow graph over:

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
from .settings import settings


@dataclass(frozen=True)
class Fixed:
    """Fixed-point: ``width`` total bits, ``frac`` fractional bits, optional sign.

    ``Fixed(8, 4, signed=True)`` is Q3.4 (one sign bit, 3 integer bits, 4 frac).
    """

    width: int
    frac: int
    signed: bool = True

    def __post_init__(self):
        if self.width <= 0 or self.frac < 0 or self.frac > self.width:
            raise ValueError(f"invalid fixed-point format {self!r}")
        if self.signed and self.width - self.frac < 2:
            raise ValueError(f"signed fixed-point {self!r} leaves no integer bits")

    @property
    def int_bits(self) -> int:
        return self.width - self.frac - (1 if self.signed else 0)

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        p = "s" if self.signed else "u"
        return f"Q{p}{self.int_bits}.{self.frac}"


@dataclass(frozen=True)
class Bits:
    width: int
    signed: bool = False


@dataclass(frozen=True)
class FloatT:
    """IEEE-754-like float: ``exp`` exponent bits, ``man`` mantissa bits (excl. implicit)."""

    exp: int
    man: int


DType = Union[Fixed, Bits, FloatT, str]


def width_of(dtype: DType) -> int:
    if isinstance(dtype, Fixed):
        return dtype.width
    if isinstance(dtype, Bits):
        return dtype.width
    if isinstance(dtype, FloatT):
        return 1 + dtype.exp + dtype.man
    raise TypeError(f"unknown dtype {dtype!r}")


def is_signed(dtype: DType) -> bool:
    if isinstance(dtype, (Fixed, Bits)):
        return dtype.signed
    if isinstance(dtype, FloatT):
        return True
    return True


@dataclass
class Tensor:
    """A value flowing through the dataflow graph."""

    name: str
    shape: List[int]
    dtype: DType
    const: bool = False


@dataclass
class Memory:
    """On-chip memory (BRAM/SRAM).  ``purpose`` hints the backend (weight/activation/kv/io)."""

    name: str
    depth: int
    dtype: DType
    ports: int = 2
    purpose: str = "weight"


@dataclass(frozen=True)
class SystolicPlan:
    """The result of automating a GEMM onto a systolic array."""

    rows: int          # PE grid rows
    cols: int          # PE grid cols
    dataflow: str
    m_tiles: int       # number of M-tiles (ceil(M / rows))
    n_tiles: int       # number of N-tiles (ceil(N / cols))
    k_steps: int       # K streams through the array (one step per reduction)
    tile_latency: int  # cycles per tile (fill + compute + drain)
    cycles: int        # total cycles (sequential tiles, no overlap)
    pe_utilization: float  # useful PEs / allocated PEs (accounts for edge padding)


@dataclass(frozen=True)
class Systolic:
    """Systolic-array GEMM target: ``rows``×``cols`` PE grid.

    ``dataflow`` selects the stationary operand: ``weight_stationary`` (weights
    pre-loaded, activations + partial sums flow — the classic TPU style) or
    ``output_stationary`` (partial sums stay in the PEs).  The compiler uses this
    target to *automatically* tile a GEMM onto the array and derive its schedule
    (see :meth:`plan`)."""

    rows: int
    cols: int
    dataflow: str = "weight_stationary"

    def __post_init__(self):
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"invalid systolic grid {self.rows}x{self.cols}")
        if self.dataflow not in ("weight_stationary", "output_stationary"):
            raise ValueError(f"unknown systolic dataflow '{self.dataflow}'")

    def plan(self, M: int, K: int, N: int) -> SystolicPlan:
        """Automatically tile ``C[M,N] = A[M,K] @ B[K,N]`` onto this array."""
        m_tiles = (M + self.rows - 1) // self.rows
        n_tiles = (N + self.cols - 1) // self.cols
        fill_drain = self.rows + self.cols
        tile_latency = K + fill_drain
        cycles = m_tiles * n_tiles * tile_latency
        pe_utilization = (M * N) / (m_tiles * self.rows * n_tiles * self.cols)
        return SystolicPlan(self.rows, self.cols, self.dataflow,
                            m_tiles, n_tiles, K, tile_latency, cycles, pe_utilization)


def systolic_plan(node: "Node") -> Optional[SystolicPlan]:
    """Read a ``Systolic`` target from a matmul node and automate its tiling."""
    s = node.attr("systolic")
    if s is None:
        return None
    if isinstance(s, dict):
        s = Systolic(**s)
    if not isinstance(s, Systolic):
        raise TypeError(f"matmul '{node.name}': systolic target must be a Systolic, got {s!r}")
    K = int(node.attr("k", 1))
    # the last two dims are the GEMM's [M, N]; leading dims are the batch.
    M, N = node.shape[-2], node.shape[-1]
    return s.plan(M, K, N)


def auto_systolic(M: int, K: int, N: int, max_pes: Optional[int] = None) -> Systolic:
    """Choose a systolic grid ``R×C`` for a ``[M,K]@[K,N]`` GEMM.

    Prefers a balanced (square-ish) grid that covers the output without wasting
    PEs on small GEMMs: ``R=min(M,√max_pes)``, ``C=min(N,√max_pes)``.  A fixed
    16×16 array wastes PEs on, say, tiny-gpt2's ``[4,2]@[2,6]`` (24 outputs);
    this returns a 4×6 grid instead, while still capping a large GEMM at 256 PEs."""
    if max_pes is None:
        max_pes = settings.max_pes
    max_dim = int(max_pes ** 0.5)
    return Systolic(min(M, max_dim), min(N, max_dim), "output_stationary")


@dataclass
class Node:
    op: str
    name: str
    inputs: List[str]
    dtype: DType
    shape: List[int]
    attrs: Dict[str, Any] = field(default_factory=dict)

    def attr(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)


@dataclass
class Module:
    name: str
    inputs: List[Tensor] = field(default_factory=list)
    outputs: List[Tensor] = field(default_factory=list)
    memories: List[Memory] = field(default_factory=list)
    nodes: List[Node] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)

    def add(self, node: Node) -> Node:
        self.nodes.append(node)
        return node

    def node(self, name: str) -> Node:
        for n in self.nodes:
            if n.name == name:
                return n
        raise KeyError(name)

    def tensor_map(self) -> Dict[str, Tensor]:
        m: Dict[str, Tensor] = {}
        for t in self.inputs + self.outputs:
            m[t.name] = t
        for n in self.nodes:
            m[n.name] = Tensor(n.name, n.shape, n.dtype)
        return m


@dataclass
class Model:
    name: str
    modules: List[Module]
    attrs: Dict[str, Any] = field(default_factory=dict)

    def module(self, name: str) -> Module:
        for m in self.modules:
            if m.name == name:
                return m
        raise KeyError(name)


def _elemwise_shape(a: Tensor, b: Tensor) -> List[int]:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch for elementwise op: {a.shape} vs {b.shape}")
    return list(a.shape)


def matmul(name: str, a: Tensor, b: Tensor, dtype: DType, attrs: Optional[Dict[str, Any]] = None,
           systolic: Optional[Systolic] = None) -> Node:
    """Dense matrix multiply ``a @ b`` (see also :func:`sparse_matmul` for 2:4).

    Pass ``systolic=Systolic(rows, cols, dataflow)`` to target a systolic array;
    the backend automates the tiling via :func:`systolic_plan`."""
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(f"matmul inner dims disagree: {a.shape} vs {b.shape}")
    shape = list(a.shape[:-1]) + [b.shape[-1]]
    attrs = dict(attrs or {})
    if systolic is not None:
        attrs["systolic"] = systolic
    return Node("matmul", name, [a.name, b.name], dtype, shape, attrs)


def sparse_matmul(name: str, a: Tensor, w_val: Tensor, w_idx: Tensor, dtype: DType, k: int) -> Node:
    """2:4 sparse matrix multiply ``a @ W`` where ``W`` is compressed.

    ``W`` is ``[K, N]`` with 2:4 sparsity along ``K`` (two non-zeros per group of
    four).  ``w_val`` is ``[K/2, N]`` (the two non-zero values per group, flattened)
    and ``w_idx`` is ``[K/2, N]`` (their 2-bit positions 0..3 within each group).
    ``k`` is the full reduction dimension ``K``."""
    return Node("sparse_matmul", name, [a.name, w_val.name, w_idx.name], dtype,
                [a.shape[0], w_val.shape[1]], {"k": k, "sparsity": "2:4"})


def add(name: str, a: Tensor, b: Tensor, dtype: DType) -> Node:
    return Node("add", name, [a.name, b.name], dtype, _elemwise_shape(a, b))


def mul(name: str, a: Tensor, b: Tensor, dtype: DType) -> Node:
    return Node("mul", name, [a.name, b.name], dtype, _elemwise_shape(a, b))


def div(name: str, a: Tensor, b: Tensor, dtype: DType) -> Node:
    """Elementwise division ``a / b`` (truncating, like Verilog ``/``)."""
    return Node("div", name, [a.name, b.name], dtype, _elemwise_shape(a, b))


def eq(name: str, a: Tensor, b: Tensor, dtype: DType) -> Node:
    """Elementwise equality (output 0/1), used for attention masks."""
    return Node("eq", name, [a.name, b.name], dtype, _elemwise_shape(a, b))


def where(name: str, c: Tensor, a: Tensor, b: Tensor, dtype: DType) -> Node:
    """Elementwise select ``c ? a : b`` (non-zero condition selects ``a``)."""
    return Node("where", name, [c.name, a.name, b.name], dtype, _elemwise_shape(a, b))


def slice(name: str, x: Tensor, dtype: DType, starts: List[int], ends: List[int],
          axes: List[int]) -> Node:
    """Slice ``x`` along ``axes`` (``starts``..``ends``); other dims keep full extent."""
    shape = list(x.shape)
    for ax, s, e in zip(axes, starts, ends):
        if ax < 0:
            ax += len(shape)
        shape[ax] = (e if e >= 0 else shape[ax] + e) - s
    return Node("slice", name, [x.name], dtype, shape,
                {"starts": list(starts), "ends": list(ends), "axes": list(axes)})


def expand(name: str, x: Tensor, dtype: DType, shape: List[int]) -> Node:
    """Broadcast ``x`` to ``shape`` (ONNX ``Expand``; -1 keeps a dim)."""
    out = []
    for i, d in enumerate(shape):
        out.append(x.shape[i] if d == -1 else d)
    return Node("expand", name, [x.name], dtype, out, {"shape": out})


def residual(name: str, a: Tensor, b: Tensor, dtype: DType) -> Node:
    return add(name, a, b, dtype)


def scale(name: str, x: Tensor, dtype: DType, factor: float) -> Node:
    """Multiply a tensor by a scalar constant (used for attention ``1/sqrt(d)``)."""
    return Node("scale", name, [x.name], dtype, list(x.shape), {"factor": factor})


def requantize(name: str, x: Tensor, dtype: DType) -> Node:
    """Re-quantize ``x`` into ``dtype``: ``y = clip(x >> (x.frac - dtype.frac))``.

    Used to bring a wide accumulator (e.g. a matmul product) back to the narrow
    activation format before a LUT-backed nonlinearity."""
    return Node("requantize", name, [x.name], dtype, list(x.shape), {})


def transpose(name: str, x: Tensor, dtype: DType, perm: List[int]) -> Node:
    """Permute the axes of ``x`` (free in RTL — pure address remap)."""
    shape = [x.shape[p] for p in perm]
    return Node("transpose", name, [x.name], dtype, shape, {"perm": list(perm)})


def reshape(name: str, x: Tensor, dtype: DType, shape: List[int]) -> Node:
    """Reshape ``x`` (free in RTL — pure address remap; -1 infers one dim)."""
    out = list(shape)
    if -1 in out:
        total = 1
        for d in x.shape:
            total *= d
        known = 1
        for d in out:
            if d != -1:
                known *= d
        out[out.index(-1)] = total // known
    return Node("reshape", name, [x.name], dtype, out, {"shape": out})


def rotary(name: str, x: Tensor, dtype: DType, pos: Optional[Tensor] = None,
           base: Optional[float] = None, max_seq: Optional[int] = None) -> Node:
    """Rotary position embedding (RoPE) over the last axis (``head_dim``).

    ``pos`` is an optional scalar id tensor (the sequence position); ``base`` is
    the RoPE frequency base.  Pairs ``(2i, 2i+1)`` are rotated by
    ``pos / base**(2i/head_dim)``.  ``max_seq`` sizes the on-chip cos/sin LUT."""
    if base is None:
        base = settings.rope["base"]
    if max_seq is None:
        max_seq = settings.rope["max_seq"]
    inputs = [x.name]
    if pos is not None:
        inputs.append(pos.name)
    return Node("rotary", name, inputs, dtype, list(x.shape), {"base": base, "max_seq": max_seq})


def relu(name: str, x: Tensor, dtype: DType) -> Node:
    return Node("relu", name, [x.name], dtype, list(x.shape))


def gelu(name: str, x: Tensor, dtype: DType) -> Node:
    return Node("gelu", name, [x.name], dtype, list(x.shape))


def silu(name: str, x: Tensor, dtype: DType) -> Node:
    return Node("silu", name, [x.name], dtype, list(x.shape))


def sigmoid(name: str, x: Tensor, dtype: DType) -> Node:
    return Node("sigmoid", name, [x.name], dtype, list(x.shape))


def tanh(name: str, x: Tensor, dtype: DType) -> Node:
    return Node("tanh", name, [x.name], dtype, list(x.shape))


def sqrt(name: str, x: Tensor, dtype: DType) -> Node:
    """Elementwise ``sqrt(x)`` (LUT over the unsigned range; input is a variance)."""
    return Node("sqrt", name, [x.name], dtype, list(x.shape))


def pow(name: str, x: Tensor, dtype: DType, exponent: float) -> Node:
    """Elementwise ``x ** exponent`` for a constant exponent (e.g. 2, 3, 0.5)."""
    return Node("pow", name, [x.name], dtype, list(x.shape), {"exponent": exponent})


def layernorm(name: str, x: Tensor, dtype: DType, eps: Optional[float] = None) -> Node:
    if eps is None:
        eps = settings.norm_eps
    return Node("layernorm", name, [x.name], dtype, list(x.shape), {"eps": eps})


def rmsnorm(name: str, x: Tensor, dtype: DType, eps: Optional[float] = None) -> Node:
    if eps is None:
        eps = settings.norm_eps
    return Node("rmsnorm", name, [x.name], dtype, list(x.shape), {"eps": eps})


def softmax(name: str, x: Tensor, dtype: DType, dim: int = -1, causal: bool = False) -> Node:
    """Softmax over ``dim``.  ``causal=True`` masks the upper triangle (position
    ``i`` attends only to ``j <= i``) before the softmax — the causal attention mask."""
    return Node("softmax", name, [x.name], dtype, list(x.shape), {"dim": dim, "causal": causal})


def embedding(name: str, ids: Tensor, table: Memory, dtype: DType, vocab: int, hidden: int) -> Node:
    return Node("embedding", name, [ids.name, table.name], dtype, [ids.shape[0], hidden], {"vocab": vocab, "hidden": hidden})


def kv_write(name: str, k: Tensor, v: Tensor, cache: Memory, dtype: DType, seq: int, heads: int, head_dim: int,
             pos: Optional[Tensor] = None) -> Node:
    """Write K/V into a KV-cache RAM at position ``pos``.  ``pos`` (a scalar id
    tensor, optional) selects the sequence slot; the cache is ``[2, heads, seq,
    head_dim]`` (K first, then V).  Output is a write-through copy of ``k``."""
    inputs = [k.name, v.name, cache.name]
    if pos is not None:
        inputs.append(pos.name)
    return Node("kv_write", name, inputs, dtype, list(k.shape),
                {"seq": seq, "heads": heads, "head_dim": head_dim})


def kv_attention(name: str, q: Tensor, cache: Memory, dtype: DType, seq: int, heads: int, head_dim: int,
                 pos: Optional[Tensor] = None, scale_int: Optional[int] = None) -> Node:
    """Causal cached attention over a KV-cache RAM.

    Reads ``q`` (``[heads, head_dim]``) and the ``[2, heads, seq, head_dim]``
    cache (K first, then V); for each head, computes
    ``softmax(q_h · K_h[:pos+1]ᵀ · scale) · V_h[:pos+1]`` and returns
    ``[heads, head_dim]``.  ``scale_int`` is the Q16.16 ``1/head_dim`` (None =
    no scale).  The K/V at ``pos`` are assumed already written (``kv_write``)."""
    inputs = [q.name, cache.name]
    if pos is not None:
        inputs.append(pos.name)
    return Node("kv_attention", name, inputs, dtype, list(q.shape),
                {"seq": seq, "heads": heads, "head_dim": head_dim, "scale_int": scale_int})


def argmax(name: str, x: Tensor, dtype: DType, dim: int = -1) -> Node:
    """Index of the maximum along the last axis of ``x`` (greedy decode)."""
    out_shape = list(x.shape[:-1]) or [1]
    return Node("argmax", name, [x.name], dtype, out_shape, {"dim": dim})


def attention(name: str, q: Tensor, k: Tensor, v: Tensor, dtype: DType, heads: int, head_dim: int,
              scale: Optional[float] = None, causal: bool = True) -> Node:
    scale = scale if scale is not None else float(head_dim) ** -0.5
    shape = list(q.shape)
    return Node("attention", name, [q.name, k.name, v.name], dtype, shape,
                {"heads": heads, "head_dim": head_dim, "scale": scale, "causal": causal})


def ceil_log2(n: int) -> int:
    if n <= 1:
        return 1
    return (n - 1).bit_length()


def fixed_product(a: Fixed, b: Fixed) -> Fixed:
    """Fixed-point format of an exact (untruncated) product."""
    return Fixed(a.width + b.width, a.frac + b.frac, a.signed or b.signed)


def fixed_accumulator(prod: Fixed, terms: int) -> Fixed:
    """Accumulator wide enough to sum ``terms`` products without overflow."""
    return Fixed(prod.width + ceil_log2(terms), prod.frac, prod.signed)
