# src/gatecraft/flow.py
#
# The generic GateCraft flow: one entry point that compiles any supported
# input (JSON spec, ONNX model, or matmul demo) through the whole
# frontend -> GIR -> ISIR -> RTL pipeline, optionally wiring the top module.
# All defaults come from src/gatecraft/settings.py (gatecraft.yaml / env).

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .settings import settings


@dataclass
class FlowResult:
    model: Any
    params: Optional[Dict[str, Any]]
    isir: Dict[str, str] = field(default_factory=dict)
    rtl: Dict[str, str] = field(default_factory=dict)
    top: Optional[str] = None
    rom_files: Dict[str, str] = field(default_factory=dict)


def run(spec=None, onnx=None, matmul=None, *, activation_fmt=None, quant=None,
        auto_systolic=None, max_pes=None, stream_weights=None, burst=None,
        with_top=True, rom_files=None) -> FlowResult:
    """Compile ``spec`` (JSON path), ``onnx`` (model path), or ``matmul``
    ("M,K,N") through GIR -> ISIR -> RTL; ``with_top`` also wires the
    connected top-level datapath."""
    from .backends import isir as isir_backend
    from .backends import rtl_backend
    from .backends.top import emit_top
    from .frontend.graph import load_graph
    from .frontend.onnx import load_onnx
    from .cli import build_matmul_model

    if activation_fmt is None:
        activation_fmt = settings.activation_format()
    if max_pes is None:
        max_pes = settings.max_pes
    if auto_systolic is None:
        auto_systolic = settings.auto_systolic
    if stream_weights is None:
        stream_weights = settings.stream["weights"]
    if burst is None:
        burst = settings.stream["burst"]

    params = None
    if onnx:
        model, params = load_onnx(onnx, quant, activation_fmt)
    elif spec is not None:
        import json

        with open(spec) as fh:
            model, params = load_graph(json.load(fh), quant, activation_fmt)
    elif matmul:
        M, K, N = (int(x) for x in matmul.split(","))
        model = build_matmul_model(M, K, N)
    else:
        raise ValueError("flow.run needs one of: spec, onnx, matmul")

    isir = isir_backend.emit_isir(model)
    rtl = rtl_backend.emit_verilog_from_gir(
        model, auto_systolic=auto_systolic, max_pes=max_pes, params=params,
        rom_files=rom_files, stream_weights=stream_weights, burst=burst)
    top = None
    if with_top:
        top = emit_top(model, params, auto_systolic=auto_systolic, max_pes=max_pes,
                       rom_files=rom_files, stream_weights=stream_weights, burst=burst)
    if settings.verbose:
        print(f"[flow] {model.name}: {len(model.modules[0].nodes)} node(s) -> "
              f"{len(isir)} ISIR spec(s), {len(rtl)} RTL module(s)")
    return FlowResult(model=model, params=params, isir=isir, rtl=rtl, top=top,
                      rom_files=rom_files or {})
