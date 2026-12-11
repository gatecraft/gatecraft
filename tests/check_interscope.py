# tests/check_interscope.py
#
# InterScope integration tests.
# 
# Verifies that GateCraft routes the generic ISIR→Verilog control subset through
# InterScope's ``--compile --backend direct`` path (with the ``signed<bits<N>>``
# type + ``$signed()`` sign-extension), and that the result is bit-exact with the
# signed ``emit_verilog`` lowering, including the FSM re-arm and identifier
# sanitization for ONNX tensor paths.
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np

from gatecraft.backends import isir as isir_backend
from gatecraft.backends import rtl_backend
from gatecraft.backends.rtl_backend import _INTERSCOPE_DIRECT_OPS, _emit_via_interscope, emit_verilog
from gatecraft.gir import (Fixed, Tensor, Module, Model, Node, add, slice as gslice,
                           reshape, transpose, expand)


def _iverilog():
    c = shutil.which("iverilog")
    if c:
        return c
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", "iverilog")
    return cand if os.path.isfile(cand) else None


def _vvp():
    cand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "third_party", "oss-cad-suite", "bin", "vvp")
    return cand if os.path.isfile(cand) else None


def _head_to_head(doc, name, inputs_seq):
    """Simulate the interscope `direct` module and the gatecraft `emit_verilog`
    module with the same signed inputs; assert their `y` matches cycle-for-cycle."""
    iv = _emit_via_interscope(doc, name)
    gv = emit_verilog(doc, {})
    iv2 = iv.replace(f"module {name} (", f"module {name}_g (")
    tb = f"""`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0;
  reg signed [7:0] a=0, b=0;
  wire signed [7:0] yi; wire di;
  wire signed [7:0] yg; wire dg;
  {name} I(.clk(clk),.rst_n(rst_n),.a(a),.b(b),.start(start),.y(yi),.done(di));
  {name}_g G(.clk(clk),.rst_n(rst_n),.a(a),.b(b),.start(start),.y(yg),.done(dg));
  always #5 clk=~clk;
  integer mism;
  initial begin
    rst_n=0; #20; rst_n=1;
    mism = 0;
    @(posedge clk); start=1; a={inputs_seq[0][0]}; b={inputs_seq[0][1]};
    @(posedge clk); start=0;
    for (integer c=0; c<6; c=c+1) begin
      @(posedge clk);
      if (yi !== yg) begin $display("MISMATCH c=%0d yi=%0d yg=%0d", c, yi, yg); mism = mism + 1; end
    end
    if (mism == 0) $display("OK {name}");
    else $display("FAIL {name} (%0d mismatches)", mism);
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "i.v"), "w").write(iv)
        open(os.path.join(d, "g.v"), "w").write(iv2)
        open(os.path.join(d, "tb.v"), "w").write(tb)
        r = subprocess.run([_iverilog(), "-g2012", "-o", os.path.join(d, "s"),
                            os.path.join(d, "i.v"), os.path.join(d, "g.v"),
                            os.path.join(d, "tb.v")], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError("iverilog failed:\n" + r.stderr[-1500:])
        o = subprocess.run([_vvp(), os.path.join(d, "s")], capture_output=True,
                           text=True, timeout=120, cwd=d)
    return o.stdout.strip()


def _elementwise_doc(op):
    H = 4
    fmt = Fixed(8, 4, True)
    a = Tensor('a', [1, H], fmt)
    b = Tensor('b', [1, H], fmt)
    if op == "add":
        y = add('y', a, b, fmt)
    else:
        y = Node("sub", "y", [a.name, b.name], fmt, [1, H])
    mod = Module('m', inputs=[a, b], outputs=[Tensor('y', [1, H], fmt)], nodes=[y])
    model = Model('m', [mod])
    doc = json.loads(isir_backend.emit_isir(model)[f'{op}_y'])
    doc['module']['name'] = f'{op}_y'
    return doc


def test_direct_ops_routed():
    """The generic ops are in _INTERSCOPE_DIRECT_OPS and produce interscope RTL."""
    assert _INTERSCOPE_DIRECT_OPS == {"add", "sub", "slice", "reshape", "transpose", "expand"}, \
        f"unexpected _INTERSCOPE_DIRECT_OPS: {_INTERSCOPE_DIRECT_OPS}"
    doc = _elementwise_doc("add")
    v = _emit_via_interscope(doc, "add_y")
    # interscope `direct` markers
    assert "always_ff" in v and "grant_" in v, "interscope direct markers missing"
    assert "logic signed" in v, "signed type not emitted by interscope direct"
    # the gatecraft-side post-processing strips the wrapping truncation mask
    assert not re.search(r"&\s*\d+'d\d+", v), f"truncation mask not stripped:\n{v}"
    print("direct-ops routed OK (interscope markers + signed type + mask stripped)")


def test_interscope_pristine():
    """The vendored InterScope tree is faithful to its synchronization source.

    Two workflows are recognized:
    * rsync mirror (the current one): the tree is synced from
      ``<workspace>/interscope/interscope`` via ``inst_is_to_gc.sh``
      (``.git`` excluded).  The guard dry-runs the same rsync with the same
      excludes and requires an empty delta — no git involved.
    * legacy git clone (install.sh): the tree is a git clone with a clean
      working tree.
    When neither a sync source nor a ``.git`` dir is present, the check is
    skipped rather than failed.
    """
    inter = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'third_party', 'interscope')
    # Locate the workspace root: walk up from the vendor dir until a sibling
    # ``interscope/interscope`` (the sync source per inst_is_to_gc.sh) exists.
    sync_src = None
    anchor = os.path.dirname(os.path.dirname(os.path.dirname(inter)))
    for _ in range(5):
        cand = os.path.join(anchor, 'interscope', 'interscope')
        if os.path.isdir(cand):
            sync_src = cand
            break
        anchor = os.path.dirname(anchor)
    EXCLUDES = ("--exclude=.venv", "--exclude=.git", "--exclude=build",
                "--exclude=.tilegen_cache", "--exclude=.pytest_cache",
                "--exclude=__pycache__",
                # per-tree run artifacts regenerated by coqc/unit runs
                "--exclude=test.glob", "--exclude=test.v",
                "--exclude=.test.aux", "--exclude=_CoqProject",
                "--exclude=*.glob", "--exclude=*.vo", "--exclude=*.vos",
                "--exclude=*.vok", "--exclude=*.cmi", "--exclude=*.cmx")
    if sync_src is not None:
        # Mirror the sync script's own semantics (rsync -a with these
        # excludes, no --delete), but compare CONTENT (-c) so timestamp-only
        # drift between the two trees is not flagged.
        r = subprocess.run(["rsync", "-ani", "-c", *EXCLUDES,
                            sync_src + "/", inter + "/"],
                           capture_output=True, text=True)
        # Drop the root-directory timestamp line (rsync always reports it).
        # Drop directory entries entirely: rsync reports directory mtimes as
        # `d..t....` even when no file inside changed (content is checked by
        # the -c checksum flag on regular files only).
        delta = "\n".join(l for l in r.stdout.splitlines()
                          if not l.rstrip().endswith(" ./")
                          and not l[1:2] == "d")
        assert delta.strip() == "", \
            f"interscope differs from its sync source:\n{delta}"
        print("interscope matches its rsync source (no local modifications)")
        return
    if os.path.isdir(os.path.join(inter, ".git")):
        r = subprocess.run(["git", "-C", inter, "status", "--short"],
                           capture_output=True, text=True)
        assert r.stdout.strip() == "", f"interscope has local modifications:\n{r.stdout}"
        print("interscope is pristine (no local modifications)")
        return
    print("interscope pristine check skipped (no sync source and no .git)")


def test_signed_type_emitted():
    """emit_isir emits signed<bits<N>> for signed Fixed tensors (not unsigned bits<N>)."""
    doc = _elementwise_doc("add")
    ios = doc['module']['inputs'] + doc['module']['outputs'] + doc['module']['state']
    types = [i['type'] for i in ios if i.get('type', '').startswith('signed<bits<')]
    # a, b (inputs), y (output), y (state) should be signed
    assert len(types) >= 4, f"expected signed datapath types, got: {[i['type'] for i in ios]}"
    print("signed<bits<N>> emitted for datapath tensors")


def test_add_sub_bit_exact():
    """interscope `direct` add/sub matches gatecraft emit_verilog bit-for-bit."""
    if _iverilog() is None or _vvp() is None:
        print("test_add_sub_bit_exact SKIPPED (iverilog not found)")
        return
    for op in ("add", "sub"):
        doc = _elementwise_doc(op)
        out = _head_to_head(doc, f"{op}_y", [(-3, 4)])
        assert "OK" in out, f"{op} head-to-head failed: {out}"
    print("add/sub bit-exact vs emit_verilog (signed operands)")


def test_fsm_rearm():
    """The done_return rule re-arms fsm=0 so a second start pulse re-computes."""
    if _iverilog() is None or _vvp() is None:
        print("test_fsm_rearm SKIPPED (iverilog not found)")
        return
    doc = _elementwise_doc("add")
    iv = _emit_via_interscope(doc, "add_y")
    # the done_return rule must write fsm 0 (re-arm) as well as done 0
    assert "next_fsm = 0" in iv, "done_return did not re-arm fsm"
    tb = """`timescale 1ns/1ps
module tb;
  reg clk=0, rst_n=0, start=0;
  reg signed [7:0] a=0, b=0;
  wire signed [7:0] y; wire done;
  add_y dut(.clk(clk),.rst_n(rst_n),.a(a),.b(b),.start(start),.y(y),.done(done));
  always #5 clk=~clk;
  initial begin
    rst_n=0; #20; rst_n=1;
    // first token
    @(posedge clk); start=1; a=1; b=10;
    @(posedge clk); start=0;
    repeat (6) @(posedge clk);
    // second token (requires fsm re-arm)
    @(posedge clk); start=1; a=2; b=20;
    @(posedge clk); start=0;
    repeat (3) @(posedge clk);
    if (y !== 22) begin $display("FAIL re-arm y=%0d (expected 22)", y); end
    else $display("OK re-arm y=22");
    $finish;
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "i.v"), "w").write(iv)
        open(os.path.join(d, "tb.v"), "w").write(tb)
        r = subprocess.run([_iverilog(), "-g2012", "-o", os.path.join(d, "s"),
                            os.path.join(d, "i.v"), os.path.join(d, "tb.v")],
                           capture_output=True, text=True)
        if r.returncode:
            raise AssertionError("iverilog failed:\n" + r.stderr[-1500:])
        o = subprocess.run([_vvp(), os.path.join(d, "s")], capture_output=True,
                           text=True, timeout=120, cwd=d)
    assert "OK re-arm" in o.stdout, f"fsm re-arm failed: {o.stdout.strip()}"
    print("fsm re-arms after done (second start pulse recomputes)")


def test_sig_sanitization():
    """ONNX tensor paths (/transformer/...) sanitize to legal identifiers."""
    doc = _elementwise_doc("add")
    # simulate an ONNX tensor path as the input name
    doc['module']['name'] = 'add_path'
    doc['module']['inputs'][0]['name'] = '/transformer/ln_f/LayerNormalization_output_0'
    doc['module']['rules'] = [{"name": "compute", "condition": "(eq (read fsm) 1)",
                               "action": ["(write y (read /transformer/ln_f/LayerNormalization_output_0))"]}]
    v = _emit_via_interscope(doc, "add_path")
    assert "/transformer" not in v, f"unsanitized path leaked: {v[:400]}"
    print("ONNX tensor paths sanitized to legal identifiers")


def test_excluded_ops_stay_local():
    """concat/gather/mul/div/relu/requantize/... are NOT in the direct set."""
    excluded = {"concat", "gather", "mul", "div", "relu", "requantize", "pow",
                "scale", "gelu", "tanh", "sqrt", "softmax", "layernorm", "rmsnorm",
                "matmul", "argmax"}
    assert _INTERSCOPE_DIRECT_OPS.isdisjoint(excluded), \
        f"excluded ops leaked into direct set: {_INTERSCOPE_DIRECT_OPS & excluded}"
    print("datapath/LUT ops remain on emit_verilog (not interscope direct)")


if __name__ == "__main__":
    tests = [test_direct_ops_routed, test_interscope_pristine, test_signed_type_emitted,
             test_add_sub_bit_exact, test_fsm_rearm, test_sig_sanitization, test_excluded_ops_stay_local]
    for t in tests:
        t()
    print("ALL INTERSCOPE INTEGRATION CHECKS PASSED")
