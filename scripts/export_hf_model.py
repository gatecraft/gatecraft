# scripts/export_hf_model.py
#
# Download a HuggingFace model (via a mirror if huggingface.co is unreachable)
# and export it to ONNX for the GateCraft flow.

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


DESCRIPTION = """Download a HuggingFace model (via a mirror if huggingface.co is unreachable)
and export it to ONNX for the GateCraft flow.

Usage (from the repo root)::

    PYTHONPATH=. python scripts/export_hf_model.py sshleifer/tiny-gpt2 /tmp/tiny-gpt2.onnx

Sets ``HF_ENDPOINT`` to ``https://hf-mirror.com`` by default (override with the
``HF_ENDPOINT`` env var).  Requires ``torch`` + ``transformers`` + ``huggingface_hub``.
"""


def main() -> None:
    p = argparse.ArgumentParser(description=DESCRIPTION)
    p.add_argument("model_id", help="HF repo id, e.g. sshleifer/tiny-gpt2")
    p.add_argument("out", help="output ONNX path")
    p.add_argument("--seq", type=int, default=8, help="sequence length to trace")
    args = p.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # xet-backed downloads have caused sandbox/cache issues; plain HTTP is fine.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    print(f"[export] HF_ENDPOINT={os.environ['HF_ENDPOINT']}")

    from huggingface_hub import snapshot_download
    local = snapshot_download(args.model_id, local_dir="/tmp/hf-" + args.model_id.replace("/", "_"))
    print(f"[export] downloaded {args.model_id} -> {local}")

    import torch
    import onnx
    from transformers import AutoModelForCausalLM
    # Eager attention: the SDPA causal-mask path (vmap) crashes the ONNX tracer.
    model = AutoModelForCausalLM.from_pretrained(local, attn_implementation="eager").eval()
    model.config.use_cache = False  # legacy ONNX export can't handle DynamicCache
    ids = torch.tensor([[1 + (i % 62) for i in range(args.seq)]], dtype=torch.long)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.onnx.export(model, (ids,), args.out, opset_version=17, dynamo=False,
                      input_names=["ids"], output_names=["logits"])
    m = onnx.load(args.out)
    from collections import Counter
    print(f"[export] wrote {args.out} ({len(m.graph.node)} nodes)")
    print("[export] ops:", dict(Counter(n.op_type for n in m.graph.node)))


if __name__ == "__main__":
    main()
