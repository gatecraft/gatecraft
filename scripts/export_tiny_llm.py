# scripts/export_tiny_llm.py
#
# Export a tiny Llama-style decoder to ONNX for GateCraft flow testing.

import argparse
import torch
import torch.nn as nn


class TinyLLM(nn.Module):
    def __init__(self, vocab=64, hidden=16, heads=2, seq=8, layers=1):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict({
                "ln1": nn.LayerNorm(hidden),
                "q": nn.Linear(hidden, hidden),
                "k": nn.Linear(hidden, hidden),
                "v": nn.Linear(hidden, hidden),
                "o": nn.Linear(hidden, hidden),
                "ln2": nn.LayerNorm(hidden),
                "gate": nn.Linear(hidden, hidden * 4),
                "up": nn.Linear(hidden, hidden * 4),
                "down": nn.Linear(hidden * 4, hidden),
            }))
        self.lm = nn.Linear(hidden, vocab)

    def forward(self, ids):
        x = self.embed(ids)
        for b in self.blocks:
            h = b["ln1"](x)
            q = b["q"](h).view(1, 2, 8, -1).transpose(1, 2)
            k = b["k"](h).view(1, 2, 8, -1).transpose(1, 2)
            v = b["v"](h).view(1, 2, 8, -1).transpose(1, 2)
            a = torch.softmax(q @ k.transpose(-1, -2) / (8 ** 0.5), dim=-1)
            ctx = (a @ v).transpose(1, 2).reshape(1, 8, -1)
            h = x + b["o"](ctx)
            m = b["ln2"](h)
            y = b["down"](torch.nn.functional.silu(b["gate"](m)) * b["up"](m))
            x = h + y
        return self.lm(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/tiny_llm.onnx")
    args = p.parse_args()

    model = TinyLLM().eval()
    ids = torch.randint(0, 64, (1, 8))
    torch.onnx.export(model, (ids,), args.out, opset_version=17,
                      input_names=["ids"], output_names=["logits"])

    import onnx
    m = onnx.load(args.out)
    from collections import Counter
    print(f"exported {args.out} ({len(m.graph.node)} nodes)")
    print("ops:", dict(Counter(n.op_type for n in m.graph.node)))


if __name__ == "__main__":
    main()
