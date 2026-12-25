#!/usr/bin/env python3
"""Re-export noema-tiny-gpt checkpoint to ONNX with dynamic sequence.

nn.MultiheadAttention's TorchScript ONNX export bakes the dummy
input's sequence length into Reshape nodes (measured in 19K: the
exported model only ran at seq=16). This exporter rebuilds the
same architecture with manual attention using dynamic shapes and
loads the trained checkpoint weights into it.
"""
import argparse
import math
import os


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=".models/own/noema-tiny-gpt.pt")
    parser.add_argument("--out", default=".models/own/noema-tiny-gpt.onnx")
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    vocab_size = checkpoint["vocab_size"]
    n_embd, n_head, n_layer, block_size = (
        config["n_embd"],
        config["n_head"],
        config["n_layer"],
        config["block_size"],
    )
    head_dim = n_embd // n_head

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(n_embd)
            self.qkv = nn.Linear(n_embd, 3 * n_embd)
            self.out_proj = nn.Linear(n_embd, n_embd)
            self.ln2 = nn.LayerNorm(n_embd)
            self.mlp = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd)
            )

        def forward(self, x):
            batch, seq, _ = x.shape
            h = self.ln1(x)
            qkv = self.qkv(h).view(batch, seq, 3, n_head, head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            attn = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
            mask = torch.triu(
                torch.full((seq, seq), float("-inf")), diagonal=1
            )
            attn = F.softmax(attn + mask, dim=-1)
            y = (attn @ v).transpose(1, 2).contiguous().view(batch, seq, n_embd)
            x = x + self.out_proj(y)
            x = x + self.mlp(self.ln2(x))
            return x

    class TinyGPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, n_embd)
            self.position_embedding = nn.Embedding(block_size, n_embd)
            self.blocks = nn.ModuleList([Block() for _ in range(n_layer)])
            self.ln_f = nn.LayerNorm(n_embd)
            self.head = nn.Linear(n_embd, vocab_size, bias=False)

        def forward(self, idx):
            positions = torch.arange(idx.shape[1])
            x = self.token_embedding(idx) + self.position_embedding(positions)
            for block in self.blocks:
                x = block(x)
            return self.head(self.ln_f(x))

    model = TinyGPT()
    # Map nn.MultiheadAttention weights onto manual attention.
    state = checkpoint["state_dict"]
    mapped = {}
    for key, value in state.items():
        if ".attn.in_proj_weight" in key:
            mapped[key.replace(".attn.in_proj_weight", ".qkv.weight")] = value
        elif ".attn.in_proj_bias" in key:
            mapped[key.replace(".attn.in_proj_bias", ".qkv.bias")] = value
        elif ".attn.out_proj." in key:
            mapped[key.replace(".attn.out_proj.", ".out_proj.")] = value
        else:
            mapped[key] = value
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if missing or unexpected:
        raise SystemExit(f"weight mapping failed: missing={missing} unexpected={unexpected}")
    model.eval()

    dummy = torch.zeros((1, 16), dtype=torch.long)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
        dynamo=False,
    )
    print(f"exported {args.out} ({os.path.getsize(args.out)} bytes)")

    # Verify dynamic sequence lengths in ONNX Runtime.
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    for seq in (3, 16, 64):
        logits = session.run(
            None, {"input_ids": np.zeros((1, seq), dtype=np.int64)}
        )[0]
        assert logits.shape == (1, seq, vocab_size), logits.shape
        print(f"onnxruntime seq={seq}: logits {logits.shape} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
