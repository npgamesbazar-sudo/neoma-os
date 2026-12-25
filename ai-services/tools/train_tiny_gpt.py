#!/usr/bin/env python3
"""NOEMA Phase 19K: train Noema's own tiny GPT from scratch.

Dataset: TinyShakespeare (public-domain Shakespeare texts).
Pipeline: byte-level BPE tokenizer trained on the corpus ->
tiny decoder-only transformer (random init, no pretrained
weights anywhere) -> validation perplexity -> ONNX export +
metrics JSON for the 19J model catalogue.

This is a pipeline proof at toy scale: the model will produce
Shakespeare-flavoured text, not useful answers. Claims stay
exactly that size.
"""
import argparse
import json
import math
import os
import time

import numpy as np


def train_bpe(corpus_path: str, vocab_size: int, out_path: str):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train([corpus_path], trainer)
    tokenizer.save(out_path)
    return tokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="testdata/corpus/tiny-shakespeare.txt")
    parser.add_argument("--out-dir", default=".models/own")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 2))
    os.makedirs(args.out_dir, exist_ok=True)
    started = time.time()

    tokenizer_path = os.path.join(args.out_dir, "noema-tiny-gpt-tokenizer.json")
    tokenizer = train_bpe(args.corpus, args.vocab_size, tokenizer_path)
    text = open(args.corpus, encoding="utf-8").read()
    ids = tokenizer.encode(text).ids
    data = np.array(ids, dtype=np.int64)
    split = int(len(data) * 0.9)
    train_data, val_data = data[:split], data[split:]
    print(
        f"corpus {len(text)} chars -> {len(data)} BPE tokens "
        f"(vocab {tokenizer.get_vocab_size()}), train {len(train_data)} val {len(val_data)}",
        flush=True,
    )

    block_size = 128
    n_embd = 128
    n_head = 4
    n_layer = 4
    vocab_size = tokenizer.get_vocab_size()

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(n_embd)
            self.attn = nn.MultiheadAttention(
                n_embd, n_head, dropout=0.0, batch_first=True
            )
            self.ln2 = nn.LayerNorm(n_embd)
            self.mlp = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.GELU(),
                nn.Linear(4 * n_embd, n_embd),
            )

        def forward(self, x, mask):
            h = self.ln1(x)
            attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
            x = x + attn_out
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
            t = idx.shape[1]
            positions = torch.arange(t, device=idx.device)
            x = self.token_embedding(idx) + self.position_embedding(positions)
            mask = torch.triu(
                torch.full((t, t), float("-inf")), diagonal=1
            )
            for block in self.blocks:
                x = block(x, mask)
            return self.head(self.ln_f(x))

    model = TinyGPT()
    params = sum(p.numel() for p in model.parameters())
    print(f"model: {params:,} parameters, {n_layer} layers, d={n_embd}, ctx={block_size}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    batch_size = 24

    def get_batch(source):
        starts = rng.integers(0, len(source) - block_size - 1, size=batch_size)
        x = np.stack([source[s : s + block_size] for s in starts])
        y = np.stack([source[s + 1 : s + block_size + 1] for s in starts])
        return torch.from_numpy(x), torch.from_numpy(y)

    @torch.no_grad()
    def evaluate(source, batches=20):
        model.eval()
        losses = []
        for _ in range(batches):
            x, y = get_batch(source)
            logits = model(x)
            losses.append(F.cross_entropy(logits.view(-1, vocab_size), y.view(-1)).item())
        model.train()
        return float(np.mean(losses))

    initial_val = evaluate(val_data)
    print(f"step 0: val loss {initial_val:.3f} (ppl {math.exp(initial_val):.1f})", flush=True)
    model.train()
    for step in range(1, args.steps + 1):
        x, y = get_batch(train_data)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 150 == 0 or step == args.steps:
            val = evaluate(val_data)
            print(
                f"step {step}: train loss {loss.item():.3f} val loss {val:.3f} "
                f"(ppl {math.exp(val):.1f}) elapsed {time.time()-started:.0f}s",
                flush=True,
            )

    final_val = evaluate(val_data, batches=40)

    # Generate a sample (greedy-ish sampling, temperature 0.8).
    model.eval()
    prompt = "ROMEO:\n"
    context = torch.tensor([tokenizer.encode(prompt).ids], dtype=torch.long)
    generated = context.clone()
    with torch.no_grad():
        for _ in range(220):
            logits = model(generated[:, -block_size:])[:, -1, :] / 0.8
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
    sample = tokenizer.decode(generated[0].tolist())
    print("--- generated sample ---")
    print(sample)
    print("------------------------")

    # Checkpoint + metrics BEFORE export: an export failure must
    # never lose a finished training run again (19K lesson).
    checkpoint_path = os.path.join(args.out_dir, "noema-tiny-gpt.pt")
    torch.save(
        {"state_dict": model.state_dict(), "vocab_size": vocab_size,
         "config": {"n_layer": n_layer, "n_head": n_head, "n_embd": n_embd, "block_size": block_size}},
        checkpoint_path,
    )
    print(f"checkpoint saved {checkpoint_path}", flush=True)
    onnx_path = os.path.join(args.out_dir, "noema-tiny-gpt.onnx")
    dummy = torch.zeros((1, 16), dtype=torch.long)
    try:
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "sequence"}, "logits": {0: "batch", 1: "sequence"}},
            opset_version=17,
            dynamo=False,
        )
    except Exception as exc:
        print(f"ONNX export failed (checkpoint preserved): {exc}", flush=True)
    metrics = {
        "dataset": "tiny-shakespeare (public domain)",
        "corpus_chars": len(text),
        "corpus_tokens": int(len(data)),
        "vocab_size": vocab_size,
        "parameters": params,
        "config": {"n_layer": n_layer, "n_head": n_head, "n_embd": n_embd, "block_size": block_size},
        "steps": args.steps,
        "batch_size": batch_size,
        "seed": args.seed,
        "initial_val_loss": initial_val,
        "final_val_loss": final_val,
        "final_val_perplexity": math.exp(final_val),
        "train_seconds": round(time.time() - started, 1),
        "sample": sample,
    }
    with open(os.path.join(args.out_dir, "noema-tiny-gpt-metrics.json"), "w") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"exported {onnx_path} ({os.path.getsize(onnx_path)} bytes)")
    print(json.dumps({k: v for k, v in metrics.items() if k != "sample"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
