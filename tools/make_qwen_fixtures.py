#!/usr/bin/env python3
"""Synthetic qwen2/qwen3 GGUF fixtures (seeded gibberish weights).

Pipeline + numeric-logic tests only, never quality claims.
 qwen2: hidden 96, ffn 192, heads 6, kv 2, head_dim 16, layers 2,
        attn q/k/v biases, tied embed, rope theta 1e6.
 qwen3: hidden 96, ffn 192, heads 4, kv 2, head_dim 32 (decoupled:
        q_dim 128 != hidden), per-head q/k RMSNorm weights, no biases.
Q/K rows are NOT RoPE-permuted (llama.cpp uses NEOX rotate-half for
qwen archs, matching HF layout + this runtime).
Usage: make_qwen_fixtures.py <outdir> [seed]
"""
import os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_pack as cp

outdir = sys.argv[1] if len(sys.argv) > 1 else "tests"
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 11
os.makedirs(outdir, exist_ok=True)

dec = cp.gpt2_byte_decoder()
byte_char = {b: ch for ch, b in dec.items()}
tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tokens += [byte_char[b] for b in range(256)]
tokens += ["th", "Ġt"]
token_types = [3, 3, 3] + [1] * 256 + [1, 1]
merges = ["t h", "Ġ t"]
VOCAB = len(tokens)


def gg_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_str(k, v):
    return gg_str(k) + struct.pack("<I", 8) + gg_str(v)


def kv_u32(k, v):
    return gg_str(k) + struct.pack("<II", 4, v)


def kv_f32(k, v):
    return gg_str(k) + struct.pack("<If", 6, v)


def kv_bool(k, v):
    return gg_str(k) + struct.pack("<IB", 7, 1 if v else 0)


def kv_arr_str(k, vals):
    return (gg_str(k) + struct.pack("<IIQ", 9, 8, len(vals)) +
            b"".join(gg_str(v) for v in vals))


def kv_arr_i32(k, vals):
    return (gg_str(k) + struct.pack("<IIQ", 9, 5, len(vals)) +
            struct.pack(f"<{len(vals)}i", *vals))


def write_gguf(path, arch, cfg, tensors):
    H, FFN, HEADS, KV, HD, LAYERS = (cfg[k] for k in
                                     ("H", "FFN", "HEADS", "KV", "HD", "LAYERS"))
    kvs = [
        kv_str("general.architecture", arch),
        kv_str("general.name", f"noema-synthetic-{arch}-fixture"),
        kv_str("general.license", "apache-2.0"),
        kv_u32("general.alignment", 32),
        kv_u32(f"{arch}.block_count", LAYERS),
        kv_u32(f"{arch}.context_length", 128),
        kv_u32(f"{arch}.embedding_length", H),
        kv_u32(f"{arch}.feed_forward_length", FFN),
        kv_u32(f"{arch}.attention.head_count", HEADS),
        kv_u32(f"{arch}.attention.head_count_kv", KV),
        kv_u32(f"{arch}.attention.key_length", HD),
        kv_u32(f"{arch}.attention.value_length", HD),
        kv_u32(f"{arch}.rope.dimension_count", HD),
        kv_f32(f"{arch}.rope.freq_base", 1000000.0),
        kv_f32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32(f"{arch}.vocab_size", VOCAB),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", token_types),
        kv_arr_str("tokenizer.ggml.merges", merges),
        kv_u32("tokenizer.ggml.bos_token_id", 0),
        kv_u32("tokenizer.ggml.eos_token_id", 2),
        kv_bool("tokenizer.ggml.add_bos_token", False),
    ]
    ALIGN = 32
    offsets, cur = [], 0
    for name, shape, typ, data in tensors:
        cur = (cur + ALIGN - 1) // ALIGN * ALIGN
        offsets.append(cur)
        cur += len(data)
    out = bytearray()
    out += b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        out += kv
    for (name, shape, typ, data), off in zip(tensors, offsets):
        out += gg_str(name)
        dims = list(reversed(shape))
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", typ, off)
    out += b"\x00" * (((len(out) + ALIGN - 1) // ALIGN * ALIGN) - len(out))
    data_start = len(out)
    for (name, shape, typ, data), off in zip(tensors, offsets):
        out += b"\x00" * (data_start + off - len(out))
        out += data
    with open(path, "wb") as f:
        f.write(out)
    print(f"{path}: {len(out):,} bytes, {len(tensors)} tensors, "
          f"arch={arch} cfg={cfg} vocab={VOCAB} seed={seed}")


def build(arch, cfg, rng):
    H, FFN, HEADS, KV, HD, LAYERS = (cfg[k] for k in
                                     ("H", "FFN", "HEADS", "KV", "HD", "LAYERS"))

    def randw(rows, cols, scale=0.08):
        return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)

    tensors = []

    def add(name, w):
        tensors.append((name, list(w.shape), 0, w.astype("<f4").tobytes()))

    add("token_embd.weight", randw(VOCAB, H))
    for l in range(LAYERS):
        p = f"blk.{l}."
        add(p + "attn_norm.weight", 1 + randw(1, H, 0.01)[0])
        add(p + "attn_q.weight", randw(HEADS * HD, H))
        add(p + "attn_k.weight", randw(KV * HD, H))
        add(p + "attn_v.weight", randw(KV * HD, H))
        if arch == "qwen2":
            add(p + "attn_q.bias", randw(1, HEADS * HD, 0.05)[0])
            add(p + "attn_k.bias", randw(1, KV * HD, 0.05)[0])
            add(p + "attn_v.bias", randw(1, KV * HD, 0.05)[0])
        if arch == "qwen3":
            add(p + "attn_q_norm.weight", 1 + randw(1, HD, 0.05)[0])
            add(p + "attn_k_norm.weight", 1 + randw(1, HD, 0.05)[0])
        add(p + "attn_output.weight", randw(H, HEADS * HD))
        add(p + "ffn_norm.weight", 1 + randw(1, H, 0.01)[0])
        add(p + "ffn_gate.weight", randw(FFN, H))
        add(p + "ffn_up.weight", randw(FFN, H))
        add(p + "ffn_down.weight", randw(H, FFN))
    add("output_norm.weight", 1 + randw(1, H, 0.01)[0])
    return tensors


cfgs = {
    "qwen2": dict(H=96, FFN=192, HEADS=6, KV=2, HD=16, LAYERS=2),
    "qwen3": dict(H=96, FFN=192, HEADS=4, KV=2, HD=32, LAYERS=2),
}
for arch, cfg in cfgs.items():
    rng = np.random.default_rng(seed + (0 if arch == "qwen2" else 1000))
    write_gguf(os.path.join(outdir, f"fixture-{arch}.gguf"), arch, cfg,
               build(arch, cfg, rng))
