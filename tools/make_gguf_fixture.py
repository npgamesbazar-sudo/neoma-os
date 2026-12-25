#!/usr/bin/env python3
"""Generate a tiny synthetic GGUF v3 llama fixture for converter tests.

Seeded random weights (gibberish model — pipeline test only, never a
quality claim). Mixed tensor types to cover every converter path:
Q8_0/Q4_0 passthrough, F32, F16, BF16, Q4_1 requantize. attn_q/attn_k
rows are written RoPE-permuted exactly as llama.cpp GGUFs store them,
so the converter's inverse permutation is exercised and verifiable.

Config: hidden 64, ffn 128, heads 4, kv_heads 2, head_dim 16, layers 2,
vocab 261 (3 specials + 256 byte tokens + 2 merged), ctx 128.

Usage: make_gguf_fixture.py [out.gguf] [seed]
"""
import os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_pack as cp
import q8_0, q4_0

H, FFN, HEADS, KV, HD, LAYERS = 64, 128, 4, 2, 16, 2
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 7)


def randw(rows, cols, scale=0.05):
    return (rng.standard_normal((rows, cols)) * scale).astype(np.float32)


def permute_rows(w, n_head):
    """HF rotate-half rows -> GGUF interleaved order (llama.cpp permute)."""
    hd = w.shape[0] // n_head
    return (w.reshape(n_head, 2, hd // 2, w.shape[1])
             .swapaxes(1, 2).reshape(w.shape).copy())


def enc_f32(w):
    return w.astype("<f4").tobytes()


def enc_f16(w):
    return w.astype(np.float16).tobytes()


def enc_bf16(w):
    return (w.view(np.uint32) >> 16).astype(np.uint16).tobytes()


def enc_q8(w):
    return q8_0.quantize(w.reshape(-1))


def enc_q4(w):
    return q4_0.quantize(w.reshape(-1))


def enc_q4_1(w):
    blocks = w.reshape(-1, 32)
    mn = blocks.min(axis=1)
    mx = blocks.max(axis=1)
    d = ((mx - mn) / 15.0).astype(np.float32)
    safe = np.where(d == 0, 1.0, d)
    q = np.clip(np.rint((blocks - mn[:, None]) / safe[:, None]),
                0, 15).astype(np.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    out = np.empty((blocks.shape[0], 20), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = mn.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 4:] = qs
    return out.tobytes()


# ggml types: F32=0 F16=1 Q4_0=2 Q4_1=3 Q8_0=8 BF16=30
tensors = []  # (name, shape[rows,cols]|[n], ggml_type, data_bytes)


def add(name, w, typ, enc):
    tensors.append((name, list(w.shape), typ, enc(w)))


dec = cp.gpt2_byte_decoder()
byte_char = {b: ch for ch, b in dec.items()}
tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
tokens += [byte_char[b] for b in range(256)]
tokens += ["th", "Ġt"]
token_types = [3, 3, 3] + [1] * 256 + [1, 1]
merges = ["t h", "Ġ t"]
VOCAB = len(tokens)

add("token_embd.weight", randw(VOCAB, H), 8, enc_q8)
layer_types = [
    # (q, k, v, o, gate, up, down) as (ggml_type, encoder)
    [(2, enc_q4), (1, enc_f16), (30, enc_bf16), (0, enc_f32),
     (8, enc_q8), (2, enc_q4), (1, enc_f16)],
    [(0, enc_f32), (8, enc_q8), (3, enc_q4_1), (30, enc_bf16),
     (1, enc_f16), (0, enc_f32), (2, enc_q4)],
]
for l in range(LAYERS):
    p = f"blk.{l}."
    (qt, qe), (kt, ke), (vt, ve), (ot, oe), (gt, ge), (ut, ue), (dt, de) \
        = layer_types[l]
    add(p + "attn_norm.weight", 1 + randw(1, H, 0.01)[0], 0, enc_f32)
    add(p + "attn_q.weight", permute_rows(randw(HEADS * HD, H), HEADS), qt, qe)
    add(p + "attn_k.weight", permute_rows(randw(KV * HD, H), KV), kt, ke)
    add(p + "attn_v.weight", randw(KV * HD, H), vt, ve)
    add(p + "attn_output.weight", randw(H, HEADS * HD), ot, oe)
    add(p + "ffn_norm.weight", 1 + randw(1, H, 0.01)[0], 0, enc_f32)
    add(p + "ffn_gate.weight", randw(FFN, H), gt, ge)
    add(p + "ffn_up.weight", randw(FFN, H), ut, ue)
    add(p + "ffn_down.weight", randw(H, FFN), dt, de)
add("output_norm.weight", 1 + randw(1, H, 0.01)[0], 0, enc_f32)
# no output.weight: tied embeddings

# ---- GGUF writing ----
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


kvs = [
    kv_str("general.architecture", "llama"),
    kv_str("general.name", "noema-synthetic-fixture"),
    kv_str("general.license", "apache-2.0"),
    kv_u32("general.alignment", 32),
    kv_u32("llama.block_count", LAYERS),
    kv_u32("llama.context_length", 128),
    kv_u32("llama.embedding_length", H),
    kv_u32("llama.feed_forward_length", FFN),
    kv_u32("llama.attention.head_count", HEADS),
    kv_u32("llama.attention.head_count_kv", KV),
    kv_u32("llama.rope.dimension_count", HD),
    kv_f32("llama.rope.freq_base", 10000.0),
    kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
    kv_u32("llama.vocab_size", VOCAB),
    kv_str("tokenizer.ggml.model", "gpt2"),
    kv_arr_str("tokenizer.ggml.tokens", tokens),
    kv_arr_i32("tokenizer.ggml.token_type", token_types),
    kv_arr_str("tokenizer.ggml.merges", merges),
    kv_u32("tokenizer.ggml.bos_token_id", 1),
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
    dims_gguf = list(reversed(shape))
    out += struct.pack("<I", len(dims_gguf))
    for d in dims_gguf:
        out += struct.pack("<Q", d)
    out += struct.pack("<IQ", typ, off)
out += b"\x00" * (((len(out) + ALIGN - 1) // ALIGN * ALIGN) - len(out))
data_start = len(out)
for (name, shape, typ, data), off in zip(tensors, offsets):
    assert len(out) == data_start + off or len(out) < data_start + off
    out += b"\x00" * (data_start + off - len(out))
    out += data

path = sys.argv[1] if len(sys.argv) > 1 else "tests/fixture.gguf"
with open(path, "wb") as f:
    f.write(out)
print(f"{path}: {len(out):,} bytes, {len(tensors)} tensors, vocab {VOCAB}, "
      f"seed {sys.argv[2] if len(sys.argv) > 2 else 7}")
