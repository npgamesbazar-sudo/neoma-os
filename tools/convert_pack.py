#!/usr/bin/env python3
"""Convert a safetensors model dir to a Noema .noempack (v1.4 Open Mind).

Pack format v1 (all little-endian, deterministic: no timestamps):
  Header, 128 bytes:
    0   char[8]  magic "NOEMPACK"
    8   u32 version=1, u32 header_size=128
    16  u32 arch (1=llama decoder, 2=bert encoder)
    20  u32 n_layers, hidden, ffn, n_heads, kv_heads, head_dim, vocab, max_ctx
    52  f32 rope_theta, f32 norm_eps
    60  u32 tied_embeddings, bos_id, eos_id, im_start_id, im_end_id
    80  u64 tensor_dir_offset, u32 n_tensors, u32 reserved
    96  u64 tokenizer_offset, u64 tokenizer_len
    112 u64 manifest_offset, u64 manifest_len
    ... header is 128 bytes; total file size is the file length itself.
  Tensor directory at tensor_dir_offset: n_tensors * 80-byte entries:
    char name[32] (NUL-padded canonical short name), u32 dims[4],
    u8 ndims, u8 dtype (0=Q8_0, 1=F32, 2=Q4_0), u16 reserved,
    u64 offset, u64 length, u32 crc32 (IEEE, of stored bytes), u32 reserved
  Tokenizer section:
    u32 vocab_size, u32 n_merges, u32 reserved, u32 reserved
    u32 byte_token_id[256]     (BPE: id of each single-byte token; 0 for BERT)
    u32 token_offsets[vocab+1] (into token blob)
    u8  special_bitmap[ceil(vocab/8)]
    token blob: raw bytes of every token (byte-BPE tokens decoded from
      GPT-2 byte-level unicode to raw bytes; special tokens literal UTF-8;
      WordPiece tokens literal UTF-8)
    merges: n_merges * {u32 left_id, u32 right_id, u32 merged_id} in rank
      order (0 for BERT/WordPiece)
  Manifest section: UTF-8 JSON (source, licence, revision, source SHA-256,
    arch, quant scheme). Pack SHA-256 goes in the sidecar <pack>.manifest.json
    (a file cannot contain its own hash).
  Tensor data: 64-byte aligned offsets. 2D matrices quantized row-wise
    (ggml layout: Q8_0 34 B/block, see q8_0.py; Q4_0 18 B/block, see
    q4_0.py; chosen by --quant, default q8_0); 1D norms/biases F32.

Conversion streams tensor-by-tensor via mmap in bounded row chunks; the
full model is never loaded into RAM. Same input -> byte-identical pack.

Usage:
  convert_pack.py <model_dir> <out.noempack> [--catalogue-manifest PATH]
                  [--quant q8_0|q4_0]
"""
import argparse, binascii, hashlib, json, mmap, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q8_0
import q4_0

HEADER_SIZE = 128
DIRENT_SIZE = 80
ALIGN = 64
DTYPE_Q8_0, DTYPE_F32, DTYPE_Q4_0 = 0, 1, 2
QUANTS = {"q8_0": (DTYPE_Q8_0, 34, q8_0.quantize),
          "q4_0": (DTYPE_Q4_0, 18, q4_0.quantize)}
ARCH_LLAMA, ARCH_BERT, ARCH_QWEN2, ARCH_QWEN3 = 1, 2, 3, 4
# v2 header flags (u32 at offset 92, reserved=0 in v1). Packs needing no
# flag and arch<=2 stay format_version=1 (byte-identical to v1.4 packs);
# qwen2/qwen3 arch or any flag -> version=2. Readers accept 1 and 2.
FLAG_ATTN_BIAS, FLAG_QK_NORM, FLAG_POOL_CLS = 1, 2, 4
MAX_CHUNK_ELEMS = 1 << 18


def align(x, a=ALIGN):
    return (x + a - 1) // a * a


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------- safetensors ----------
class SafeTensors:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        (hlen,) = struct.unpack("<Q", self.f.read(8))
        self.header = json.loads(self.f.read(hlen).decode("utf-8"))
        self.data_start = 8 + hlen
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def names(self):
        return [k for k in self.header if k != "__metadata__"]

    def info(self, name):
        return self.header[name]

    def read_rows_f32(self, name, row0, row1):
        """Rows [row0,row1) of a 2D tensor, or whole 1D tensor if row0=0,row1=1
        with shape (n,) treated as one row. Returns float32 ndarray copy."""
        t = self.header[name]
        shape, dtype = t["shape"], t["dtype"]
        cols = shape[-1]
        start = self.data_start + t["data_offsets"][0]
        count = (row1 - row0) * cols
        off = start + row0 * cols * (2 if dtype in ("BF16", "F16") else 4)
        if dtype == "BF16":
            raw = np.frombuffer(self.mm, dtype=np.uint16, count=count,
                                offset=off).astype(np.uint32)
            return (raw << 16).view(np.float32).copy()
        if dtype == "F16":
            return np.frombuffer(self.mm, dtype=np.float16, count=count,
                                 offset=off).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(self.mm, dtype=np.float32, count=count,
                                 offset=off).copy()
        raise ValueError(f"{name}: unsupported dtype {dtype}")


# ---------- canonical tensor mapping ----------
def llama_tensors(cfg, model_type="llama"):
    """[(canonical_name, source_name)] in deterministic order.
    qwen2 adds q/k/v projection biases; qwen3 adds per-head q/k RMSNorm
    weights (shape [head_dim], applied per head before RoPE)."""
    out = [("embed", "model.embed_tokens.weight")]
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        out += [
            (f"L{i:02d}.attn_norm", p + "input_layernorm.weight"),
            (f"L{i:02d}.q", p + "self_attn.q_proj.weight"),
            (f"L{i:02d}.k", p + "self_attn.k_proj.weight"),
            (f"L{i:02d}.v", p + "self_attn.v_proj.weight"),
        ]
        if model_type == "qwen2":
            out += [
                (f"L{i:02d}.q_b", p + "self_attn.q_proj.bias"),
                (f"L{i:02d}.k_b", p + "self_attn.k_proj.bias"),
                (f"L{i:02d}.v_b", p + "self_attn.v_proj.bias"),
            ]
        if model_type == "qwen3":
            out += [
                (f"L{i:02d}.q_norm", p + "self_attn.q_norm.weight"),
                (f"L{i:02d}.k_norm", p + "self_attn.k_norm.weight"),
            ]
        out += [
            (f"L{i:02d}.o", p + "self_attn.o_proj.weight"),
            (f"L{i:02d}.ffn_norm", p + "post_attention_layernorm.weight"),
            (f"L{i:02d}.gate", p + "mlp.gate_proj.weight"),
            (f"L{i:02d}.up", p + "mlp.up_proj.weight"),
            (f"L{i:02d}.down", p + "mlp.down_proj.weight"),
        ]
    out.append(("norm", "model.norm.weight"))
    if not cfg.get("tie_word_embeddings", False):
        out.append(("head", "lm_head.weight"))
    return out


def bert_tensors(cfg):
    out = [
        ("embed.word", "embeddings.word_embeddings.weight"),
        ("embed.pos", "embeddings.position_embeddings.weight"),
        ("embed.type", "embeddings.token_type_embeddings.weight"),
        ("embed.norm_w", "embeddings.LayerNorm.weight"),
        ("embed.norm_b", "embeddings.LayerNorm.bias"),
    ]
    for i in range(cfg["num_hidden_layers"]):
        p = f"encoder.layer.{i}."
        out += [
            (f"L{i:02d}.q", p + "attention.self.query.weight"),
            (f"L{i:02d}.q_b", p + "attention.self.query.bias"),
            (f"L{i:02d}.k", p + "attention.self.key.weight"),
            (f"L{i:02d}.k_b", p + "attention.self.key.bias"),
            (f"L{i:02d}.v", p + "attention.self.value.weight"),
            (f"L{i:02d}.v_b", p + "attention.self.value.bias"),
            (f"L{i:02d}.attn_out", p + "attention.output.dense.weight"),
            (f"L{i:02d}.attn_out_b", p + "attention.output.dense.bias"),
            (f"L{i:02d}.attn_norm_w", p + "attention.output.LayerNorm.weight"),
            (f"L{i:02d}.attn_norm_b", p + "attention.output.LayerNorm.bias"),
            (f"L{i:02d}.ffn_in", p + "intermediate.dense.weight"),
            (f"L{i:02d}.ffn_in_b", p + "intermediate.dense.bias"),
            (f"L{i:02d}.ffn_out", p + "output.dense.weight"),
            (f"L{i:02d}.ffn_out_b", p + "output.dense.bias"),
            (f"L{i:02d}.ffn_norm_w", p + "output.LayerNorm.weight"),
            (f"L{i:02d}.ffn_norm_b", p + "output.LayerNorm.bias"),
        ]
    # pooler.dense deliberately dropped: sentence-transformers pipeline is
    # mean-pool + L2-normalize; pooler is unused (see README).
    return out


# ---------- tokenizers ----------
def gpt2_byte_decoder():
    """unicode char -> raw byte, GPT-2 byte-level mapping inverse."""
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_bpe_tokenizer(model_dir, vocab_size):
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        tj = json.load(f)
    vocab = tj["model"]["vocab"]
    merges_raw = tj["model"]["merges"]
    special_ids = {t["id"] for t in tj.get("added_tokens", []) if t.get("special")}
    assert len(vocab) == vocab_size, (len(vocab), vocab_size)
    inv = [None] * vocab_size
    for tok, i in vocab.items():
        inv[i] = tok
    assert all(t is not None for t in inv), "vocab ids not contiguous"
    dec = gpt2_byte_decoder()
    token_bytes, byte_token_id = [], [0xFFFFFFFF] * 256
    for i, tok in enumerate(inv):
        if i in special_ids:
            token_bytes.append(tok.encode("utf-8"))
        else:
            token_bytes.append(bytes(dec[ch] for ch in tok))
    for i, tb in enumerate(token_bytes):
        if len(tb) == 1 and i not in special_ids:
            byte_token_id[tb[0]] = i
    # SmolLM2 vocab has no single-byte token for 21 bytes (control bytes
    # 4,6,19,20,22,29 and bytes that never/rarely occur in valid UTF-8:
    # 192,193,241,242,245-255). Sentinel 0xFFFFFFFF marks them; the runtime
    # substitutes U+FFFD for such bytes before BPE. All bytes occurring in
    # ordinary UTF-8 text (ASCII printable, continuation 128-191, leads
    # 194-240,243,244) are present.
    missing = [b for b in range(256) if byte_token_id[b] == 0xFFFFFFFF]
    if missing:
        print(f"  note: no single-byte token for bytes {missing} "
              f"(runtime substitutes U+FFFD)")
    merges = []
    for line in merges_raw:
        # tokenizer.json merges may be "A B" strings or [A, B] pairs
        a, b = line.split(" ") if isinstance(line, str) else line
        merged = vocab.get(a + b)
        assert merged is not None, f"merge result not in vocab: {a!r}+{b!r}"
        merges.append((vocab[a], vocab[b], merged))
    return token_bytes, special_ids, byte_token_id, merges


def build_wordpiece_tokenizer(model_dir, vocab_size):
    with open(os.path.join(model_dir, "vocab.txt"), encoding="utf-8") as f:
        toks = [line.rstrip("\n") for line in f]
    assert len(toks) == vocab_size, (len(toks), vocab_size)
    special_ids = {i for i, t in enumerate(toks)
                   if t.startswith("[") and t.endswith("]")}
    return [t.encode("utf-8") for t in toks], special_ids, [0] * 256, []


def tokenizer_section(token_bytes, special_ids, byte_token_id, merges):
    vocab = len(token_bytes)
    offsets, blob = [], bytearray()
    for tb in token_bytes:
        offsets.append(len(blob))
        blob += tb
    offsets.append(len(blob))
    bitmap = bytearray((vocab + 7) // 8)
    for i in special_ids:
        bitmap[i // 8] |= 1 << (i % 8)
    out = bytearray()
    out += struct.pack("<4I", vocab, len(merges), 0, 0)
    out += struct.pack("<256I", *byte_token_id)
    out += struct.pack(f"<{vocab + 1}I", *offsets)
    out += bitmap
    out += blob
    for left, right, merged in merges:
        out += struct.pack("<3I", left, right, merged)
    return bytes(out)


# ---------- conversion ----------
def convert(model_dir, out_path, catalogue_manifest=None, quant="q8_0"):
    qdtype, qblock_bytes, qquantize = QUANTS[quant]
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model_type = cfg.get("model_type")
    st = SafeTensors(os.path.join(model_dir, "model.safetensors"))

    flags = 0
    pooling = None
    if model_type in ("llama", "qwen2", "qwen3"):
        arch = {"llama": ARCH_LLAMA, "qwen2": ARCH_QWEN2,
                "qwen3": ARCH_QWEN3}[model_type]
        if model_type == "qwen2":
            flags |= FLAG_ATTN_BIAS
        if model_type == "qwen3":
            flags |= FLAG_QK_NORM
        mapping = llama_tensors(cfg, model_type)
        hidden, ffn = cfg["hidden_size"], cfg["intermediate_size"]
        heads, kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        head_dim = cfg.get("head_dim", hidden // heads)
        vocab, max_ctx = cfg["vocab_size"], cfg["max_position_embeddings"]
        rope_theta = float(cfg.get("rope_theta", 10000.0))
        eps = float(cfg["rms_norm_eps"])
        tied = 1 if cfg.get("tie_word_embeddings") else 0
        bos, eos = cfg.get("bos_token_id", 0), cfg.get("eos_token_id", 0)
        if isinstance(eos, list):
            eos = eos[0]
        # ChatML special ids: tokenizer.json added_tokens, else vocab.json
        im_start = im_end = 0
        tj_path = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tj_path):
            with open(tj_path, encoding="utf-8") as f:
                for t in json.load(f).get("added_tokens", []):
                    if t.get("content") == "<|im_start|>":
                        im_start = t["id"]
                    if t.get("content") == "<|im_end|>":
                        im_end = t["id"]
        vj_path = os.path.join(model_dir, "vocab.json")
        if (not im_start or not im_end) and os.path.exists(vj_path):
            with open(vj_path, encoding="utf-8") as f:
                vj = json.load(f)
            im_start = im_start or vj.get("<|im_start|>", 0)
            im_end = im_end or vj.get("<|im_end|>", 0)
        tok = build_bpe_tokenizer(model_dir, vocab)
    elif model_type == "bert":
        arch = ARCH_BERT
        mapping = bert_tensors(cfg)
        hidden, ffn = cfg["hidden_size"], cfg["intermediate_size"]
        heads = kv_heads = cfg["num_attention_heads"]
        head_dim = hidden // heads
        vocab, max_ctx = cfg["vocab_size"], cfg["max_position_embeddings"]
        rope_theta, eps = 0.0, float(cfg.get("layer_norm_eps", 1e-12))
        tied, bos, eos, im_start, im_end = 0, 101, 102, 0, 0  # [CLS]/[SEP]
        # sentence-transformers pooling mode: MiniLM mean, bge CLS
        pooling = "mean"
        pool_cfg = os.path.join(model_dir, "1_Pooling", "config.json")
        if os.path.exists(pool_cfg):
            with open(pool_cfg, encoding="utf-8") as f:
                pc = json.load(f)
            if pc.get("pooling_mode_cls_token"):
                pooling = "cls"
                flags |= FLAG_POOL_CLS
            elif pc.get("pooling_mode_mean_tokens"):
                pooling = "mean"
        tok = build_wordpiece_tokenizer(model_dir, vocab)
    else:
        raise ValueError(f"unsupported model_type {model_type!r}")

    for canon, src in mapping:
        assert len(canon) < 32, canon
        assert src in st.header, f"missing source tensor {src}"

    # plan tensor storage
    plan = []  # (canon, src, shape, dtype, stored_len)
    for canon, src in mapping:
        shape = st.info(src)["shape"]
        elems = 1
        for d in shape:
            elems *= d
        if len(shape) == 2:
            assert shape[1] % 32 == 0, f"{src} cols {shape[1]} not multiple of 32"
            plan.append((canon, src, shape, qdtype,
                         elems // 32 * qblock_bytes))
        else:
            plan.append((canon, src, shape, DTYPE_F32, elems * 4))

    tok_bytes = tokenizer_section(*tok)

    cat = {}
    if catalogue_manifest and os.path.exists(catalogue_manifest):
        with open(catalogue_manifest, encoding="utf-8") as f:
            cat = json.load(f)
    source_sha = sha256_file(os.path.join(model_dir, "model.safetensors"))
    if cat.get("sha256", {}).get("model.safetensors") not in (None, source_sha):
        raise ValueError("source safetensors SHA-256 does not match catalogue")
    format_version = 2 if (flags or arch > 2) else 1
    manifest = {
        "format": "noempack", "format_version": format_version,
        "flags": flags, "pooling": pooling,
        "name": cat.get("name", os.path.basename(os.path.abspath(model_dir))),
        "task": cat.get("task"), "arch": model_type,
        "licence": cat.get("licence"), "source": cat.get("source"),
        "revision": cat.get("revision"),
        "source_safetensors_sha256": source_sha,
        "quant": quant,
        "quantization": f"{quant.upper()} (ggml layout, 32-weight blocks) "
                        "for 2D matrices; F32 norms/biases; converted by "
                        "tools/convert_pack.py (modified work, Apache-2.0 "
                        "NOTICE applies)",
        "config": {k: cfg[k] for k in sorted(cfg)
                   if isinstance(cfg[k], (int, float, str, bool))},
        "n_tensors": len(plan), "vocab_size": vocab,
        "tokenizer": "wordpiece" if arch == ARCH_BERT else "byte-bpe",
        "n_merges": len(tok[3]),
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True,
                                separators=(",", ":")).encode("utf-8")

    dir_offset = HEADER_SIZE
    tok_offset = align(dir_offset + len(plan) * DIRENT_SIZE)
    manifest_offset = align(tok_offset + len(tok_bytes))
    data_offset = align(manifest_offset + len(manifest_bytes))
    offsets, cur = [], data_offset
    for _, _, _, _, stored_len in plan:
        offsets.append(cur)
        cur = align(cur + stored_len)
    total_size = offsets[-1] + plan[-1][4]

    crcs = []
    with open(out_path, "wb") as out:
        out.truncate(total_size)  # zero-filled; gaps stay zero (deterministic)
        out.seek(tok_offset)
        out.write(tok_bytes)
        out.seek(manifest_offset)
        out.write(manifest_bytes)
        for (canon, src, shape, dtype, stored_len), off in zip(plan, offsets):
            out.seek(off)
            crc = 0
            written = 0
            rows, cols = (shape if len(shape) == 2 else (1, shape[0]))
            chunk_rows = max(1, MAX_CHUNK_ELEMS // cols)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                x = st.read_rows_f32(src, r0, r1)
                data = qquantize(x) if dtype == qdtype \
                    else x.astype("<f4").tobytes()
                out.write(data)
                crc = binascii.crc32(data, crc)
                written += len(data)
            assert written == stored_len, (canon, written, stored_len)
            crcs.append(crc & 0xFFFFFFFF)
        # directory
        out.seek(dir_offset)
        for (canon, src, shape, dtype, stored_len), off, crc in \
                zip(plan, offsets, crcs):
            dims = (shape + [0, 0, 0, 0])[:4]
            entry = struct.pack("<32s4IBBHQQIII",
                                canon.encode("ascii"), *dims,
                                len(shape), dtype, 0, off, stored_len, crc, 0, 0)
            assert len(entry) == DIRENT_SIZE, len(entry)
            out.write(entry)
        # header
        header = struct.pack(
            "<8s2I I 8I 2f 5I Q2I 4Q",
            b"NOEMPACK", format_version, HEADER_SIZE,
            arch,
            cfg["num_hidden_layers"], hidden, ffn, heads, kv_heads,
            head_dim, vocab, max_ctx,
            rope_theta, eps,
            tied, bos, eos, im_start, im_end,
            dir_offset, len(plan), flags,
            tok_offset, len(tok_bytes), manifest_offset, len(manifest_bytes))
        assert len(header) <= HEADER_SIZE, len(header)
        out.seek(0)
        out.write(header + b"\x00" * (HEADER_SIZE - len(header)))

    pack_sha = sha256_file(out_path)
    sidecar = dict(manifest)
    sidecar["pack_file"] = os.path.basename(out_path)
    sidecar["pack_bytes"] = total_size
    sidecar["pack_sha256"] = pack_sha
    with open(out_path + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{out_path}: {total_size:,} bytes, {len(plan)} tensors, "
          f"tokenizer {len(tok_bytes):,} B ({len(tok[3])} merges), "
          f"manifest {len(manifest_bytes)} B")
    print(f"  pack sha256 {pack_sha}")
    print(f"  source sha256 {source_sha} (catalogue match: "
          f"{cat.get('sha256', {}).get('model.safetensors') == source_sha})")
    return total_size, pack_sha


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--catalogue-manifest")
    ap.add_argument("--quant", choices=sorted(QUANTS), default="q8_0")
    a = ap.parse_args(argv[1:])
    convert(a.model_dir, a.out, a.catalogue_manifest, a.quant)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
