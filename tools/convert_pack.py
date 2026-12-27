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
import argparse, binascii, hashlib, json, math, mmap, os, struct, sys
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

# Input-hardening limits (fuzz/CONVERTER_FUZZ.md): converter inputs are
# untrusted. Config caps mirror tools/validate_pack.py MAX so a pack
# the converter emits is a pack the loader accepts; file-size caps are
# generous vs real models (tokenizer.json ~11 MB for Qwen vocab).
MAX_LAYERS, MAX_HIDDEN, MAX_FFN = 128, 16384, 65536
MAX_HEADS, MAX_HEAD_DIM, MAX_VOCAB, MAX_CTX = 256, 512, 1048576, 131072
MAX_TENSORS, MAX_MERGES, MAX_TOKEN_LEN = 8192, 1048576, 1024
MAX_CONFIG_BYTES = 4 << 20
MAX_TOKENIZER_BYTES = 128 << 20
MAX_VOCAB_TXT_BYTES = 16 << 20
MAX_ST_HEADER_BYTES = 64 << 20


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def req_int(cfg, key, lo, hi, default=None):
    v = cfg.get(key, default)
    if not _is_int(v) or not lo <= v <= hi:
        raise ValueError(f"config {key}={v!r}: want int in [{lo},{hi}]")
    return v


def req_float(cfg, key, lo, hi, default=None, lo_exclusive=True):
    v = cfg.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) \
            or not math.isfinite(v) \
            or not (lo < v <= hi if lo_exclusive else lo <= v <= hi):
        raise ValueError(f"config {key}={v!r}: want finite in ({lo},{hi}]")
    return float(v)


def _no_dup_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def load_json_bytes(raw, what):
    try:
        return json.loads(raw.decode("utf-8"),
                          object_pairs_hook=_no_dup_keys)
    except ValueError:
        raise
    except (UnicodeDecodeError, RecursionError) as e:
        raise ValueError(f"{what}: invalid JSON ({e})") from e


def file_size(path, what):
    try:
        return os.path.getsize(path)
    except OSError as e:
        raise ValueError(f"{what}: cannot read {path} ({e.strerror})") from e


def load_json_file(path, max_bytes, what):
    size = file_size(path, what)
    if size > max_bytes:
        raise ValueError(f"{what}: {size} bytes over {max_bytes} cap")
    with open(path, "rb") as f:
        return load_json_bytes(f.read(), what)


def validate_decoder_config(cfg, bert=False):
    """Config range checks mirroring validate_pack.py; returns dict."""
    layers = req_int(cfg, "num_hidden_layers", 1, 64 if bert else MAX_LAYERS)
    hidden = req_int(cfg, "hidden_size", 32, MAX_HIDDEN)
    ffn = req_int(cfg, "intermediate_size", 32, MAX_FFN)
    heads = req_int(cfg, "num_attention_heads", 1, MAX_HEADS)
    vocab = req_int(cfg, "vocab_size", 1, MAX_VOCAB)
    ctx = req_int(cfg, "max_position_embeddings", 1,
                  8192 if bert else MAX_CTX)
    if hidden % 32 or ffn % 32:
        raise ValueError("hidden_size/intermediate_size must be %32==0")
    if bert:
        if hidden % heads:
            raise ValueError("bert hidden_size % num_attention_heads != 0")
        head_dim = hidden // heads
        if not 2 <= head_dim <= MAX_HEAD_DIM:
            raise ValueError(f"bert head_dim {head_dim} out of range")
        kv_heads = heads
        if vocab <= 102:
            raise ValueError("bert vocab_size must exceed [SEP] id 102")
    else:
        kv_heads = req_int(cfg, "num_key_value_heads", 1, heads)
        if heads % kv_heads:
            raise ValueError("num_attention_heads % num_key_value_heads")
        if "head_dim" in cfg:
            head_dim = req_int(cfg, "head_dim", 2, MAX_HEAD_DIM)
        else:
            if hidden % heads:
                raise ValueError("hidden_size % num_attention_heads != 0")
            head_dim = hidden // heads
            if not 2 <= head_dim <= MAX_HEAD_DIM:
                raise ValueError(f"head_dim {head_dim} out of range")
        if head_dim % 2 or heads * head_dim > 32768 \
                or (heads * head_dim) % 32 or kv_heads * head_dim > 32768:
            raise ValueError("attention dims out of range")
    return dict(layers=layers, hidden=hidden, ffn=ffn, heads=heads,
                kv_heads=kv_heads, head_dim=head_dim, vocab=vocab,
                ctx=ctx)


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
ST_ELEM_SIZE = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8,
                "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


class SafeTensors:
    """Hardened safetensors reader: header size-capped, duplicate keys
    rejected, every tensor span exact (shape*dtype bytes), inside the
    file, and non-overlapping — dtype/offset lies cannot smuggle
    neighbouring bytes into a pack."""
    def __init__(self, path):
        self.path = path
        size = file_size(path, "model.safetensors")
        if size < 8:
            raise ValueError("safetensors: file too small")
        self.f = open(path, "rb")
        (hlen,) = struct.unpack("<Q", self.f.read(8))
        if hlen > MAX_ST_HEADER_BYTES or hlen > size - 8:
            raise ValueError(f"safetensors: header length {hlen} "
                             f"out of bounds (file {size} bytes)")
        header = load_json_bytes(self.f.read(hlen), "safetensors header")
        if not isinstance(header, dict):
            raise ValueError("safetensors: header is not a JSON object")
        self.header = header
        self.data_start = 8 + hlen
        data_len = size - self.data_start
        names = [k for k in header if k != "__metadata__"]
        if len(names) > MAX_TENSORS:
            raise ValueError(f"safetensors: {len(names)} tensors over cap")
        meta = header.get("__metadata__")
        if meta is not None and not (isinstance(meta, dict) and all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in meta.items())):
            raise ValueError("safetensors: __metadata__ must be str->str")
        spans = []
        for name in names:
            e = header[name]
            if not isinstance(e, dict) or set(e) != \
                    {"dtype", "shape", "data_offsets"}:
                raise ValueError(f"safetensors {name}: bad entry keys")
            dtype, shape, offs = e["dtype"], e["shape"], e["data_offsets"]
            if dtype not in ST_ELEM_SIZE:
                raise ValueError(f"safetensors {name}: dtype {dtype!r}")
            if not isinstance(shape, list) or len(shape) > 4 or any(
                    not _is_int(d) or d < 0 for d in shape):
                raise ValueError(f"safetensors {name}: shape {shape!r}")
            elems = 1
            for d in shape:
                elems *= d
                if elems > data_len:      # early overflow/alloc guard
                    raise ValueError(f"safetensors {name}: shape {shape} "
                                     "larger than file data")
            if not isinstance(offs, list) or len(offs) != 2 or any(
                    not _is_int(o) for o in offs):
                raise ValueError(f"safetensors {name}: data_offsets")
            start, end = offs
            if not 0 <= start <= end <= data_len:
                raise ValueError(f"safetensors {name}: span [{start},{end})"
                                 f" outside data ({data_len} bytes)")
            if end - start != elems * ST_ELEM_SIZE[dtype]:
                raise ValueError(
                    f"safetensors {name}: span {end - start} bytes != "
                    f"shape {shape} x {dtype} "
                    f"({elems * ST_ELEM_SIZE[dtype]} bytes)")
            if end > start:
                spans.append((start, end, name))
        spans.sort()
        for (s0, e0, n0), (s1, e1, n1) in zip(spans, spans[1:]):
            if s1 < e0:
                raise ValueError(f"safetensors: tensors {n0} and {n1} "
                                 "overlap")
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
        if dtype not in ("BF16", "F16", "F32"):
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        cols = shape[-1]
        rows = shape[0] if len(shape) == 2 else 1
        if not 0 <= row0 <= row1 <= rows or cols < 1:
            raise ValueError(f"{name}: row range [{row0},{row1}) of "
                             f"shape {shape}")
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
        return np.frombuffer(self.mm, dtype=np.float32, count=count,
                             offset=off).copy()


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
    tj = load_json_file(os.path.join(model_dir, "tokenizer.json"),
                        MAX_TOKENIZER_BYTES, "tokenizer.json")
    if not isinstance(tj, dict) or not isinstance(tj.get("model"), dict):
        raise ValueError("tokenizer.json: missing model object")
    vocab = tj["model"].get("vocab")
    merges_raw = tj["model"].get("merges")
    if not isinstance(vocab, dict) or not isinstance(merges_raw, list):
        raise ValueError("tokenizer.json: vocab/merges wrong type")
    if len(merges_raw) > MAX_MERGES:
        raise ValueError(f"tokenizer.json: {len(merges_raw)} merges over cap")
    added = tj.get("added_tokens", [])
    if not isinstance(added, list):
        raise ValueError("tokenizer.json: added_tokens not a list")
    special_ids = set()
    for t in added:
        if not isinstance(t, dict) or not _is_int(t.get("id")) \
                or not isinstance(t.get("content"), str):
            raise ValueError("tokenizer.json: bad added_token entry")
        if t.get("special"):
            if not 0 <= t["id"] < vocab_size:
                raise ValueError(f"added_token id {t['id']} out of range")
            special_ids.add(t["id"])
    if len(vocab) != vocab_size:
        raise ValueError(f"tokenizer vocab {len(vocab)} != config "
                         f"vocab_size {vocab_size}")
    inv = [None] * vocab_size
    for tok, i in vocab.items():
        if not isinstance(tok, str) or not _is_int(i) \
                or not 0 <= i < vocab_size or inv[i] is not None:
            raise ValueError(f"tokenizer vocab entry {tok!r}: {i!r} "
                             "not a permutation of ids")
        inv[i] = tok
    if any(t is None for t in inv):
        raise ValueError("vocab ids not contiguous")
    dec = gpt2_byte_decoder()
    token_bytes, byte_token_id = [], [0xFFFFFFFF] * 256
    for i, tok in enumerate(inv):
        if i in special_ids:
            tb = tok.encode("utf-8")
        else:
            try:
                tb = bytes(dec[ch] for ch in tok)
            except KeyError as e:
                raise ValueError(f"token {i} {tok!r}: char {e} not in "
                                 "GPT-2 byte alphabet") from e
        if len(tb) > MAX_TOKEN_LEN:
            raise ValueError(f"token {i} is {len(tb)} bytes over cap")
        token_bytes.append(tb)
    for i, tb in enumerate(token_bytes):
        if len(tb) == 1 and i not in special_ids:
            byte_token_id[tb[0]] = i
    # SmolLM2 vocab has no single-byte token for 21 bytes (control bytes
    # and bytes that never/rarely occur in valid UTF-8). Sentinel
    # 0xFFFFFFFF marks them; runtime substitutes U+FFFD, so its three
    # bytes must exist (validate_pack enforces the same).
    missing = [b for b in range(256) if byte_token_id[b] == 0xFFFFFFFF]
    if any(byte_token_id[b] == 0xFFFFFFFF for b in (0xEF, 0xBF, 0xBD)):
        raise ValueError("tokenizer lacks U+FFFD byte tokens")
    if missing:
        print(f"  note: no single-byte token for bytes {missing} "
              f"(runtime substitutes U+FFFD)")
    merges = []
    for line in merges_raw:
        # tokenizer.json merges may be "A B" strings or [A, B] pairs
        if isinstance(line, str):
            parts = line.split(" ")
            if len(parts) != 2:
                raise ValueError(f"bad merge line {line!r}")
            a, b = parts
        elif isinstance(line, list) and len(line) == 2 and all(
                isinstance(x, str) for x in line):
            a, b = line
        else:
            raise ValueError(f"bad merge entry {line!r}")
        if a not in vocab or b not in vocab or (a + b) not in vocab:
            raise ValueError(f"merge {a!r}+{b!r} references unknown token")
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    return token_bytes, special_ids, byte_token_id, merges


def build_wordpiece_tokenizer(model_dir, vocab_size):
    path = os.path.join(model_dir, "vocab.txt")
    if file_size(path, "vocab.txt") > MAX_VOCAB_TXT_BYTES:
        raise ValueError("vocab.txt over size cap")
    try:
        with open(path, encoding="utf-8") as f:
            toks = [line.rstrip("\n") for line in f]
    except UnicodeDecodeError as e:
        raise ValueError(f"vocab.txt: invalid UTF-8 ({e})") from e
    if len(toks) != vocab_size:
        raise ValueError(f"vocab.txt {len(toks)} tokens != config "
                         f"vocab_size {vocab_size}")
    if len(set(toks)) != len(toks):
        raise ValueError("vocab.txt: duplicate tokens")
    if not {"[CLS]", "[SEP]", "[UNK]"} <= set(toks):
        raise ValueError("vocab.txt lacks [CLS]/[SEP]/[UNK]")
    for t in toks:
        if not t or len(t.encode("utf-8")) > MAX_TOKEN_LEN:
            raise ValueError(f"vocab.txt: bad token {t[:40]!r}")
    special_ids = {i for i, t in enumerate(toks)
                   if t.startswith("[") and t.endswith("]")}
    return [t.encode("utf-8") for t in toks], special_ids, [0] * 256, []


def tokenizer_section(token_bytes, special_ids, byte_token_id, merges):
    vocab = len(token_bytes)
    if vocab > MAX_VOCAB or len(merges) > MAX_MERGES:
        raise ValueError("tokenizer vocab/merges over cap")
    if any(not _is_int(i) or not 0 <= i < vocab for i in special_ids):
        raise ValueError("special token id out of range")
    if any(x != 0xFFFFFFFF and not 0 <= x < vocab
           for x in byte_token_id):
        raise ValueError("byte_token_id out of range")
    if any(not 0 <= x < vocab for m in merges for x in m):
        raise ValueError("merge id out of range")
    offsets, blob = [], bytearray()
    for tb in token_bytes:
        if len(tb) > MAX_TOKEN_LEN:
            raise ValueError("token over length cap")
        offsets.append(len(blob))
        blob += tb
    offsets.append(len(blob))
    if len(blob) > 0xFFFFFFFF:
        raise ValueError("token blob over u32 offset range")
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
def expected_shapes(arch, v, flags, tied):
    """Canonical tensor -> exact shape (None = min-rows 2D, bert pos/type).
    Mirrors validate_pack.py per-arch shape checks."""
    H, F, V = v["hidden"], v["ffn"], v["vocab"]
    exp = {}
    if arch == ARCH_BERT:
        exp = {"embed.word": (V, H), "embed.pos": (None, H),
               "embed.type": (None, H), "embed.norm_w": (H,),
               "embed.norm_b": (H,)}
        for i in range(v["layers"]):
            p = f"L{i:02d}."
            for nm in ("q", "k", "v", "attn_out"):
                exp[p + nm] = (H, H)
                exp[p + nm + "_b"] = (H,)
            exp[p + "attn_norm_w"] = exp[p + "attn_norm_b"] = (H,)
            exp[p + "ffn_in"] = (F, H)
            exp[p + "ffn_in_b"] = (F,)
            exp[p + "ffn_out"] = (H, F)
            exp[p + "ffn_out_b"] = (H,)
            exp[p + "ffn_norm_w"] = exp[p + "ffn_norm_b"] = (H,)
        return exp
    q_dim, kv_dim = v["heads"] * v["head_dim"], v["kv_heads"] * v["head_dim"]
    exp = {"embed": (V, H), "norm": (H,)}
    if not tied:
        exp["head"] = (V, H)
    for i in range(v["layers"]):
        p = f"L{i:02d}."
        exp[p + "attn_norm"] = exp[p + "ffn_norm"] = (H,)
        exp[p + "q"] = (q_dim, H)
        exp[p + "k"] = exp[p + "v"] = (kv_dim, H)
        exp[p + "o"] = (H, q_dim)
        exp[p + "gate"] = exp[p + "up"] = (F, H)
        exp[p + "down"] = (H, F)
        if flags & FLAG_ATTN_BIAS:
            exp[p + "q_b"] = (q_dim,)
            exp[p + "k_b"] = exp[p + "v_b"] = (kv_dim,)
        if flags & FLAG_QK_NORM:
            exp[p + "q_norm"] = exp[p + "k_norm"] = (v["head_dim"],)
    return exp


def convert(model_dir, out_path, catalogue_manifest=None, quant="q8_0"):
    """Convert, self-validate the emitted pack, and never leave a
    partial/stale pack behind on failure."""
    try:
        result = _convert(model_dir, out_path, catalogue_manifest, quant)
        import validate_pack as vp
        try:
            vp.validate(out_path)
        except vp.Bad as e:
            raise ValueError(f"converter emitted invalid pack: {e}") from e
        return result
    except BaseException:
        for p in (out_path, out_path + ".manifest.json"):
            try:
                os.unlink(p)
            except OSError:
                pass
        raise


def _convert(model_dir, out_path, catalogue_manifest=None, quant="q8_0"):
    if quant not in QUANTS:
        raise ValueError(f"quant {quant!r}")
    qdtype, qblock_bytes, qquantize = QUANTS[quant]
    cfg = load_json_file(os.path.join(model_dir, "config.json"),
                         MAX_CONFIG_BYTES, "config.json")
    if not isinstance(cfg, dict):
        raise ValueError("config.json: not a JSON object")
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
        v = validate_decoder_config(cfg)
        hidden, ffn = v["hidden"], v["ffn"]
        heads, kv_heads, head_dim = v["heads"], v["kv_heads"], v["head_dim"]
        vocab, max_ctx = v["vocab"], v["ctx"]
        rope_theta = req_float(cfg, "rope_theta", 0, 1e9, default=10000.0)
        eps = req_float(cfg, "rms_norm_eps", 0, 1)
        tied_raw = cfg.get("tie_word_embeddings", False)
        if not isinstance(tied_raw, bool) and tied_raw not in (0, 1):
            raise ValueError(f"tie_word_embeddings={tied_raw!r}")
        tied = 1 if tied_raw else 0
        mapping = llama_tensors({**cfg, "num_hidden_layers": v["layers"],
                                 "tie_word_embeddings": bool(tied)},
                                model_type)
        bos = req_int(cfg, "bos_token_id", 0, vocab - 1, default=0)
        eos_raw = cfg.get("eos_token_id", 0)
        if isinstance(eos_raw, list):
            if not eos_raw:
                raise ValueError("eos_token_id: empty list")
            eos_raw = eos_raw[0]
        eos = req_int({"eos_token_id": eos_raw}, "eos_token_id",
                      0, vocab - 1)
        # ChatML special ids: tokenizer.json added_tokens, else vocab.json
        im_start = im_end = 0
        tj_path = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tj_path):
            tj = load_json_file(tj_path, MAX_TOKENIZER_BYTES,
                                "tokenizer.json")
            added = tj.get("added_tokens", []) if isinstance(tj, dict) \
                else None
            if not isinstance(added, list):
                raise ValueError("tokenizer.json: added_tokens not a list")
            for t in added:
                if not isinstance(t, dict) or not _is_int(t.get("id")) \
                        or not 0 <= t["id"] < vocab:
                    raise ValueError("tokenizer.json: bad added_token id")
                if t.get("content") == "<|im_start|>":
                    im_start = t["id"]
                if t.get("content") == "<|im_end|>":
                    im_end = t["id"]
        vj_path = os.path.join(model_dir, "vocab.json")
        if (not im_start or not im_end) and os.path.exists(vj_path):
            vj = load_json_file(vj_path, MAX_TOKENIZER_BYTES, "vocab.json")
            if not isinstance(vj, dict):
                raise ValueError("vocab.json: not a JSON object")
            for key, cur in (("<|im_start|>", "im_start"),
                             ("<|im_end|>", "im_end")):
                val = vj.get(key, 0)
                if not _is_int(val) or not 0 <= val < vocab:
                    raise ValueError(f"vocab.json {key}={val!r}")
                if cur == "im_start":
                    im_start = im_start or val
                else:
                    im_end = im_end or val
        tok = build_bpe_tokenizer(model_dir, vocab)
    elif model_type == "bert":
        arch = ARCH_BERT
        v = validate_decoder_config(cfg, bert=True)
        hidden, ffn = v["hidden"], v["ffn"]
        heads = kv_heads = v["heads"]
        head_dim = v["head_dim"]
        vocab, max_ctx = v["vocab"], v["ctx"]
        rope_theta = 0.0
        eps = req_float(cfg, "layer_norm_eps", 0, 1, default=1e-12)
        tied, bos, eos, im_start, im_end = 0, 101, 102, 0, 0  # [CLS]/[SEP]
        mapping = bert_tensors({**cfg, "num_hidden_layers": v["layers"]})
        # sentence-transformers pooling mode: MiniLM mean, bge CLS
        pooling = "mean"
        pool_cfg = os.path.join(model_dir, "1_Pooling", "config.json")
        if os.path.exists(pool_cfg):
            pc = load_json_file(pool_cfg, MAX_CONFIG_BYTES,
                                "1_Pooling/config.json")
            if not isinstance(pc, dict):
                raise ValueError("1_Pooling/config.json: not an object")
            if pc.get("pooling_mode_cls_token"):
                pooling = "cls"
                flags |= FLAG_POOL_CLS
            elif pc.get("pooling_mode_mean_tokens"):
                pooling = "mean"
        tok = build_wordpiece_tokenizer(model_dir, vocab)
    else:
        raise ValueError(f"unsupported model_type {model_type!r}")

    exp = expected_shapes(arch, v, flags, tied)
    for canon, src in mapping:
        if len(canon) >= 32:
            raise ValueError(f"canonical name too long: {canon}")
        if src not in st.header:
            raise ValueError(f"missing source tensor {src}")
        if canon not in exp:
            raise ValueError(f"internal: no expected shape for {canon}")

    # plan tensor storage (exact shapes vs config; source dtype float)
    plan = []  # (canon, src, shape, dtype, stored_len)
    for canon, src in mapping:
        info = st.info(src)
        shape, src_dtype = info["shape"], info["dtype"]
        if src_dtype not in ("F32", "F16", "BF16"):
            raise ValueError(f"{src}: dtype {src_dtype} unsupported "
                             "(want F32/F16/BF16)")
        want = exp[canon]
        if want[0] is None:            # bert embed.pos / embed.type
            min_rows = max_ctx if canon == "embed.pos" else 2
            if len(shape) != 2 or shape[0] < min_rows or shape[1] != want[1]:
                raise ValueError(f"{src}: shape {shape}, want "
                                 f"[>={min_rows},{want[1]}]")
        elif tuple(shape) != want:
            raise ValueError(f"{src}: shape {shape}, want {list(want)} "
                             "from config")
        elems = 1
        for d in shape:
            elems *= d
        if len(shape) == 2:
            if shape[1] % 32:
                raise ValueError(f"{src} cols {shape[1]} not multiple of 32")
            plan.append((canon, src, shape, qdtype,
                         elems // 32 * qblock_bytes))
        else:
            plan.append((canon, src, shape, DTYPE_F32, elems * 4))

    tok_bytes = tokenizer_section(*tok)

    cat = {}
    if catalogue_manifest and os.path.exists(catalogue_manifest):
        cat = load_json_file(catalogue_manifest, MAX_CONFIG_BYTES,
                             "catalogue manifest")
        if not isinstance(cat, dict):
            raise ValueError("catalogue manifest: not a JSON object")
        for k in ("name", "task", "licence", "source", "revision"):
            if cat.get(k) is not None and not isinstance(cat[k], str):
                raise ValueError(f"catalogue manifest {k} not a string")
    source_path = os.path.join(model_dir, "model.safetensors")
    source_sha = sha256_file(source_path)
    cat_sha = cat.get("sha256", {})
    if not isinstance(cat_sha, dict):
        raise ValueError("catalogue manifest sha256 not an object")
    if cat_sha.get("model.safetensors") not in (None, source_sha):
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
                   if isinstance(cfg[k], (int, str, bool))
                   or (isinstance(cfg[k], float)
                       and math.isfinite(cfg[k]))},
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
    # Stored bytes are bounded by source spans (exact-shape + span
    # checks); this is a belt-and-braces cap against huge sparse packs.
    if total_size > 4 * (os.path.getsize(source_path) + len(tok_bytes)
                         + len(manifest_bytes) + (1 << 20)):
        raise ValueError(f"pack size {total_size} implausible vs source")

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
            if written != stored_len:
                raise ValueError(f"{canon}: wrote {written} of "
                                 f"{stored_len} bytes")
            crcs.append(crc & 0xFFFFFFFF)
        # directory
        out.seek(dir_offset)
        for (canon, src, shape, dtype, stored_len), off, crc in \
                zip(plan, offsets, crcs):
            dims = (shape + [0, 0, 0, 0])[:4]
            entry = struct.pack("<32s4IBBHQQIII",
                                canon.encode("ascii"), *dims,
                                len(shape), dtype, 0, off, stored_len, crc, 0, 0)
            out.write(entry)
        # header
        header = struct.pack(
            "<8s2I I 8I 2f 5I Q2I 4Q",
            b"NOEMPACK", format_version, HEADER_SIZE,
            arch,
            v["layers"], hidden, ffn, heads, kv_heads,
            head_dim, vocab, max_ctx,
            rope_theta, eps,
            tied, bos, eos, im_start, im_end,
            dir_offset, len(plan), flags,
            tok_offset, len(tok_bytes), manifest_offset, len(manifest_bytes))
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
          f"{cat_sha.get('model.safetensors') == source_sha})")
    return total_size, pack_sha


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--catalogue-manifest")
    ap.add_argument("--quant", choices=sorted(QUANTS), default="q8_0")
    a = ap.parse_args(argv[1:])
    try:
        convert(a.model_dir, a.out, a.catalogue_manifest, a.quant)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
