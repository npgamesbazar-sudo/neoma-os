#!/usr/bin/env python3
"""Convert a GGUF v3 llama-arch model to a Noema .noempack.

Parses GGUF metadata KV + tensor directory (alignment-aware), maps
llama tensor names to .noempack canonical names, extracts the GPT-2
byte-BPE tokenizer (tokens/merges/special ids) from metadata, and emits
a pack in the exact format of tools/convert_pack.py.

Tensor handling:
  Q8_0 / Q4_0 2D matrices  -> byte passthrough (no requantization loss)
  F32 / F16 / BF16 2D      -> quantized to --quant (default q8_0)
  Q4_1 2D (ggml type 3)    -> dequantized, requantized to --quant
                              (bartowski Q4_0 files keep 3 ffn_down
                              tensors in Q4_1; pack format has no Q4_1)
  1D norms/biases          -> F32 (converted if F16/BF16)
Q6_K 2D (bartowski Q4_0 files keep output.weight in Q6_K) is
  dequantized and requantized to --quant. Other ggml types
  (Q4_K/Q5_K, IQ...) are rejected with a list —
convert those upstream to Q8_0/Q4_0/F16 first. Arch must be "llama"
(qwen2/qwen3 GGUFs have biases / QK-norms the runtime does not run yet).

RoPE permutation: llama.cpp GGUFs store attn_q/attn_k rows permuted
for interleaved RoPE (HF rotate-half row h*(hd/2)+i becomes GGUF row
i*2+h within each head). The converter applies the inverse row
permutation so the pack matches HF layout our runtime uses; pass
--no-unpermute-rope for a GGUF known not to be permuted.

Licence is taken from general.license metadata if present, else
--licence must declare it; the converter never invents one. Only bundle
Apache-2.0/MIT weights in Noema images (plan rule).

Usage:
  gguf_to_pack.py --inspect model.gguf
  gguf_to_pack.py model.gguf out.noempack [--quant q8_0|q4_0]
                  [--licence apache-2.0] [--source-url URL]
Deterministic: same input -> byte-identical pack. Streaming: tensor
data is copied/requantized in bounded chunks via mmap.
"""
import argparse, binascii, collections, json, mmap, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_pack as cp
import q8_0, q4_0

GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q4_1, GGML_Q8_0, GGML_Q6_K, GGML_BF16 = 0, 1, 2, 3, 8, 14, 30
GGML_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0",
              7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
              12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
              16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
              24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 30: "BF16"}
BLOCK = {GGML_Q4_0: (32, 18), GGML_Q4_1: (32, 20), GGML_Q8_0: (32, 34),
         GGML_Q6_K: (256, 210)}
ELEM = {GGML_F32: 4, GGML_F16: 2, GGML_BF16: 2}
MAX_CHUNK_ELEMS = 1 << 18

KV_TYPES = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
            4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("B", 1),
            10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}


class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.off = 0
        magic = self.mm[:4]
        if magic != b"GGUF":
            raise ValueError(f"bad magic {magic!r} (not GGUF)")
        self.off = 4
        self.version = self._u32()
        if self.version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {self.version}")
        n_tensors = self._u64()
        n_kv = self._u64()
        self.meta = {}
        for _ in range(n_kv):
            key = self._str()
            self.meta[key] = self._value(self._u32())
        self.tensors = {}   # name -> (dims_gguf, type, offset)
        self.tensor_order = []
        for _ in range(n_tensors):
            name = self._str()
            nd = self._u32()
            dims = [self._u64() for _ in range(nd)]
            typ = self._u32()
            off = self._u64()
            self.tensors[name] = (dims, typ, off)
            self.tensor_order.append(name)
        align = int(self.meta.get("general.alignment", 32))
        self.data_start = (self.off + align - 1) // align * align

    def _u32(self):
        v, = struct.unpack_from("<I", self.mm, self.off)
        self.off += 4
        return v

    def _u64(self):
        v, = struct.unpack_from("<Q", self.mm, self.off)
        self.off += 8
        return v

    def _str(self):
        n = self._u64()
        v = self.mm[self.off:self.off + n].decode("utf-8")
        self.off += n
        return v

    def _value(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            et = self._u32()
            n = self._u64()
            if et == 8:
                return [self._str() for _ in range(n)]
            fmt, sz = KV_TYPES[et]
            vals = list(struct.unpack_from(f"<{n}{fmt}", self.mm, self.off))
            self.off += n * sz
            return vals
        fmt, sz = KV_TYPES[t]
        v, = struct.unpack_from("<" + fmt, self.mm, self.off)
        self.off += sz
        return v

    def tensor_bytes_len(self, name):
        dims, typ, _ = self.tensors[name]
        elems = 1
        for d in dims:
            elems *= d
        if typ in BLOCK:
            be, bb = BLOCK[typ]
            assert elems % be == 0, (name, elems)
            return elems // be * bb
        if typ in ELEM:
            return elems * ELEM[typ]
        raise ValueError(f"{name}: unsupported ggml type "
                         f"{typ} ({GGML_NAMES.get(typ, '?')})")

    def tensor_slice(self, name, byte0, byte1):
        _, _, off = self.tensors[name]
        start = self.data_start + off
        return self.mm[start + byte0:start + byte1]


def dequant_q6_k(raw, count):
    """ggml Q6_K: 256 elems / 210 B = ql[128] qh[64] scales[16]i8 d f16.
    Layout per ggml dequantize_row_q6_K (two 128-elem halves)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    nb = arr.shape[0]
    assert nb * 256 == count, (nb, count)
    ql = arr[:, :128].reshape(nb, 2, 64).astype(np.int32)
    qh = arr[:, 128:192].reshape(nb, 2, 32).astype(np.int32)
    sc = arr[:, 192:208].copy().view(np.int8).reshape(nb, 2, 8).astype(np.float32)
    d = arr[:, 208:210].copy().view(np.float16).reshape(nb, 1).astype(np.float32)
    out = np.empty((nb, 2, 128), dtype=np.float32)
    l = np.arange(32)
    is_ = l // 16  # scale index within half: is, is+2, is+4, is+6
    for half in range(2):
        q = [((ql[:, half, l] & 0xF) | ((qh[:, half, l] & 3) << 4)) - 32,
             ((ql[:, half, l + 32] & 0xF) | (((qh[:, half, l] >> 2) & 3) << 4)) - 32,
             ((ql[:, half, l] >> 4) | (((qh[:, half, l] >> 4) & 3) << 4)) - 32,
             ((ql[:, half, l + 32] >> 4) | (((qh[:, half, l] >> 6) & 3) << 4)) - 32]
        for j in range(4):
            out[:, half, j * 32:(j + 1) * 32] = \
                d * sc[:, half, is_ + 2 * j] * q[j].astype(np.float32)
    return out.reshape(-1)



def dequant_chunk(gg, name, row0, row1, cols):
    """Rows [row0,row1) of a 2D tensor as float32 (any supported type)."""
    _, typ, off = gg.tensors[name]
    count = (row1 - row0) * cols
    if typ in BLOCK:
        be, bb = BLOCK[typ]
        row_bytes = cols // be * bb
        raw = gg.tensor_slice(name, row0 * row_bytes, row1 * row_bytes)
        if typ == GGML_Q8_0:
            return q8_0.dequantize(raw, count)
        if typ == GGML_Q4_0:
            return q4_0.dequantize(raw, count)
        if typ == GGML_Q6_K:
            return dequant_q6_k(raw, count)
        # Q4_1: block = f16 d, f16 m, 16 nibble bytes; x=(nib)*d+m
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
        d = arr[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
        m = arr[:, 2:4].copy().view(np.float16).reshape(-1).astype(np.float32)
        qs = arr[:, 4:]
        out = np.empty((arr.shape[0], 32), dtype=np.float32)
        out[:, :16] = (qs & 0x0F).astype(np.float32) * d[:, None] + m[:, None]
        out[:, 16:] = (qs >> 4).astype(np.float32) * d[:, None] + m[:, None]
        return out.reshape(-1)
    start = gg.data_start + off + row0 * cols * ELEM[typ]
    if typ == GGML_F32:
        return np.frombuffer(gg.mm, dtype=np.float32, count=count,
                             offset=start).copy()
    if typ == GGML_F16:
        return np.frombuffer(gg.mm, dtype=np.float16, count=count,
                             offset=start).astype(np.float32)
    if typ == GGML_BF16:
        raw = np.frombuffer(gg.mm, dtype=np.uint16, count=count,
                            offset=start).astype(np.uint32)
        return (raw << 16).view(np.float32).copy()
    raise ValueError(f"{name}: unsupported ggml type {typ}")


def llama_mapping(n_layers, has_head, arch="llama"):
    out = [("embed", "token_embd.weight")]
    for i in range(n_layers):
        p = f"blk.{i}."
        out += [
            (f"L{i:02d}.attn_norm", p + "attn_norm.weight"),
            (f"L{i:02d}.q", p + "attn_q.weight"),
            (f"L{i:02d}.k", p + "attn_k.weight"),
            (f"L{i:02d}.v", p + "attn_v.weight"),
        ]
        if arch == "qwen2":
            out += [
                (f"L{i:02d}.q_b", p + "attn_q.bias"),
                (f"L{i:02d}.k_b", p + "attn_k.bias"),
                (f"L{i:02d}.v_b", p + "attn_v.bias"),
            ]
        if arch == "qwen3":
            out += [
                (f"L{i:02d}.q_norm", p + "attn_q_norm.weight"),
                (f"L{i:02d}.k_norm", p + "attn_k_norm.weight"),
            ]
        out += [
            (f"L{i:02d}.o", p + "attn_output.weight"),
            (f"L{i:02d}.ffn_norm", p + "ffn_norm.weight"),
            (f"L{i:02d}.gate", p + "ffn_gate.weight"),
            (f"L{i:02d}.up", p + "ffn_up.weight"),
            (f"L{i:02d}.down", p + "ffn_down.weight"),
        ]
    out.append(("norm", "output_norm.weight"))
    if has_head:
        out.append(("head", "output.weight"))
    return out


def build_tokenizer(gg):
    meta = gg.meta
    model = meta.get("tokenizer.ggml.model")
    if model != "gpt2":
        raise ValueError(f"tokenizer.ggml.model={model!r}: only gpt2 "
                         "byte-BPE supported (llama/SPM needs a decoder)")
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        raise ValueError("no tokenizer.ggml.tokens in GGUF metadata")
    vocab = len(tokens)
    types = meta.get("tokenizer.ggml.token_type") or [1] * vocab
    # ggml token types: 1 normal, 2 unknown, 3 control, 4 user-defined,
    # 5 unused, 6 byte
    special_ids = {i for i, t in enumerate(types) if t in (3, 4)}
    if not special_ids:
        special_ids = {i for i, t in enumerate(tokens)
                       if t.startswith("<|") and t.endswith("|>")}
    dec = cp.gpt2_byte_decoder()
    token_bytes, byte_token_id = [], [0xFFFFFFFF] * 256
    for i, tok in enumerate(tokens):
        if i in special_ids:
            token_bytes.append(tok.encode("utf-8"))
        else:
            try:
                token_bytes.append(bytes(dec[ch] for ch in tok))
            except KeyError as e:
                raise ValueError(f"token {i} {tok!r}: char {e} not in "
                                 "GPT-2 byte alphabet") from e
    for i, tb in enumerate(token_bytes):
        if len(tb) == 1 and i not in special_ids:
            byte_token_id[tb[0]] = i
    missing = [b for b in range(256) if byte_token_id[b] == 0xFFFFFFFF]
    if missing:
        print(f"  note: no single-byte token for {len(missing)} bytes "
              f"(runtime substitutes U+FFFD)")
    tok_id = {t: i for i, t in enumerate(tokens)}
    merges = []
    for line in meta.get("tokenizer.ggml.merges") or []:
        parts = line.split(" ")
        if len(parts) != 2:
            raise ValueError(f"bad merge line {line!r}")
        a, b = parts
        if a not in tok_id or b not in tok_id or (a + b) not in tok_id:
            raise ValueError(f"merge {line!r} references unknown token")
        merges.append((tok_id[a], tok_id[b], tok_id[a + b]))
    if not merges:
        print("  warning: no merges in GGUF; byte-level tokenization only")
    return token_bytes, special_ids, byte_token_id, merges, tok_id


def inspect(gg):
    print(f"{gg.path}: GGUF v{gg.version}, {len(gg.tensors)} tensors, "
          f"{len(gg.meta)} metadata KV, data_start={gg.data_start}")
    for k in sorted(gg.meta):
        v = gg.meta[k]
        if isinstance(v, list):
            print(f"  {k}: list[{len(v)}] {v[:3]!r}...")
        elif isinstance(v, str) and len(v) > 120:
            print(f"  {k}: {v[:120]!r}... ({len(v)} chars)")
        else:
            print(f"  {k}: {v!r}")
    counts = collections.Counter(t[1] for t in gg.tensors.values())
    print("  tensor types:", {GGML_NAMES.get(t, t): c
                              for t, c in sorted(counts.items())})
    for name in gg.tensor_order[:6]:
        print("   ", name, gg.tensors[name])
    print("    ...")
    for name in gg.tensor_order[-2:]:
        print("   ", name, gg.tensors[name])


def convert(gg, out_path, quant="q8_0", licence=None, source_url=None,
            unpermute_rope=None):
    meta = gg.meta
    arch = meta.get("general.architecture")
    if arch not in ("llama", "qwen2", "qwen3"):
        raise ValueError(f"general.architecture={arch!r}: only "
                         "llama/qwen2/qwen3 supported by the runtime")
    if unpermute_rope is None:
        # llama.cpp permutes q/k rows only for NORM (interleaved) RoPE
        # archs like llama; qwen2/qwen3 use NEOX rotate-half in
        # llama.cpp, so their GGUF rows are already HF layout.
        unpermute_rope = arch == "llama"
    licence = licence or meta.get("general.license")
    if not licence:
        raise ValueError("no general.license in GGUF and no --licence "
                         "declared; refusing to guess")
    if licence.lower() not in ("apache-2.0", "mit"):
        print(f"  WARNING: licence {licence!r} is not Apache-2.0/MIT — "
              "do not bundle this pack in Noema images (plan rule)")
    n_layers = int(meta[f"{arch}.block_count"])
    hidden = int(meta[f"{arch}.embedding_length"])
    ffn = int(meta[f"{arch}.feed_forward_length"])
    heads = int(meta[f"{arch}.attention.head_count"])
    kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", heads))
    head_dim = int(meta.get(f"{arch}.attention.key_length",
                            meta.get(f"{arch}.rope.dimension_count",
                                     hidden // heads)))
    max_ctx = int(meta.get(f"{arch}.context_length", 2048))
    rope_theta = float(meta.get(f"{arch}.rope.freq_base", 10000.0))
    eps = float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
    tok = build_tokenizer(gg)
    vocab = len(tok[0])
    if f"{arch}.vocab_size" in meta and \
            int(meta[f"{arch}.vocab_size"]) != vocab:
        raise ValueError(f"{arch}.vocab_size != tokenizer token count")
    tok_id = tok[4]
    bos = int(meta.get("tokenizer.ggml.bos_token_id", 0))
    eos = int(meta.get("tokenizer.ggml.eos_token_id", 0))
    im_start = tok_id.get("<|im_start|>", 0)
    im_end = tok_id.get("<|im_end|>", 0)
    has_head = "output.weight" in gg.tensors
    mapping = llama_mapping(n_layers, has_head, arch)
    arch_code = {"llama": cp.ARCH_LLAMA, "qwen2": cp.ARCH_QWEN2,
                 "qwen3": cp.ARCH_QWEN3}[arch]
    flags = (cp.FLAG_ATTN_BIAS if arch == "qwen2" else
             cp.FLAG_QK_NORM if arch == "qwen3" else 0)
    format_version = 2 if (flags or arch_code > 2) else 1
    for canon, src in mapping:
        if src not in gg.tensors:
            raise ValueError(f"missing GGUF tensor {src} (for {canon})")
    extra = set(gg.tensors) - {src for _, src in mapping}
    if extra:
        print(f"  note: ignoring {len(extra)} unmapped GGUF tensors: "
              f"{sorted(extra)[:8]}")

    qdtype, qblock_bytes, qquantize = cp.QUANTS[quant]
    # plan: (canon, src, shape[rows,cols]|[n], dtype_out, stored_len, mode)
    plan, modes = [], collections.Counter()
    for canon, src in mapping:
        dims, typ, _ = gg.tensors[src]
        shape = list(reversed(dims))  # GGUF ne[] is cols-first
        elems = 1
        for d in shape:
            elems *= d
        if len(shape) == 2:
            assert shape[1] % 32 == 0, f"{src} cols {shape[1]} % 32 != 0"
            permute = unpermute_rope and canon[3:] in (".q", ".k")
            if typ == GGML_Q8_0:
                plan.append((canon, src, shape, cp.DTYPE_Q8_0,
                             elems // 32 * 34, "passthrough", permute))
            elif typ == GGML_Q4_0:
                plan.append((canon, src, shape, cp.DTYPE_Q4_0,
                             elems // 32 * 18, "passthrough", permute))
            elif typ in (GGML_F32, GGML_F16, GGML_BF16, GGML_Q4_1, GGML_Q6_K):
                if typ == GGML_Q6_K and shape[1] % 256:
                    raise ValueError(f"{src}: Q6_K cols {shape[1]} not "
                                     "multiple of 256 (block row layout)")
                plan.append((canon, src, shape, qdtype,
                             elems // 32 * qblock_bytes,
                             f"requant-{GGML_NAMES[typ]}->{quant}", permute))
            else:
                raise ValueError(f"{src}: unsupported ggml type "
                                 f"{typ} ({GGML_NAMES.get(typ, '?')}); "
                                 "convert upstream to Q8_0/Q4_0/F16")
        elif len(shape) == 1:
            if typ not in (GGML_F32, GGML_F16, GGML_BF16):
                raise ValueError(f"{src}: 1D tensor type "
                                 f"{GGML_NAMES.get(typ, typ)} unsupported")
            plan.append((canon, src, shape, cp.DTYPE_F32, elems * 4,
                         "f32" if typ == GGML_F32 else "to-f32", False))
        else:
            raise ValueError(f"{src}: {len(shape)}D tensor unsupported")
        modes[plan[-1][5] + ("+rope-unpermute" if plan[-1][6] else "")] += 1

    tok_bytes = cp.tokenizer_section(tok[0], tok[1], tok[2], tok[3])
    source_sha = cp.sha256_file(gg.path)
    manifest = {
        "format": "noempack", "format_version": format_version,
        "flags": flags, "rope_unpermuted": bool(unpermute_rope),
        "name": meta.get("general.name",
                         os.path.basename(gg.path).removesuffix(".gguf")),
        "task": "chat", "arch": arch,
        "licence": licence, "source": source_url or os.path.basename(gg.path),
        "source_gguf_sha256": source_sha,
        "converted_from": "GGUF v%d via tools/gguf_to_pack.py" % gg.version,
        "quant": quant,
        "quantization": f"GGUF tensors: {dict(modes)}; Q8_0/Q4_0 byte "
                        "passthrough, float/Q4_1 requantized to "
                        f"{quant}; F32 norms (modified work, licence "
                        "NOTICE applies)",
        "config": {"num_hidden_layers": n_layers, "hidden_size": hidden,
                   "intermediate_size": ffn,
                   "num_attention_heads": heads,
                   "num_key_value_heads": kv_heads, "head_dim": head_dim,
                   "vocab_size": vocab, "max_position_embeddings": max_ctx,
                   "rope_theta": rope_theta, "rms_norm_eps": eps,
                   "tie_word_embeddings": not has_head},
        "n_tensors": len(plan), "vocab_size": vocab,
        "tokenizer": "byte-bpe (from GGUF metadata)",
        "n_merges": len(tok[3]),
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True,
                                separators=(",", ":")).encode("utf-8")
    dir_offset = cp.HEADER_SIZE
    tok_offset = cp.align(dir_offset + len(plan) * cp.DIRENT_SIZE)
    manifest_offset = cp.align(tok_offset + len(tok_bytes))
    data_offset = cp.align(manifest_offset + len(manifest_bytes))
    offsets, cur = [], data_offset
    for entry in plan:
        offsets.append(cur)
        cur = cp.align(cur + entry[4])
    total_size = offsets[-1] + plan[-1][4]

    crcs = []
    with open(out_path, "wb") as out:
        out.truncate(total_size)
        out.seek(tok_offset)
        out.write(tok_bytes)
        out.seek(manifest_offset)
        out.write(manifest_bytes)
        for (canon, src, shape, dtype, stored_len, mode, permute), off in \
                zip(plan, offsets):
            out.seek(off)
            crc, written = 0, 0
            if permute:
                # inverse RoPE row permutation within each head:
                # pack row (h, half, i) <- GGUF row (h, i*2+half)
                rows, cols = shape
                n_head = heads if canon.endswith(".q") else kv_heads
                assert rows == n_head * head_dim, (canon, rows)
                row_order = []
                for h in range(n_head):
                    for half in range(2):
                        for i in range(head_dim // 2):
                            row_order.append(h * head_dim + i * 2 + half)
                if mode in ("passthrough", "f32"):
                    row_bytes = stored_len // rows
                    for r in row_order:
                        chunk = gg.tensor_slice(src, r * row_bytes,
                                                (r + 1) * row_bytes)
                        out.write(chunk)
                        crc = binascii.crc32(chunk, crc)
                        written += len(chunk)
                else:
                    buf = []
                    for r in row_order:
                        buf.append(dequant_chunk(gg, src, r, r + 1, cols))
                        if len(buf) == 64:
                            data = qquantize(np.concatenate(buf))
                            out.write(data)
                            crc = binascii.crc32(data, crc)
                            written += len(data)
                            buf = []
                    if buf:
                        data = qquantize(np.concatenate(buf))
                        out.write(data)
                        crc = binascii.crc32(data, crc)
                        written += len(data)
            elif mode == "passthrough" or mode == "f32":
                remaining = stored_len
                pos = 0
                while remaining:
                    chunk = gg.tensor_slice(src, pos,
                                            pos + min(remaining, 1 << 20))
                    out.write(chunk)
                    crc = binascii.crc32(chunk, crc)
                    pos += len(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
            else:
                rows, cols = (shape if len(shape) == 2 else (1, shape[0]))
                chunk_rows = max(1, MAX_CHUNK_ELEMS // cols)
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(rows, r0 + chunk_rows)
                    x = dequant_chunk(gg, src, r0, r1, cols)
                    data = qquantize(x) if dtype == qdtype \
                        else x.astype("<f4").tobytes()
                    out.write(data)
                    crc = binascii.crc32(data, crc)
                    written += len(data)
            assert written == stored_len, (canon, written, stored_len)
            crcs.append(crc & 0xFFFFFFFF)
        out.seek(dir_offset)
        for (canon, src, shape, dtype, stored_len, mode, _perm), off, crc in \
                zip(plan, offsets, crcs):
            dims = (shape + [0, 0, 0, 0])[:4]
            entry = struct.pack("<32s4IBBHQQIII",
                                canon.encode("ascii"), *dims,
                                len(shape), dtype, 0, off, stored_len,
                                crc, 0, 0)
            assert len(entry) == cp.DIRENT_SIZE
            out.write(entry)
        header = struct.pack(
            "<8s2I I 8I 2f 5I Q2I 4Q",
            b"NOEMPACK", format_version, cp.HEADER_SIZE,
            arch_code,
            n_layers, hidden, ffn, heads, kv_heads, head_dim, vocab, max_ctx,
            rope_theta, eps,
            0 if has_head else 1, bos, eos, im_start, im_end,
            dir_offset, len(plan), flags,
            tok_offset, len(tok_bytes), manifest_offset, len(manifest_bytes))
        out.seek(0)
        out.write(header + b"\x00" * (cp.HEADER_SIZE - len(header)))

    pack_sha = cp.sha256_file(out_path)
    sidecar = dict(manifest)
    sidecar["pack_file"] = os.path.basename(out_path)
    sidecar["pack_bytes"] = total_size
    sidecar["pack_sha256"] = pack_sha
    with open(out_path + ".manifest.json", "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{out_path}: {total_size:,} bytes, {len(plan)} tensors "
          f"({dict(modes)}), tokenizer {len(tok_bytes):,} B "
          f"({len(tok[3])} merges), licence {licence}")
    print(f"  pack sha256 {pack_sha}")
    print(f"  source gguf sha256 {source_sha}")
    return total_size, pack_sha


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--quant", choices=sorted(cp.QUANTS), default="q8_0")
    ap.add_argument("--licence")
    ap.add_argument("--source-url")
    ap.add_argument("--unpermute-rope", action="store_true", default=None,
                    help="force inverse RoPE row permutation (llama default)")
    ap.add_argument("--no-unpermute-rope", action="store_false",
                    dest="unpermute_rope",
                    help="GGUF q/k rows are not RoPE-permuted "
                         "(qwen2/qwen3 default)")
    a = ap.parse_args(argv[1:])
    gg = GGUF(a.gguf)
    if a.inspect:
        inspect(gg)
        return 0
    if not a.out:
        ap.error("out pack path required (or --inspect)")
    convert(gg, a.out, a.quant, a.licence, a.source_url,
            unpermute_rope=a.unpermute_rope)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
