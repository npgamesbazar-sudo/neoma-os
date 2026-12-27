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


# Input-hardening caps (fuzz/CONVERTER_FUZZ.md): GGUF files are
# untrusted. Caps are generous vs real models (Qwen3 vocab 151,936,
# merges ~151k, chat templates tens of KB).
MAX_KV = 100000
MAX_GGUF_TENSORS = 100000
MAX_KEY_LEN = 1024
MAX_STR_LEN = 1 << 20          # metadata string value (chat template)
MAX_ARR_STR_LEN = 8192         # token / merge strings
MAX_ARRAY_LEN = 1100000
MAX_DIM = 1 << 24
MAX_HEADER_BYTES = 1 << 30


class GGUF:
    """Hardened GGUF parser: every read bounds-checked against file
    size, counts/string lengths capped before allocation, duplicate
    KV/tensor names rejected, tensor spans exact and non-overlapping."""
    def __init__(self, path):
        self.path = path
        self.size = cp.file_size(path, "GGUF")
        if self.size < 24:
            raise ValueError("GGUF: file too small")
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
        if n_tensors > MAX_GGUF_TENSORS:
            raise ValueError(f"GGUF: {n_tensors} tensors over cap")
        if n_kv > MAX_KV:
            raise ValueError(f"GGUF: {n_kv} metadata KV over cap")
        self.meta = {}
        for _ in range(n_kv):
            key = self._str(MAX_KEY_LEN, "metadata key")
            if key in self.meta:
                raise ValueError(f"GGUF: duplicate metadata key {key!r}")
            self.meta[key] = self._value(self._u32(), key)
        self.tensors = {}   # name -> (dims_gguf, type, offset)
        self.tensor_order = []
        for _ in range(n_tensors):
            name = self._str(MAX_KEY_LEN, "tensor name")
            if name in self.tensors:
                raise ValueError(f"GGUF: duplicate tensor {name!r}")
            nd = self._u32()
            if nd > 4:
                raise ValueError(f"GGUF tensor {name}: ndims {nd}")
            dims = [self._u64() for _ in range(nd)]
            if any(d > MAX_DIM for d in dims):
                raise ValueError(f"GGUF tensor {name}: dims {dims}")
            typ = self._u32()
            off = self._u64()
            self.tensors[name] = (dims, typ, off)
            self.tensor_order.append(name)
        if self.off > MAX_HEADER_BYTES:
            raise ValueError("GGUF: header/metadata over size cap")
        align = self.meta.get("general.alignment", 32)
        if not cp._is_int(align) or align < 1 or align > 4096 \
                or align & (align - 1):
            raise ValueError(f"general.alignment={align!r}: want "
                             "power of two in [1,4096]")
        self.data_start = (self.off + align - 1) // align * align
        if self.data_start > self.size:
            raise ValueError("GGUF: data_start beyond end of file")
        self._check_tensor_spans()

    def _need(self, n, what):
        if n < 0 or self.off > self.size or n > self.size - self.off:
            raise ValueError(f"GGUF: truncated {what} at offset {self.off} "
                             f"(file {self.size} bytes)")

    def _u32(self):
        self._need(4, "u32")
        v, = struct.unpack_from("<I", self.mm, self.off)
        self.off += 4
        return v

    def _u64(self):
        self._need(8, "u64")
        v, = struct.unpack_from("<Q", self.mm, self.off)
        self.off += 8
        return v

    def _str(self, max_len, what):
        n = self._u64()
        if n > max_len:
            raise ValueError(f"GGUF {what}: string length {n} over cap")
        self._need(n, what)
        try:
            v = self.mm[self.off:self.off + n].decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"GGUF {what}: invalid UTF-8") from e
        self.off += n
        return v

    def _value(self, t, key):
        if t == 8:
            return self._str(MAX_STR_LEN, f"metadata {key}")
        if t == 9:
            et = self._u32()
            n = self._u64()
            if n > MAX_ARRAY_LEN:
                raise ValueError(f"GGUF metadata {key}: array length "
                                 f"{n} over cap")
            if et == 8:
                return [self._str(MAX_ARR_STR_LEN, f"metadata {key}[]")
                        for _ in range(n)]
            if et not in KV_TYPES:
                raise ValueError(f"GGUF metadata {key}: array elem type "
                                 f"{et}")
            fmt, sz = KV_TYPES[et]
            self._need(n * sz, f"metadata {key} array")
            vals = list(struct.unpack_from(f"<{n}{fmt}", self.mm, self.off))
            self.off += n * sz
            return vals
        if t not in KV_TYPES:
            raise ValueError(f"GGUF metadata {key}: value type {t}")
        fmt, sz = KV_TYPES[t]
        self._need(sz, f"metadata {key}")
        v, = struct.unpack_from("<" + fmt, self.mm, self.off)
        self.off += sz
        return v

    def tensor_bytes_len(self, name):
        dims, typ, _ = self.tensors[name]
        elems = 1
        for d in dims:
            elems *= d
            if elems > 2 * self.size:
                raise ValueError(f"GGUF tensor {name}: dims {dims} "
                                 "larger than file")
        if typ in BLOCK:
            be, bb = BLOCK[typ]
            if elems % be:
                raise ValueError(f"GGUF tensor {name}: {elems} elems "
                                 f"not multiple of block {be}")
            return elems // be * bb
        if typ in ELEM:
            return elems * ELEM[typ]
        raise ValueError(f"{name}: unsupported ggml type "
                         f"{typ} ({GGML_NAMES.get(typ, '?')})")

    def _check_tensor_spans(self):
        spans = []
        for name in self.tensor_order:
            dims, typ, off = self.tensors[name]
            if off > self.size:
                raise ValueError(f"GGUF tensor {name}: offset beyond EOF")
            if typ not in BLOCK and typ not in ELEM:
                continue    # unmapped exotic type; convert() rejects
                            # it if the tensor is actually mapped
            length = self.tensor_bytes_len(name)
            start = self.data_start + off
            if start > self.size or length > self.size - start:
                raise ValueError(f"GGUF tensor {name}: span beyond EOF "
                                 f"(truncated file?)")
            if length:
                spans.append((start, start + length, name))
        spans.sort()
        for (s0, e0, n0), (s1, e1, n1) in zip(spans, spans[1:]):
            if s1 < e0:
                raise ValueError(f"GGUF: tensors {n0} and {n1} overlap")

    def tensor_slice(self, name, byte0, byte1):
        _, _, off = self.tensors[name]
        total = self.tensor_bytes_len(name)
        if not 0 <= byte0 <= byte1 <= total:
            raise ValueError(f"GGUF tensor {name}: slice "
                             f"[{byte0},{byte1}) of {total} bytes")
        start = self.data_start + off
        return self.mm[start + byte0:start + byte1]


def dequant_q6_k(raw, count):
    """ggml Q6_K: 256 elems / 210 B = ql[128] qh[64] scales[16]i8 d f16.
    Layout per ggml dequantize_row_q6_K (two 128-elem halves)."""
    if len(raw) % 210 or len(raw) // 210 * 256 != count:
        raise ValueError(f"Q6_K chunk {len(raw)} bytes for {count} elems")
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
    nb = arr.shape[0]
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
    if cols < 1 or not 0 <= row0 <= row1:
        raise ValueError(f"{name}: bad row range [{row0},{row1}) cols {cols}")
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
        if len(raw) % 20:
            raise ValueError(f"{name}: Q4_1 chunk {len(raw)} bytes")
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
    if not isinstance(tokens, list) or not tokens or any(
            not isinstance(x, str) for x in tokens):
        raise ValueError("tokenizer.ggml.tokens missing/not a string list")
    vocab = len(tokens)
    if vocab > cp.MAX_VOCAB:
        raise ValueError(f"tokenizer vocab {vocab} over cap")
    if len(set(tokens)) != vocab:
        raise ValueError("tokenizer.ggml.tokens: duplicate tokens")
    types = meta.get("tokenizer.ggml.token_type")
    if types is None:
        types = [1] * vocab
    if not isinstance(types, list) or len(types) != vocab or any(
            not cp._is_int(x) or not 0 <= x <= 6 for x in types):
        raise ValueError("tokenizer.ggml.token_type: want int list "
                         "matching vocab, values 0..6")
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
            tb = tok.encode("utf-8")
        else:
            try:
                tb = bytes(dec[ch] for ch in tok)
            except KeyError as e:
                raise ValueError(f"token {i} {tok!r}: char {e} not in "
                                 "GPT-2 byte alphabet") from e
        if len(tb) > cp.MAX_TOKEN_LEN:
            raise ValueError(f"token {i} is {len(tb)} bytes over cap")
        token_bytes.append(tb)
    for i, tb in enumerate(token_bytes):
        if len(tb) == 1 and i not in special_ids:
            byte_token_id[tb[0]] = i
    missing = [b for b in range(256) if byte_token_id[b] == 0xFFFFFFFF]
    if any(byte_token_id[b] == 0xFFFFFFFF for b in (0xEF, 0xBF, 0xBD)):
        raise ValueError("tokenizer lacks U+FFFD byte tokens")
    if missing:
        print(f"  note: no single-byte token for {len(missing)} bytes "
              f"(runtime substitutes U+FFFD)")
    tok_id = {t: i for i, t in enumerate(tokens)}
    merges_raw = meta.get("tokenizer.ggml.merges")
    if merges_raw is None:
        merges_raw = []
    if not isinstance(merges_raw, list) or any(
            not isinstance(x, str) for x in merges_raw):
        raise ValueError("tokenizer.ggml.merges: not a string list")
    if len(merges_raw) > cp.MAX_MERGES:
        raise ValueError(f"{len(merges_raw)} merges over cap")
    merges = []
    for line in merges_raw:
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
    """Convert, self-validate the emitted pack, and never leave a
    partial/stale pack behind on failure."""
    try:
        result = _convert(gg, out_path, quant, licence, source_url,
                          unpermute_rope)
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


def _convert(gg, out_path, quant="q8_0", licence=None, source_url=None,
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
    if quant not in cp.QUANTS:
        raise ValueError(f"quant {quant!r}")
    licence = licence or meta.get("general.license")
    if not licence:
        raise ValueError("no general.license in GGUF and no --licence "
                         "declared; refusing to guess")
    if not isinstance(licence, str) or len(licence) > 256:
        raise ValueError(f"licence {licence!r}: not a short string")
    if licence.lower() not in ("apache-2.0", "mit"):
        print(f"  WARNING: licence {licence!r} is not Apache-2.0/MIT — "
              "do not bundle this pack in Noema images (plan rule)")
    name_meta = meta.get("general.name")
    if name_meta is not None and (not isinstance(name_meta, str)
                                  or len(name_meta) > 1024):
        raise ValueError("general.name: not a short string")

    def meta_int(key, lo, hi, default=None):
        return cp.req_int(meta, key, lo, hi, default=default)

    n_layers = meta_int(f"{arch}.block_count", 1, cp.MAX_LAYERS)
    hidden = meta_int(f"{arch}.embedding_length", 32, cp.MAX_HIDDEN)
    ffn = meta_int(f"{arch}.feed_forward_length", 32, cp.MAX_FFN)
    heads = meta_int(f"{arch}.attention.head_count", 1, cp.MAX_HEADS)
    kv_heads = meta_int(f"{arch}.attention.head_count_kv", 1, heads,
                        default=heads)
    if heads % kv_heads or hidden % 32 or ffn % 32:
        raise ValueError("attention/hidden/ffn dims out of range")
    if f"{arch}.attention.key_length" in meta:
        head_dim = meta_int(f"{arch}.attention.key_length", 2,
                            cp.MAX_HEAD_DIM)
    elif f"{arch}.rope.dimension_count" in meta:
        head_dim = meta_int(f"{arch}.rope.dimension_count", 2,
                            cp.MAX_HEAD_DIM)
    else:
        if hidden % heads:
            raise ValueError("embedding_length % head_count != 0")
        head_dim = hidden // heads
        if not 2 <= head_dim <= cp.MAX_HEAD_DIM:
            raise ValueError(f"head_dim {head_dim} out of range")
    if head_dim % 2 or heads * head_dim > 32768 \
            or (heads * head_dim) % 32 or kv_heads * head_dim > 32768:
        raise ValueError("attention dims out of range")
    max_ctx = meta_int(f"{arch}.context_length", 1, cp.MAX_CTX,
                       default=2048)
    rope_theta = cp.req_float(meta, f"{arch}.rope.freq_base", 0, 1e9,
                              default=10000.0)
    eps = cp.req_float(meta, f"{arch}.attention.layer_norm_rms_epsilon",
                       0, 1, default=1e-5)
    tok = build_tokenizer(gg)
    vocab = len(tok[0])
    if f"{arch}.vocab_size" in meta and \
            meta_int(f"{arch}.vocab_size", 1, cp.MAX_VOCAB) != vocab:
        raise ValueError(f"{arch}.vocab_size != tokenizer token count")
    tok_id = tok[4]
    bos = meta_int("tokenizer.ggml.bos_token_id", 0, vocab - 1, default=0)
    eos = meta_int("tokenizer.ggml.eos_token_id", 0, vocab - 1, default=0)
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

    exp = cp.expected_shapes(
        arch_code,
        dict(layers=n_layers, hidden=hidden, ffn=ffn, heads=heads,
             kv_heads=kv_heads, head_dim=head_dim, vocab=vocab,
             ctx=max_ctx),
        flags, tied=0 if has_head else 1)
    qdtype, qblock_bytes, qquantize = cp.QUANTS[quant]
    # plan: (canon, src, shape[rows,cols]|[n], dtype_out, stored_len, mode)
    plan, modes = [], collections.Counter()
    for canon, src in mapping:
        dims, typ, _ = gg.tensors[src]
        shape = list(reversed(dims))  # GGUF ne[] is cols-first
        if tuple(shape) != exp[canon]:
            raise ValueError(f"{src}: shape {shape}, want "
                             f"{list(exp[canon])} from config")
        elems = 1
        for d in shape:
            elems *= d
        if len(shape) == 2:
            if shape[1] % 32:
                raise ValueError(f"{src} cols {shape[1]} % 32 != 0")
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
    if total_size > 4 * (gg.size + len(tok_bytes)
                         + len(manifest_bytes) + (1 << 20)):
        raise ValueError(f"pack size {total_size} implausible vs source")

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
                if rows != n_head * head_dim:
                    raise ValueError(f"{canon}: rows {rows} != "
                                     f"{n_head}*{head_dim}")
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
                    if not chunk:
                        raise ValueError(f"{src}: short read at {pos} "
                                         "(truncated GGUF?)")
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
            if written != stored_len:
                raise ValueError(f"{canon}: wrote {written} of "
                                 f"{stored_len} bytes")
            crcs.append(crc & 0xFFFFFFFF)
        out.seek(dir_offset)
        for (canon, src, shape, dtype, stored_len, mode, _perm), off, crc in \
                zip(plan, offsets, crcs):
            dims = (shape + [0, 0, 0, 0])[:4]
            entry = struct.pack("<32s4IBBHQQIII",
                                canon.encode("ascii"), *dims,
                                len(shape), dtype, 0, off, stored_len,
                                crc, 0, 0)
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
    if not a.inspect and not a.out:
        ap.error("out pack path required (or --inspect)")
    try:
        gg = GGUF(a.gguf)
        if a.inspect:
            inspect(gg)
            return 0
        convert(gg, a.out, a.quant, a.licence, a.source_url,
                unpermute_rope=a.unpermute_rope)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
