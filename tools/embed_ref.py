#!/usr/bin/env python3
"""BERT embedding reference: reads a BERT .noempack (v1 mean-pool
MiniLM, v2 flag-4 CLS-pool bge), runs the encoder in numpy
(tensor-by-tensor dequantize, embedding rows gathered selectively
so the 30k x 384 matrix is never materialized as float), pools per
pack flag and L2-normalizes like the sentence-transformers pipeline.

This validates the BERT pack + WordPiece tokenizer section end to end.
It is a host reference, not the in-OS embedding cell.

Usage: embed_ref.py <pack.noempack> "sentence" ["sentence" ...]
Prints token ids per sentence and the cosine similarity matrix.
"""
import binascii, math, mmap, struct, sys, unicodedata
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import q8_0


class Pack:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        b = self.mm
        assert b[:8] == b"NOEMPACK", "bad magic"
        self.version, = struct.unpack_from("<I", b, 8)
        assert self.version in (1, 2), f"pack version {self.version}"
        self.arch, = struct.unpack_from("<I", b, 16)
        self.flags = struct.unpack_from("<I", b, 92)[0] \
            if self.version >= 2 else 0
        (self.n_layers, self.hidden, self.ffn, self.n_heads, self.kv_heads,
         self.head_dim, self.vocab, self.max_ctx) = \
            struct.unpack_from("<8I", b, 20)
        self.eps, = struct.unpack_from("<f", b, 56)
        dir_off, = struct.unpack_from("<Q", b, 80)
        n_tensors, = struct.unpack_from("<I", b, 88)
        tok_off, tok_len = struct.unpack_from("<2Q", b, 96)
        assert self.arch == 2, f"arch {self.arch} is not bert"
        self.tensors = {}
        for i in range(n_tensors):
            e = dir_off + i * 80
            name = b[e:e + 32].split(b"\x00")[0].decode()
            dims = struct.unpack_from("<4I", b, e + 32)
            ndims, dtype = b[e + 48], b[e + 49]
            off, length = struct.unpack_from("<2Q", b, e + 52)
            crc, = struct.unpack_from("<I", b, e + 68)
            got = binascii.crc32(b[off:off + length]) & 0xFFFFFFFF
            assert got == crc, f"CRC mismatch {name}"
            self.tensors[name] = (dims[:ndims], dtype, off, length)
        # tokenizer: vocab strings from blob
        assert struct.unpack_from("<I", b, tok_off)[0] == self.vocab
        offs_at = tok_off + 16 + 256 * 4
        offsets = struct.unpack_from(f"<{self.vocab + 1}I", b, offs_at)
        blob_at = offs_at + (self.vocab + 1) * 4 + (self.vocab + 7) // 8
        self.vocab_list = [b[blob_at + offsets[i]:blob_at + offsets[i + 1]]
                           .decode("utf-8") for i in range(self.vocab)]
        self.vocab_id = {t: i for i, t in enumerate(self.vocab_list)}

    def matrix(self, name):
        """Dequantize a whole 2D tensor (layer matrices only; small)."""
        dims, dtype, off, length = self.tensors[name]
        assert dtype == 0 and len(dims) == 2
        x = q8_0.dequantize(self.mm[off:off + length], dims[0] * dims[1])
        return x.reshape(dims)

    def rows(self, name, ids):
        """Dequantize selected rows of a Q8_0 matrix."""
        dims, dtype, off, _ = self.tensors[name]
        cols = dims[1]
        row_bytes = cols // 32 * 34
        out = np.empty((len(ids), cols), dtype=np.float32)
        for j, r in enumerate(ids):
            seg = self.mm[off + r * row_bytes:off + (r + 1) * row_bytes]
            out[j] = q8_0.dequantize(seg, cols)
        return out

    def vector(self, name):
        dims, dtype, off, length = self.tensors[name]
        assert dtype == 1
        return np.frombuffer(self.mm, dtype="<f4", count=dims[0],
                             offset=off).copy()


def basic_tokenize(text):
    """BERT uncased basic tokenizer: lowercase, strip accents, split
    punctuation, whitespace split."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    out, cur = [], []
    for c in text:
        if c.isspace():
            if cur: out.append("".join(cur)); cur = []
        elif unicodedata.category(c).startswith("P"):
            if cur: out.append("".join(cur)); cur = []
            out.append(c)
        else:
            cur.append(c)
    if cur: out.append("".join(cur))
    return out


def wordpiece(pack, text):
    ids = [pack.vocab_id["[CLS]"]]
    for word in basic_tokenize(text):
        if len(word) > 100:
            ids.append(pack.vocab_id["[UNK]"]); continue
        start, sub = 0, []
        while start < len(word):
            end, found = len(word), None
            while end > start:
                piece = word[start:end] if start == 0 else "##" + word[start:end]
                if piece in pack.vocab_id:
                    found = pack.vocab_id[piece]; break
                end -= 1
            if found is None:
                sub = [pack.vocab_id["[UNK]"]]; break
            sub.append(found); start = end
        ids += sub
    ids.append(pack.vocab_id["[SEP]"])
    return ids


def layernorm(x, w, b, eps):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def embed(pack, text):
    ids = wordpiece(pack, text)
    n, H = len(ids), pack.hidden
    x = (pack.rows("embed.word", ids) +
         pack.rows("embed.pos", list(range(n))) +
         pack.rows("embed.type", [0] * n))
    x = layernorm(x, pack.vector("embed.norm_w"),
                  pack.vector("embed.norm_b"), pack.eps)
    hd, nh = pack.head_dim, pack.n_heads
    for i in range(pack.n_layers):
        p = f"L{i:02d}."
        q = x @ pack.matrix(p + "q").T + pack.vector(p + "q_b")
        k = x @ pack.matrix(p + "k").T + pack.vector(p + "k_b")
        v = x @ pack.matrix(p + "v").T + pack.vector(p + "v_b")
        q = q.reshape(n, nh, hd).transpose(1, 0, 2)
        k = k.reshape(n, nh, hd).transpose(1, 0, 2)
        v = v.reshape(n, nh, hd).transpose(1, 0, 2)
        att = q @ k.transpose(0, 2, 1) / math.sqrt(hd)
        att = np.exp(att - att.max(axis=-1, keepdims=True))
        att /= att.sum(axis=-1, keepdims=True)
        ctx = (att @ v).transpose(1, 0, 2).reshape(n, H)
        x = layernorm(x + ctx @ pack.matrix(p + "attn_out").T +
                      pack.vector(p + "attn_out_b"),
                      pack.vector(p + "attn_norm_w"),
                      pack.vector(p + "attn_norm_b"), pack.eps)
        h = x @ pack.matrix(p + "ffn_in").T + pack.vector(p + "ffn_in_b")
        h = 0.5 * h * (1.0 + np.vectorize(math.erf)(h / math.sqrt(2.0)))
        x = layernorm(x + h @ pack.matrix(p + "ffn_out").T +
                      pack.vector(p + "ffn_out_b"),
                      pack.vector(p + "ffn_norm_w"),
                      pack.vector(p + "ffn_norm_b"), pack.eps)
    emb = x[0] if pack.flags & 4 else x.mean(axis=0)  # CLS or mean pool
    emb = emb / np.linalg.norm(emb)           # L2 normalize
    return ids, emb.astype(np.float64)


def main(argv):
    pack = Pack(argv[1])
    print(f"bert pack: v{pack.version} flags={pack.flags} "
          f"pooling={'cls' if pack.flags & 4 else 'mean'} "
          f"{pack.n_layers} layers hidden={pack.hidden} "
          f"heads={pack.n_heads} vocab={pack.vocab} "
          f"tensors={len(pack.tensors)} (all CRC ok)")
    embs = []
    for text in argv[2:]:
        ids, emb = embed(pack, text)
        toks = [pack.vocab_list[i] for i in ids]
        print(f"{text!r}\n  ids={ids}\n  toks={toks}\n  "
              f"emb[:4]={np.round(emb[:4], 4)} norm={np.linalg.norm(emb):.4f}")
        embs.append(emb)
    if len(embs) > 1:
        print("cosine similarity:")
        for i in range(len(embs)):
            print("  " + " ".join(f"{float(embs[i] @ embs[j]):.6f}"
                                   for j in range(len(embs))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
