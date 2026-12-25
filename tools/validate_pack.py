#!/usr/bin/env python3
"""Validate a .noempack's structure before install (ai pull pre-check).

Python mirror of the loader validation in user/packrt.h (ring-3
cells) and tools/host_runtime/{llm,embed}_host.c, fuzz-hardened in
v1.6 "Many Minds" (pre-fix loaders crashed on mutated packs: u64
offset+length wraparound, unchecked tokenizer offsets/id spaces,
tensor dims/length unchecked vs config), plus embedded manifest
UTF-8/JSON parsing which the C loaders ignore. The kernel runs the
same structural checks (cell caps below, no manifest JSON parse, no
CRC - the cell verifies CRCs at load) in the `ai pull` install path
after SHA-256 verification and before the pack enters the store:
a hash proves provenance, this proves the parser can survive it.

Usage: validate_pack.py [--crc] PACK...
Exit 0 iff every pack is valid. --crc also verifies tensor CRC32s.
"""
import binascii
import json
import math
import struct
import sys

# Cell caps (user/packrt.h): tighter than the host prototype limits
# where fixed ring-3 state arrays demand it.
MAX = dict(layers=128, hidden=8192, ffn=65536, heads=256, head_dim=256,
           vocab=262144, ctx=131072, tensors=320, merges=1048576,
           token_len=1024)


class Bad(Exception):
    pass


def range_ok(off, length, size):
    return off <= size and length <= size - off


def overlap(a_off, a_len, b_off, b_len):
    return bool(a_len and b_len and a_off < b_off + b_len
                and b_off < a_off + a_len)


def validate(path, check_crc=False):
    d = open(path, "rb").read()
    n = len(d)
    if n < 128 or d[:8] != b"NOEMPACK":
        raise Bad("bad magic / too small")
    (version, hdr_size, arch, layers, hidden, ffn, heads, kv, head_dim,
     vocab, ctx) = struct.unpack_from("<11I", d, 8)
    rope, eps = struct.unpack_from("<2f", d, 52)
    tied, bos, eos, im_start, im_end = struct.unpack_from("<5I", d, 60)
    dir_off, = struct.unpack_from("<Q", d, 80)
    n_tensors, flags = struct.unpack_from("<2I", d, 88)
    tok_off, tok_len, man_off, man_len = struct.unpack_from("<4Q", d, 96)
    if version not in (1, 2) or hdr_size != 128:
        raise Bad("unsupported version/header")
    if arch not in (1, 2, 3, 4):
        raise Bad(f"arch {arch}")
    bert = arch == 2
    if not (1 <= layers <= (64 if bert else MAX["layers"])
            and 32 <= hidden <= MAX["hidden"] and hidden % 32 == 0
            and 32 <= ffn <= MAX["ffn"] and ffn % 32 == 0
            and 1 <= heads <= MAX["heads"]
            and 2 <= head_dim <= MAX["head_dim"]
            and 1 <= vocab <= MAX["vocab"]
            and 1 <= ctx <= (8192 if bert else MAX["ctx"])
            and 1 <= n_tensors <= MAX["tensors"]
            and bos < vocab and eos < vocab
            and math.isfinite(eps) and 0 < eps < 1):
        raise Bad("config out of range")
    if bert:
        if kv != heads or heads * head_dim != hidden:
            raise Bad("bert heads/head_dim/hidden mismatch")
        if flags & ~4 or (version == 1 and flags):
            raise Bad("bert flags")
    else:
        if not (1 <= kv <= heads and heads % kv == 0 and head_dim % 2 == 0
                and heads * head_dim <= 32768
                and (heads * head_dim) % 32 == 0
                and kv * head_dim <= 32768 and tied <= 1
                and im_start < vocab and im_end < vocab
                and math.isfinite(rope) and 0 < rope <= 1e9):
            raise Bad("decoder config out of range")
        allowed = {1: 0, 3: 1, 4: 2}[arch]
        if flags & ~allowed or (version == 1 and flags):
            raise Bad("decoder flags")
    dir_len = n_tensors * 80
    if (dir_off < 128 or tok_off < 128 or tok_off % 4
            or not range_ok(dir_off, dir_len, n)
            or not range_ok(tok_off, tok_len, n)
            or not range_ok(man_off, man_len, n)
            or (man_len and man_off < 128)
            or overlap(dir_off, dir_len, tok_off, tok_len)
            or overlap(dir_off, dir_len, man_off, man_len)
            or overlap(tok_off, tok_len, man_off, man_len)):
        raise Bad("section bounds/overlap")
    if man_len:
        try:
            json.loads(d[man_off:man_off + man_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise Bad(f"manifest not valid UTF-8 JSON: {e}")
    names = set()
    shapes = {}
    for i in range(n_tensors):
        e = d[dir_off + i * 80:dir_off + (i + 1) * 80]
        name = e[:32].split(b"\x00")[0]
        if (not name or len(name) == 32
                or any(c < 0x21 or c > 0x7E for c in name)):
            raise Bad(f"tensor {i} bad name")
        name = name.decode()
        if name in names:
            raise Bad(f"duplicate tensor {name}")
        names.add(name)
        dims = struct.unpack_from("<4I", e, 32)
        ndims, dtype = e[48], e[49]
        off, length, crc = struct.unpack_from("<QQI", e, 52)
        if (not range_ok(off, length, n) or off < 128
                or (dtype == 1 and off % 4)
                or overlap(off, length, dir_off, dir_len)
                or overlap(off, length, tok_off, tok_len)
                or overlap(off, length, man_off, man_len)):
            raise Bad(f"tensor {name} bounds/overlap")
        if ndims not in (1, 2) or any(
                not 1 <= dims[k] <= MAX["vocab"] for k in range(ndims)):
            raise Bad(f"tensor {name} dims")
        if dtype == 1:
            expect = dims[0] * (dims[1] if ndims == 2 else 1) * 4
        elif dtype in (0, 2):
            if ndims != 2 or dims[1] % 32:
                raise Bad(f"tensor {name} quantized shape")
            expect = dims[0] * (dims[1] // 32) * (34 if dtype == 0 else 18)
        else:
            raise Bad(f"tensor {name} dtype {dtype}")
        if length != expect:
            raise Bad(f"tensor {name} length {length} != {expect}")
        if check_crc and binascii.crc32(d[off:off + length]) & 0xFFFFFFFF != crc:
            raise Bad(f"tensor {name} CRC mismatch")
        shapes[name] = (dims[:ndims], dtype)
    # per-arch tensor shapes vs config (mirror model_init/bert_init)
    def expect(name, want_dims, quant):
        if name not in shapes:
            raise Bad(f"missing tensor {name}")
        dims, dtype = shapes[name]
        if dims != want_dims or (dtype not in (0, 2) if quant
                                 else dtype != 1):
            raise Bad(f"tensor {name} shape/dtype {dims}/{dtype} "
                      f"want {want_dims}/{'quant' if quant else 'f32'}")
    if bert:
        expect("embed.word", (vocab, hidden), True)
        for nm, min_rows in (("embed.pos", ctx), ("embed.type", 2)):
            if nm not in shapes or len(shapes[nm][0]) != 2 \
                    or shapes[nm][0][0] < min_rows \
                    or shapes[nm][0][1] != hidden \
                    or shapes[nm][1] not in (0, 2):
                raise Bad(f"tensor {nm} shape/dtype")
        expect("embed.norm_w", (hidden,), False)
        expect("embed.norm_b", (hidden,), False)
        for i in range(layers):
            p = f"L{i:02d}."
            for nm in ("q", "k", "v", "attn_out"):
                expect(p + nm, (hidden, hidden), True)
                expect(p + nm + "_b", (hidden,), False)
            expect(p + "attn_norm_w", (hidden,), False)
            expect(p + "attn_norm_b", (hidden,), False)
            expect(p + "ffn_in", (ffn, hidden), True)
            expect(p + "ffn_in_b", (ffn,), False)
            expect(p + "ffn_out", (hidden, ffn), True)
            expect(p + "ffn_out_b", (hidden,), False)
            expect(p + "ffn_norm_w", (hidden,), False)
            expect(p + "ffn_norm_b", (hidden,), False)
    else:
        q_dim, kv_dim = heads * head_dim, kv * head_dim
        expect("embed", (vocab, hidden), True)
        if not tied:
            expect("head", (vocab, hidden), True)
        expect("norm", (hidden,), False)
        for i in range(layers):
            p = f"L{i:02d}."
            expect(p + "attn_norm", (hidden,), False)
            expect(p + "ffn_norm", (hidden,), False)
            expect(p + "q", (q_dim, hidden), True)
            expect(p + "k", (kv_dim, hidden), True)
            expect(p + "v", (kv_dim, hidden), True)
            expect(p + "o", (hidden, q_dim), True)
            expect(p + "gate", (ffn, hidden), True)
            expect(p + "up", (ffn, hidden), True)
            expect(p + "down", (hidden, ffn), True)
            if flags & 1:
                expect(p + "q_b", (q_dim,), False)
                expect(p + "k_b", (kv_dim,), False)
                expect(p + "v_b", (kv_dim,), False)
            if flags & 2:
                expect(p + "q_norm", (head_dim,), False)
                expect(p + "k_norm", (head_dim,), False)
    # tokenizer
    tok_min = 16 + 1024 + (vocab + 1) * 4 + (vocab + 7) // 8
    if tok_len < tok_min:
        raise Bad("tokenizer section too small")
    tok_vocab, n_merges = struct.unpack_from("<2I", d, tok_off)
    if tok_vocab != vocab:
        raise Bad("tokenizer vocab mismatch")
    byte_ids = struct.unpack_from("<256I", d, tok_off + 16)
    offsets = struct.unpack_from(f"<{vocab + 1}I", d, tok_off + 16 + 1024)
    blob_start = tok_off + 16 + 1024 + (vocab + 1) * 4 + (vocab + 7) // 8
    if offsets[0] != 0 or any(
            offsets[i + 1] < offsets[i]
            or offsets[i + 1] - offsets[i] > MAX["token_len"]
            for i in range(vocab)):
        raise Bad("token offsets non-monotonic/too long")
    if not range_ok(blob_start - tok_off, offsets[vocab], tok_len):
        raise Bad("token blob out of bounds")
    if bert:
        blob = d[blob_start:blob_start + offsets[vocab]]
        toks = {blob[offsets[i]:offsets[i + 1]] for i in range(vocab)}
        if not {b"[CLS]", b"[SEP]", b"[UNK]"} <= toks:
            raise Bad("tokenizer lacks [CLS]/[SEP]/[UNK]")
    else:
        if n_merges > MAX["merges"]:
            raise Bad("merges count")
        if any(x != 0xFFFFFFFF and x >= vocab for x in byte_ids):
            raise Bad("byte_token_id out of range")
        if any(byte_ids[b] == 0xFFFFFFFF for b in (0xEF, 0xBF, 0xBD)):
            raise Bad("tokenizer lacks U+FFFD byte tokens")
        merges_off = blob_start + offsets[vocab]
        if not range_ok(merges_off - tok_off, n_merges * 12, tok_len):
            raise Bad("merges out of bounds")
        for r in range(n_merges):
            if any(x >= vocab for x in
                   struct.unpack_from("<3I", d, merges_off + r * 12)):
                raise Bad(f"merge {r} id out of range")
    return (f"arch={arch} v{version} flags={flags} layers={layers} "
            f"hidden={hidden} vocab={vocab} tensors={n_tensors}")


def main(argv):
    check_crc = "--crc" in argv
    paths = [a for a in argv[1:] if a != "--crc"]
    if not paths:
        print(__doc__)
        return 2
    rc = 0
    for p in paths:
        try:
            print(f"OK {p}: {validate(p, check_crc)}")
        except (Bad, OSError, struct.error) as e:
            print(f"REJECT {p}: {e}")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
