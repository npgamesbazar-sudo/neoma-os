#!/usr/bin/env python3
"""Convert OpenAI whisper-tiny.en safetensors -> Noema voice pack.

Source (pinned): https://huggingface.co/openai/whisper-tiny.en
revision 87c7102498dcde7456f24cfd30239ca606ed9063
  model.safetensors sha256 db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad
  vocab.json        sha256 3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7
  config.json       sha256 b5366317df280f79e6cc366f259f379674f81a8721d458acf2e00680ccb10b1d
Weights are MIT-licensed (OpenAI Whisper). Weights/pack live OUTSIDE
the git tree (default ~/workspace/noema-voice-packs/); only the JSON
manifest is written into models/.

Pack format "NOEMVOIC" v1 (see docs/VOICE_ASR.md, user/whisper.h):
  128B header, 80B tensor directory entries (same layout as packrt.h
  NOEMPACK: name[32], dims[4], ndims, dtype, u64 off, u64 len,
  u32 crc32), tensor blobs, tokenizer section, JSON manifest section.
  dtype 0=Q8_0 (32-weight blocks, f16 scale + 32 i8), 1=F32,
  2=Q4_0 (f16 scale + 16 nibbles, value=(nibble-8)*scale).
Quantization: Q8_0 for all matrices/positional embeddings, Q4_0 for
the tied token embedding (51864x384, the single largest tensor),
F32 for conv1 (240 cols, not a multiple of 32), biases, norms, and
the generated mel/DFT/Hann front-end tables. Result ~32MB (<40MB).
"""
import argparse, hashlib, json, math, os, struct, sys, urllib.request
import zlib
import numpy as np

REV = "87c7102498dcde7456f24cfd30239ca606ed9063"
BASE = f"https://huggingface.co/openai/whisper-tiny.en/resolve/{REV}"
FILES = {
    "model.safetensors": "db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad",
    "vocab.json": "3ba3c3109ff33976c4bd966589c11ee14fcaa1f4c9e5e154c2ed7f99d80709e7",
    "config.json": "b5366317df280f79e6cc366f259f379674f81a8721d458acf2e00680ccb10b1d",
}
D, HEADS, FFN, MEL, VOCAB = 384, 6, 1536, 80, 51864
ENC_L, DEC_L, SRC_POS, TGT_POS = 4, 4, 1500, 448
SOT, EOT, NOTS = 50257, 50256, 50362  # english-only layout, config.json


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def fetch(src_dir):
    os.makedirs(src_dir, exist_ok=True)
    for name, want in FILES.items():
        path = os.path.join(src_dir, name)
        if not os.path.exists(path):
            print(f"downloading {BASE}/{name}")
            urllib.request.urlretrieve(f"{BASE}/{name}", path)
        got = sha256(open(path, "rb").read())
        if got != want:
            sys.exit(f"SHA256 mismatch {name}: got {got} want {want}")
        print(f"{name}: sha256 ok")


def load_safetensors(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        assert meta["dtype"] == "F32", (name, meta)
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(raw[base + a:base + b],
                                  dtype="<f4").reshape(meta["shape"]).copy()
    return out


def q8_0(w):  # w [rows, cols], cols % 32 == 0 -> bytes
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    scale = np.max(np.abs(blocks), axis=2) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.rint(blocks / scale[:, :, None]), -127, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[:, :, :2] = scale.astype("<f2").view(np.uint8).reshape(rows, -1, 2)
    out[:, :, 2:] = q.view(np.uint8)
    return out.tobytes()


def q4_0(w):
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    scale = np.max(np.abs(blocks), axis=2) / 7.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.rint(blocks / scale[:, :, None]), -8, 7).astype(np.int8) + 8
    packed = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    out = np.empty((rows, cols // 32, 18), dtype=np.uint8)
    out[:, :, :2] = scale.astype("<f2").view(np.uint8).reshape(rows, -1, 2)
    out[:, :, 2:] = packed
    return out.tobytes()


def mel_filterbank():
    """librosa.filters.mel(sr=16000, n_fft=400, n_mels=80), slaney norm,
    replicated exactly (whisper's front-end table)."""
    def hz_to_mel(f):
        f_sp, min_log_hz = 200.0 / 3, 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return f / f_sp if f < min_log_hz else \
            min_log_mel + math.log(f / min_log_hz) / logstep

    def mel_to_hz(m):
        f_sp, min_log_hz = 200.0 / 3, 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return m * f_sp if m < min_log_mel else \
            min_log_hz * math.exp(logstep * (m - min_log_mel))

    fft_freqs = np.linspace(0, 8000, 201)
    mel_pts = np.linspace(hz_to_mel(0), hz_to_mel(8000), MEL + 2)
    hz_pts = np.array([mel_to_hz(m) for m in mel_pts])
    fb = np.zeros((MEL, 201), dtype=np.float64)
    for i in range(MEL):
        lo, ce, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((fft_freqs - lo) / (ce - lo),
                                         (hi - fft_freqs) / (hi - ce)))
        fb[i] *= 2.0 / (hi - lo)  # slaney enorm
    return fb.astype("<f4")


def byte_decoder():
    """GPT-2 bytes_to_unicode, inverted: unicode char -> byte value."""
    bs = list(range(ord("!"), ord("~") + 1)) + \
        list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def tokenizer_section(vocab, suppress):
    inv = {i: s for s, i in vocab.items()}
    dec = byte_decoder()
    offsets, blob = [0], bytearray()
    for i in range(VOCAB):
        if i < EOT:
            tok = inv[i]
            data = bytes(dec[c] for c in tok)
            assert 0 < len(data) <= 128, (i, tok)
        elif i == EOT:
            data = b"<|endoftext|>"
        else:
            data = b""  # specials/timestamps never detokenized
        blob += data
        offsets.append(len(blob))
    sec = struct.pack("<4I", VOCAB, len(suppress), 0, 0)
    sec += struct.pack(f"<{VOCAB + 1}I", *offsets)
    sec += bytes(blob)
    sec += struct.pack(f"<{len(suppress)}I", *suppress)
    return sec


def main():
    ap = argparse.ArgumentParser()
    home = os.path.expanduser("~")
    ap.add_argument("--src-dir", default=f"{home}/workspace/noema-voice-packs/src")
    ap.add_argument("--out", default=f"{home}/workspace/noema-voice-packs/whisper-tiny-en.noemvoice")
    ap.add_argument("--manifest", default=None,
                    help="also write manifest JSON here (models/whisper-tiny-en.pack.json)")
    args = ap.parse_args()

    fetch(args.src_dir)
    cfg = json.load(open(os.path.join(args.src_dir, "config.json")))
    assert (cfg["d_model"], cfg["encoder_layers"], cfg["decoder_layers"],
            cfg["vocab_size"], cfg["num_mel_bins"]) == (D, ENC_L, DEC_L, VOCAB, MEL)
    assert cfg["decoder_start_token_id"] == SOT and cfg["eos_token_id"] == EOT
    assert cfg["forced_decoder_ids"] == [[1, NOTS]]
    w = load_safetensors(os.path.join(args.src_dir, "model.safetensors"))
    vocab = json.load(open(os.path.join(args.src_dir, "vocab.json")))

    tensors = []  # (name, dims, dtype, bytes)

    def add(name, arr, dtype):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == 0:
            data = q8_0(arr)
        elif dtype == 2:
            data = q4_0(arr)
        else:
            data = arr.astype("<f4").tobytes()
        tensors.append((name, list(arr.shape), dtype, data))

    # front-end tables (generated, not learned)
    add("mel_fb", mel_filterbank(), 1)
    n = np.arange(400)
    add("hann", 0.5 - 0.5 * np.cos(2 * np.pi * n / 400), 1)  # periodic
    k = np.arange(201)[:, None]
    add("dft_cos", np.cos(2 * np.pi * k * n[None, :] / 400), 1)
    add("dft_sin", np.sin(2 * np.pi * k * n[None, :] / 400), 1)

    e = "model.encoder."
    add("enc.conv1.w", w[e + "conv1.weight"].reshape(D, MEL * 3), 1)
    add("enc.conv1.b", w[e + "conv1.bias"], 1)
    add("enc.conv2.w", w[e + "conv2.weight"].reshape(D, D * 3), 0)
    add("enc.conv2.b", w[e + "conv2.bias"], 1)
    add("enc.pos", w[e + "embed_positions.weight"], 0)
    add("enc.ln.w", w[e + "layer_norm.weight"], 1)
    add("enc.ln.b", w[e + "layer_norm.bias"], 1)

    def attn(prefix, src):
        for proj in ("q", "k", "v"):
            add(f"{prefix}.{proj}.w", w[src + f"{proj}_proj.weight"], 0)
            if src + f"{proj}_proj.bias" in w:  # q,v have bias; k none
                add(f"{prefix}.{proj}.b", w[src + f"{proj}_proj.bias"], 1)
        add(f"{prefix}.o.w", w[src + "out_proj.weight"], 0)
        add(f"{prefix}.o.b", w[src + "out_proj.bias"], 1)

    def block(prefix, src, cross):
        attn(prefix + ".attn", src + "self_attn.")
        add(prefix + ".ln1.w", w[src + "self_attn_layer_norm.weight"], 1)
        add(prefix + ".ln1.b", w[src + "self_attn_layer_norm.bias"], 1)
        if cross:
            attn(prefix + ".xattn", src + "encoder_attn.")
            add(prefix + ".ln2.w", w[src + "encoder_attn_layer_norm.weight"], 1)
            add(prefix + ".ln2.b", w[src + "encoder_attn_layer_norm.bias"], 1)
        add(prefix + ".fc1.w", w[src + "fc1.weight"], 0)
        add(prefix + ".fc1.b", w[src + "fc1.bias"], 1)
        add(prefix + ".fc2.w", w[src + "fc2.weight"], 0)
        add(prefix + ".fc2.b", w[src + "fc2.bias"], 1)
        add(prefix + ".ln3.w", w[src + "final_layer_norm.weight"], 1)
        add(prefix + ".ln3.b", w[src + "final_layer_norm.bias"], 1)

    for i in range(ENC_L):
        block(f"enc.l{i}", f"{e}layers.{i}.", cross=False)
    d = "model.decoder."
    add("tok_emb", w[d + "embed_tokens.weight"], 2)  # Q4_0, tied head
    add("dec.pos", w[d + "embed_positions.weight"], 0)
    add("dec.ln.w", w[d + "layer_norm.weight"], 1)
    add("dec.ln.b", w[d + "layer_norm.bias"], 1)
    for i in range(DEC_L):
        block(f"dec.l{i}", f"{d}layers.{i}.", cross=True)

    for name, dims, _, _ in tensors:
        assert len(name) < 32, name

    tok = tokenizer_section(vocab, cfg["suppress_tokens"])
    manifest = {
        "name": "whisper-tiny-en",
        "task": "asr",
        "arch": "whisper",
        "format": "noemvoice",
        "format_version": 1,
        "licence": "MIT (OpenAI Whisper weights; HF repo metadata tags apache-2.0)",
        "source": "https://huggingface.co/openai/whisper-tiny.en",
        "revision": REV,
        "source_safetensors_sha256": FILES["model.safetensors"],
        "quantization": "Q8_0 matrices/positions, Q4_0 tied token embedding, "
                        "F32 conv1/biases/norms/front-end tables; "
                        "tools/voice/convert_whisper.py",
        "config": {"d_model": D, "encoder_layers": ENC_L,
                   "decoder_layers": DEC_L, "heads": HEADS, "ffn": FFN,
                   "mel_bins": MEL, "vocab_size": VOCAB,
                   "max_source_positions": SRC_POS,
                   "max_target_positions": TGT_POS,
                   "sot_id": SOT, "eot_id": EOT, "notimestamps_id": NOTS},
        "languages": ["en"],
        "nepali": "unsupported (english-only model; no Nepali ASR claim)",
        "runtime_arena_bytes": 67108864,  # whisper_arena_needed(), 64 MiB
        "max_audio_seconds": 30,
    }
    # pack layout: header | tensor blobs (16B aligned) | tok | manifest | dir
    off = 128
    entries = []
    blobs = []
    for name, dims, dtype, data in tensors:
        pad = (-off) % 16
        blobs.append(b"\0" * pad)
        off += pad
        entries.append((name, dims, dtype, off, len(data),
                        zlib.crc32(data) & 0xFFFFFFFF))
        blobs.append(data)
        off += len(data)
    tok_off = off + ((-off) % 16)
    man_off = tok_off + len(tok)
    man_off += (-man_off) % 16
    dir_off = man_off + 4096  # manifest JSON padded to 4KiB slot
    # fill manifest pack fields after size known (dir size fixed)
    pack_len = dir_off + len(entries) * 80
    manifest["pack_file"] = os.path.basename(args.out)
    manifest["pack_bytes"] = pack_len
    man = json.dumps(manifest, indent=1, sort_keys=True).encode()
    assert len(man) <= 4096
    # sha256 cannot include itself in-pack; external manifest gets it below
    hdr = bytearray(128)
    hdr[0:8] = b"NOEMVOIC"
    struct.pack_into("<13I", hdr, 8, 1, 128, D, ENC_L, DEC_L, HEADS, FFN,
                     MEL, VOCAB, SRC_POS, TGT_POS, SOT, EOT)
    struct.pack_into("<I", hdr, 60, NOTS)
    struct.pack_into("<Q", hdr, 64, dir_off)
    struct.pack_into("<2I", hdr, 72, len(entries), 0)
    struct.pack_into("<4Q", hdr, 80, tok_off, len(tok), man_off, len(man))
    # header reserved slots: CRC32 of tokenizer / manifest sections
    struct.pack_into("<2I", hdr, 112, zlib.crc32(tok) & 0xFFFFFFFF,
                     zlib.crc32(man) & 0xFFFFFFFF)

    pack = bytearray(hdr)
    for b in blobs:
        pack += b
    pack += b"\0" * (tok_off - len(pack)) + tok
    pack += b"\0" * (man_off - len(pack)) + man
    pack += b"\0" * (dir_off - len(pack))
    for name, dims, dtype, o, ln, crc in entries:
        ent = bytearray(80)
        ent[0:len(name)] = name.encode()
        dims4 = dims + [0] * (4 - len(dims))
        struct.pack_into("<4I", ent, 32, *dims4)
        ent[48] = len(dims)
        ent[49] = dtype
        struct.pack_into("<2Q", ent, 52, o, ln)
        struct.pack_into("<I", ent, 68, crc)
        pack += ent
    assert len(pack) == pack_len

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "wb").write(pack)
    digest = sha256(bytes(pack))
    print(f"pack: {args.out}")
    print(f"pack_bytes: {len(pack)} ({len(pack)/1048576:.2f} MiB), "
          f"tensors: {len(entries)}")
    print(f"pack_sha256: {digest}")
    if args.manifest:
        manifest["pack_sha256"] = digest
        with open(args.manifest, "w") as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"manifest: {args.manifest}")


if __name__ == "__main__":
    main()
