#!/usr/bin/env python3
"""Build noema-ai.img: core image + pack store v2 with open-model packs.

Packs are NOT in git (weights are large; licences Apache-2.0/MIT
with NOTICE in docs/MODELS.md). v1.6 "Many Minds" + v1.7 voice packs: the default is
ONE full sparse AI image bundling every pack (135M Q8/Q4, MiniLM,
360M, Qwen2.5-Coder, Qwen3-0.6B, bge-small, whisper-tiny-en,
g2p-dict, kitten-nano; ~1.30 GiB of packs) —
Sush's decision 2026-12-25. Bundling is not loading: the in-OS
router RAM budgets govern what actually loads per profile, and
`ai pull` remains for future optional models. This builder takes
.noempack files from $NOEMA_PACKS_DIR (default
../noema-openmind-prep/packs, ../noema-manyminds-prep/packs, then
./packs),
verifies each against the SHA-256 + size pinned in models/*.pack.json,
and writes the pack directory (LBA 16384) + extents into a sparse
copy of noema.img. A hash mismatch aborts the build.

Regenerate packs from pinned sources with tools/convert_pack.py /
tools/gguf_to_pack.py (see docs/MODELS.md for exact provenance).
Usage: make_ai_image.py [core.img] [out.img] [pack ...]
Default packs: all ten (full image). Pass pack names to build a
subset image instead.
"""
import hashlib
import json
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK_STORE_LBA = 16384
PACK_DIR_SECTORS = 16
PACK_EXTENT_LBA = PACK_STORE_LBA + PACK_DIR_SECTORS
ENTRY = struct.Struct("<32s12s16s12sIIIII32s16sII")  # 148 B, kernel struct
assert ENTRY.size == 148

# name -> (manifest, pack file, task, quant, params, ctx, ram_mib)
PACKS = {
    "smollm2-135m-q8": ("models/smollm2-135m-q8.pack.json",
                        "smollm2-135m-instruct.noempack",
                        "chat", "q8_0", 134515008, 8192, 175),
    "smollm2-135m-q4": ("models/smollm2-135m-q4.pack.json",
                        "smollm2-135m-instruct-gguf-q4_0.noempack",
                        "chat", "q4-imatrix", 134515008, 8192, 119),
    "all-minilm-l6-v2": ("models/all-minilm-l6-v2.pack.json",
                         "all-minilm-l6-v2.noempack",
                         "embed", "q8_0", 22713728, 512, 28),
    "smollm2-360m-q4": ("models/smollm2-360m-q4.pack.json",
                        "smollm2-360m-instruct-gguf-q4_0.noempack",
                        "chat", "q4-imatrix", 361821120, 2048, 303),
    "qwen2.5-coder-0.5b-q4": ("models/qwen2.5-coder-0.5b-q4.pack.json",
                              "qwen2.5-coder-0.5b-instruct-gguf-q4_0.noempack",
                              "code", "q4-imatrix", 494032768, 2048, 364),
    "qwen3-0.6b-q4": ("models/qwen3-0.6b-q4.pack.json",
                      "qwen3-0.6b-gguf-q4_0.noempack",
                      # ram = kv8 ctx1024 profile (407+58); router
                      # accounts 523 at ctx2048. ctx field = max.
                      "chat", "q4-imatrix", 751632384, 2048, 465),
    "bge-small-en-v1.5": ("models/bge-small-en-v1.5.pack.json",
                          "bge-small-en-v1.5-q8_0.noempack",
                          "embed", "q8_0", 33212160, 512, 38),
    # v1.7 Voice & Language: English ASR + TTS dictionary packs.
    # Bundled in the full AI image like the model packs; the voice
    # cell blob itself is in every core image (LBA 10240).
    "whisper-tiny-en": ("models/whisper-tiny-en.pack.json",
                        "whisper-tiny-en.noemvoice",
                        "transcribe", "q8/q4", 39000000, 448, 96),
    "g2p-dict": ("models/g2p-dict.pack.json",
                 "g2p.dict.bin",
                 "speak", "dict", 0, 0, 8),
    # v1.8.1 Kitten nano native TTS (single NKIT1 blob).
    "kitten-nano": ("models/kitten-nano.pack.json",
                    "kitten-nano.noemvoice",
                    "speak", "int8/fp16", 15000000, 0, 128),
    # Kokoro quality voice: catalogue-optional, NOT in the
    # default bundle (see OPTIONAL below); name it explicitly.
    "kokoro-82m": ("models/kokoro-82m.pack.json",
                   "kokoro-82m.noemvoice",
                   "speak", "int8/fp16", 82000000, 0, 640),
}
OPTIONAL = {"kokoro-82m"}


def fnv1a(data):
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def find_pack(filename):
    candidates = []
    env = os.environ.get("NOEMA_PACKS_DIR")
    if env:
        candidates.append(env)
    candidates += [os.path.join(ROOT, "..", "noema-openmind-prep", "packs"),
                   os.path.join(ROOT, "..", "noema-manyminds-prep", "packs"),
                   os.path.join(ROOT, "..", "noema-voice-packs"),
                   os.path.join(ROOT, "packs")]
    for d in candidates:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    raise SystemExit(
        f"pack file {filename} not found in {candidates}; "
        "set NOEMA_PACKS_DIR or regenerate (docs/MODELS.md)")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    core = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "noema.img")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "noema-ai.img")
    names = sys.argv[3:] or [n for n in PACKS if n not in OPTIONAL]
    entries = []
    blobs = []
    lba = PACK_EXTENT_LBA
    for name in names:
        if name not in PACKS:
            raise SystemExit(f"unknown pack {name} (known: {list(PACKS)})")
        manifest_rel, filename, task, quant, params, ctx, ram = PACKS[name]
        manifest = json.load(open(os.path.join(ROOT, manifest_rel)))
        path = find_pack(filename)
        size = os.path.getsize(path)
        if size != manifest["pack_bytes"]:
            raise SystemExit(f"{name}: size {size} != manifest "
                             f"{manifest['pack_bytes']}")
        digest = sha256_file(path)
        if digest != manifest["pack_sha256"]:
            raise SystemExit(f"{name}: SHA-256 mismatch\n  got      {digest}\n"
                             f"  expected {manifest['pack_sha256']}")
        print(f"pack {name}: {size} bytes sha256 verified")
        entries.append(ENTRY.pack(
            name.encode(), task.encode(),
            manifest["licence"].encode(), quant.encode(),
            size, lba, params, ctx, ram,
            bytes.fromhex(digest),
            manifest.get("revision", "")[:15].encode(), 1, 0))
        blobs.append((lba, path, size))
        lba += (size + 511) // 512
    total_sectors = lba
    # round up to 16 MiB, plus 32 MiB headroom so `ai pull` has
    # somewhere to install additional packs
    total_bytes = ((total_sectors * 512 + (16 << 20) - 1) // (16 << 20)) * (16 << 20)
    total_bytes += 32 << 20
    with open(core, "rb") as fh:
        core_data = fh.read()
    with open(out, "wb") as fh:
        fh.write(core_data)
        fh.truncate(total_bytes)
        # directory: header sector + entries (zero-padded to 32)
        dir_blob = b"".join(entries)
        dir_blob += b"\0" * (32 * ENTRY.size - len(dir_blob))
        header = struct.pack("<IIII", 0x50454F4E, 1, len(entries),
                             fnv1a(dir_blob))
        fh.seek(PACK_STORE_LBA * 512)
        fh.write(header + b"\0" * (512 - len(header)))
        fh.write(dir_blob)
        for extent_lba, path, size in blobs:
            fh.seek(extent_lba * 512)
            with open(path, "rb") as src:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            print(f"  {path} -> LBA {extent_lba} ({size} bytes)")
    print(f"ai image: {out} {total_bytes // 1048576} MiB, "
          f"{len(entries)} packs, pack store at LBA {PACK_STORE_LBA}")


if __name__ == "__main__":
    main()
