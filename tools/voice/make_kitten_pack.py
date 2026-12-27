#!/usr/bin/env python3
"""Assemble the kitten-nano single-blob pack (NKIT1) from the
prep section packs: model NKTP1 (int8/fp16, 14.08 MB) + voices
NKTV1 (8 voices, 1.64 MB) + g2p NKTG1 (CMUdict, 2.21 MB).
Each section carries its SHA-256 in the header; the cell verifies
all three before dequantizing, and the whole-pack SHA-256 is
pinned in models/kitten-nano.pack.json (verified by ai pull /
make_ai_image). Weights are never committed: output goes to the
packs directory (default ~/workspace/noema-voice-packs).

Provenance: KittenTTS nano 0.8 weights Apache-2.0 (KittenML),
converted offline by prep pack.py; voices from the same release;
G2P dictionary CMUdict BSD-style. See docs/VOICE_TTS.md.
Usage: make_kitten_pack.py [prep_kitten_dir] [out_file]"""
import hashlib
import os
import struct
import sys

PREP = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/workspace/noema-v18-prep/kitten")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/workspace/noema-voice-packs/kitten-nano.noemvoice")

SECTIONS = [("model", "kitten.pack", b"NKTP1"),
            ("voices", "voices.pack", b"NKTV1"),
            ("g2p", "g2p.pack", b"NKTG1")]


def main():
    blobs = []
    for name, fn, magic in SECTIONS:
        data = open(os.path.join(PREP, fn), "rb").read()
        assert data[:5] == magic, (fn, data[:5])
        blobs.append((name, data))
    header_len = 12 + len(blobs) * 56
    off = header_len
    entries = b""
    body = b""
    for name, data in blobs:
        entries += struct.pack("<16sII32s", name.encode(), off,
                               len(data), hashlib.sha256(data).digest())
        body += data
        off += len(data)
    pack = b"NKIT1\0\0\0" + struct.pack("<I", len(blobs)) + entries + body
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as fh:
        fh.write(pack)
    print(f"{OUT}: {len(pack)} bytes")
    print(f"sha256 {hashlib.sha256(pack).hexdigest()}")
    for name, data in blobs:
        print(f"  {name}: {len(data)} bytes "
              f"sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
