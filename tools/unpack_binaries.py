#!/usr/bin/env python3
"""Restore binary assets (model weights, prebuilt WASM, screenshots)
that are stored base64-encoded (*.b64) because they were pushed through
a text-only channel. Run once after cloning: python3 tools/unpack_binaries.py
"""
import base64, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
count = 0
for base, dirs, files in os.walk(ROOT):
    if ".git" in dirs:
        dirs.remove(".git")
    for name in files:
        if name.endswith(".b64"):
            src = os.path.join(base, name)
            dst = src[:-4]
            with open(src, "rb") as fh:
                data = base64.b64decode(fh.read())
            with open(dst, "wb") as fh:
                fh.write(data)
            count += 1
            print("restored", os.path.relpath(dst, ROOT), len(data), "bytes")
print(f"{count} binary files restored")
