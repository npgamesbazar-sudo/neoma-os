#!/usr/bin/env python3
"""Deterministic release packaging: manifest with SHA-256 of every
shipped file + sorted tarball with fixed mtime/owners. The update
signing private key (build/) is never included.
Usage: release.py <version> <out.tar.gz>"""
import hashlib
import io
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"build", "__pycache__", ".git", "checkpoints", "packs",
             "target", "testdata"}  # cargo artifacts + ai-services fixtures
SKIP_FILES = {"update_key.pem", "noema-ai.img",
              "RELEASE-MANIFEST.sha256"}  # regenerated below; self-hash impossible
# no weights, no private keys/certs (test suites regenerate ephemeral
# throwaway TLS certs on demand)
SKIP_SUFFIXES = (".noempack", ".gguf", ".safetensors", ".pem", ".key",
                 ".noemvoice", ".onnx")  # voice weights never ship


def collect():
    paths = []
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            if name in SKIP_FILES or name.endswith(".pyc") or \
                    name.endswith(SKIP_SUFFIXES):
                continue
            full = os.path.join(base, name)
            paths.append(os.path.relpath(full, ROOT))
    return sorted(paths)


def main():
    version, out = sys.argv[1], sys.argv[2]
    paths = collect()
    manifest = []
    for rel in paths:
        data = open(os.path.join(ROOT, rel), "rb").read()
        manifest.append(f"{hashlib.sha256(data).hexdigest()}  {rel}")
    manifest_text = (f"# Noema {version} release manifest\n" +
                     "\n".join(manifest) + "\n")
    with tarfile.open(out, "w:gz", compresslevel=9) as tar:
        for rel in paths:
            data = open(os.path.join(ROOT, rel), "rb").read()
            info = tarfile.TarInfo(f"noema-os/{rel}")
            info.size = len(data)
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
        data = manifest_text.encode()
        info = tarfile.TarInfo("noema-os/RELEASE-MANIFEST.sha256")
        info.size = len(data)
        info.mtime = 0
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(data))
    size = os.path.getsize(out)
    print(f"release: {out} {size} bytes, {len(paths)+1} entries, "
          f"manifest sha256 {hashlib.sha256(manifest_text.encode()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
