#!/usr/bin/env python3
"""Create a signed Noema update bundle disk image.
Format: 'NOEU' | version u32le | kernel_len u32le | reserved |
Ed25519 signature over header[0..16]||kernel | kernel image.
Write the output to a spare disk and attach it as primary slave;
in Noema: `update apply-disk`.
Usage: make_update.py <key.pem> <version e.g. 101> <kernel.bin> <bundle.img>"""
import struct
import subprocess
import sys
import tempfile
import os


def main():
    key_path, version, kernel_path, out_path = sys.argv[1:5]
    kernel = open(kernel_path, "rb").read()
    # v1.4 layout: kernel slot and signed-update backup slot are
    # both 1152 sectors (576 KiB); see docs/ARCHITECTURE.md s21
    if len(kernel) > 1152 * 512:
        sys.exit(f"kernel {len(kernel)} exceeds update slot {1152*512}")
    header = b"NOEU" + struct.pack("<III", int(version), len(kernel), 0)
    msg = header + kernel
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(msg)
        msg_path = tf.name
    sig_path = msg_path + ".sig"
    try:
        subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", key_path,
                        "-rawin", "-in", msg_path, "-out", sig_path],
                       check=True)
        sig = open(sig_path, "rb").read()
    finally:
        os.unlink(msg_path)
        if os.path.exists(sig_path):
            os.unlink(sig_path)
    assert len(sig) == 64, len(sig)
    bundle = header + sig + kernel
    bundle += b"\0" * ((512 - len(bundle) % 512) % 512)
    # pad to a 16 MiB disk image so it attaches like any Noema disk
    bundle += b"\0" * (16 * 1024 * 1024 - len(bundle))
    with open(out_path, "wb") as fh:
        fh.write(bundle)
    print(f"bundle: {out_path} version {version} kernel {len(kernel)} bytes")


if __name__ == "__main__":
    main()
