#!/usr/bin/env python3
"""Generate build/voice_hash.h: SHA-256 + size of voice cell blob.
Kernel verifies this hash before spawning the ring-3 voice cell
(disk extent LBA 10240, like the QuickJS renderer at 12288)."""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
digest = hashlib.sha256(data).hexdigest() if data else ""
with open(dst, "w") as fh:
    fh.write('#define VOICE_SHA256_HEX "%s"\n' % digest)
    fh.write("#define VOICE_BYTES %d\n" % len(data))
print("voice hash header: %d bytes" % len(data))
