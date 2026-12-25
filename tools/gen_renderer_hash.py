#!/usr/bin/env python3
"""Generate build/renderer_hash.h: SHA-256 + size of renderer cell.
Kernel verifies this hash before spawning the QuickJS renderer."""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
digest = hashlib.sha256(data).hexdigest() if data else ""
with open(dst, "w") as fh:
    fh.write('#define RENDERER_SHA256_HEX "%s"\n' % digest)
    fh.write("#define RENDERER_BYTES %d\n" % len(data))
print("renderer hash header: %d bytes" % len(data))
