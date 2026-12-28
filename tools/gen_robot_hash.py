#!/usr/bin/env python3
"""Generate build/robot_hash.h: SHA-256 (byte array) + size of robot
cell blob. Kernel verifies before spawning the ring-3 robot cell
(disk extent LBA 8704, like the voice cell at 10240)."""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
digest = hashlib.sha256(data).digest() if data else bytes(32)
with open(dst, "w") as fh:
    fh.write("static const unsigned char ROBOT_SHA256[32]={%s};\n"
             % ",".join(str(b) for b in digest))
    fh.write("#define ROBOT_BYTES %d\n" % len(data))
print("robot hash header: %d bytes" % len(data))
