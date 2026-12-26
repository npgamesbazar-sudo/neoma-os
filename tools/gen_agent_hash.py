#!/usr/bin/env python3
"""Generate build/agent_hash.h: SHA-256 + size of agent cell blob.
Kernel verifies this hash before spawning the ring-3 agent cell
(disk extent LBA 9216)."""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
digest = hashlib.sha256(data).hexdigest() if data else ""
with open(dst, "w") as fh:
    fh.write('#define AGENT_SHA256_HEX "%s"\n' % digest)
    fh.write("#define AGENT_BYTES %d\n" % len(data))
print("agent hash header: %d bytes" % len(data))
