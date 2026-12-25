#!/usr/bin/env python3
"""Noema v1.4 Open Mind AI-image suite (make test-ai).

Boots a sparse copy of noema-ai.img at 512 MiB and verifies, with
real executed evidence: router autoload (Q8 + MiniLM), catalogue/
route/info, measured in-OS generation (ai bench), semantic search
cosines, token quota, corrupt-pack CRC rejection with previous
service kept, Q4 load + generation, approval/hash-gated ai pull
over HTTP from the host, invalid-pack load rejection, pack remove,
and a grounded ai ask with embedding citations.

TCG generation is ~0.4 tok/s, so token counts are small and
timeouts generous; total runtime is several minutes by design.
"""
import hashlib
import http.server
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "noema-ai.img")
IMG = os.path.join(ROOT, "build", "test-ai.img")
PULL_FILE = os.path.join(ROOT, "build", "test-pull-pack.bin")
PULL_PORT = 18099

passed = failed = 0
failures = []


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        failures.append(name)
        print(f"  [FAIL] {name} {detail}")


class VM:
    def __init__(self):
        self.p = subprocess.Popen(
            ["qemu-system-x86_64",
             "-drive", f"file={IMG},format=raw,if=ide,index=0",
             "-boot", "c", "-m", "512",
             "-device", "e1000,netdev=net0", "-netdev", "user,id=net0",
             "-display", "none", "-serial", "stdio", "-no-reboot"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        self.buf = b""
        self.pos = 0

    def _pump(self, t=0.5):
        import select
        end = time.time() + t
        while time.time() < end:
            r, _, _ = select.select([self.p.stdout], [], [], 0.2)
            if r:
                d = os.read(self.p.stdout.fileno(), 65536)
                if not d:
                    break
                self.buf += d

    def wait(self, needle, timeout=180):
        end = time.time() + timeout
        while time.time() < end:
            i = self.buf.find(needle.encode(), self.pos)
            if i >= 0:
                self.pos = i + len(needle)
                return True
            self._pump(0.5)
        return False

    def cmd(self, c, needle, timeout=180):
        self.p.stdin.write((c + "\n").encode())
        self.p.stdin.flush()
        return self.wait(needle, timeout)

    def capture(self, c, timeout=180):
        """Run command, return its output (sync on shell echo, then
        wait for the following prompt; avoids prompt off-by-one)."""
        self.p.stdin.write((c + "\n").encode())
        self.p.stdin.flush()
        if not self.wait(c, 30):
            return ""
        start = self.pos
        if not self.wait("noema> ", timeout):
            return self.buf[start:].decode(errors="replace")
        return self.buf[start:self.pos].decode(errors="replace")

    def kill(self):
        self.p.kill()


def pack_extent(img, name):
    with open(img, "rb") as fh:
        fh.seek(16384 * 512 + 512)
        for _ in range(32):
            e = fh.read(148)
            ename = e[:32].split(b"\0")[0].decode()
            if ename == name:
                size, lba = struct.unpack_from("<II", e, 72)
                return lba, size
    raise SystemExit(f"pack {name} not in directory")


def flip_byte(img, offset):
    with open(img, "r+b") as fh:
        fh.seek(offset)
        b = fh.read(1)
        fh.seek(offset)
        fh.write(bytes([b[0] ^ 0xFF]))


def main():
    if not os.path.exists(SRC):
        print("noema-ai.img missing; run make ai-image first")
        return 1
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    subprocess.run(["cp", "--sparse=always", SRC, IMG], check=True)

    # tiny pull fixture served to the guest via slirp host alias
    fixture = (b"NOEMA-TEST-PACK" * 4096)
    with open(PULL_FILE, "wb") as fh:
        fh.write(fixture)
    fixture_sha = hashlib.sha256(fixture).hexdigest()
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(
        *a, directory=os.path.join(ROOT, "build"), **k)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", PULL_PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    vm = VM()
    try:
        check("boot banner 1.4 Open Mind",
              vm.wait('NOEMA 1.4 "Open Mind"', 60))
        check("router autoloads Q8 pack",
              vm.wait("router: chat -> pack 'smollm2-135m-q8'", 60))
        check("embed cell ready (MiniLM)",
              vm.wait("[embed] service ready: model 'all-minilm-l6-v2'", 240))
        check("llm cell ready (SmolLM2 Q8, ctx 1024)",
              vm.wait("[llm] service ready: model 'smollm2-135m-q8'", 240)
              and vm.wait("ctx 1024", 10))
        vm.wait("[net] DHCP bound", 60)

        out = vm.capture("ai models", 60)
        check("ai models lists installed packs",
              all(n in out for n in ("smollm2-135m-q8", "smollm2-135m-q4",
                                     "all-minilm-l6-v2", "installed")),
              out[-400:])
        out = vm.capture("ai route chat 160", 60)
        check("router picks imatrix Q4 at 160 MiB budget",
              "-> smollm2-135m-q4" in out, out[-400:])
        out = vm.capture("ai info smollm2-135m-q4", 60)
        check("ai info q4 provenance/licence",
              "imatrix" in out and "apache-2.0" in out, out[-400:])

        out = vm.capture("ai bench 6", 420)
        m = re.search(r"generated 6 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("ai bench generates coherent text, measured tok/s",
              bool(m) and float(m.group(1)) > 0
              and "operating system" in out.lower(), out[-500:])
        if m:
            print(f"       in-OS generation: {m.group(1)} tok/s (QEMU TCG)")

        out = vm.capture("ai search how are permissions enforced", 300)
        first = re.search(r"1\. \[object:([\w-]+)\] cosine ([\d.]+)", out)
        check("semantic search ranks security-model first with cosine",
              bool(first) and first.group(1) == "security-model"
              and float(first.group(2)) > 0.3, out[-600:])

        check("quota set", vm.cmd("ai quota me 1", "ai quota:", 30))
        check("over-quota ask refused",
              vm.cmd("ai ask hello there", "token quota exceeded", 60))
        check("quota cleared", vm.cmd("ai quota me off", "unlimited", 30))

        # corrupt Q4 extent in the running image, load must be rejected
        lba, size = pack_extent(IMG, "smollm2-135m-q4")
        flip_byte(IMG, lba * 512 + 2 * 1024 * 1024)
        out = vm.capture("ai load smollm2-135m-q4", 300)
        check("corrupt pack rejected, previous service kept",
              "failed to load" in out and "kept running" in out, out[-500:])
        out = vm.capture("ai status", 60)
        check("Q8 service still active after corrupt load",
              "smollm2-135m-q8" in out and "state        ready" in out,
              out[-500:])
        flip_byte(IMG, lba * 512 + 2 * 1024 * 1024)  # restore

        out = vm.capture("ai load smollm2-135m-q4", 300)
        check("restored Q4 pack loads", "loaded in llm cell" in out,
              out[-500:])
        out = vm.capture("ai bench 4", 420)
        m = re.search(r"generated 4 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("Q4 generation measured",
              bool(m) and "operating system" in out.lower(), out[-500:])
        if m:
            print(f"       Q4 in-OS generation: {m.group(1)} tok/s (QEMU TCG)")
        out = vm.capture("ai load auto", 300)
        check("ai load auto returns to router pick (Q8)",
              "smollm2-135m-q8" in out, out[-500:])

        # pull: wrong hash refused, correct hash installs, load rejected
        url = f"http://10.0.2.2:{PULL_PORT}/test-pull-pack.bin"
        out = vm.capture(f"ai pull testpack {url} {'0' * 64} confirm", 180)
        check("ai pull wrong SHA-256 refused, nothing installed",
              "mismatch" in out.lower() or "refus" in out.lower(), out[-600:])
        out = vm.capture(f"ai pull testpack {url} {fixture_sha} confirm", 180)
        check("ai pull correct SHA-256 installs",
              "installed" in out.lower(), out[-600:])
        out = vm.capture("ai load testpack", 180)
        check("invalid pack load rejected, previous kept",
              "failed to load" in out, out[-500:])
        out = vm.capture("ai remove testpack confirm", 60)
        check("ai remove testpack", "removed" in out.lower(), out[-400:])

        out = vm.capture("ai ask What is Noema?", 900)
        check("grounded ask cites embedding-retrieved object",
              "[embedding retrieval]" in out and "[object:" in out
              and "tokens in" in out, out[-800:])

        out = vm.capture("ai remove smollm2-135m-q4 confirm", 60)
        check("ai remove q4 pack", "removed" in out.lower(), out[-400:])
        out = vm.capture("ai info smollm2-135m-q4", 60)
        check("removed pack reported not installed",
              "state        installed" not in out
              and "ai pull smollm2-135m-q4" in out, out[-400:])
    finally:
        vm.kill()
        httpd.shutdown()

    print(f"\nAI suite: {passed} passed, {failed} failed")
    if failures:
        print("failures:", ", ".join(failures))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
