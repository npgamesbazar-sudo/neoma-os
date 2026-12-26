#!/usr/bin/env python3
"""Noema v1.6 "Many Minds" AI-image suite (make test-ai).

Boots sparse copies of the full noema-ai.img (all seven packs
bundled) at three RAM profiles, real executed evidence:
  512 MiB: router autoloads 360M chat + bge CLS embed, route
    verdicts per profile budget, measured 360M generation, bge
    semantic search, token quota, corrupt v2 Coder pack CRC
    rejection with previous service restored, Coder load + bench
    (attention biases), 135M-Q4 load + bench, approval/hash-gated
    ai pull, invalid-pack rejection, remove, grounded ask with
    bge citations.
  768 MiB: router autoloads Qwen3 kv8 ctx2048 (QK-norm, empty
    think-block prefix: no <think> in output) + bge, measured bench,
    eff RAM 523 displayed not stale store-dir 631.
  640 MiB: budget 544 autoloads Qwen3 kv8 ctx1024 (ctx2048 spawn
    needs total >=736), measured bench. 512-total (budget 416)
    still routes 360M; chat budget 512 picks Qwen3 ram 465.
  256 MiB: router autoloads 135M imatrix Q4 + bge, measured bench.
TCG generation on big packs is ~0.1 tok/s class: token counts
small, timeouts generous, runtime many minutes by design. Each
profile gets a fresh image copy.
"""
import binascii
import hashlib
import json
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
IMG = os.path.join(ROOT, "build", "test-ai-512.img")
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
    def __init__(self, img=IMG, mem=512):
        self.p = subprocess.Popen(
            ["qemu-system-x86_64",
             "-drive", f"file={img},format=raw,if=ide,index=0",
             "-boot", "c", "-m", str(mem),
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
        self.p.wait()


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


def pack_first_tensor_offset(img, name):
    """Byte offset (from pack start) of the first tensor's data,
    via the pack header + tensor directory. Corruption tests must
    flip tensor data (CRC-covered), not tokenizer bytes: a flip
    at a fixed 2 MiB lands in the Qwen tokenizer section and the
    pack legitimately still loads."""
    lba, _size = pack_extent(img, name)
    with open(img, "rb") as fh:
        fh.seek(lba * 512 + 80)
        dir_off, = struct.unpack("<Q", fh.read(8))
        fh.seek(lba * 512 + dir_off + 52)
        off, = struct.unpack("<Q", fh.read(8))
    return lba, off


def set_store_ram(img, name, ram):
    """Rewrite a pack's store-directory ram_mib (entry offset 88).
    KV8 regression: pre-1.7.1 AI images carry Qwen3 ram 631 on
    disk; router/display must override via catalogue eff RAM
    (465/523), so the suite forces the stale value back in."""
    with open(img, "r+b") as fh:
        fh.seek(16384 * 512 + 512)
        dir_blob = bytearray(fh.read(32 * 148))
        for i in range(32):
            e = dir_blob[i * 148:(i + 1) * 148]
            if e[:32].split(b"\0")[0].decode() == name:
                struct.pack_into("<I", dir_blob, i * 148 + 88, ram)
                fh.seek(16384 * 512 + 512)
                fh.write(dir_blob)
                h = 2166136261
                for b in dir_blob:
                    h = ((h ^ b) * 16777619) & 0xFFFFFFFF
                fh.seek(16384 * 512 + 12)  # header checksum field
                fh.write(struct.pack("<I", h))
                return
    raise SystemExit(f"pack {name} not in directory")


def flip_byte(img, offset):
    with open(img, "r+b") as fh:
        fh.seek(offset)
        b = fh.read(1)
        fh.seek(offset)
        fh.write(bytes([b[0] ^ 0xFF]))


def tiny_llama_pack():
    """Minimal structurally-valid llama pack (1 layer, hidden 64,
    vocab 300, tied) for the ai pull install path: hash-valid
    garbage must now be refused at install by the kernel pack
    validator, and a valid pack must install + load. Synthetic
    pattern weights, not a trained model."""
    def align(x, a=64):
        return (x + a - 1) // a * a
    def q8(rows, cols, seed):
        out = bytearray()
        for r in range(rows):
            for b in range(cols // 32):
                out += struct.pack("<e", 0.01)
                out += bytes(((seed + r * 7 + b * 13 + i) % 15) - 7 & 0xFF
                             for i in range(32))
        return bytes(out)
    def f32(n, v):
        return struct.pack(f"<{n}f", *([v] * n))
    H, FFN, VOCAB, CTX, HD = 64, 64, 300, 64, 32
    toks = [bytes([i]) for i in range(256)]
    toks += [b"<|im_start|>", b"<|im_end|>", b"<think>", b"</think>",
             b"Hello", b" world", b"the", b"ing", b"er", b"Hello world"]
    while len(toks) < VOCAB:
        toks.append(b"tok%d" % len(toks))
    offsets, blob = [0], bytearray()
    for t in toks:
        blob += t
        offsets.append(len(blob))
    merges = [(72, 101, 260), (260, 108, 261)]
    tok = struct.pack("<4I", VOCAB, len(merges), 0, 0)
    tok += struct.pack("<256I", *range(256))
    tok += struct.pack(f"<{VOCAB + 1}I", *offsets)
    bitmap = bytearray((VOCAB + 7) // 8)
    for sid in (256, 257, 258, 259):
        bitmap[sid // 8] |= 1 << (sid % 8)
    tok += bytes(bitmap) + bytes(blob)
    for a, b, m in merges:
        tok += struct.pack("<3I", a, b, m)
    tensors = [("embed", (VOCAB, H), 0, q8(VOCAB, H, 1)),
               ("norm", (H,), 1, f32(H, 1.0)),
               ("L00.attn_norm", (H,), 1, f32(H, 1.0)),
               ("L00.q", (64, H), 0, q8(64, H, 2)),
               ("L00.k", (32, H), 0, q8(32, H, 3)),
               ("L00.v", (32, H), 0, q8(32, H, 4)),
               ("L00.o", (H, 64), 0, q8(H, 64, 5)),
               ("L00.ffn_norm", (H,), 1, f32(H, 1.0)),
               ("L00.gate", (FFN, H), 0, q8(FFN, H, 6)),
               ("L00.up", (FFN, H), 0, q8(FFN, H, 7)),
               ("L00.down", (H, FFN), 0, q8(H, FFN, 8))]
    manifest = json.dumps({"name": "tiny-pull-fixture"},
                          sort_keys=True).encode()
    dir_off = 128
    tok_off = align(dir_off + len(tensors) * 80)
    man_off = align(tok_off + len(tok))
    data_off = align(man_off + len(manifest))
    out = bytearray(data_off)
    entries, pos = [], data_off
    for name, dims, dtype, data in tensors:
        pos = align(pos)
        if len(out) < pos:
            out += b"\x00" * (pos - len(out))
        entries.append((name, dims, dtype, pos, len(data),
                        binascii.crc32(data) & 0xFFFFFFFF))
        out += data
        pos += len(data)
    out[tok_off:tok_off + len(tok)] = tok
    out[man_off:man_off + len(manifest)] = manifest
    for i, (name, dims, dtype, off, length, crc) in enumerate(entries):
        d = list(dims) + [0] * (4 - len(dims))
        out[dir_off + i * 80:dir_off + (i + 1) * 80] = struct.pack(
            "<32s4IBBHQQIII", name.encode(), *d, len(dims), dtype, 0,
            off, length, crc, 0, 0)
    out[0:128] = struct.pack(
        "<8s11I2f5IQ2I4Q", b"NOEMPACK", 1, 128, 1, 1, H, FFN, 2, 1,
        HD, VOCAB, CTX, 10000.0, 1e-6, 1, 256, 257, 256, 257,
        dir_off, len(tensors), 0, tok_off, len(tok),
        man_off, len(manifest))
    return bytes(out)


def main():
    if not os.path.exists(SRC):
        print("noema-ai.img missing; run make ai-image first")
        return 1
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    subprocess.run(["cp", "--sparse=always", SRC, IMG], check=True)
    set_store_ram(IMG, "qwen3-0.6b-q4", 631)  # stale pre-kv8 store dir

    # tiny pull fixture served to the guest via slirp host alias
    fixture = (b"NOEMA-TEST-PACK" * 4096)
    with open(PULL_FILE, "wb") as fh:
        fh.write(fixture)
    fixture_sha = hashlib.sha256(fixture).hexdigest()
    valid = tiny_llama_pack()
    with open(os.path.join(ROOT, "build", "test-pull-valid.bin"),
              "wb") as fh:
        fh.write(valid)
    valid_sha = hashlib.sha256(valid).hexdigest()
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(
        *a, directory=os.path.join(ROOT, "build"), **k)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", PULL_PORT), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    vm = VM()
    try:
        check("boot banner 1.7 Voice & Language",
              vm.wait('NOEMA 1.7 "Voice & Language"', 60))
        check("router autoloads 360M chat at 512 MiB",
              b"router: chat -> pack 'smollm2-360m-q4'" in vm.buf
              or vm.wait("router: chat -> pack 'smollm2-360m-q4'", 300))
        check("embed cell ready (bge, CLS pool)",
              vm.wait("[embed] service ready: model 'bge-small-en-v1.5'", 300)
              and vm.wait("cls-pool", 10))
        check("llm cell ready (360M, ctx 1024)",
              vm.wait("[llm] service ready: model 'smollm2-360m-q4'", 900)
              and vm.wait("ctx 1024", 10))
        vm.wait("[net] DHCP bound", 60)

        out = vm.capture("ai models", 60)
        check("ai models lists all nine bundled packs",
              all(n in out for n in ("smollm2-135m-q8", "smollm2-135m-q4",
                                     "all-minilm-l6-v2", "smollm2-360m-q4",
                                     "qwen2.5-coder-0.5b-q4", "qwen3-0.6b-q4",
                                     "bge-small-en-v1.5", "whisper-tiny-en",
                                     "g2p-dict", "installed")),
              out[-400:])
        check("kv8: ai models shows Qwen3 eff RAM 465 not stale 631",
              bool(re.search(r"qwen3-0\.6b-q4.*~465 MiB RAM", out))
              and "631" not in out, out[-600:])
        out = vm.capture("ai route chat 160", 60)
        check("router: 256-profile budget picks 135M-Q4",
              "-> smollm2-135m-q4" in out, out[-400:])
        out = vm.capture("ai route code 416", 60)
        check("router: 512-profile code picks Coder",
              "-> qwen2.5-coder-0.5b-q4" in out, out[-400:])
        out = vm.capture("ai route chat 416", 60)
        check("kv8: 512-total budget 416 still picks 360M not Qwen3",
              "-> smollm2-360m-q4" in out
              and "qwen3-0.6b-q4" in out
              and "over RAM budget" in out, out[-600:])
        out = vm.capture("ai route chat 512", 60)
        check("kv8: chat budget 512 picks Qwen3 ram 465 candidate",
              "-> qwen3-0.6b-q4" in out
              and bool(re.search(r"qwen3-0\.6b-q4\s+installed ram 465 MiB"
                                 r" rank \d+: candidate", out)),
              out[-600:])
        out = vm.capture("ai route chat 544", 60)
        check("kv8: chat budget 544 picks Qwen3 ram 523 ctx2048 profile",
              "-> qwen3-0.6b-q4" in out
              and bool(re.search(r"qwen3-0\.6b-q4\s+installed ram 523 MiB"
                                 r" rank \d+: candidate", out)),
              out[-600:])
        out = vm.capture("ai route chat 672", 60)
        check("router: 768-profile chat picks Qwen3",
              "-> qwen3-0.6b-q4" in out, out[-400:])
        out = vm.capture("ai route embed 128", 60)
        check("router: embed picks bge",
              "-> bge-small-en-v1.5" in out, out[-400:])
        out = vm.capture("ai info qwen3-0.6b-q4", 60)
        check("ai info qwen3 provenance/licence/hash",
              "apache-2.0" in out and "c02432f6" in out, out[-400:])

        out = vm.capture("ai bench 2", 1200)
        m = re.search(r"generated 2 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("360M bench coherent text, measured tok/s",
              bool(m) and float(m.group(1)) > 0
              and "operating" in out.lower(), out[-500:])
        if m:
            print(f"       360M in-OS generation: {m.group(1)} tok/s (QEMU TCG)")

        out = vm.capture("ai search how are permissions enforced", 600)
        first = re.search(r"1\. \[object:([\w-]+)\] cosine ([\d.]+)", out)
        check("bge semantic search ranks security-model first",
              bool(first) and first.group(1) == "security-model"
              and float(first.group(2)) > 0.5, out[-1200:])
        if first:
            print(f"       bge top cosine: {first.group(2)}")

        check("quota set", vm.cmd("ai quota me 1", "ai quota:", 30))
        check("over-quota ask refused",
              vm.cmd("ai ask hello there", "token quota exceeded", 300))
        check("quota cleared", vm.cmd("ai quota me off", "unlimited", 120))

        # Corrupt the Coder v2 pack in the running image: load must
        # be CRC-rejected in the cell and the 360M service restored
        # (RAM eviction unloads it to make room for the candidate).
        lba, tensor_off = pack_first_tensor_offset(
            IMG, "qwen2.5-coder-0.5b-q4")
        flip_byte(IMG, lba * 512 + tensor_off + 100)
        out = vm.capture("ai load qwen2.5-coder-0.5b-q4", 900)
        check("corrupt v2 pack rejected, previous service restored",
              "failed to load" in out
              and ("kept running" in out or "restored" in out),
              out[-600:])
        out = vm.capture("ai status", 60)
        check("360M service active after corrupt Coder load",
              "smollm2-360m-q4" in out and "state        ready" in out,
              out[-500:])
        flip_byte(IMG, lba * 512 + tensor_off + 100)  # restore

        out = vm.capture("ai load qwen2.5-coder-0.5b-q4", 900)
        check("restored Coder pack loads (attn biases, arch 3)",
              "pack model 'qwen2.5-coder-0.5b-q4' loaded in llm cell"
              in out and "failed to load" not in out, out[-500:])
        out = vm.capture("ai bench 2", 1200)
        m = re.search(r"generated 2 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("Coder bench coherent, measured tok/s",
              bool(m) and float(m.group(1)) > 0
              and "operating" in out.lower(), out[-500:])
        if m:
            print(f"       Coder in-OS generation: {m.group(1)} tok/s (QEMU TCG)")

        out = vm.capture("ai load smollm2-135m-q4", 600)
        check("135M-Q4 loads after Coder (RAM eviction)",
              "pack model 'smollm2-135m-q4' loaded in llm cell" in out
              and "failed to load" not in out, out[-500:])
        out = vm.capture("ai bench 2", 900)
        m = re.search(r"generated 2 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("135M-Q4 bench coherent, measured tok/s",
              bool(m) and "operating" in out.lower(), out[-500:])
        if m:
            print(f"       135M-Q4 in-OS generation: {m.group(1)} tok/s (QEMU TCG)")

        # pull: wrong hash refused; correct hash but structurally
        # invalid pack refused at install (kernel validator,
        # fuzz-hardened v1.6); valid tiny pack installs + loads
        url = f"http://10.0.2.2:{PULL_PORT}/test-pull-pack.bin"
        out = vm.capture(f"ai pull testpack {url} {'0' * 64} confirm", 180)
        check("ai pull wrong SHA-256 refused, nothing installed",
              "mismatch" in out.lower() or "refus" in out.lower(), out[-600:])
        out = vm.capture(f"ai pull testpack {url} {fixture_sha} confirm", 180)
        check("ai pull hash-valid invalid pack refused at install",
              "structure invalid" in out.lower()
              and "nothing installed" in out.lower(), out[-600:])
        vurl = f"http://10.0.2.2:{PULL_PORT}/test-pull-valid.bin"
        out = vm.capture(f"ai pull testpack {vurl} {valid_sha} confirm", 180)
        check("ai pull valid pack installs (sha256 + structure)",
              "installed" in out.lower()
              and "structure" in out.lower(), out[-600:])
        out = vm.capture("ai load testpack", 180)
        check("pulled tiny pack loads in ring-3 cell",
              "pack model 'testpack' loaded in llm cell" in out
              and "failed to load" not in out, out[-500:])
        out = vm.capture("ai load smollm2-135m-q4", 300)
        check("reload 135M-Q4 after pulled pack",
              "pack model 'smollm2-135m-q4' loaded in llm cell" in out
              and "failed to load" not in out, out[-500:])
        out = vm.capture("ai remove testpack confirm", 60)
        check("ai remove testpack", "removed" in out.lower(), out[-400:])

        out = vm.capture("ai ask What is Noema?", 1200)
        check("grounded ask cites bge-retrieved object",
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
        if os.path.exists(IMG):
            os.unlink(IMG)

    # ---- 768 MiB profile: Qwen3 chat + bge ----
    img768 = os.path.join(ROOT, "build", "test-ai-768.img")
    subprocess.run(["cp", "--sparse=always", SRC, img768], check=True)
    set_store_ram(img768, "qwen3-0.6b-q4", 631)
    vm = VM(img768, 768)
    try:
        check("768: router autoloads Qwen3 chat",
              b"router: chat -> pack 'qwen3-0.6b-q4'" in vm.buf
              or vm.wait("router: chat -> pack 'qwen3-0.6b-q4'", 300))
        check("768: embed cell ready (bge)",
              vm.wait("[embed] service ready: model 'bge-small-en-v1.5'", 300))
        check("768: llm ready (Qwen3 arch 4 flags 2, ctx 2048, kv8 KV)",
              vm.wait("[llm] service ready: model 'qwen3-0.6b-q4'", 1200)
              and vm.wait("ctx 2048", 10)
              and vm.wait("arch 4 packv2 flags 2, kv8 KV", 10))
        out = vm.capture("ai models", 60)
        check("768: ai models shows Qwen3 eff RAM 523 not stale 631",
              bool(re.search(r"qwen3-0\.6b-q4.*~523 MiB RAM", out))
              and "631" not in out, out[-600:])
        out = vm.capture("ai bench 2", 1500)
        m = re.search(r"generated 2 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("Qwen3 kv8 bench coherent, no think tokens, measured tok/s",
              bool(m) and float(m.group(1)) > 0
              and "operating" in out.lower()
              and "<think>" not in out, out[-500:])
        if m:
            print(f"       Qwen3 kv8 in-OS generation: {m.group(1)} tok/s (QEMU TCG)")
        out = vm.capture("ai route chat 416", 60)
        check("768: 512-profile budget still picks 360M (not Qwen3)",
              "-> smollm2-360m-q4" in out, out[-400:])
    finally:
        vm.kill()
        os.unlink(img768)

    # ---- 640 MiB total: budget 544 -> Qwen3 kv8 ctx1024 spawn ----
    # (ctx2048 spawn needs total >=736; 512-total above proves the
    # other side of the semantics: budget 416 -> 360M.)
    img640 = os.path.join(ROOT, "build", "test-ai-640.img")
    subprocess.run(["cp", "--sparse=always", SRC, img640], check=True)
    set_store_ram(img640, "qwen3-0.6b-q4", 631)
    vm = VM(img640, 640)
    try:
        check("640: router autoloads Qwen3 chat (budget 544)",
              b"router: chat -> pack 'qwen3-0.6b-q4'" in vm.buf
              or vm.wait("router: chat -> pack 'qwen3-0.6b-q4'", 300))
        check("640: embed cell ready (bge)",
              vm.wait("[embed] service ready: model 'bge-small-en-v1.5'", 300))
        check("640: llm ready (Qwen3 ctx 1024, kv8 KV, not ctx2048)",
              vm.wait("[llm] service ready: model 'qwen3-0.6b-q4'", 1200)
              and vm.wait("ctx 1024", 10)
              and vm.wait("arch 4 packv2 flags 2, kv8 KV", 10))
        out = vm.capture("ai bench 2", 1500)
        m = re.search(r"generated 2 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("640: Qwen3 kv8 bench coherent, measured tok/s",
              bool(m) and float(m.group(1)) > 0
              and "operating" in out.lower()
              and "<think>" not in out, out[-500:])
        if m:
            print(f"       640 Qwen3 kv8 generation: {m.group(1)} tok/s (QEMU TCG)")
    finally:
        vm.kill()
        os.unlink(img640)

    # ---- 256 MiB profile: 135M-Q4 chat + bge ----
    img256 = os.path.join(ROOT, "build", "test-ai-256.img")
    subprocess.run(["cp", "--sparse=always", SRC, img256], check=True)
    vm = VM(img256, 256)
    try:
        check("256: router autoloads 135M-Q4 chat",
              b"router: chat -> pack 'smollm2-135m-q4'" in vm.buf
              or vm.wait("router: chat -> pack 'smollm2-135m-q4'", 300))
        check("256: embed cell ready (bge)",
              vm.wait("[embed] service ready: model 'bge-small-en-v1.5'", 300))
        check("256: llm ready (135M-Q4, ctx 256)",
              vm.wait("[llm] service ready: model 'smollm2-135m-q4'", 600)
              and vm.wait("ctx 256", 10))
        out = vm.capture("ai bench 2", 900)
        m = re.search(r"generated 2 tokens in [\d.]+ s \(([\d.]+) tok/s\)", out)
        check("256-profile bench coherent, measured tok/s",
              bool(m) and "operating" in out.lower(), out[-500:])
        if m:
            print(f"       256-profile generation: {m.group(1)} tok/s (QEMU TCG)")
    finally:
        vm.kill()
        os.unlink(img256)

    print(f"\nAI suite: {passed} passed, {failed} failed")
    if failures:
        print("failures:", ", ".join(failures))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
