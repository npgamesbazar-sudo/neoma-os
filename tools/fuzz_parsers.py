#!/usr/bin/env python3
"""Parser fuzzing campaign (v1.0 audit):
- TLS client vs mutated hostile server flights + Ed25519 forgeries
  (tools/fuzz_driver.c, ASan+UBSan when available)
- WASM validator/interpreter vs mutated modules (host harness)
Deterministic seeds. Success = zero crashes/hangs, all mutations
rejected or trapped cleanly."""
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    tls_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    wasm_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    san = ["-fsanitize=address,undefined"]
    try:
        build(["gcc", "-O1", "-g"] + san + ["-DTLS_HOST_TEST", "-Ikernel",
               "tools/fuzz_driver.c", "-o", "/tmp/noema-fuzz-driver"])
    except subprocess.CalledProcessError:
        san = []
        build(["gcc", "-O1", "-g", "-DTLS_HOST_TEST", "-Ikernel",
               "tools/fuzz_driver.c", "-o", "/tmp/noema-fuzz-driver"])
    print("sanitizers:", "asan+ubsan" if san else "none available")
    r = subprocess.run(["/tmp/noema-fuzz-driver", str(tls_iters)],
                       capture_output=True, text=True, timeout=600)
    print(r.stdout.strip())
    if r.returncode != 0:
        print(r.stderr[-2000:])
        return 1

    build(["gcc", "-O2", "-DWASMRT_HOST_TEST", "-Iuser", "-Ikernel",
           "user/wasmrt.c", "-o", "/tmp/noema-wasmrt-host"])
    seed = open(os.path.join(ROOT, "sdk/apps/prebuilt/hello.wasm"),
                "rb").read()
    rng = random.Random(20261224)
    crashes = 0
    for i in range(wasm_iters):
        mutated = bytearray(seed)
        for _ in range(1 + rng.randrange(24)):
            mutated[rng.randrange(len(mutated))] = rng.randrange(256)
        if rng.random() < 0.3:
            mutated = mutated[:rng.randrange(len(mutated))]
        path = "/tmp/noema-fuzz.wasm"
        open(path, "wb").write(mutated)
        try:
            r = subprocess.run(["/tmp/noema-wasmrt-host", path],
                               capture_output=True, timeout=5)
            if r.returncode < 0:      # killed by signal = crash
                crashes += 1
                print(f"wasm crash iter {i} rc={r.returncode}")
        except subprocess.TimeoutExpired:
            crashes += 1
            print(f"wasm hang iter {i}")
    print(f"fuzz: {wasm_iters} mutated WASM modules, {crashes} crashes/hangs")
    if crashes:
        return 1
    print("FUZZ CAMPAIGN PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
