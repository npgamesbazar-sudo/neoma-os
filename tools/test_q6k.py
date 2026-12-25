#!/usr/bin/env python3
"""Q6_K dequant regression: hand-encoded blocks with known q/scales/d
must dequantize exactly (ggml layout). Real-file oracle (Qwen3-0.6B
output.weight Q6_K vs tied token_embd Q4_0 cosine ~0.996) is recorded
in README; this test pins the byte layout against regressions."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import gguf_to_pack as g

rng = np.random.default_rng(3)
fails = 0
for trial in range(4):
    nb = 3
    q = rng.integers(0, 64, size=(nb, 256)).astype(np.int32)  # stored 0..63
    sc = rng.integers(-8, 9, size=(nb, 16)).astype(np.int8)
    d = np.float16(0.001 * (trial + 1))
    raw = np.zeros((nb, 210), dtype=np.uint8)
    for b in range(nb):
        for half in range(2):
            base = half * 128
            for l in range(32):
                q1, q2 = q[b, base+l], q[b, base+32+l]
                q3, q4 = q[b, base+64+l], q[b, base+96+l]
                raw[b, half*64+l] = (q1 & 0xF) | ((q3 & 0xF) << 4)
                raw[b, half*64+32+l] = (q2 & 0xF) | ((q4 & 0xF) << 4)
                raw[b, 128+half*32+l] = ((q1 >> 4) | ((q2 >> 4) << 2)
                                         | ((q3 >> 4) << 4) | ((q4 >> 4) << 6))
        raw[b, 192:208] = sc[b].view(np.uint8)
        raw[b, 208:210] = np.array([d], dtype=np.float16).view(np.uint8)
    got = g.dequant_q6_k(raw.tobytes(), nb * 256).reshape(nb, 256)
    want = np.empty((nb, 256), dtype=np.float32)
    for b in range(nb):
        for half in range(2):
            for j in range(4):
                for l in range(32):
                    s = sc[b, half*8 + l//16 + 2*j]
                    want[b, half*128 + j*32 + l] = float(d) * float(s) * (q[b, half*128+j*32+l] - 32)
    ok = np.array_equal(got, want)
    print(f"{'PASS' if ok else 'FAIL'} q6k trial {trial} exact={ok} "
          f"maxdiff={np.abs(got-want).max()}")
    fails += 0 if ok else 1
print("ALL PASS" if not fails else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
