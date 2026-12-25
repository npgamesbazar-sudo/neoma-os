#!/usr/bin/env python3
"""Q4_0 block quantizer/dequantizer for Noema v1.4 (ggml layout).

Block = 32 weights -> 1 fp16 scale + 16 bytes of nibbles = 18 bytes
(4.5 bits/weight). Dequant (ggml block_q4_0): for i in 0..15,
  x[i]    = ((qs[i] & 0x0F) - 8) * d
  x[i+16] = ((qs[i] >> 4)   - 8) * d

Quantizer follows ggml's quantize_row_q4_0 reference: take the element
of largest absolute value `max` (signed), d = max / -8, then
  q = min(15, int(x / d + 8.5))   (C truncation; argument is >= 0.5 here)
The signed-max choice lets the extreme element land exactly on a rail.
d is stored as fp16; the fp32 d is used for the division, as in ggml.

Usage:
  q4_0.py synthetic [num_elements]
  q4_0.py test <model_dir> <tensor_name> [num_elements]
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q8_0  # reuse tensor-slice reader

BLOCK = 32
BLOCK_BYTES = 18  # fp16 scale + 16 nibble bytes


def quantize(x):
    """float32 1-D array, len multiple of 32 -> bytes of Q4_0 blocks."""
    assert x.dtype == np.float32 and x.size % BLOCK == 0
    blocks = x.reshape(-1, BLOCK)
    amax_idx = np.abs(blocks).argmax(axis=1)
    maxv = blocks[np.arange(blocks.shape[0]), amax_idx]  # signed extreme
    d = (maxv / np.float32(-8.0)).astype(np.float32)
    safe = np.where(d == 0, np.float32(1.0), d)
    # ggml: xi = MIN(15, (int)(x * (1/d) + 8.5)); values are in [0.5, 16.5]
    q = np.floor(blocks / safe[:, None] + np.float32(8.5))
    q = np.clip(q, 0, 15).astype(np.uint8)
    qs = q[:, :16] | (q[:, 16:] << 4)
    out = np.empty((blocks.shape[0], BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs
    return out.tobytes()


def dequantize(data, count):
    """Q4_0 bytes -> float32 array of `count` elements."""
    nblocks = count // BLOCK
    arr = np.frombuffer(data, dtype=np.uint8).reshape(nblocks, BLOCK_BYTES)
    d = arr[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    out = np.empty((nblocks, BLOCK), dtype=np.float32)
    out[:, :16] = lo * d[:, None]
    out[:, 16:] = hi * d[:, None]
    return out.reshape(-1)


def report(label, x):
    data = quantize(x)
    y = dequantize(data, x.size)
    err = y - x
    cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    print(f"{label}: n={x.size:,} blocks={x.size//BLOCK:,} "
          f"q4_bytes={len(data):,} ({len(data)/x.size:.3f} B/weight)")
    print(f"  max|err|={np.abs(err).max():.6g} mean|err|={np.abs(err).mean():.6g} "
          f"rmse={np.sqrt((err**2).mean()):.6g} "
          f"signal_rms={np.sqrt((x**2).mean()):.6g} "
          f"rel_rmse={np.sqrt((err**2).mean())/np.sqrt((x**2).mean()):.4%} "
          f"cosine={cos:.8f}")
    again = quantize(y)
    print(f"  idempotent_requantize={'YES' if again == data else 'NO'}")
    return cos


def main(argv):
    if argv[1] == "synthetic":
        n = int(argv[2]) if len(argv) > 2 else 1 << 18
        rng = np.random.default_rng(42)
        x = (rng.standard_normal(n) * 0.02).astype(np.float32)
        x[::997] *= 30
        report("synthetic (seed 42, sigma=0.02, outliers)", x)
        return 0
    model_dir, tensor = argv[2], argv[3]
    n = int(argv[4]) if len(argv) > 4 else 1 << 18
    x, shape, dtype = q8_0.read_tensor_slice(model_dir, tensor, n)
    report(f"{model_dir} {tensor} shape={shape} dtype={dtype} slice", x)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
