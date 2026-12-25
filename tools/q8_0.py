#!/usr/bin/env python3
"""Q8_0 block quantizer/dequantizer prototype for Noema v1.4 (ggml layout).

Block = 32 weights -> 1 fp16 scale + 32 int8 = 34 bytes (8.5 bits/weight).
scale = amax/127, q = clamp(round(x/scale), -127, 127); dequant x = q*scale.
This matches the format the in-OS runtime cell will dequantize; the host
converter will emit exactly these blocks.

Roundtrip test reads a bounded slice of a real tensor via mmap (never the
whole model) and reports error stats. Falls back to synthetic data if the
weights file is absent.

Usage:
  q8_0.py test <model_dir> <tensor_name> [num_elements]
  q8_0.py synthetic [num_elements]
"""
import json, mmap, os, struct, sys
import numpy as np

BLOCK = 32
BLOCK_BYTES = 34  # fp16 scale + 32 int8


def quantize(x):
    """float32 1-D array, len multiple of 32 -> bytes of Q8_0 blocks."""
    assert x.dtype == np.float32 and x.size % BLOCK == 0
    blocks = x.reshape(-1, BLOCK)
    amax = np.abs(blocks).max(axis=1)
    scale = (amax / 127.0).astype(np.float32)
    safe = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.rint(blocks / safe[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = scale.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def dequantize(data, count):
    """Q8_0 bytes -> float32 array of `count` elements."""
    nblocks = count // BLOCK
    arr = np.frombuffer(data, dtype=np.uint8).reshape(nblocks, BLOCK_BYTES)
    scale = arr[:, :2].copy().view(np.float16).reshape(-1).astype(np.float32)
    q = arr[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * scale[:, None]).reshape(-1)


def read_tensor_slice(model_dir, tensor_name, count):
    """mmap-read the first `count` elements of one tensor as float32."""
    path = os.path.join(model_dir, "model.safetensors")
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen).decode("utf-8"))
    t = header[tensor_name]
    total = 1
    for d in t["shape"]:
        total *= d
    count = min(count, total)
    count -= count % BLOCK
    start = 8 + hlen + t["data_offsets"][0]
    dtype = t["dtype"]
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        if dtype == "BF16":
            raw = np.frombuffer(mm, dtype=np.uint16, count=count,
                                offset=start).astype(np.uint32)
            x = (raw << 16).view(np.float32).copy()
        elif dtype == "F32":
            x = np.frombuffer(mm, dtype=np.float32, count=count,
                              offset=start).copy()
        elif dtype == "F16":
            x = np.frombuffer(mm, dtype=np.float16, count=count,
                              offset=start).astype(np.float32)
        else:
            raise ValueError(f"unsupported dtype {dtype}")
        mm.close()
    return x, t["shape"], dtype


def report(label, x):
    data = quantize(x)
    y = dequantize(data, x.size)
    err = y - x
    cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
    print(f"{label}: n={x.size:,} blocks={x.size//BLOCK:,} "
          f"q8_bytes={len(data):,} ({len(data)/x.size:.3f} B/weight, "
          f"{x.size*2/len(data):.2f}x smaller than 2-byte bf16/fp16)")
    print(f"  max|err|={np.abs(err).max():.6g} mean|err|={np.abs(err).mean():.6g} "
          f"rmse={np.sqrt((err**2).mean()):.6g} "
          f"signal_rms={np.sqrt((x**2).mean()):.6g} "
          f"rel_rmse={np.sqrt((err**2).mean())/np.sqrt((x**2).mean()):.4%} "
          f"cosine={cos:.8f}")
    # exactness check: re-quantizing dequantized values is idempotent
    again = quantize(y)
    print(f"  idempotent_requantize={'YES' if again == data else 'NO'}")
    return cos


def main(argv):
    if argv[1] == "synthetic":
        n = int(argv[2]) if len(argv) > 2 else 1 << 18
        rng = np.random.default_rng(42)
        x = (rng.standard_normal(n) * 0.02).astype(np.float32)
        x[::997] *= 30  # outliers, like real weight rows
        report("synthetic (seed 42, sigma=0.02, outliers)", x)
        return 0
    model_dir, tensor = argv[2], argv[3]
    n = int(argv[4]) if len(argv) > 4 else 1 << 18
    if not os.path.exists(os.path.join(model_dir, "model.safetensors")):
        print(f"weights absent in {model_dir}; synthetic fallback")
        return main(["", "synthetic", str(n)])
    x, shape, dtype = read_tensor_slice(model_dir, tensor, n)
    report(f"{model_dir} {tensor} shape={shape} dtype={dtype} slice", x)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
