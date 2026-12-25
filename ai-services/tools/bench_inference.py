#!/usr/bin/env python3
"""NOEMA Phase 19L: measured inference benchmarks + quantization.

Benchmarks real catalogue models on ONNX Runtime CPU EP at
thread counts 1 and 4, then dynamic-INT8-quantizes MobileNetV2
and the own-trained tiny GPT, comparing size, latency, and
output cosine similarity against FP32. No GPU/NPU exists in
this VM; providers are reported as detected, never assumed.
"""
import os
import time

import numpy as np


def bench(session, feeds, warmup=2, iters=10):
    for _ in range(warmup):
        session.run(None, feeds)
    samples = []
    for _ in range(iters):
        started = time.perf_counter()
        outputs = session.run(None, feeds)
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    # Median, not mean: this VM is shared with other workloads and
    # mean latency is dominated by scheduling spikes (measured).
    median = samples[len(samples) // 2]
    return float(median), samples[int(len(samples) * 0.95) - 1], outputs


def make_session(path, threads):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(
        path, sess_options=options, providers=["CPUExecutionProvider"]
    )


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> int:
    import onnxruntime as ort

    print(f"onnxruntime {ort.__version__} providers={ort.get_available_providers()} device={ort.get_device()}")
    rng = np.random.default_rng(42)
    models = [
        ("mobilenetv2", ".models/vision/mobilenetv2-12.onnx",
         {"input": rng.standard_normal((1, 3, 224, 224), dtype=np.float32)}, 10),
        ("ultraface", ".models/vision/ultraface-rfb320.onnx",
         {"input": rng.standard_normal((1, 3, 240, 320), dtype=np.float32)}, 10),
        ("clip-vision", ".models/image/clip-vision-quantized.onnx",
         {"pixel_values": rng.standard_normal((1, 3, 224, 224), dtype=np.float32)}, 5),
        ("noema-tiny-gpt", ".models/own/noema-tiny-gpt.onnx",
         {"input_ids": rng.integers(0, 2048, size=(1, 32), dtype=np.int64)}, 10),
        ("detr-resnet50-int8", ".models/vision/detr-resnet50-int8.onnx",
         {"pixel_values": rng.standard_normal((1, 3, 800, 800), dtype=np.float32)}, 2),
    ]
    results = {}
    for name, path, feeds, iters in models:
        if not os.path.exists(path):
            print(f"{name}: missing {path}, skipped")
            continue
        # Resolve the real input name from the model.
        probe = make_session(path, 1)
        real_name = probe.get_inputs()[0].name
        feeds = {real_name: next(iter(feeds.values()))}
        for threads in (1, 4):
            session = make_session(path, threads)
            mean, p95, _ = bench(session, feeds, warmup=1, iters=iters)
            results[(name, threads)] = mean
            print(f"{name:22} threads={threads} median {mean:8.2f} ms  p95 {p95:8.2f} ms  {1000/mean:7.1f}/s")
        if (name, 1) in results and (name, 4) in results:
            print(f"{name:22} thread speedup 1->4: {results[(name,1)]/results[(name,4)]:.2f}x")

    # Dynamic INT8 quantization experiment.
    from onnxruntime.quantization import QuantType, quantize_dynamic

    for name, path, feed in [
        ("mobilenetv2", ".models/vision/mobilenetv2-12.onnx",
         rng.standard_normal((1, 3, 224, 224), dtype=np.float32)),
        ("noema-tiny-gpt", ".models/own/noema-tiny-gpt.onnx",
         rng.integers(0, 2048, size=(1, 32), dtype=np.int64)),
    ]:
        quantized_path = f"/tmp/{name}-int8.onnx"
        quantize_dynamic(path, quantized_path, weight_type=QuantType.QInt8)
        fp32_session = make_session(path, 4)
        int8_session = make_session(quantized_path, 4)
        input_name = fp32_session.get_inputs()[0].name
        feeds = {input_name: feed}
        fp32_mean, _, fp32_out = bench(fp32_session, feeds, warmup=1, iters=10)
        int8_mean, _, int8_out = bench(int8_session, feeds, warmup=1, iters=10)
        similarity = cosine(fp32_out[0], int8_out[0])
        print(
            f"quantize {name}: {os.path.getsize(path)/1e6:.1f}MB -> "
            f"{os.path.getsize(quantized_path)/1e6:.1f}MB, "
            f"{fp32_mean:.2f}ms -> {int8_mean:.2f}ms "
            f"({fp32_mean/int8_mean:.2f}x), output cosine {similarity:.4f}"
        )
    print("PHASE 19L BENCH DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
