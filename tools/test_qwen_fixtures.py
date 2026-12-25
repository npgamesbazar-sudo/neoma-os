#!/usr/bin/env python3
"""Qwen2/Qwen3 fixture tests: convert synthetic GGUFs, check pack v2
header/flags/tensors, generate (gibberish expected), and numerically
verify runtime logic (attn biases / per-head QK-norm / decoupled
head_dim) by comparing llm_host --score NLL against an independent
numpy forward over the dequantized pack tensors.
Also verifies a v1 llama pack still loads (backward compat) if present.
Run from repo root: python3 tools/test_qwen_fixtures.py
Fixtures are generated into build/qwen-fixtures (synthetic seeded
weights, never committed); host runtime is tools/host_runtime/
llm_host.c, the host mirror of the ring-3 llm cell logic.
"""
import json, math, os, struct, subprocess, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import q8_0, q4_0

os.chdir(ROOT)
WORK = os.path.join(ROOT, "build", "qwen-fixtures")
os.makedirs(WORK, exist_ok=True)
HOST = os.path.join(ROOT, "build", "llm_host")
r0 = subprocess.run(["gcc", "-O2", "-o", HOST,
                     os.path.join(ROOT, "tools/host_runtime/llm_host.c"),
                     "-lm"], capture_output=True, text=True)
if r0.returncode != 0:
    print("FAIL host runtime build", r0.stderr[-500:])
    sys.exit(1)
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    return r


def read_pack(path):
    data = open(path, "rb").read()
    assert data[:8] == b"NOEMPACK"
    version, arch = struct.unpack_from("<II", data, 8)[0], \
        struct.unpack_from("<I", data, 16)[0]
    n_layers, hidden, ffn, heads, kv, hd, vocab, ctx = \
        struct.unpack_from("<8I", data, 20)
    theta, eps = struct.unpack_from("<2f", data, 52)
    tied, bos, eos, ims, ime = struct.unpack_from("<5I", data, 60)
    dir_off, n_tensors, flags = struct.unpack_from("<QII", data, 80)
    tensors = {}
    for i in range(n_tensors):
        e = data[dir_off + i * 80: dir_off + (i + 1) * 80]
        name = e[:32].split(b"\x00")[0].decode()
        dims = struct.unpack_from("<4I", e, 32)
        ndims, dtype = e[48], e[49]
        off, length = struct.unpack_from("<QQ", e, 52)
        raw = data[off:off + length]
        shape = dims[:ndims]
        if dtype == 1:
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        elif dtype == 0:
            arr = q8_0.dequantize(raw, int(np.prod(shape)))
        elif dtype == 2:
            arr = q4_0.dequantize(raw, int(np.prod(shape)))
        else:
            raise ValueError(dtype)
        tensors[name] = arr.reshape(shape)
    hdr = dict(version=version, arch=arch, flags=flags, n_layers=n_layers,
               hidden=hidden, ffn=ffn, heads=heads, kv=kv, hd=hd,
               vocab=vocab, theta=theta, eps=eps, tied=tied, eos=eos,
               im_start=ims, im_end=ime)
    return hdr, tensors


def rmsnorm(x, w, eps):
    return x / math.sqrt(float(np.mean(x * x)) + eps) * w


def rope(vec, pos, theta, hd):
    out = vec.copy()
    for h in range(len(vec) // hd):
        v = vec[h * hd:(h + 1) * hd]
        o = out[h * hd:(h + 1) * hd]
        for i in range(hd // 2):
            ang = pos * theta ** (-2.0 * i / hd)
            c, s = math.cos(ang), math.sin(ang)
            a, b = v[i], v[i + hd // 2]
            o[i] = a * c - b * s
            o[i + hd // 2] = a * s + b * c
    return out


def numpy_nll(hdr, T, ids):
    """Teacher-forced avg NLL, mirroring runtime math in float64."""
    H, hd = hdr["hidden"], hdr["hd"]
    group = hdr["heads"] // hdr["kv"]
    kv_dim = hdr["kv"] * hd
    kcache = [[] for _ in range(hdr["n_layers"])]
    vcache = [[] for _ in range(hdr["n_layers"])]
    total, scored = 0.0, 0
    for pos in range(len(ids) - 1):
        x = T["embed"][ids[pos]].astype(np.float64).copy()
        for l in range(hdr["n_layers"]):
            p = f"L{l:02d}."
            xb = rmsnorm(x, T[p + "attn_norm"].astype(np.float64), hdr["eps"])
            q = T[p + "q"].astype(np.float64) @ xb
            k = T[p + "k"].astype(np.float64) @ xb
            v = T[p + "v"].astype(np.float64) @ xb
            if hdr["flags"] & 1:
                q = q + T[p + "q_b"]; k = k + T[p + "k_b"]; v = v + T[p + "v_b"]
            if hdr["flags"] & 2:
                for h in range(hdr["heads"]):
                    q[h * hd:(h + 1) * hd] = rmsnorm(
                        q[h * hd:(h + 1) * hd],
                        T[p + "q_norm"].astype(np.float64), hdr["eps"])
                for h in range(hdr["kv"]):
                    k[h * hd:(h + 1) * hd] = rmsnorm(
                        k[h * hd:(h + 1) * hd],
                        T[p + "k_norm"].astype(np.float64), hdr["eps"])
            q = rope(q, pos, hdr["theta"], hd)
            k = rope(k, pos, hdr["theta"], hd)
            kcache[l].append(k); vcache[l].append(v)
            att = np.zeros(hdr["heads"] * hd)
            for h in range(hdr["heads"]):
                kvh = h // group
                scores = np.array([
                    float(q[h * hd:(h + 1) * hd] @
                          kcache[l][t][kvh * hd:(kvh + 1) * hd])
                    / math.sqrt(hd) for t in range(pos + 1)])
                w = np.exp(scores - scores.max())
                w /= w.sum()
                for t in range(pos + 1):
                    att[h * hd:(h + 1) * hd] += \
                        w[t] * vcache[l][t][kvh * hd:(kvh + 1) * hd]
            x = x + T[p + "o"].astype(np.float64) @ att
            xb = rmsnorm(x, T[p + "ffn_norm"].astype(np.float64), hdr["eps"])
            g = T[p + "gate"].astype(np.float64) @ xb
            u = T[p + "up"].astype(np.float64) @ xb
            hb = (g / (1 + np.exp(-g))) * u
            x = x + T[p + "down"].astype(np.float64) @ hb
        xb = rmsnorm(x, T["norm"].astype(np.float64), hdr["eps"])
        logits = T["embed"].astype(np.float64) @ xb
        lse = float(np.log(np.exp(logits - logits.max()).sum()) + logits.max())
        total += lse - float(logits[ids[pos + 1]])
        scored += 1
    return total / scored


# generate + convert fixtures
r = run([sys.executable, "tools/make_qwen_fixtures.py", WORK])
print(r.stdout.strip())
check("fixture-gen", r.returncode == 0, r.stderr[-300:])

expect = {"qwen2": dict(arch=3, flags=1, hd=16, heads=6,
                        extra=["L00.q_b", "L01.v_b"]),
          "qwen3": dict(arch=4, flags=2, hd=32, heads=4,
                        extra=["L00.q_norm", "L01.k_norm"])}
for arch, exp in expect.items():
    gguf = f"{WORK}/fixture-{arch}.gguf"
    pack = f"{WORK}/fixture-{arch}.noempack"
    r = run([sys.executable, "tools/gguf_to_pack.py", gguf, pack,
             "--source-url", "synthetic fixture"])
    print(r.stdout.strip())
    check(f"{arch}-convert", r.returncode == 0, r.stderr[-300:])
    if r.returncode != 0:
        continue
    hdr, T = read_pack(pack)
    check(f"{arch}-header", hdr["version"] == 2 and hdr["arch"] == exp["arch"]
          and hdr["flags"] == exp["flags"] and hdr["hd"] == exp["hd"]
          and hdr["heads"] == exp["heads"] and hdr["tied"] == 1
          and hdr["im_start"] == 1 and hdr["im_end"] == 2, str(hdr))
    check(f"{arch}-tensors", all(n in T for n in exp["extra"])
          and T["embed"].shape == (261, 96), str(sorted(T)[:5]))
    if arch == "qwen3":
        check("qwen3-decoupled-head_dim",
              T["L00.q"].shape == (128, 96) and T["L00.o"].shape == (96, 128)
              and T["L00.q_norm"].shape == (32,),
              f"q{T['L00.q'].shape} o{T['L00.o'].shape}")
    if arch == "qwen2":
        check("qwen2-bias-shapes",
              T["L00.q_b"].shape == (96,) and T["L00.k_b"].shape == (32,),
              f"q_b{T['L00.q_b'].shape} k_b{T['L00.k_b'].shape}")
    # generation pipeline (gibberish expected)
    r = run(["nice", "-n", "10", HOST, pack,
             "Hello there", "8"])
    check(f"{arch}-generate", r.returncode == 0 and f"arch={arch}" in r.stderr,
          f"out={r.stdout!r} err={r.stderr.strip().splitlines()[:1]}")
    # tokenizer roundtrip
    r = run([HOST, "--roundtrip", pack, "the cat, sat! 123"])
    check(f"{arch}-roundtrip", r.returncode == 0 and "PASS" in r.stdout,
          r.stdout.strip().splitlines()[-1:] and r.stdout.strip())
    # numeric oracle vs --score
    text = "the cat sat on the mat"
    r = run([HOST, "--encode", pack, text])
    ids = [int(x) for x in r.stdout.splitlines()[0].split(":")[1].split()]
    r = run(["nice", "-n", "10", HOST, "--score", pack, text])
    c_nll = float(r.stdout.split("avg_nll=")[1].split()[0])
    py_nll = numpy_nll(hdr, T, ids)
    check(f"{arch}-nll-oracle", abs(c_nll - py_nll) < 2e-3,
          f"C={c_nll:.6f} numpy={py_nll:.6f} diff={abs(c_nll-py_nll):.2e} "
          f"ids={ids}")

# backward compat: v1 llama pack still loads + generates
v1 = os.path.expanduser(
    os.path.join(ROOT, "..", "noema-openmind-prep", "packs",
                 "smollm2-135m-instruct.noempack"))
if os.path.exists(v1):
    r = run(["nice", "-n", "10", HOST, v1,
             "What is an operating system?", "8"])
    check("v1-llama-backcompat",
          r.returncode == 0 and "arch=llama v1" in r.stderr
          and r.stdout.startswith("An operating system"),
          f"out={r.stdout!r}")
else:
    print("SKIP v1-llama-backcompat (pack not present)")

print("ALL PASS" if not fails else f"FAILURES: {fails}")
sys.exit(1 if fails else 0)
