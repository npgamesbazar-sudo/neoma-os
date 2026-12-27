#!/usr/bin/env python3
"""Deterministic seeded mutational fuzzing of the model converters
(tools/gguf_to_pack.py, tools/convert_pack.py) — the parsers of
untrusted GGUF / safetensors files. See fuzz/CONVERTER_FUZZ.md.

Method: one worker subprocess (nice, RLIMIT_AS, per-case SIGALRM
timeout, self RSS check) runs a chunk of cases in-process; the
orchestrator watches for stalls/crashes, records the culprit case,
and restarts the worker at the next index. Case i is fully determined
by (seed, i), so any finding reproduces with --only i.

Classification per case:
  ok_reject     clean ValueError rejection
  ok_convert    converted; validate_pack.py accepts (incl. CRC)
  unclean       other exception type (assert/struct/Index/Key/Type/
                ZeroDivision/Overflow/Memory/Recursion/...)
  emit_invalid  converted but validate_pack.py rejects the pack
  huge_output   converted pack > 64 MiB from a tiny seed
  timeout       per-case alarm fired
  oom_rss       worker RSS over cap after the case
  worker_crash  worker died / stalled (orchestrator-assigned)

Usage:
  converter_fuzz.py campaign --seed S --cases N --phase NAME
  converter_fuzz.py --only I --seed S     # reproduce one case, dump it
"""
import argparse, copy, io, json, os, random, resource, signal, struct
import subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))  # repo root (tools/fuzz/..)
sys.path.insert(0, os.path.join(ROOT, "tools"))
FIXTURE_DIR = os.path.join(ROOT, "build", "conv-fuzz-fixtures")
RSS_CAP_KB = 384 * 1024
CASE_TIMEOUT = 3.0

EVIL_U32 = [0, 1, 2, 3, 31, 32, 33, 64, 127, 128, 129, 255, 256, 1024,
            16384, 65535, 65536, 1 << 20, 1 << 24, 1 << 30, (1 << 31) - 1,
            1 << 31, (1 << 32) - 1]
EVIL_U64 = EVIL_U32 + [1 << 32, 1 << 48, 1 << 62, (1 << 63) - 1,
                       1 << 63, (1 << 64) - 1]
EVIL_F32 = [0.0, -0.0, -1.0, 1e-45, 1e-12, 1e-5, 0.5, 1.0, 10000.0,
            1e9, 1e30, float("inf"), float("-inf"), float("nan")]

# ---------------------------------------------------------------- seeds
def gpt2_chars():
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return [chr(c) for c in cs]          # index = byte value

def tiny_llama_dir_files():
    """Minimal valid safetensors llama model dir (hidden64, 1 layer,
    vocab 259 = 256 byte tokens + ab + 2 specials). Deterministic."""
    import numpy as np
    rng = np.random.default_rng(11)
    H, FFN, V = 64, 128, 259
    shapes = {"model.embed_tokens.weight": (V, H),
              "model.layers.0.input_layernorm.weight": (H,),
              "model.layers.0.self_attn.q_proj.weight": (64, H),
              "model.layers.0.self_attn.k_proj.weight": (32, H),
              "model.layers.0.self_attn.v_proj.weight": (32, H),
              "model.layers.0.self_attn.o_proj.weight": (H, 64),
              "model.layers.0.post_attention_layernorm.weight": (H,),
              "model.layers.0.mlp.gate_proj.weight": (FFN, H),
              "model.layers.0.mlp.up_proj.weight": (FFN, H),
              "model.layers.0.mlp.down_proj.weight": (H, FFN),
              "model.norm.weight": (H,)}
    header, blob = {}, bytearray()
    for name, shape in shapes.items():
        n = 1
        for d in shape: n *= d
        data = (rng.standard_normal(n) * 0.05).astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(shape),
                        "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    st = struct.pack("<Q", len(hj)) + hj + bytes(blob)
    chars = gpt2_chars()
    vocab = {chars[b]: b for b in range(256)}
    vocab["ab"] = 256
    vocab["<|im_start|>"] = 257
    vocab["<|im_end|>"] = 258
    cfg = {"model_type": "llama", "num_hidden_layers": 1,
           "hidden_size": H, "intermediate_size": FFN,
           "num_attention_heads": 4, "num_key_value_heads": 2,
           "head_dim": 16, "vocab_size": V,
           "max_position_embeddings": 128, "rope_theta": 10000.0,
           "rms_norm_eps": 1e-5, "tie_word_embeddings": True,
           "bos_token_id": 1, "eos_token_id": 2}
    tok = {"model": {"vocab": vocab, "merges": ["a b"]},
           "added_tokens": [
               {"id": 257, "content": "<|im_start|>", "special": True},
               {"id": 258, "content": "<|im_end|>", "special": True}]}
    return {"model.safetensors": st,
            "config.json": json.dumps(cfg).encode(),
            "tokenizer.json": json.dumps(tok).encode()}

def tiny_bert_dir_files():
    import numpy as np
    rng = np.random.default_rng(13)
    H, FFN, V = 32, 32, 128
    shapes = {"embeddings.word_embeddings.weight": (V, H),
              "embeddings.position_embeddings.weight": (16, H),
              "embeddings.token_type_embeddings.weight": (2, H),
              "embeddings.LayerNorm.weight": (H,),
              "embeddings.LayerNorm.bias": (H,)}
    p = "encoder.layer.0."
    for nm, sh in [("attention.self.query.weight", (H, H)),
                   ("attention.self.query.bias", (H,)),
                   ("attention.self.key.weight", (H, H)),
                   ("attention.self.key.bias", (H,)),
                   ("attention.self.value.weight", (H, H)),
                   ("attention.self.value.bias", (H,)),
                   ("attention.output.dense.weight", (H, H)),
                   ("attention.output.dense.bias", (H,)),
                   ("attention.output.LayerNorm.weight", (H,)),
                   ("attention.output.LayerNorm.bias", (H,)),
                   ("intermediate.dense.weight", (FFN, H)),
                   ("intermediate.dense.bias", (FFN,)),
                   ("output.dense.weight", (H, FFN)),
                   ("output.dense.bias", (H,)),
                   ("output.LayerNorm.weight", (H,)),
                   ("output.LayerNorm.bias", (H,))]:
        shapes[p + nm] = sh
    header, blob = {}, bytearray()
    for name, shape in shapes.items():
        n = 1
        for d in shape: n *= d
        data = (rng.standard_normal(n) * 0.05).astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(shape),
                        "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    st = struct.pack("<Q", len(hj)) + hj + bytes(blob)
    cfg = {"model_type": "bert", "num_hidden_layers": 1,
           "hidden_size": H, "intermediate_size": FFN,
           "num_attention_heads": 2, "vocab_size": V,
           "max_position_embeddings": 16, "layer_norm_eps": 1e-12}
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + \
            [f"tok{i}" for i in range(V - 5)]
    return {"model.safetensors": st,
            "config.json": json.dumps(cfg).encode(),
            "vocab.txt": ("\n".join(vocab) + "\n").encode()}

SEEDS = {}
def load_seeds():
    if SEEDS: return SEEDS
    os.makedirs(FIXTURE_DIR, exist_ok=True)
    if not os.path.exists(os.path.join(FIXTURE_DIR, "fixture.gguf")):
        subprocess.run([sys.executable, os.path.join(
            ROOT, "tools/make_gguf_fixture.py"),
            os.path.join(FIXTURE_DIR, "fixture.gguf")],
            check=True, capture_output=True)
    if not os.path.exists(os.path.join(FIXTURE_DIR,
                                       "fixture-qwen2.gguf")):
        subprocess.run([sys.executable, os.path.join(
            ROOT, "tools/make_qwen_fixtures.py"), FIXTURE_DIR],
            check=True, capture_output=True)
    for name in ("fixture", "fixture-qwen2", "fixture-qwen3"):
        path = os.path.join(FIXTURE_DIR, name + ".gguf")
        with open(path, "rb") as f:
            SEEDS[name] = f.read()
    SEEDS["st-llama"] = tiny_llama_dir_files()
    SEEDS["st-bert"] = tiny_bert_dir_files()
    return SEEDS

# ------------------------------------------------------- GGUF structure
KV_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
         10: 8, 11: 8, 12: 8}
def scan_gguf(d):
    """Locate patchable fields: returns dict of lists of (off, kind, label).
    kind in u32/u64/f32/str-len. Only used on valid seeds."""
    fields = {"u32": [], "u64": [], "f32": [], "strlen": []}
    off = 4
    def u32(o): return struct.unpack_from("<I", d, o)[0]
    def u64(o): return struct.unpack_from("<Q", d, o)[0]
    fields["u32"].append((off, "version")); off += 4
    fields["u64"].append((off, "n_tensors")); n_t = u64(off); off += 8
    fields["u64"].append((off, "n_kv")); n_kv = u64(off); off += 8
    def rd_str(o, label):
        fields["strlen"].append((o, label + ":len"))
        n = u64(o); o += 8
        return d[o:o + n].decode("utf-8", "replace"), o + n
    for _ in range(n_kv):
        key, off = rd_str(off, "kv-key")
        fields["u32"].append((off, key + ":type")); t = u32(off); off += 4
        if t == 8:
            _, off = rd_str(off, key)
        elif t == 9:
            fields["u32"].append((off, key + ":arr-type")); et = u32(off)
            off += 4
            fields["u64"].append((off, key + ":arr-count"))
            n = u64(off); off += 8
            if et == 8:
                for j in range(n):
                    _, off = rd_str(off, f"{key}[{j}]")
            else:
                off += n * KV_SZ[et]
        else:
            kind = {4: "u32", 5: "u32", 6: "f32", 10: "u64",
                    11: "u64"}.get(t)
            if kind: fields[kind].append((off, key))
            off += KV_SZ[t]
    for _ in range(n_t):
        name, off = rd_str(off, "tensor-name")
        fields["u32"].append((off, name + ":ndims")); nd = u32(off); off += 4
        for j in range(nd):
            fields["u64"].append((off, f"{name}:dim{j}")); off += 8
        fields["u32"].append((off, name + ":type")); off += 4
        fields["u64"].append((off, name + ":offset")); off += 8
    fields["header_end"] = off
    return fields

GGUF_FIELDS = {}
def gguf_fields(name, data):
    if name not in GGUF_FIELDS:
        GGUF_FIELDS[name] = scan_gguf(data)
    return GGUF_FIELDS[name]

def mutate_gguf(rng, name, data):
    d = bytearray(data)
    f = gguf_fields(name, data)
    r = rng.random()
    if r < 0.30:      # structured field patch (1-3 fields)
        desc = []
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            kind = rng.choice(("u32", "u64", "f32", "strlen"))
            if not f[kind]: continue
            off, label = rng.choice(f[kind])
            if kind == "u32":
                v = rng.choice(EVIL_U32)
                struct.pack_into("<I", d, off, v)
            elif kind in ("u64", "strlen"):
                v = rng.choice(EVIL_U64)
                struct.pack_into("<Q", d, off, v)
            else:
                v = rng.choice(EVIL_F32)
                struct.pack_into("<f", d, off, v)
            desc.append(f"{label}={v}")
        return bytes(d), "field:" + ",".join(desc)
    if r < 0.50:      # byte flips, biased to header region
        desc = []
        for _ in range(rng.choice((1, 2, 4, 8, 16))):
            hi = f["header_end"] if rng.random() < 0.8 else len(d)
            pos = rng.randrange(hi)
            d[pos] ^= 1 << rng.randrange(8)
            desc.append(str(pos))
        return bytes(d), "flip:" + ",".join(desc)
    if r < 0.62:      # truncation
        n = rng.randrange(len(d))
        return bytes(d[:n]), f"trunc:{n}"
    if r < 0.72:      # duplicate tensor name (same-length q->k etc.)
        for a, b in ((b"attn_q", b"attn_k"), (b"ffn_gate", b"ffn_down"),
                     (b"token_embd", b"output_norm")):
            if a in d and len(a) == len(b):
                return bytes(d).replace(a, b, 1), f"dupname:{a.decode()}"
        return bytes(d), "dupname:none"
    if r < 0.82:      # string content corruption in header
        pos = rng.randrange(f["header_end"])
        ln = rng.choice((1, 4, 16, 64))
        for j in range(pos, min(len(d), pos + ln)):
            d[j] = rng.randrange(256)
        return bytes(d), f"garbage:{pos}+{ln}"
    # append junk / extend
    return bytes(d) + bytes(rng.randrange(256)
                             for _ in range(rng.choice((1, 64, 4096)))), \
        "append"

# ------------------------------------------------- safetensors mutation
def st_rebuild(header, blob):
    hj = json.dumps(header).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    return struct.pack("<Q", len(hj)) + hj + blob

def mutate_st(rng, files):
    files = dict(files)
    st = files["model.safetensors"]
    hlen, = struct.unpack_from("<Q", st, 0)
    header = json.loads(st[8:8 + hlen])
    blob = st[8 + hlen:]
    cfg = json.loads(files["config.json"])
    r = rng.random()
    names = [k for k in header if k != "__metadata__"]
    if r < 0.34:      # header semantic tweak
        desc = []
        for _ in range(rng.choice((1, 1, 2))):
            name = rng.choice(names)
            e = header[name]
            what = rng.choice(("shape", "dtype", "offsets", "delete",
                               "extra-key", "shape-type"))
            if what == "shape":
                e["shape"] = [rng.choice(EVIL_U32[:20])
                              for _ in range(rng.choice((0, 1, 2, 2, 3)))]
            elif what == "dtype":
                e["dtype"] = rng.choice(("F32", "F16", "BF16", "I64",
                                         "F64", "f32", "", 3, None))
            elif what == "offsets":
                e["data_offsets"] = [rng.choice(EVIL_U64[:24]),
                                     rng.choice(EVIL_U64[:24])]
            elif what == "delete":
                header.pop(name, None)
                names = [k for k in header if k != "__metadata__"]
                if not names: break
            elif what == "extra-key":
                e["bogus"] = {"x": [1] * rng.choice((1, 100))}
            else:
                e["shape"] = rng.choice(("64", [64.0, 32], [-1, 32],
                                         [True, 32], None, [[64], 32]))
            desc.append(f"{name}:{what}")
        files["model.safetensors"] = st_rebuild(header, blob)
        return files, "st-header:" + ",".join(desc)
    if r < 0.52:      # config tweak
        keys = list(cfg)
        desc = []
        for _ in range(rng.choice((1, 1, 2))):
            k = rng.choice(keys + ["model_type", "bos_token_id",
                                   "eos_token_id", "tie_word_embeddings"])
            cfg[k] = rng.choice((0, 1, -1, 2, 3, 32, 64, 128, 129, 259,
                                 65536, 1 << 24, 1 << 31, 1.5, "64",
                                 "llama", "bert", "qwen3", None, True,
                                 [], [1, 2], float("nan"), float("inf")))
            desc.append(k)
        files["config.json"] = json.dumps(cfg).encode()
        return files, "config:" + ",".join(desc)
    if r < 0.68:      # tokenizer tweak
        if "tokenizer.json" in files:
            tok = json.loads(files["tokenizer.json"])
            what = rng.choice(("vocab-id", "vocab-del", "merges",
                               "added-id", "merges-type"))
            if what == "vocab-id":
                k = rng.choice(list(tok["model"]["vocab"]))
                tok["model"]["vocab"][k] = rng.choice(
                    (0, 1, 256, 258, 259, -1, 1 << 24, "3", 1.5))
            elif what == "vocab-del":
                tok["model"]["vocab"].pop(
                    rng.choice(list(tok["model"]["vocab"])), None)
            elif what == "merges":
                tok["model"]["merges"] = rng.choice(
                    ([], ["a b"], ["x y"], ["ab"], [["a", "b"]],
                     [[1, 2]], ["a b c"], [None], "a b"))
            elif what == "added-id":
                tok["added_tokens"][0]["id"] = rng.choice(
                    (0, 257, 259, -1, 1 << 24, "x"))
            else:
                tok["model"]["merges"] = rng.choice((None, 3, {"a": 1}))
            files["tokenizer.json"] = json.dumps(tok).encode()
            return files, "tokenizer:" + what
        lines = files["vocab.txt"].decode().splitlines()
        what = rng.choice(("del", "dup", "empty", "long"))
        if what == "del" and lines: lines.pop(rng.randrange(len(lines)))
        elif what == "dup": lines.append(lines[2])
        elif what == "empty": lines = []
        else: lines[3] = "x" * 5000
        files["vocab.txt"] = ("\n".join(lines) + "\n").encode()
        return files, "vocab:" + what
    if r < 0.80:      # raw flips / truncation of safetensors
        d = bytearray(st)
        if rng.random() < 0.5:
            n = rng.randrange(len(d))
            files["model.safetensors"] = bytes(d[:n])
            return files, f"st-trunc:{n}"
        for _ in range(rng.choice((1, 4, 16))):
            pos = rng.randrange(min(len(d), 8 + hlen + 64))
            d[pos] ^= 1 << rng.randrange(8)
        files["model.safetensors"] = bytes(d)
        return files, "st-flip"
    if r < 0.90:      # duplicate JSON keys / deep nesting in header
        if rng.random() < 0.5:
            raw = st[8:8 + hlen].decode().strip()
            dup = raw[:-1] + f',"{names[0]}":' + \
                json.dumps(header[names[0]]) + "}"
            hj = dup.encode()
            hj += b" " * ((8 - len(hj) % 8) % 8)
            files["model.safetensors"] = \
                struct.pack("<Q", len(hj)) + hj + blob
            return files, "st-dupkey"
        deep = ('{"a":' * 2000 + "1" + "}" * 2000).encode()
        files["config.json"] = deep
        return files, "config-deepnest"
    # hlen lie
    d = bytearray(st)
    struct.pack_into("<Q", d, 0, rng.choice(EVIL_U64))
    files["model.safetensors"] = bytes(d)
    return files, "st-hlen"

# ---------------------------------------------------------------- worker
class CaseTimeout(Exception):
    pass

def _alarm(sig, frm):
    raise CaseTimeout()

def rss_kb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    return 0

def run_case(seed, idx, workdir, dump_dir=None):
    rng = random.Random(seed * 1000003 + idx)
    seeds = load_seeds()
    pick = rng.random()
    if pick < 0.55:
        name = rng.choice(("fixture", "fixture", "fixture",
                           "fixture-qwen2", "fixture-qwen3"))
        data, desc = mutate_gguf(rng, name, seeds[name])
        kind = "gguf:" + name
    else:
        name = "st-llama" if rng.random() < 0.75 else "st-bert"
        files, desc = mutate_st(rng, seeds[name])
        kind = name
    desc = f"{kind} {desc}"
    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        if kind.startswith("gguf"):
            with open(os.path.join(dump_dir, "input.gguf"), "wb") as f:
                f.write(data)
        else:
            for fn, content in files.items():
                p = os.path.join(dump_dir, fn)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(content)
        with open(os.path.join(dump_dir, "case.json"), "w") as f:
            json.dump({"seed": seed, "idx": idx, "desc": desc}, f)
    out_pack = os.path.join(workdir, "out.noempack")
    for p in (out_pack, out_pack + ".manifest.json"):
        if os.path.exists(p): os.unlink(p)
    import contextlib
    signal.setitimer(signal.ITIMER_REAL, CASE_TIMEOUT)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if kind.startswith("gguf"):
                import gguf_to_pack as gp
                inp = os.path.join(workdir, "input.gguf")
                with open(inp, "wb") as f:
                    f.write(data)
                gg = gp.GGUF(inp)
                gp.convert(gg, out_pack, licence="apache-2.0")
            else:
                import convert_pack as cp
                mdir = os.path.join(workdir, "model")
                os.makedirs(mdir, exist_ok=True)
                for old in os.listdir(mdir):
                    os.unlink(os.path.join(mdir, old))
                for fn, content in files.items():
                    with open(os.path.join(mdir, fn), "wb") as f:
                        f.write(content)
                cp.convert(mdir, out_pack)
    except CaseTimeout:
        return {"idx": idx, "cls": "timeout", "desc": desc}
    except ValueError as e:
        return {"idx": idx, "cls": "ok_reject", "desc": desc,
                "err": str(e)[:160]}
    except BaseException as e:                     # noqa: BLE001 - fuzz
        return {"idx": idx, "cls": "unclean", "desc": desc,
                "err": f"{type(e).__name__}: {e}"[:200]}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    size = os.path.getsize(out_pack)
    if size > 64 * 1024 * 1024:
        return {"idx": idx, "cls": "huge_output", "desc": desc,
                "err": f"pack {size} bytes"}
    import validate_pack as vp
    try:
        vp.validate(out_pack, check_crc=True)
    except BaseException as e:                     # noqa: BLE001
        return {"idx": idx, "cls": "emit_invalid", "desc": desc,
                "err": f"{type(e).__name__}: {e}"[:200]}
    return {"idx": idx, "cls": "ok_convert", "desc": desc}

def worker(seed, start, count, phase):
    resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024,) * 2)
    signal.signal(signal.SIGALRM, _alarm)
    workdir = f"/tmp/converter-fuzz-{os.getpid()}"
    os.makedirs(workdir, exist_ok=True)
    load_seeds()
    for idx in range(start, start + count):
        print(json.dumps({"idx": idx, "start": 1}), flush=True)
        res = run_case(seed, idx, workdir)
        if rss_kb() > RSS_CAP_KB and res["cls"].startswith("ok"):
            res = dict(res, cls="oom_rss", err=f"rss {rss_kb()} KiB")
        if not res["cls"].startswith("ok"):
            dump = os.path.join(ROOT, "fuzz", "converter-findings", phase,
                                f"case-{idx}-{res['cls']}")
            run_case_dump(seed, idx, workdir, dump)
            res["dump"] = os.path.relpath(dump, ROOT)
        print(json.dumps(res), flush=True)
        if res["cls"] == "oom_rss":
            return 3
    return 0

def run_case_dump(seed, idx, workdir, dump):
    """Re-derive the mutated input and dump it (no conversion)."""
    rng = random.Random(seed * 1000003 + idx)
    seeds = load_seeds()
    pick = rng.random()
    os.makedirs(dump, exist_ok=True)
    if pick < 0.55:
        name = rng.choice(("fixture", "fixture", "fixture",
                           "fixture-qwen2", "fixture-qwen3"))
        data, desc = mutate_gguf(rng, name, seeds[name])
        with open(os.path.join(dump, "input.gguf"), "wb") as f:
            f.write(data)
        kind = "gguf:" + name
    else:
        name = "st-llama" if rng.random() < 0.75 else "st-bert"
        files, desc = mutate_st(rng, seeds[name])
        for fn, content in files.items():
            with open(os.path.join(dump, fn), "wb") as f:
                f.write(content)
        kind = name
    with open(os.path.join(dump, "case.json"), "w") as f:
        json.dump({"seed": seed, "idx": idx, "desc": f"{kind} {desc}"}, f)

# ------------------------------------------------------------ orchestrator
def campaign(seed, cases, phase, chunk=500):
    counts, findings = {}, []
    idx, t0 = 0, time.time()
    while idx < cases:
        n = min(chunk, cases - idx)
        cmd = ["nice", "-n", "10", sys.executable,
               os.path.abspath(__file__), "worker",
               "--seed", str(seed), "--start", str(idx),
               "--count", str(n), "--phase", phase]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True)
        cur, done_upto, last = None, idx - 1, time.time()
        import select
        buf = ""
        while True:
            r, _, _ = select.select([proc.stdout], [], [], 1.0)
            if r:
                line = proc.stdout.readline()
                if not line:
                    break
                last = time.time()
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("start"):
                    cur = rec["idx"]
                    continue
                done_upto = rec["idx"]
                counts[rec["cls"]] = counts.get(rec["cls"], 0) + 1
                if not rec["cls"].startswith("ok"):
                    findings.append(rec)
            elif time.time() - last > 20:
                proc.kill()
                break
            if proc.poll() is not None and not r:
                # drain
                for line in proc.stdout:
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("start"):
                        cur = rec["idx"]; continue
                    done_upto = rec["idx"]
                    counts[rec["cls"]] = counts.get(rec["cls"], 0) + 1
                    if not rec["cls"].startswith("ok"):
                        findings.append(rec)
                break
        proc.wait()
        nxt = done_upto + 1
        if nxt < idx + n and cur is not None and cur >= nxt:
            # worker died/stalled on case cur
            rec = {"idx": cur, "cls": "worker_crash",
                   "desc": f"worker exit {proc.returncode}"}
            counts["worker_crash"] = counts.get("worker_crash", 0) + 1
            findings.append(rec)
            dump = os.path.join(ROOT, "fuzz", "converter-findings", phase,
                                f"case-{cur}-worker_crash")
            run_case_dump(seed, cur, "/tmp", dump)
            nxt = cur + 1
        idx = max(nxt, idx + 1) if nxt <= idx else nxt
        el = time.time() - t0
        print(f"[{phase}] {min(idx, cases)}/{cases} "
              f"{el:.0f}s counts={counts}", flush=True)
    summary = {"seed": seed, "cases": cases, "phase": phase,
               "wall_s": round(time.time() - t0, 1), "counts": counts,
               "findings": findings}
    out = os.path.join(ROOT, "fuzz", f"converter-campaign-{phase}.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in
                      ("seed", "cases", "phase", "wall_s", "counts")}))
    return summary

def main(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    for name in ("campaign", "worker"):
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=20261226)
        p.add_argument("--phase", default="pre")
        if name == "campaign":
            p.add_argument("--cases", type=int, default=20000)
        else:
            p.add_argument("--start", type=int, required=True)
            p.add_argument("--count", type=int, required=True)
    ap.add_argument("--only", type=int)
    ap.add_argument("--seed", type=int, default=20261226)
    a = ap.parse_args(argv[1:])
    if a.cmd == "campaign":
        campaign(a.seed, a.cases, a.phase)
        return 0
    if a.cmd == "worker":
        return worker(a.seed, a.start, a.count, a.phase)
    if a.only is not None:
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024,) * 2)
        signal.signal(signal.SIGALRM, _alarm)
        workdir = f"/tmp/converter-fuzz-{os.getpid()}"
        os.makedirs(workdir, exist_ok=True)
        dump = os.path.join(ROOT, "fuzz", "converter-findings", "only",
                            f"case-{a.only}")
        run_case_dump(a.seed, a.only, workdir, dump)
        print(run_case(a.seed, a.only, workdir))
        print("dumped to", dump)
        return 0
    ap.print_help()
    return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv))
