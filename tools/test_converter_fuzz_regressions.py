#!/usr/bin/env python3
"""Converter-input fuzz regressions: crafted GGUF / safetensors inputs
that must be rejected cleanly (ValueError, CLI exit 1, no partial pack)
or, for valid controls, convert to a validate_pack-clean pack.

Cases distilled from fuzz/converter_fuzz.py pre-fix campaign
(seed 20261226) + targeted bogus-accept probes (dtype lies, tensor
span lies, overlaps). Run from repo root:
  python3 tools/test_converter_fuzz_regressions.py
"""
import copy, io, json, os, struct, subprocess, sys, tempfile
import contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tools", "fuzz"))
import converter_fuzz as cf
import convert_pack as cp
import gguf_to_pack as gp
import validate_pack as vp

fails = []
TMP = tempfile.mkdtemp(prefix="conv-fuzz-regr-")

def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)

def expect_reject(name, fn):
    out = os.path.join(TMP, "out.noempack")
    for p in (out, out + ".manifest.json"):
        if os.path.exists(p):
            os.unlink(p)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(out)
    except ValueError as e:
        check(name, not os.path.exists(out),
              f"clean reject, no partial pack: {str(e)[:70]}")
        return
    except BaseException as e:  # noqa: BLE001
        check(name, False, f"unclean {type(e).__name__}: {e}")
        return
    check(name, False, "converted bogus input without error")

def expect_ok(name, fn):
    out = os.path.join(TMP, "out.noempack")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(out)
        info = vp.validate(out, check_crc=True)
        check(name, True, info)
    except BaseException as e:  # noqa: BLE001
        check(name, False, f"{type(e).__name__}: {e}")

seeds = cf.load_seeds()
FIX = seeds["fixture"]
FIELDS = cf.scan_gguf(FIX)

def gguf_case(data):
    def fn(out):
        inp = os.path.join(TMP, "in.gguf")
        with open(inp, "wb") as f:
            f.write(data)
        gp.convert(gp.GGUF(inp), out, licence="apache-2.0")
    return fn

def patch_field(data, label, value, kind):
    d = bytearray(data)
    off = dict((l, o) for o, l in FIELDS[kind])[label]
    fmt = {"u32": "<I", "u64": "<Q", "f32": "<f", "strlen": "<Q"}[kind]
    struct.pack_into(fmt, d, off, value)
    return bytes(d)

# ---- GGUF valid control + crafted rejects
expect_ok("gguf fixture converts valid", gguf_case(FIX))
expect_reject("gguf truncated mid-tensor (was hang)",
              gguf_case(FIX[:16972]))
expect_reject("gguf truncated header", gguf_case(FIX[:100]))
expect_reject("gguf empty", gguf_case(b""))
expect_reject("gguf rope_theta -inf (was emit_invalid)",
              gguf_case(patch_field(FIX, "llama.rope.freq_base",
                                    float("-inf"), "f32")))
expect_reject("gguf eps inf (was emit_invalid)",
              gguf_case(patch_field(
                  FIX, "llama.attention.layer_norm_rms_epsilon",
                  float("inf"), "f32")))
expect_reject("gguf alignment 0 (was ZeroDivision)",
              gguf_case(patch_field(FIX, "general.alignment", 0, "u32")))
expect_reject("gguf alignment huge",
              gguf_case(patch_field(FIX, "general.alignment",
                                    1 << 30, "u32")))
expect_reject("gguf block_count huge (was OOM/hang)",
              gguf_case(patch_field(FIX, "llama.block_count",
                                    1 << 30, "u32")))
expect_reject("gguf block_count 0",
              gguf_case(patch_field(FIX, "llama.block_count", 0, "u32")))
expect_reject("gguf hidden mismatch vs tensor shapes",
              gguf_case(patch_field(FIX, "llama.embedding_length",
                                    128, "u32")))
expect_reject("gguf head_count 0",
              gguf_case(patch_field(FIX, "llama.attention.head_count",
                                    0, "u32")))
expect_reject("gguf bos >= vocab",
              gguf_case(patch_field(FIX, "tokenizer.ggml.bos_token_id",
                                    99999, "u32")))
expect_reject("gguf merges array count huge (was MemoryError)",
              gguf_case(patch_field(FIX, "tokenizer.ggml.merges:arr-count",
                                    1 << 62, "u64")))
expect_reject("gguf tokens array count huge",
              gguf_case(patch_field(FIX, "tokenizer.ggml.tokens:arr-count",
                                    1 << 40, "u64")))
expect_reject("gguf kv type unknown (was KeyError)",
              gguf_case(patch_field(FIX, "llama.rope.freq_base:type",
                                    255, "u32")))
expect_reject("gguf tensor dim huge (was OverflowError/huge pack)",
              gguf_case(patch_field(
                  FIX, "blk.0.attn_output.weight:dim0", 1 << 62, "u64")))
expect_reject("gguf tensor offset beyond EOF (was hang)",
              gguf_case(patch_field(
                  FIX, "blk.0.attn_output.weight:offset", 1 << 40, "u64")))
expect_reject("gguf tensor ndims 0 (dir desync)",
              gguf_case(patch_field(
                  FIX, "blk.0.attn_output.weight:ndims", 0, "u32")))
expect_reject("gguf duplicate tensor name q->k",
              gguf_case(FIX.replace(b"attn_q", b"attn_k", 1)))
expect_reject("gguf n_kv huge",
              gguf_case(patch_field(FIX, "n_kv", 1 << 60, "u64")))
expect_reject("gguf n_tensors huge",
              gguf_case(patch_field(FIX, "n_tensors", 1 << 60, "u64")))

# ---- safetensors valid controls + crafted rejects
def st_case(files):
    def fn(out):
        mdir = os.path.join(TMP, "model")
        os.makedirs(mdir, exist_ok=True)
        for old in os.listdir(mdir):
            os.unlink(os.path.join(mdir, old))
        for fn_, content in files.items():
            with open(os.path.join(mdir, fn_), "wb") as f:
                f.write(content)
        cp.convert(mdir, out)
    return fn

def st_tweak(files, header_fn=None, cfg_fn=None, tok_fn=None):
    files = dict(files)
    if header_fn:
        st = files["model.safetensors"]
        hlen, = struct.unpack_from("<Q", st, 0)
        header = json.loads(st[8:8 + hlen])
        header_fn(header)
        files["model.safetensors"] = cf.st_rebuild(header, st[8 + hlen:])
    if cfg_fn:
        cfg = json.loads(files["config.json"])
        cfg_fn(cfg)
        files["config.json"] = json.dumps(cfg).encode()
    if tok_fn and "tokenizer.json" in files:
        tok = json.loads(files["tokenizer.json"])
        tok_fn(tok)
        files["tokenizer.json"] = json.dumps(tok).encode()
    return files

def _dup_files(files):
    st = files["model.safetensors"]
    hlen, = struct.unpack_from("<Q", st, 0)
    raw = st[8:8 + hlen].decode().strip()
    header = json.loads(raw)
    name = "model.norm.weight"
    dup = raw[:-1] + f',"{name}":' + json.dumps(header[name]) + "}"
    hj = dup.encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    return {**files, "model.safetensors":
            struct.pack("<Q", len(hj)) + hj + st[8 + hlen:]}

LL = seeds["st-llama"]
BE = seeds["st-bert"]
expect_ok("st llama converts valid", st_case(LL))
expect_ok("st bert converts valid", st_case(BE))
expect_reject("st dtype lie F16 over F32 span (was bogus-accept)",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h["model.norm.weight"].update(dtype="F16"))))
expect_reject("st data_offsets beyond EOF",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h["model.norm.weight"].update(
                          data_offsets=[0, 1 << 40]))))
expect_reject("st data_offsets end<start",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h["model.norm.weight"].update(
                          data_offsets=[256, 0]))))
expect_reject("st tensor spans overlap",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h["model.layers.0.input_layernorm.weight"].update(
                          data_offsets=h["model.norm.weight"]
                          ["data_offsets"]))))
expect_reject("st shape bool dim (was emit_invalid)",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h["model.layers.0.self_attn.k_proj.weight"].update(
                          shape=[True, 32]))))
expect_reject("st shape huge cols (was alloc blowup)",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h["model.embed_tokens.weight"].update(
                          shape=[259, 1 << 40]))))
expect_reject("st shape 3d",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h["model.norm.weight"].update(shape=[4, 4, 4]))))
expect_reject("st missing tensor (was AssertionError)",
              st_case(st_tweak(LL, header_fn=lambda h:
                      h.pop("model.norm.weight"))))
expect_reject("st duplicate header key", st_case(_dup_files(LL)))
expect_reject("st hlen huge",
              st_case({**LL, "model.safetensors":
                       struct.pack("<Q", 1 << 60) +
                       LL["model.safetensors"][8:]}))
expect_reject("config layers huge (was OOM/hang)",
              st_case(st_tweak(LL, cfg_fn=lambda c:
                      c.update(num_hidden_layers=1 << 30))))
expect_reject("config layers str (was TypeError)",
              st_case(st_tweak(LL, cfg_fn=lambda c:
                      c.update(num_hidden_layers="1"))))
expect_reject("config rope NaN (was emit_invalid)",
              st_case({**LL, "config.json":
                       LL["config.json"].replace(b"10000.0", b"NaN")}))
expect_reject("config eps negative (was emit_invalid)",
              st_case(st_tweak(LL, cfg_fn=lambda c:
                      c.update(rms_norm_eps=-1.0))))
expect_reject("config eos empty list (was IndexError)",
              st_case(st_tweak(LL, cfg_fn=lambda c:
                      c.update(eos_token_id=[]))))
expect_reject("config bos >= vocab",
              st_case(st_tweak(LL, cfg_fn=lambda c:
                      c.update(bos_token_id=99999))))
expect_reject("config deep nesting (was RecursionError)",
              st_case({**LL, "config.json":
                       ('{"a":' * 2000 + "1" + "}" * 2000).encode()}))
expect_reject("tokenizer vocab id huge",
              st_case(st_tweak(LL, tok_fn=lambda t:
                      t["model"]["vocab"].update(a=1 << 24))))
expect_reject("tokenizer merge unknown token",
              st_case(st_tweak(LL, tok_fn=lambda t:
                      t["model"].update(merges=["x y"]))))
expect_reject("tokenizer added id huge",
              st_case(st_tweak(LL, tok_fn=lambda t:
                      t["added_tokens"][0].update(id=1 << 24))))
expect_reject("config model_type bert on llama dir (missing vocab.txt)",
              st_case(st_tweak(LL, cfg_fn=lambda c:
                      c.update(model_type="bert"))))
expect_reject("bert vocab lacks [CLS] (was emit_invalid)",
              st_case({**BE, "vocab.txt":
                       BE["vocab.txt"].replace(b"[CLS]", b"[XYZ]")}))


# ---- CLI clean exit (no traceback) on bogus input
inp = os.path.join(TMP, "bad.gguf")
with open(inp, "wb") as f:
    f.write(FIX[:1000])
r = subprocess.run([sys.executable,
                    os.path.join(ROOT, "tools", "gguf_to_pack.py"),
                    inp, os.path.join(TMP, "cli.noempack")],
                   capture_output=True, text=True, timeout=60)
check("gguf CLI clean error exit", r.returncode == 1 and
      "Traceback" not in r.stderr, r.stderr.strip()[:100])
check("gguf CLI no partial pack",
      not os.path.exists(os.path.join(TMP, "cli.noempack")))

print(f"\n{len(fails)} failures" if fails else "\nALL PASS")
sys.exit(1 if fails else 0)
