#!/usr/bin/env python3
"""Memory-light safetensors inspector + config validator for Noema v1.4 prep.

Reads only the 8-byte header length + JSON header (never the weights),
inventories tensors, checks data offsets/sizes against the file size,
and validates shapes against the model's config.json for the two
architectures Noema 1.4 targets: Llama-style decoder (SmolLM2) and
BERT-style encoder (all-MiniLM-L6-v2).

Usage: safetensors_inspect.py <model_dir> [--json OUT]
Exit code 0 = all checks pass, 1 = validation failure.
Pure stdlib; numpy only needed by q8_0.py.
"""
import json, os, struct, sys
from collections import Counter

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8,
               "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("file too short for safetensors header")
        (hlen,) = struct.unpack("<Q", raw)
        header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen


def inventory(path):
    header, data_start = read_header(path)
    meta = header.pop("__metadata__", {})
    tensors = {}
    for name, t in header.items():
        n = 1
        for d in t["shape"]:
            n *= d
        tensors[name] = {"dtype": t["dtype"], "shape": t["shape"],
                         "offsets": t["data_offsets"], "params": n}
    return meta, tensors, data_start


def check_offsets(path, tensors, data_start):
    problems = []
    fsize = os.path.getsize(path)
    spans = []
    for name, t in tensors.items():
        a, b = t["offsets"]
        expect = t["params"] * DTYPE_BYTES[t["dtype"]]
        if b - a != expect:
            problems.append(f"{name}: span {b-a} != params*dtype {expect}")
        spans.append((a, b, name))
    spans.sort()
    pos = 0
    for a, b, name in spans:
        if a != pos:
            problems.append(f"{name}: gap/overlap at {a}, expected {pos}")
        pos = b
    if data_start + pos != fsize:
        problems.append(f"file size {fsize} != header {data_start} + data {pos}")
    return problems


def expect(tensors, problems, name, shape):
    t = tensors.get(name)
    if t is None:
        problems.append(f"missing tensor {name}")
    elif t["shape"] != shape:
        problems.append(f"{name}: shape {t['shape']} != expected {shape}")


def validate_llama(cfg, tensors):
    p = []
    h, ffn = cfg["hidden_size"], cfg["intermediate_size"]
    layers, vocab = cfg["num_hidden_layers"], cfg["vocab_size"]
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = h // heads
    expect(tensors, p, "model.embed_tokens.weight", [vocab, h])
    expect(tensors, p, "model.norm.weight", [h])
    if cfg.get("tie_word_embeddings"):
        if "lm_head.weight" in tensors:
            p.append("tie_word_embeddings=true but lm_head.weight present")
    else:
        expect(tensors, p, "lm_head.weight", [vocab, h])
    seen = sorted({int(n.split(".")[2]) for n in tensors
                   if n.startswith("model.layers.")})
    if seen != list(range(layers)):
        p.append(f"layer indices {seen} != 0..{layers-1}")
    for i in range(layers):
        b = f"model.layers.{i}."
        expect(tensors, p, b + "input_layernorm.weight", [h])
        expect(tensors, p, b + "post_attention_layernorm.weight", [h])
        expect(tensors, p, b + "self_attn.q_proj.weight", [heads * hd, h])
        expect(tensors, p, b + "self_attn.k_proj.weight", [kv * hd, h])
        expect(tensors, p, b + "self_attn.v_proj.weight", [kv * hd, h])
        expect(tensors, p, b + "self_attn.o_proj.weight", [h, heads * hd])
        expect(tensors, p, b + "mlp.gate_proj.weight", [ffn, h])
        expect(tensors, p, b + "mlp.up_proj.weight", [ffn, h])
        expect(tensors, p, b + "mlp.down_proj.weight", [h, ffn])
        if not cfg.get("attention_bias", False):
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if b + f"self_attn.{proj}.bias" in tensors:
                    p.append(f"{b}self_attn.{proj}.bias present, attention_bias=false")
    return p


def validate_bert(cfg, tensors):
    p = []
    h, ffn = cfg["hidden_size"], cfg["intermediate_size"]
    layers, vocab = cfg["num_hidden_layers"], cfg["vocab_size"]
    pos = cfg["max_position_embeddings"]
    pre = "embeddings."
    expect(tensors, p, pre + "word_embeddings.weight", [vocab, h])
    expect(tensors, p, pre + "position_embeddings.weight", [pos, h])
    expect(tensors, p, pre + "token_type_embeddings.weight",
           [cfg["type_vocab_size"], h])
    expect(tensors, p, pre + "LayerNorm.weight", [h])
    expect(tensors, p, pre + "LayerNorm.bias", [h])
    seen = sorted({int(n.split(".")[2]) for n in tensors
                   if n.startswith("encoder.layer.")})
    if seen != list(range(layers)):
        p.append(f"layer indices {seen} != 0..{layers-1}")
    for i in range(layers):
        b = f"encoder.layer.{i}."
        for proj in ("query", "key", "value"):
            expect(tensors, p, b + f"attention.self.{proj}.weight", [h, h])
            expect(tensors, p, b + f"attention.self.{proj}.bias", [h])
        expect(tensors, p, b + "attention.output.dense.weight", [h, h])
        expect(tensors, p, b + "attention.output.dense.bias", [h])
        expect(tensors, p, b + "attention.output.LayerNorm.weight", [h])
        expect(tensors, p, b + "intermediate.dense.weight", [ffn, h])
        expect(tensors, p, b + "intermediate.dense.bias", [ffn])
        expect(tensors, p, b + "output.dense.weight", [h, ffn])
        expect(tensors, p, b + "output.dense.bias", [h])
        expect(tensors, p, b + "output.LayerNorm.weight", [h])
    # Optional tensors some BERT checkpoints ship: validate shape if present.
    # all-MiniLM-L6-v2 ships both; sentence-transformers uses mean pooling
    # (1_Pooling/config.json), so the pooler is unused for embeddings and
    # the pack converter may drop it (768x384... here 384x384) to save space.
    if "pooler.dense.weight" in tensors:
        expect(tensors, p, "pooler.dense.weight", [h, h])
        expect(tensors, p, "pooler.dense.bias", [h])
    if "embeddings.position_ids" in tensors:
        expect(tensors, p, "embeddings.position_ids", [1, pos])
    return p


def inspect(model_dir):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    path = os.path.join(model_dir, "model.safetensors")
    meta, tensors, data_start = inventory(path)
    problems = check_offsets(path, tensors, data_start)
    mt = cfg.get("model_type")
    if mt == "llama":
        problems += validate_llama(cfg, tensors)
    elif mt == "bert":
        problems += validate_bert(cfg, tensors)
    else:
        problems.append(f"no validator for model_type={mt!r}")
    params = sum(t["params"] for t in tensors.values())
    dtypes = Counter(t["dtype"] for t in tensors.values())
    matrix_params = sum(t["params"] for t in tensors.values()
                        if len(t["shape"]) == 2)
    return {
        "model_dir": model_dir, "model_type": mt,
        "architectures": cfg.get("architectures"),
        "file_bytes": os.path.getsize(path), "header_bytes": data_start,
        "metadata": meta, "tensor_count": len(tensors),
        "total_params": params, "matrix_params_2d": matrix_params,
        "non_matrix_params": params - matrix_params,
        "dtypes": dict(dtypes), "problems": problems,
        "tensors": {k: {"dtype": v["dtype"], "shape": v["shape"],
                        "params": v["params"]}
                    for k, v in sorted(tensors.items())},
    }


def main(argv):
    model_dir = argv[1]
    out = None
    if "--json" in argv:
        out = argv[argv.index("--json") + 1]
    r = inspect(model_dir)
    print(f"{model_dir}: {r['architectures']} tensors={r['tensor_count']} "
          f"params={r['total_params']:,} (2D matrices {r['matrix_params_2d']:,}, "
          f"other {r['non_matrix_params']:,}) dtypes={r['dtypes']} "
          f"file={r['file_bytes']:,} bytes header={r['header_bytes']}")
    if r["problems"]:
        print("PROBLEMS:")
        for p in r["problems"]:
            print("  -", p)
    else:
        print("validation: ALL CHECKS PASS (offsets contiguous, file size "
              "exact, every config-derived shape matches)")
    if out:
        with open(out, "w") as f:
            json.dump(r, f, indent=1)
        print("wrote", out)
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
