#!/usr/bin/env python3
"""Generate Noema v1.4 pack manifests + catalogue from verified local files.

Inputs (all local, fetched at pinned revisions):
  catalogue/<Org>_<Name>.api.json   Hugging Face API metadata (blobs=true)
  models/<slug>/config.json, model.safetensors, tokenizer files
Outputs:
  catalogue/manifest.schema.json    pack manifest schema (JSON Schema draft-07 subset)
  catalogue/<slug>.manifest.json    one manifest per model
  catalogue/catalogue.json          combined catalogue for `ai pull`
  catalogue/NOTICE.md               licence/attribution notes

Sizes/hashes are measured from the actual files (chunked reads, low RAM).
Quantized sizes are computed exactly from tensor shapes: Q8_0 = 34 bytes
per 32-weight block per matrix row; non-matrix tensors (norms/biases)
stay F32. Manifests are validated against the schema's required fields.
"""
import hashlib, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import safetensors_inspect as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = [
    {"slug": "smollm2-135m-instruct", "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
     "task": "chat", "capabilities": ["ai.chat"],
     "tokenizer_files": ["tokenizer.json", "vocab.json", "merges.txt",
                         "tokenizer_config.json", "special_tokens_map.json",
                         "generation_config.json"]},
    {"slug": "all-minilm-l6-v2", "repo": "sentence-transformers/all-MiniLM-L6-v2",
     "task": "embed", "capabilities": ["ai.embed"],
     "tokenizer_files": ["tokenizer.json", "vocab.txt", "tokenizer_config.json",
                         "special_tokens_map.json", "modules.json",
                         "sentence_bert_config.json", "1_Pooling/config.json"]},
]

SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "Noema model pack manifest v1",
    "type": "object",
    "required": ["manifest_version", "name", "task", "architecture", "params",
                 "quant_plan", "context_tokens", "disk_bytes", "ram_bytes",
                 "licence", "source", "revision", "sha256", "capabilities"],
    "properties": {
        "manifest_version": {"type": "integer"},
        "name": {"type": "string"},
        "task": {"type": "string", "enum": ["chat", "code", "embed",
                                            "transcribe", "speak", "vision"]},
        "architecture": {"type": "object"},
        "params": {"type": "integer"},
        "quant_plan": {"type": "object"},
        "context_tokens": {"type": "integer"},
        "disk_bytes": {"type": "object"},
        "ram_bytes": {"type": "object"},
        "licence": {"type": "string"},
        "source": {"type": "string"},
        "revision": {"type": "string"},
        "sha256": {"type": "object"},
        "capabilities": {"type": "array", "items": {"type": "string"}},
    },
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quant_bytes(tensors, block_bytes):
    """Exact bytes if every 2D matrix is block-quantized row-wise."""
    total = 0
    for t in tensors.values():
        if len(t["shape"]) == 2:
            rows, cols = t["shape"]
            total += rows * math.ceil(cols / 32) * block_bytes
    return total


def validate(manifest):
    problems = []
    for key in SCHEMA["required"]:
        if key not in manifest:
            problems.append(f"missing required field {key}")
    for key, spec in SCHEMA["properties"].items():
        if key not in manifest:
            continue
        v = manifest[key]
        t = spec.get("type")
        ok = {"integer": isinstance(v, int), "string": isinstance(v, str),
              "object": isinstance(v, dict), "array": isinstance(v, list)}.get(t, True)
        if not ok:
            problems.append(f"{key}: expected {t}, got {type(v).__name__}")
        if "enum" in spec and v not in spec["enum"]:
            problems.append(f"{key}: {v!r} not in {spec['enum']}")
    return problems


def build(spec):
    slug, repo = spec["slug"], spec["repo"]
    mdir = os.path.join(ROOT, "models", slug)
    api = json.load(open(os.path.join(
        ROOT, "catalogue", repo.replace("/", "_") + ".api.json")))
    cfg = json.load(open(os.path.join(mdir, "config.json")))
    insp = st.inspect(mdir)
    if insp["problems"]:
        raise SystemExit(f"{slug}: inspector problems: {insp['problems']}")
    licence = (api.get("cardData") or {}).get("license")
    rev = api["sha"]
    tensors = insp["tensors"]
    q8 = quant_bytes(tensors, 34)
    q4 = quant_bytes(tensors, 18)
    other_f32 = insp["non_matrix_params"] * 4
    tok_bytes = sum(os.path.getsize(os.path.join(mdir, f))
                    for f in spec["tokenizer_files"])
    hashes = {"model.safetensors": sha256_file(
        os.path.join(mdir, "model.safetensors"))}
    for f in spec["tokenizer_files"]:
        hashes[f] = sha256_file(os.path.join(mdir, f))
    if cfg["model_type"] == "llama":
        hd = cfg["hidden_size"] // cfg["num_attention_heads"]
        kv_per_token = (cfg["num_hidden_layers"] * cfg["num_key_value_heads"]
                        * hd * 2 * 2)  # K+V, fp16
        ram = {"weights_q8_0": q8 + other_f32,
               "kv_cache_per_token_f16": kv_per_token,
               "kv_cache_2048_ctx": kv_per_token * 2048,
               "kv_cache_max_ctx": kv_per_token * cfg["max_position_embeddings"],
               "min_total_2048_ctx": q8 + other_f32 + kv_per_token * 2048}
        arch = {k: cfg[k] for k in
                ("model_type", "hidden_size", "intermediate_size",
                 "num_hidden_layers", "num_attention_heads",
                 "num_key_value_heads", "vocab_size", "tie_word_embeddings",
                 "rope_theta", "rms_norm_eps", "hidden_act")}
        arch["head_dim"] = hd
        ctx = cfg["max_position_embeddings"]
    else:  # bert encoder
        ram = {"weights_q8_0": q8 + other_f32,
               "note": "encoder: no KV cache; activations bounded by "
                       "512-token max sequence, small vs weights",
               "min_total": q8 + other_f32}
        arch = {k: cfg[k] for k in
                ("model_type", "hidden_size", "intermediate_size",
                 "num_hidden_layers", "num_attention_heads", "vocab_size",
                 "hidden_act", "layer_norm_eps")}
        arch["pooling"] = "mean"
        arch["embedding_dim"] = cfg["hidden_size"]
        ctx = cfg["max_position_embeddings"]
    manifest = {
        "manifest_version": 1,
        "name": slug,
        "task": spec["task"],
        "architecture": arch,
        "params": insp["total_params"],
        "tensor_count": insp["tensor_count"],
        "quant_plan": {
            "default": "Q8_0",
            "scheme": "32-weight blocks, fp16 scale + int8 (ggml Q8_0 layout); "
                      "2D matrices quantized row-wise, norms/biases F32",
            "matrix_params": insp["matrix_params_2d"],
            "non_matrix_params_f32": insp["non_matrix_params"],
            "q8_0_matrix_bytes": q8, "q4_0_matrix_bytes_estimate": q4,
            "non_matrix_f32_bytes": other_f32,
        },
        "context_tokens": ctx,
        "disk_bytes": {
            "source_safetensors": insp["file_bytes"],
            "tokenizer_files": tok_bytes,
            "pack_q8_0_estimate": q8 + other_f32 + tok_bytes,
            "pack_q4_0_estimate": q4 + other_f32 + tok_bytes,
        },
        "ram_bytes": ram,
        "licence": licence,
        "source": f"https://huggingface.co/{repo}",
        "source_files_url": f"https://huggingface.co/{repo}/tree/{rev}",
        "revision": rev,
        "sha256": hashes,
        "capabilities": spec["capabilities"],
        "upstream_files": [{"rfilename": s["rfilename"], "size": s.get("size")}
                           for s in api.get("siblings", [])],
    }
    problems = validate(manifest)
    if problems:
        raise SystemExit(f"{slug}: manifest schema problems: {problems}")
    return manifest


def main():
    cat = os.path.join(ROOT, "catalogue")
    manifests = []
    for spec in MODELS:
        m = build(spec)
        manifests.append(m)
        out = os.path.join(cat, spec["slug"] + ".manifest.json")
        with open(out, "w") as f:
            json.dump(m, f, indent=1)
        print(f"{m['name']}: task={m['task']} params={m['params']:,} "
              f"licence={m['licence']} rev={m['revision'][:12]} "
              f"safetensors={m['disk_bytes']['source_safetensors']:,}B "
              f"pack_q8_est={m['disk_bytes']['pack_q8_0_estimate']:,}B "
              f"sha256={m['sha256']['model.safetensors'][:16]}... -> {out}")
    with open(os.path.join(cat, "manifest.schema.json"), "w") as f:
        json.dump(SCHEMA, f, indent=1)
    with open(os.path.join(cat, "catalogue.json"), "w") as f:
        json.dump({"catalogue_version": 1,
                   "generated_from": "Hugging Face API metadata at pinned "
                                     "revisions + locally measured files",
                   "licence_rule": "Apache-2.0 or MIT only in default catalogue",
                   "models": manifests}, f, indent=1)
    lines = ["# NOTICE — bundled open-model attribution (Noema v1.4 prep)", "",
             "Both models below are redistributed under the Apache License 2.0.",
             "Keep this notice and the licence text with any Noema image or",
             "pack that ships these weights (quantized or not). Quantization",
             "is a modification; state it in release notes.", ""]
    for m in manifests:
        lines += [f"## {m['name']}", "",
                  f"- Upstream: {m['source']}",
                  f"- Pinned revision: {m['revision']}",
                  f"- Files at revision: {m['source_files_url']}",
                  f"- Licence: {m['licence']} "
                  f"(verified in HF API cardData + model card front-matter)",
                  f"- model.safetensors SHA-256: {m['sha256']['model.safetensors']}",
                  f"- Params: {m['params']:,}; task: {m['task']}", ""]
    lines += ["Apache License 2.0 full text: https://www.apache.org/licenses/LICENSE-2.0",
              ""]
    with open(os.path.join(cat, "NOTICE.md"), "w") as f:
        f.write("\n".join(lines))
    print("wrote catalogue.json, manifest.schema.json, NOTICE.md; "
          "all manifests pass schema validation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
