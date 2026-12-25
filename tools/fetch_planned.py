#!/usr/bin/env python3
"""Fetch HF API metadata for planned (not downloaded) catalogue models.

Writes models/planned_models.json: pinned revision, licence as
declared in the HF card, file sizes, config subset. No weights are
downloaded and no hashes are invented for undownloaded files — entries
are status=planned until a pack is built and measured locally.
"""
import json, urllib.request

REPOS = [
    ("smollm2-360m-instruct", "chat", "HuggingFaceTB/SmolLM2-360M-Instruct"),
    ("qwen3-0.6b", "chat", "Qwen/Qwen3-0.6B"),
    ("qwen2.5-coder-0.5b-instruct", "code",
     "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
    ("bge-small-en-v1.5", "embed", "BAAI/bge-small-en-v1.5"),
    ("whisper-tiny", "transcribe", "openai/whisper-tiny"),
    ("kokoro-82m", "speak", "hexgrad/Kokoro-82M"),
    ("smolvlm-256m-instruct", "describe",
     "HuggingFaceTB/SmolVLM-256M-Instruct"),
]
CONFIG_KEYS = ("model_type", "hidden_size", "intermediate_size",
               "num_hidden_layers", "num_attention_heads",
               "num_key_value_heads", "vocab_size",
               "max_position_embeddings", "head_dim", "d_model",
               "encoder_layers", "decoder_layers", "tie_word_embeddings")


def get(url):
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 noema-prep"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main():
    out = []
    for name, task, repo in REPOS:
        m = get(f"https://huggingface.co/api/models/{repo}?blobs=true")
        sib = m.get("siblings", [])
        entry = {
            "name": name, "task": task, "status": "planned",
            "source": f"https://huggingface.co/{repo}",
            "revision": m.get("sha"),
            "licence_api": (m.get("cardData") or {}).get("license"),
            "licence_verified_locally": False,
            "safetensors_bytes": sum(
                s.get("size", 0) for s in sib
                if s["rfilename"].endswith(".safetensors")),
            "repo_total_bytes": sum(s.get("size", 0) for s in sib),
            "files": [{"name": s["rfilename"], "size": s.get("size")}
                      for s in sib],
        }
        try:
            cfg = get(f"https://huggingface.co/{repo}/resolve/"
                      f"{m['sha']}/config.json")
            entry["config"] = {k: cfg[k] for k in CONFIG_KEYS if k in cfg}
        except Exception as e:
            entry["config_error"] = str(e)
        out.append(entry)
        print(name, entry["revision"][:12], entry["licence_api"],
              f"safetensors={entry['safetensors_bytes']/1e6:.1f}MB")
    doc = {
        "generated_from": "HF API metadata (no weights downloaded)",
        "note": "status=planned; licence as declared in HF card, not yet "
                "verified locally; no file hashes for undownloaded files. "
                "Whisper upstream is MIT; HF card declares apache-2.0 — "
                "verify before bundling.",
        "models": out,
    }
    with open("models/planned_models.json", "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print("wrote models/planned_models.json")


if __name__ == "__main__":
    main()
