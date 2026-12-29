#!/usr/bin/env python3
"""Unit tests for tools/router.py (deterministic routing rules).
Catalogue v2 (v1.6 Many Minds): 360M GGUF-Q4, Qwen2.5-Coder and bge
packs installed+host-verified; Qwen3-0.6B GGUF-Q4 pack verified
(RAM 631, chat wins >=768); whisper/kokoro/smolvlm still gated."""
import copy, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import router

CAT = router.load_catalogue()
ALL = [m["name"] for m in CAT]
fails = 0


def check(label, got, want):
    global fails
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'} {label}: got={got} want={want}")
    if not ok:
        fails += 1


def pick(task, ram, installed=ALL, **kw):
    return router.route(task, ram, installed, CAT, **kw)["model"]


# default installed set (installed+core only): best chat is 360M GGUF-Q4
check("chat 512 default-installed",
      router.route("chat", 512, None, CAT)["model"],
      "smollm2-360m-q4")
check("code 512 default-installed",
      router.route("code", 512, None, CAT)["model"],
      "qwen2.5-coder-0.5b-q4")
check("embed 128 default-installed",
      router.route("embed", 128, None, CAT)["model"],
      "bge-small-en-v1.5")
# planned models only route when installed
check("chat 4096 only-135-installed",
      pick("chat", 4096, ["smollm2-135m-q8"]),
      "smollm2-135m-q8")
# RAM ladder over installed 135 variants
check("chat 200 all-135", pick("chat", 200, [
    "smollm2-135m-q8", "smollm2-135m-q4"]), "smollm2-135m-q8")
check("chat 140 all-135 (q8 RAM 175 over, q4 119 fits)",
      pick("chat", 140, ["smollm2-135m-q8", "smollm2-135m-q4"]),
      "smollm2-135m-q4")
check("chat 128 all-135", pick("chat", 128, [
    "smollm2-135m-q8", "smollm2-135m-q4"]), "smollm2-135m-q4")
check("chat 160 budget (256 MiB profile: total-96) picks 135m-q4",
      router.route("chat", 160, None, CAT)["model"],
      "smollm2-135m-q4")
check("chat 416 budget (512 MiB profile) picks 360m-q4",
      router.route("chat", 416, None, CAT)["model"],
      "smollm2-360m-q4")
check("chat 672 budget (768 MiB profile) picks qwen3",
      router.route("chat", 672, None, CAT)["model"], "qwen3-0.6b-q4")
check("code 416 budget (512 MiB profile) picks coder",
      router.route("code", 416, None, CAT)["model"],
      "qwen2.5-coder-0.5b-q4")
# core fallback when nothing fits
r = router.route("chat", 64, ALL, CAT)
check("chat 64 core fallback", r["model"], "noema-mind-core")
check("chat 64 reason mentions fallback",
      "core fallback" in r["reason"], True)
# bigger planned chat models, runtime gate on/off
check("chat 512 all runtime-gated", pick("chat", 512),
      "smollm2-360m-q8")
check("chat 1024 all (qwen3 pack verified, RAM 631)",
      pick("chat", 1024), "qwen3-0.6b-q4")
check("chat 768 all (qwen3 fits, beats 360M-Q8 planned rank)",
      pick("chat", 768), "qwen3-0.6b-q4")
check("chat 640 default-installed (qwen3 installed, fits)",
      router.route("chat", 640, None, CAT)["model"],
      "qwen3-0.6b-q4")
check("code 1024 all (coder rank 90 stays over qwen3 75)",
      pick("code", 1024), "qwen2.5-coder-0.5b-q4")
check("chat 1024 assume-runtime-ready", pick(
    "chat", 1024, assume_runtime_ready=True), "qwen3-0.6b-q4")
check("chat 320 all", pick("chat", 320),
      "smollm2-360m-q4")
check("chat 300 all (360M measured RAM 303 does not fit)",
      pick("chat", 300), "smollm2-135m-q8")
# code routing: coder wins when runtime assumed; gated otherwise
check("code 512 assume-runtime-ready", pick(
    "code", 512, assume_runtime_ready=True),
    "qwen2.5-coder-0.5b-q4")
check("code 512 runtime-ready (coder pack verified)",
      pick("code", 512), "qwen2.5-coder-0.5b-q4")
check("code 200 runtime-gated", pick("code", 200),
      "smollm2-135m-q8")
check("code 32 core fallback", pick("code", 32), "noema-mind-core")
# embed ladder
check("embed 128 all", pick("embed", 128), "bge-small-en-v1.5")
check("embed 32 all (bge measured RAM 38 does not fit)",
      pick("embed", 32), "all-minilm-l6-v2")
check("embed 8 core fallback", pick("embed", 8), "keyword-retrieval-core")
# tasks with no core fallback
check("transcribe 128 unavailable", pick("transcribe", 128), None)
check("transcribe 512 runtime-gated", pick("transcribe", 512), None)
check("transcribe 512 assume-ready", pick(
    "transcribe", 512, assume_runtime_ready=True), "whisper-tiny")
check("speak 768 assume-ready (kokoro RAM 640)", pick(
    "speak", 768, assume_runtime_ready=True), "kokoro-82m")
check("describe 512 assume-ready", pick(
    "describe", 512, assume_runtime_ready=True),
    "smolvlm-256m-q4")
# licence filter: custom-licence model rejected by default
cat2 = copy.deepcopy(CAT)
cat2.append({"name": "llama-custom-1b", "tasks": ["chat"],
             "licence": "llama-community", "status": "installed",
             "runtime_ready": True, "ram_mib": 10, "disk_mib": 10,
             "quality_rank": 99})
check("licence filter rejects custom",
      router.route("chat", 512, ALL + ["llama-custom-1b"], cat2)["model"],
      "smollm2-360m-q8")
check("licence filter allow-custom",
      router.route("chat", 512, ALL + ["llama-custom-1b"], cat2,
                   allow_custom=True)["model"],
      "llama-custom-1b")
r = router.route("chat", 512, ALL + ["llama-custom-1b"], cat2)
rej = [c for c in r["considered"] if c["name"] == "llama-custom-1b"][0]
check("licence rejection reason recorded",
      rej["verdict"] == "reject" and "licence" in rej["why"], True)
# determinism: same inputs, same output, catalogue order shuffled
import random
cat3 = copy.deepcopy(CAT)
random.Random(1).shuffle(cat3)
check("deterministic under catalogue shuffle",
      router.route("chat", 300, ALL, cat3)["model"],
      router.route("chat", 300, ALL, CAT)["model"])
# unknown task raises
try:
    router.route("paint", 512, ALL, CAT)
    check("unknown task raises", "no error", "ValueError")
except ValueError:
    check("unknown task raises", "ValueError", "ValueError")

print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
