# Noema local models

Core models run in the AI service cell (`user/ai_service.c`), a ring-3
transformer inference engine. Nothing here is simulated: weights below
were trained on this machine and generation happens token by token
inside the OS.

Open-source packs (v1.6 "Many Minds": SmolLM2-135M Q8/Q4,
SmolLM2-360M-Q4, Qwen2.5-Coder-0.5B-Q4, Qwen3-0.6B-Q4 chat/code;
bge-small-en-v1.5 CLS + all-MiniLM-L6-v2 mean embeddings) live in
the pack store on the full AI image (all seven bundled; router
RAM budgets govern loading per profile) and run in `llm_service`
/ `embed_service` cells; manifests/catalogue in this directory,
provenance and measured behaviour in `docs/MODELS.md`. Pack
weights are never committed to git or tarballs.

## Models

| Model | Params | Shape | Notes |
|---|---|---|---|
| `noema-mind` | 629,280 | d112, 4 layers, 4 heads, ctx 192, ffn 352, BPE vocab 768 | default, auto-loaded at boot |
| `noema-tiny` | 159,616 | d64, 3 layers, 4 heads, ctx 64, ffn 256, char vocab 85 | legacy v1 format, still loads |
| `noema-micro` | 63,792 | d48, 2 layers, 4 heads, ctx 64, ffn 192, char vocab 85 | smaller/faster, weaker |
| `corrupt` | — | truncated + bit-flipped fixture | validation must reject it |

All models are decoder-only transformers trained on `corpus.txt` plus
the project documentation, quantized to int8 with per-output-channel
scales. They are small domain models: fluent-ish Noema-flavored text,
not general assistants. noema-mind uses byte-fallback BPE (512 merges);
training uses a 90/10 train/validation split and reports validation
loss. Final training loss for noema-tiny was ~0.85 (2000 steps, batch 8).

## Training

No torch on the dev machine, so `tools/train_model.py` carries a small
reverse-mode autograd over numpy:

```sh
python3 tools/train_model.py --name noema-mind --bpe 512 --steps 650 \
  --d 112 --layers 4 --heads 4 --ctx 192 --ffn 352 --batch 4 --lr 3e-3
python3 tools/train_model.py --name noema-tiny --steps 2000 \
  --d 64 --layers 3 --heads 4 --ctx 64 --ffn 256 --batch 8 --lr 3e-3
```

It writes `models/<name>.noem` + `models/<name>.manifest`. The kernel
registry is generated from manifests at build time; weights live in the
disk model store (LBA 2321+) and are read via ATA at load time, then
preloaded into the service cell's arena.

## .noem format

Fixed 64-byte header (magic `NOEM`, version, vocab, d_model, layers,
heads, context, ffn, param count, FNV-1a checksum; v2 adds tokenizer
type + merge count). v1: 128-byte vocab table. v2 BPE: merge pairs
(u16,u16) in rank order, base tokens are raw bytes. Then tensors in
order: token/position embeddings (int8 per
row + scales), per layer (layernorms float32; Q/K/V/O and FFN matrices
int8 stored [out][in] with per-output-row scales; biases float32),
final layernorm. The output head is tied to the token embedding.
The service validates magic, version, dimension bounds, exact tensor
sizes and checksum before running; anything else is rejected and the
previous service keeps running.

## Host testing

```sh
gcc -O2 -DAI_HOST_TEST -Ikernel user/ai_service.c -o /tmp/ai_service -lm
/tmp/ai_service models/noema-tiny.noem "Noema is" 120 70
```

## In the OS

```
ai status | ai models | ai load <model> | ai unload
ai ask "User: What is Noema? Noema:"
ai chat            # service-side context
ai context [clear] | ai memory | ai cancel | ai diag
grant app ai 60 && wasm run ai-hello
```

Limits, honestly: char tokenizer (no BPE yet), 64-token context,
prompt ≤100 chars per request, ≤256 generated tokens, one request in
flight per app, single float-using cell (SSE state is not saved across
context switches because nothing else uses it). Measured in QEMU TCG
(no KVM/GPU): ~140 tokens/s for noema-tiny.
