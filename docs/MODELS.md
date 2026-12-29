# Open models in Noema — v1.6 "Many Minds" (v1.4 "Open Mind" platform)

Noema runs real open-source models locally, inside ring-3 service
cells, behind the same capability gates as everything else. The
model proposes text; deterministic kernel code (router, plan
compiler + validator, capability checks, audit) decides what may
execute. No cloud account, no ambient authority.

## Shipped packs (AI image)

One full AI image bundles **all seven packs** (~1.25 GiB of packs,
1296 MiB sparse image; Sush's decision 2026-12-25). Bundling is
not loading: the deterministic router's RAM budgets (total −
96 MiB) govern what loads per profile — 256 MiB → 135M-Q4 + bge,
512 MiB → 360M chat / Coder code + bge, 640 MiB → Qwen3 kv8
ctx1024 + bge, 768 MiB → Qwen3 kv8 ctx2048 + bge. `ai pull`
(approval + SHA-256) remains for future optional models.
Resident = pack + KV estimate (fp16 except Qwen3 kv8, below).

| Pack | Model | Quant | Pack size | Resident | Licence |
|---|---|---|---|---|---|
| `smollm2-135m-q8` | SmolLM2-135M-Instruct | Q8_0 | 144,171,520 B | ~175 MiB | Apache-2.0 |
| `smollm2-135m-q4` | SmolLM2-135M-Instruct (GGUF imatrix) | Q4_0 | 91,087,168 B | ~119 MiB | Apache-2.0 |
| `all-minilm-l6-v2` | all-MiniLM-L6-v2 (mean-pool) | Q8_0 | 24,403,264 B | ~28 MiB | Apache-2.0 |
| `smollm2-360m-q4` | SmolLM2-360M-Instruct (GGUF imatrix) | Q4_0 | 233,394,496 B | ~303 MiB | Apache-2.0 |
| `qwen2.5-coder-0.5b-q4` | Qwen2.5-Coder-0.5B-Instruct (GGUF imatrix, attn biases) | Q4_0 | 356,192,064 B | ~364 MiB | Apache-2.0 |
| `qwen3-0.6b-q4` | Qwen3-0.6B (GGUF imatrix, QK-norm, kv8 int8 KV) | Q4_0 | 426,468,224 B | ~465 MiB ctx1024 / ~523 MiB ctx2048 | Apache-2.0 |
| `bge-small-en-v1.5` | bge-small-en-v1.5 (CLS-pool) | Q8_0 | 35,811,200 B | ~38 MiB | MIT |

Pack format v2: header flags (1=attention q/k/v biases,
2=per-head QK RMSNorm, 4=CLS pooling), arch codes qwen2=3,
qwen3=4; v1 packs parse identically. KV cache is fp16 except
Qwen3, which since v1.7.1 uses kv8 int8 K+V with per-(layer,
position, kv-head) f32 scales (57.75 MiB at ctx1024 vs 112 MiB
fp16; fp16 path retained as fallback). Host evidence: needle
recall exact at 75%/90% depth in a 971-token prompt (fp16 = kv8),
long-context PPL 74.65 fp16 vs 76.42 kv8 (+2.37%, the honest
price), short-context PPL unchanged. Routing semantics: budget
= total RAM − 96 MiB reserve, so chat budget 512 picks Qwen3
kv8, but a 512 MiB-total machine (budget 416) still routes chat
to SmolLM2-360M — Qwen3 needs total ≥561 MiB; ctx2048 spawn
needs total ≥736 MiB. Catalogue RAM is authoritative over the
store-dir copy, so existing AI images (store ram 631) route and
display 465/523 without a rebuild. Coder/360M/135M stay fp16
(kv8 not A/B'd there). Qwen3
thinking is disabled by the broker with an empty think-block
assistant prefix — the soft `/no_think` switch was measured
ignored by greedy Qwen3-0.6B host-side, and thinking tokens at
in-OS TCG speeds would be a latency liability. Switching between
big packs at 512 MiB evicts/unloads the previous model to free
RAM (restored from disk if the candidate fails validation).

Provenance (pinned revisions, verified three ways at prep time —
HF API cardData, licence tag, model-card front-matter):

- SmolLM2-135M-Instruct — https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
  rev `12fd25f77366fa6b3b4b768ec3050bf629380bac`,
  `model.safetensors` SHA-256
  `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`,
  134,515,008 params, Llama decoder (30L, hidden 576, GQA 9:3,
  RoPE θ=100000, tied embeddings, ChatML).
  Q8 pack SHA-256 `702ae3f0…b70` (full hash in
  `models/smollm2-135m-q8.pack.json`).
- Q4 pack converted from bartowski's imatrix GGUF —
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF
  rev `09816acd5d99df7be770d85ea30822623dab342c`, GGUF SHA-256
  `bcc3af28…b03`; converter inverse-permutes RoPE q/k rows
  (`tools/gguf_to_pack.py`). Measured host perplexity 34.72 vs
  Q8 30.28 and naive Q4 37.99 — imatrix Q4 ≈ Q8 quality on the
  9-prompt eval (13/16 checks) at 63% of the size, so it is the
  256 MiB profile pick.
- all-MiniLM-L6-v2 — https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
  rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`,
  `model.safetensors` SHA-256
  `53aa5117…d9db`, 22,713,728 params, BERT 6L/384, mean-pool +
  L2-normalize, 384-dim embeddings.

- SmolLM2-360M-Instruct GGUF imatrix Q4_0 — bartowski rev
  `7be6f65f1db715fe5dc5a4634c0d459b4eed42ec`, GGUF SHA-256
  `c3608933…627`, pack SHA-256 `20ce7667…b41`, 361,821,120
  params (32L, hidden 960, GQA 15:5, head_dim 64, RoPE θ=100000).
- Qwen2.5-Coder-0.5B-Instruct GGUF imatrix Q4_0 — bartowski rev
  `69a2c192eed24297fb09a34d8ba948b8624cc3e2`, GGUF SHA-256
  `bf52e650…c6c`, pack SHA-256 `1fee21e0…c68`, 494,032,768
  params (24L, hidden 896, GQA 14:2, attention q/k/v biases,
  vocab 151,936, RoPE θ=1e6, NEOX rotate-half — converter does
  not unpermute qwen RoPE rows).
- Qwen3-0.6B GGUF imatrix Q4_0 — bartowski rev
  `60b85c0e3d8fe0f6474f406922a26d12aca4550d`, GGUF SHA-256
  `4b78d8e3…8d5`, pack SHA-256 `c02432f6…ccc`, 751,632,384
  params (28L, hidden 1024, GQA 16:8, head_dim 128 decoupled,
  per-head QK RMSNorm, untied head; output.weight Q6_K
  dequantized→Q4_0 by the converter, validated by hand-encoded
  blocks + tied-embedding cosine oracle 0.996). Licence
  Apache-2.0 from upstream Qwen/Qwen3-0.6B cards (bartowski card
  declares none; declared from upstream evidence, never guessed).
- bge-small-en-v1.5 — BAAI rev
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, safetensors
  SHA-256 `3c9f3166…ad`, pack SHA-256 `d8e60d39…ca`,
  33,212,160 params, BERT 12L/384, **CLS pooling** (MiniLM is
  mean), MIT. Host cosine: paraphrase 0.944261 vs unrelated
  0.365/0.330 (numpy oracle exact); bge baseline runs higher
  than MiniLM, so grounded-retrieval thresholds are per-model
  (bge 0.50, MiniLM 0.20).

Host eval (9 fixed prompts, greedy, prep-verified): 135M Q8
6/9 prompts 13/16 checks, 360M-Q4 6/9 13/16, Coder 6/9 12/16
(both code prompts exact, first pack to pass plan-json with the
correct target; specialist — wrong planet, tea refusal), Qwen3
8/9 15/16 (best in catalogue; plan-json target inexact
`file.notes.txt`). The deterministic plan compiler + validator
stays authoritative regardless of plan-json passes.

Quantized packs are modified works under Apache-2.0/MIT: keep
this notice and `docs/LICENSE-apache-2.0.txt` with any image or
pack that ships these weights, and state the quantization.

Weights/packs are **never committed to git** (`.gitignore` +
release packaging exclude `*.noempack`/`*.gguf`/`*.safetensors`/
`noema-ai.img`). Manifests with pinned hashes live in `models/`;
`tools/make_ai_image.py` verifies SHA-256 before writing the AI
image and aborts on mismatch.

![AI Assistant answering with SmolLM2-135M in-OS](../screenshot-1.4-ai.png)

## Images and profiles

- **Core** `noema.img` (16 MiB, `make run`, 256 MiB RAM): core
  `.noem` models only (noema-mind), keyword retrieval. Unchanged
  behaviour; pack store region exists but is empty.
- **AI** `noema-ai.img` (`make ai-image`, then `make run-ai`,
  512 MiB RAM): router autoloads SmolLM2-360M-Q4 chat (ctx 1024)
  + bge embeddings in the background; `ai load
  qwen2.5-coder-0.5b-q4` switches to the code model (previous
  model unloaded to free RAM, restored if the load fails).
- **AI 640 MiB**: budget 544 picks Qwen3-0.6B kv8 ctx1024 chat
  + bge (ctx2048 spawn needs total ≥736 MiB).
- **AI 768 MiB** (`make run-ai-768`): router picks Qwen3-0.6B
  kv8 ctx2048 chat (empty think-block prefix, no thinking
  tokens) + bge.
- **AI 256 MiB** (`make run-ai-256`): router budget excludes the
  big packs, picks 135M imatrix Q4 (ctx 256) + bge.

Router (`ai route <task> [budget_mib]`): deterministic — task +
RAM budget (total − 96 MiB reserve) + installed set → highest
quality rank that fits; Apache-2.0/MIT/core licence filter;
planned models never route; core fallback (noema-mind / keyword
retrieval) when nothing fits. Catalogue: `ai models`,
`ai info <name>`, `models/router_catalogue.json`,
`models/planned_models.json`.

## Voice packs (v1.7 "Voice & Language")

Bundled in the full AI image alongside the seven model packs:
- `whisper-tiny-en` (task asr, MIT, 31,826,416 B pack
  SHA-256 2653f5f4…, rev 87c7102): native ring-3 Whisper runtime
  (user/whisper.h, docs/VOICE_ASR.md). Host: JFK WER 0.0%,
  RTF 0.39–0.52; in-OS QEMU TCG is batch (minutes for seconds of
  audio), KVM/hardware near host. English only. Mic gate:
  RIGHT_MIC default-deny + sensor session/indicator/audit;
  transcript confirmed before it can become an intention.
- `g2p-dict` (task tts, BSD-2-Clause CMUdict-derived, 144,269 B):
  own G2P + Klatt-style formant synthesizer (user/tts.h,
  docs/VOICE_TTS.md), host round-trip WER 21.1% (Whisper-tiny
  judge). Robotic but intelligible; English only.
- `kitten-nano` (task speak, Apache-2.0, 17,926,716 B NKIT1
  pack SHA-256 150e373f…): KittenTTS nano native C runtime in
  the voice cell (user/kitten/, docs/VOICE_TTS.md), 8 voices,
  speed control, chunked synth. Host WER 10.9% multi-sentence
  int8-all vs ONNX 9.9%; host RTF ~0.25 int8 VNNI, in-OS i686
  fp32/TCG batch. Router rank 60: speak picks kitten when
  installed, formant g2p-dict is the pack-absent fallback.
- `kokoro-82m` (task speak, Apache-2.0, 86,004,520 B NKOK1
  pack SHA-256 f840c873…): Kokoro-82M native C runtime in the
  voice cell (user/kokoro/, docs/VOICE_TTS.md), 8 English
  voices, speed, chunked synth. Catalogue-optional, never in
  base/default AI image. Router rank 70, RAM 640 MiB: speak
  picks it only on >=736 MiB-total machines, Kitten/formant
  fallback below. Host WER 2/13 named sentence, RTF 1.66 int8.
- Still gated: KittenTTS-micro (Apache-2.0, 40 MB ONNX —
  different decoder width, native port not done; catalogue
  entry models/kitten-tts-micro.pack.json), SmolVLM-256M
  (vision), SmolLM2-360M Q8 pack not built.
- Nepali speech deferred honestly: ngo-nepali-asr-v2 (MIT,
  WER 14.3% on Piper Nepali demo host-side) is a catalogue entry
  only — q4_k 452 MiB, ~900 MiB resident, slow; labelled
  experimental/not-bundled, router never picks it (rank 0,
  runtime not ready, over profile). v1.8 path: own Whisper
  fine-tune on IndicVoices-ne (CC-BY) for a profile-fitting
  Nepali pack. Nepali TTS likewise deferred (no permissive
  fit). Voice cloning: not shipped, consent-gated future only.

## Commands

```
ai models                     core + installed packs + catalogue
ai info <model>               provenance, licence, hash, residency
ai load <model|auto>          load pack/core model (router for auto)
ai ask <question>             grounded answer, cited [object:name]
ai search <query>             semantic search (bge/MiniLM cosine)
ai chat                       multi-turn, KV kept in the llm cell
ai plan <intention>           model proposal -> validator; sensitive
                              steps held for ai plan approve
ai route <task> [budget_mib]     deterministic routing + verdicts
ai pull <name> <url> [sha] confirm
                              approval-gated, SHA-256-verified install
ai remove <pack> confirm      delete pack, return extent
ai verify <pack>              re-hash installed pack vs directory
ai bench [tokens]             measured in-OS prefill/gen tok/s
ai quota [cell|me tokens|off] per-cell AI token budget
ai embed | ai status | ai memory | ai diag
```

`ai pull` never downloads without the exact `confirm` token, and
never installs bytes whose SHA-256 does not match the catalogue
(or a user-supplied hash for mirrors/non-catalogue packs).
Downloads stream over HTTP or TLS 1.3 (same cert validation /
explicit pinning as the Browser) straight to disk sectors;
nothing is buffered whole in RAM. Packs are not hosted by Noema —
supply a mirror URL. A hash proves provenance, not sanity: after
SHA-256 verification and before install, the kernel runs the
fuzz-hardened structural validator (`tools/validate_pack.py`
mirror: overflow-safe section/tensor bounds + overlap rejection,
u32 config limits, exact tensor dims/dtype/length vs config,
tokenizer offsets and byte/merge/special id spaces) and refuses
a structurally invalid pack. The ring-3 parser
(`user/packrt.h`) enforces the same checks plus every tensor
CRC32 at load and refuses a corrupt pack, keeping the previous
service running. (Pre-hardening loaders crashed on mutated packs
— u64 offset+length wraparound, unchecked tokenizer offsets,
unchecked tensor shapes; post-fix fuzz campaign: 2,501,282 execs,
0 findings, regression corpus 49/49.)

## How it runs (memory model)

- Cell window is 1 GiB VA (PDEs 256–511); page tables allocated
  as regions map. PMM manages up to 1 GiB RAM (32-bit identity
  map); >512 MiB guests work.
- Pack weights: loaded once into frames owned by the kernel pack
  cache, mapped **read-only shared** into the llm/embed cell at
  `0x50000000`. Restarts remap the same pages; the cell cannot
  write its weights.
- KV cache / activations / tokenizer tables: **demand-paged**
  region at `0x70000000` (256 MiB reserved VA), pages materialize
  on first touch under a per-cell quota; context is bounded
  (256/512/1024 by RAM) and resets rather than overflowing.
- Disk layout v1.4: kernel LBA 17–1168 (576 KiB), signed-update
  backup slot 1169–2320 (576 KiB, was 450 KiB — the old slot had
  ~7 KiB headroom), core models 2321–8191, objects 8192+,
  pack store directory 16384 + extents to end of disk.
  Installer clones the whole boot disk (core or AI image).

## Honest limits

- SmolLM2-135M is a small model: coherent short answers, weak
  reasoning/code, and its plan proposals still fail validation
  often enough that the deterministic plan compiler fallback
  remains authoritative (measured at prep: plan-JSON value wrong
  on all three packs). Eval is a 9-prompt smoke gate
  (`eval/prompts.json`, `tools/eval_models.py`), not a benchmark.
- Speed, measured in-OS under QEMU TCG (no KVM on the dev host),
  final v1.6 gate `ai bench 2` generation (guest ticks; wall time
  varies with host contention): 135M-Q4 0.27 tok/s, 360M-Q4
  0.10 tok/s, Qwen2.5-Coder 0.07 tok/s, Qwen3 0.06 tok/s, all
  coherent greedy output ("An operating…", no Qwen3 think
  tokens); 135M-Q8 measured 0.37-0.38 tok/s in v1.4. Prefill
  dominates latency (~33-token bench prompt). Pack load from
  disk (ATA PIO) runs in the background while the shell stays
  usable. First semantic search embeds every object, then
  caches per boot (bge: "how are permissions enforced" ranks
  security-model first, cosine 0.660). Usable interactive
  speeds need KVM/real hardware; host numbers are not in-OS
  numbers.
- GGUF conversion covers llama/qwen2/qwen3 + gpt2/qwen2
  tokenizers; Q8_0/Q4_0 passthrough, F32/F16/BF16/Q4_1/Q6_K
  requantize (Q6_K cols multiple of 256); Q4_K/Q5_K/IQ rejected.
  Vision archs not runnable yet (no cell); Whisper/Kokoro run in the voice cell.
- Bigger packs are slower under TCG and Qwen's 151,936 vocab
  makes the logits matvec + merge hash (151k merges, 8 MiB) the
  RAM/latency cost; Qwen3 kv8 needs total ≥561 MiB (router
  refuses it at 512-total, budget 416; manual load there fails
  cleanly out-of-RAM with the previous service restored).
  ctx2048 quality drift beyond ~1026 validated tokens is
  unmeasured. Interactive
  speeds need KVM/real hardware.
- Tokenizer ids were not cross-validated against the HF
  reference implementation (library unavailable at prep);
  roundtrip + coherent generation + embedding-oracle cosine are
  the evidence. 21 rare bytes lack single-byte tokens and
  substitute U+FFFD.
- One llm request in flight per cell, one embed request at a
  time; embedding cache is per-boot (object hashes key it).
