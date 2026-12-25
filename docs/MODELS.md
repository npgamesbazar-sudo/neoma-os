# Open models in Noema — v1.4 "Open Mind"

Noema runs real open-source models locally, inside ring-3 service
cells, behind the same capability gates as everything else. The
model proposes text; deterministic kernel code (router, plan
compiler + validator, capability checks, audit) decides what may
execute. No cloud account, no ambient authority.

## Shipped packs (AI image)

| Pack | Model | Quant | Pack size | Resident | Licence |
|---|---|---|---|---|---|
| `smollm2-135m-q8` | SmolLM2-135M-Instruct | Q8_0 | 144,171,520 B | ~175 MiB | Apache-2.0 |
| `smollm2-135m-q4` | SmolLM2-135M-Instruct (GGUF imatrix) | Q4_0 | 91,087,168 B | ~119 MiB | Apache-2.0 |
| `all-minilm-l6-v2` | all-MiniLM-L6-v2 | Q8_0 | 24,403,264 B | ~28 MiB | Apache-2.0 |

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

Quantized packs are modified works under Apache-2.0: keep this
notice and `docs/LICENSE-apache-2.0.txt` with any image or pack
that ships these weights, and state the quantization.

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
  512 MiB RAM): router autoloads SmolLM2 Q8 (ctx 1024) +
  MiniLM embeddings in the background; shell is usable while
  weights load.
- **AI 256 MiB** (`make run-ai-256`): router budget excludes Q8,
  picks imatrix Q4 (ctx 256) + MiniLM.

Router (`ai route <task> [budget_mib]`): deterministic — task +
RAM budget (total − 96 MiB reserve) + installed set → highest
quality rank that fits; Apache-2.0/MIT/core licence filter;
planned models never route; core fallback (noema-mind / keyword
retrieval) when nothing fits; transcribe/speak/describe report
unavailable until their cells exist. Catalogue: `ai models`,
`ai info <name>`, `models/router_catalogue.json`,
`models/planned_models.json` (7 planned: SmolLM2-360M,
Qwen3-0.6B, Qwen2.5-Coder-0.5B, bge-small, Whisper-tiny,
Kokoro-82M, SmolVLM-256M — runtime blockers stated per entry;
Qwen needs QK-norm/attention biases in the runtime first).

## Commands

```
ai models                     core + installed packs + catalogue
ai info <model>               provenance, licence, hash, residency
ai load <model|auto>          load pack/core model (router for auto)
ai ask <question>             grounded answer, cited [object:name]
ai search <query>             semantic search (MiniLM cosine)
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
supply a mirror URL. After install, the service cell still
verifies every tensor CRC32 at load and refuses a corrupt pack,
keeping the previous service running.

## How it runs (memory model)

- Cell window is 1 GiB VA (PDEs 256–511); page tables allocated
  as regions map. PMM manages up to 1 GiB RAM (32-bit identity
  map); >512 MiB guests work.
- Pack weights: loaded once into frames owned by the kernel pack
  cache, mapped **read-only shared** into the llm/embed cell at
  `0x50000000`. Restarts remap the same pages; the cell cannot
  write its weights.
- KV cache / activations / tokenizer tables: **demand-paged**
  region at `0x60000000` (256 MiB reserved VA), pages materialize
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
- Speed, measured in-OS under QEMU TCG (no KVM on the dev host):
  SmolLM2 Q8 `ai bench` prefill 0.40 tok/s, generation 0.37-0.38
  tok/s, coherent greedy output ("An operating system (OS) is a
  software program that manages the hardware resources of…").
  Pack load from disk ~8 MiB/s (ATA PIO): Q8 resident in ~17-21 s,
  MiniLM ~3 s, in the background while the shell stays usable.
  First semantic search embeds every object (~65 s for 5 objects
  under TCG), then caches per boot. Usable interactive speeds
  need KVM/real hardware; host numbers (Q8 ~10 tok/s
  single-thread) are not in-OS numbers.
- GGUF conversion is llama-arch + gpt2 tokenizer only; K/IQ/Q5/Q6
  quants and qwen/whisper/kokoro/vision archs are not runnable
  yet. Planned catalogue RAM/disk figures are estimates until
  packs are built and measured.
- Tokenizer ids were not cross-validated against the HF
  reference implementation (library unavailable at prep);
  roundtrip + coherent generation + embedding-oracle cosine are
  the evidence. 21 rare bytes lack single-byte tokens and
  substitute U+FFFD.
- One llm request in flight per cell, one embed request at a
  time; embedding cache is per-boot (object hashes key it).
