# Nexus → Noema merge plan

Decision (Sush, 2026-12-25): **one OS — Noema.** Nexus development
stops; its useful work merges into Noema as features. This prep
workspace is the merge artifact, built isolated so it does not
collide with the Noema v1.6 gate running in the builder chat.
Land it after the gate clears and v1.6.0 is cut.

## What this prep contains

The former Nexus Phase 19 multimodal ecosystem (19A–19N),
rebranded and adapted as the **Noema AI services** crate
(`noema-ai-services` v1.6.0): 15 permission-gated services,
15-model catalogue with hash verification (2 own-trained),
desktop assistant shell, adversarial security audit.
Verified in this prep: **116/116 tests pass** under Noema naming.
Model weights are symlinked for verification only — never commit
weights; Noema's pack system remains the distribution format.

## Component mapping

| Former Nexus piece | Noema home | Merge action |
|---|---|---|
| ai-multimodal Rust crate (19A–19N) | `noema-os/ai-services/` | Land this prep as-is after v1.6 gate |
| permission.rs / bus.rs (grants, tokens, indicators, audit chain) | Noema capability cells + `kernel/ai_cmd.c` gates | Adopt semantics: sensitive-confirmation, expiry, instant revoke, hash-chained audit; map service codes to cell IDs |
| multimodal.rs intent router + plan validator | `kernel/intent.c` | Port only the BlockedMissingGrant/NeedsApproval plan ladder + permission mapping; **consume the v1.6 Many Minds router** (34/34) — do not introduce a second routing table; LLM stays advisory |
| model_manager.rs catalogue/verify/quarantine | `kernel/model_store.c` + pack format v2 | **One catalogue:** adapt model-manager to consume the v1.6 catalogue/router/model_store (135M, MiniLM, 360M, Qwen2.5-Coder, Qwen3-0.6B, bge-small); merge only the extra metadata (license class, quality tier, RAM fit) into pack manifests; keep SHA-256 verify + quarantine; no second registry |
| inference.rs provider/quant/memory planning | `user/packrt.h`, llm/embed cells | Adopt fit/memory planning; cloud EP stays policy-excluded |
| desktop.rs/html assistant + Permission Center | `kernel/gui.c` AI app | Port panels into the Aurora GUI: assistant, permission center, indicators, audit view |
| speech.rs/voice.rs (Whisper/Piper EN+NE) | Noema v1.7 Voice & Language | Service architecture + privacy boundaries merge; default-bundle engines are the v1.7 licence-clean choices (Whisper tiny ASR MIT, KittenTTS micro Apache-2.0 + own CMUdict G2P). Piper Nepali TTS stays OUT of the default bundle (GPL engine + CC-BY-SA voice vs Apache/MIT catalogue rule) — user-installable pack only if Sush explicitly accepts terms. EN ASR works, NE ASR poor (needs fine-tune), Nepali speech honestly deferred in 1.7. Evidence: `~/workspace/noema-v16-prep/RESEARCH.md` |
| vision/screen/image/video engines | New Noema AI apps over cells | Stage after v1.7; DETR 12s latency debt named — lighter detector or smaller input first |
| training.rs + own tiny GPT/trigram | Noema model programme | Dataset governance + license inheritance for future Noema-trained models |
| security.rs audit (30 checks) | Noema CI | Add as a CI job beside fuzz/CodeQL; scorecard in docs |
| Nexus Rust kernel (UEFI/Limine, phases 1–9) | — | **Dropped.** Noema kernel is the kernel. Ideas already equivalent: AI Core policy table ≈ Noema capability gates; single-use approval expiry + audit chain are the two gaps worth porting (above) |
| Nexus boot/drivers/filesystem/networking | — | **Dropped.** Duplicates of Noema subsystems |

## Landing checklist (after v1.6.0 release)

1. Copy this prep to `noema-os/ai-services/` (exclude `.models`
   symlink, `target/`; keep testdata, docs, tools).
2. Makefile: `make ai-services-test` running `cargo test --offline`;
   add to CI as its own job (offline, zero external crates).
3. GUI: assistant panel + Permission Center in `kernel/gui.c`
   using the desktop.html layout as reference; indicators wired
   to live cell sensor sessions.
4. Router: port intent table into `kernel/intent.c`; keep the
   deterministic-router-authoritative rule.
5. Model store: extend pack manifests with license class +
   quality tier + min-RAM; quarantine on hash mismatch.
6. Security audit in CI; publish scorecard with release notes.
7. Archive `~/workspace/nexus-os/` read-only as reference;
   no further development there.

## Honest limits carried over

Host-side service layer, not yet running inside Noema ring-3
cells; no mic/camera/GPU hardware tested; Nepali ASR poor;
DETR latency debt; token signing key must move to first-boot
generation in the security service. All documented in
`docs/SECURITY_SCORECARD.md` inside this prep.
