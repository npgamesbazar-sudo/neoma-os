# Noema roadmap — status against the 15-phase plan

Status key: ✅ done and tested · 🟡 v0 done, deepening next · 🔜 designed, not built

| Phase | Status | What exists / what's next |
|---|---|---|
| 1. Architecture & foundation | ✅ | Capability hybrid kernel, cells, object store, AI broker contract. `docs/ARCHITECTURE.md` |
| 2. Bootloader & kernel | ✅ | Two-stage BIOS bootloader (own code), e820, VESA, protected mode, IDT/PIC/PIT, panic path |
| 3. Memory & hardware | 🟡 | Frame bitmap allocator, kernel identity paging (PSE), 8 MiB heap, per-cell page directories. **v1.4**: 1 GiB cell VA window, demand paging with per-cell quotas, RO shared weight pages, up to 1 GiB RAM. Next: COW object mapping, PAE/NX, >1 GiB RAM |
| 4. Processes & scheduling | 🟡 | Preemptive round-robin cells, quotas, sleep/wait, reaping, **ring-3 user cells with CR3/TSS switching, syscall gate, fault isolation**. Next: priorities, IPC channels between cells |
| 5. Filesystem & storage | 🟡 | Semantic object store, tags/hash/provenance, checksummed disk persistence, ATA driver. Next: content-addressed chunked store, journaling, larger objects |
| 6. Drivers & HAL | 🟡 | **1.1 shipped**: AHCI/SATA DMA, virtio-blk, USB HID (UHCI), virtio-tablet, ACPI poweroff/reset. Next: xHCI, virtio-gpu, NVMe, SMP |
| 7. Networking & security | 🟡 | **Open Web shipped (v0.9)**: virtio-net + ring-3 stack (TCP/UDP/DHCP/DNS), TLS 1.3 client from scratch with X.509 validation + pinning, Browser app, WASM https_get. **v1.5 Real Web**: TLS 1.2+AES-GCM beside 1.3, AI-powered browser (CSS/images/forms/cookies/tabs/QuickJS renderer cells/local-AI sidebar/agent validator). Next: TLS in a service cell, larger root store, IPv6 |
| 8. Shell & commands | ✅ | Intent console: direct commands + natural-language fallback, help, health, diag, caps/grant/revoke/audit |
| 9. Graphical desktop | 🟡 | Full desktop: WM, launcher, 9 native apps incl. Browser, WASM GUI ABI. **v1.3 Aurora**: professional design system — proportional AA UI font, semantic tokens, 7 themes incl. light, Lucide icon pack, floating dock, sidebar Settings. **v1.9 design tokens v2 (Phase A)**: flat neutral graphite/light, one accent (accent2/violet deleted), flat muted app tiles, message-square AI glyph (sparkles banned), radius control 6/card 8/window 10/dock 14, TITLE 36/TOP 28/DOCK 56, underline AI tabs, no gradient wallpaper/orbit ring/hero clock, single shadow, WCAG >=4.5 diag (8 pairs x 7 themes) + tools/token_lint.py. **Phase B**: per-app flat polish (AI empty state, Terminal no footer, Files/Monitor dividers not cards, Settings flat swatches + labelled accents, Browser 2x2 sidebar chips, Audit wrap, Calculator operator family), semantic UI tree for AI+Files (`desktop ui-tree|ui-invoke`, audit-logged, input value NULL, Delete verb none), argument-bound approvals (hash of canonical args at intent/plan/agent/download/robot, swap denied+audited, max 3 pending fail-closed, dedupe same slot). Next: workspaces, virtio-gpu |
| 10. App runtime & SDK | 🟡 | **Advanced WASM runtime**: type checking, call_indirect/tables, 256 KiB multi-page memory, input + IPC + AI + GUI + socket + HTTPS imports, 23 apps. Next: floats, larger modules, signed app bundles as objects, JIT study |
| 11. AI-native architecture | 🟡 | Hybrid broker: deterministic intent → plan → capability gate → approval → audit, with local LLM advisory fallback; automations; local-first, CLOUD off by default |
| 12. AI assistant & automation | 🟡 | Second Mind (v0.8) + Third Mind retrieval (v1.2) + **Open Mind (v1.4)**: SmolLM2-135M-Instruct Q8/Q4 + MiniLM embeddings in ring-3 cells, deterministic router, hash-verified `ai pull`, semantic cited search, token quotas; plan validator + approval unchanged. **Many Minds (v1.6)**: 360M + Qwen2.5-Coder (biases) + Qwen3 (QK-norm, think-block prefix) + bge CLS packs bundled in full AI image, router by RAM profile, fp16 KV. **Voice & Language (v1.7)**: Whisper-tiny.en ASR + formant TTS/G2P voice cell, mic capability/indicator/audit, Devanagari text stack + Romanized IME. **KV8 (v1.7.1)**: Qwen3 int8 KV cache, 465 MiB ctx1024 / 523 MiB ctx2048 profiles, effective-RAM routing (Qwen3 needs total ≥561 MiB; 512-total still 360M). **FXSAVE (v1.7.2 candidate)**: eager per-cell FXSAVE/FXRSTOR in sched_switch for the five SSE cells (ai/llm/embed/voice/renderer), clean hardware-captured spawn template, two-cell XMM+MXCSR isolation diag with negative control — fixes the merge-audit XMM leak/corruption bug. **Obscura Rust agent cell (v1.8)**: snapshot/markdown/SSRF-policy/tool catalogue in ring-3 Rust cell (LBA 9216, IPC-only), CSPRNG origin-bound approval tokens. **Kitten native TTS (v1.8.1)**: KittenTTS nano own-C runtime in voice cell (8 voices, speed, chunked, WER 10.9% host multi vs ONNX 9.9%), formant fallback. **Merge tranche 2+3 (v1.8.2 candidate)**: per-cell rights ceilings (manifest capabilities enforced at WASM launch; service ceilings) + default tick/syscall budgets with audited kills (exit -13/-14); approval stamps (expiry via `approval ttl`, downloads 300 s) + requester pid/principal/generation binding on intent/plan/agent/download, supersede audited. **Robert robot cell (v1.8.3 candidate)**: ring-3 robot cell PR_ROBOT/RIGHT_ROBOT (IPC|ROBOT ceiling), approval-expiry+requester-bound held motion, ESTOP latch, audit, virtual body labelled, COM2 polled serial (loopback-verified, not physical Uno; USB CDC-ACM missing), blob LBA 8704 hash-verified. UI redesign v1.9 Phase A+B landed (tokens v2, per-app polish, semantic UI tree, argument-bound approvals). **Kokoro quality voice**: native C Kokoro-82M in voice cell, catalogue-optional 86 MB pack, RAM-gated router rank 70, host WER 2/13 named, RTF 1.66 int8; next Nepali ASR fine-tune, vision |
| 13. Performance | 🔜 | Polling drivers and identity paging are bring-up choices. Next: IRQ/virtio I/O, per-cell TLB strategy, zero-copy object mapping, scheduler tuning with measurements |
| 14. Security audit & testing | 🟡 | **v1.0 audit shipped**: ASan/UBSan fuzz (TLS flights, Ed25519, WASM), UEFI/installer/update test suites, deterministic release manifest. Next: intent/object-store fuzzing, capability-model formal review |
| 15. Bootable release | 🟡 | v1.0: BIOS+UEFI boot, installer, Ed25519 signed updates + rollback, fuzz audit (docs/AUDIT.md), deterministic release packaging. v1.1 hardware breadth; v1.2 Third Mind retrieval; v1.3 Aurora professional GUI; **v1.4 Open Mind open models + AI image** (core 16 MiB / AI 288 MiB profiles); **v1.5 Real Web AI-powered browser**; **v1.6 Many Minds** (full AI image, seven packs). **v1.7 Voice & Language** (UTF-8/Devanagari, English speech, mic gate). Next: v1.8 Nepali speech, 64-bit kernel study, SMP |

## Near-term order of work

1. ~~Per-cell address spaces~~ — **done in v0.2**: ring-3 user cells, own
   page directories, syscall gate, fault isolation, verified by `diag`
   from inside ring 3 and by the sandbox demo.
2. ~~WASM app runtime~~ — **done in v0.3, advanced in v0.4**: type
   checking, call_indirect/tables, multi-page memory, input + IPC.
   Next for apps: floats, larger modules, signed app bundles as objects.
3. ~~Local LLM service cell~~ — **done, then opened up in v1.4**: real
   open models (SmolLM2/MiniLM) in ring-3 cells behind the broker,
   deterministic router + plan validator authoritative.
4. **virtio drivers + UDP/TCP/DHCP/DNS** in a network service cell holding
   NET — the kernel itself stays off the network.
5. **Compositor + intent surfaces**, pointer input, settings as objects
   (inspectable, versioned, synced like everything else).
6. **UEFI + x86-64 long mode**, SMP, then ARM64 port of the cell/capability
   core.

## Non-goals

- POSIX compatibility layer (apps target capabilities, not Unix).
- Running existing Windows/Linux binaries.
- Cloud dependence for core function. Ever.
