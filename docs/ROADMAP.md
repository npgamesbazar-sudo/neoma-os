# Noema roadmap — status against the 15-phase plan

Status key: ✅ done and tested · 🟡 v0 done, deepening next · 🔜 designed, not built

| Phase | Status | What exists / what's next |
|---|---|---|
| 1. Architecture & foundation | ✅ | Capability hybrid kernel, cells, object store, AI broker contract. `docs/ARCHITECTURE.md` |
| 2. Bootloader & kernel | ✅ | Two-stage BIOS bootloader (own code), e820, VESA, protected mode, IDT/PIC/PIT, panic path |
| 3. Memory & hardware | 🟡 | Frame bitmap allocator, kernel identity paging (PSE), 8 MiB heap, **per-cell page directories with private code/arena/stack + guard page**. Next: COW object mapping, PAE/NX |
| 4. Processes & scheduling | 🟡 | Preemptive round-robin cells, quotas, sleep/wait, reaping, **ring-3 user cells with CR3/TSS switching, syscall gate, fault isolation**. Next: priorities, IPC channels between cells |
| 5. Filesystem & storage | 🟡 | Semantic object store, tags/hash/provenance, checksummed disk persistence, ATA driver. Next: content-addressed chunked store, journaling, larger objects |
| 6. Drivers & HAL | 🟡 | **1.1 shipped**: AHCI/SATA DMA, virtio-blk, USB HID (UHCI), virtio-tablet, ACPI poweroff/reset. Next: xHCI, virtio-gpu, NVMe, SMP |
| 7. Networking & security | 🟡 | **Open Web shipped (v0.9)**: virtio-net + ring-3 stack (TCP/UDP/DHCP/DNS), TLS 1.3 client from scratch with X.509 validation + pinning, Browser app, WASM https_get. Next: TLS in a service cell, larger root store, IPv6 |
| 8. Shell & commands | ✅ | Intent console: direct commands + natural-language fallback, help, health, diag, caps/grant/revoke/audit |
| 9. Graphical desktop | 🟡 | Full desktop: WM, dock, launcher, 9 native apps incl. Browser, WASM GUI ABI. Next: workspaces, animations, virtio tablet/gpu |
| 10. App runtime & SDK | 🟡 | **Advanced WASM runtime**: type checking, call_indirect/tables, 256 KiB multi-page memory, input + IPC + AI + GUI + socket + HTTPS imports, 23 apps. Next: floats, larger modules, signed app bundles as objects, JIT study |
| 11. AI-native architecture | 🟡 | Hybrid broker: deterministic intent → plan → capability gate → approval → audit, with local LLM advisory fallback; automations; local-first, CLOUD off by default |
| 12. AI assistant & automation | 🟡 | **Second Mind shipped (v0.8)**: BPE model (629K params, ctx 192) in ring-3 cell, disk model store, structured plan proposals with deterministic validation + approval, explicit remember/forget memory. Next: developer assistance, larger corpus/model, retrieval over objects |
| 13. Performance | 🔜 | Polling drivers and identity paging are bring-up choices. Next: IRQ/virtio I/O, per-cell TLB strategy, zero-copy object mapping, scheduler tuning with measurements |
| 14. Security audit & testing | 🟡 | **v1.0 audit shipped**: ASan/UBSan fuzz (TLS flights, Ed25519, WASM), UEFI/installer/update test suites, deterministic release manifest. Next: intent/object-store fuzzing, capability-model formal review |
| 15. Bootable release | 🟡 | v1.0: BIOS+UEFI boot, installer, Ed25519 signed updates + rollback, fuzz audit (docs/AUDIT.md), deterministic release packaging. v1.1 hardware breadth shipped (AHCI/USB/virtio/ACPI). Next: 64-bit kernel study, SMP, larger AI |

## Near-term order of work

1. ~~Per-cell address spaces~~ — **done in v0.2**: ring-3 user cells, own
   page directories, syscall gate, fault isolation, verified by `diag`
   from inside ring 3 and by the sandbox demo.
2. ~~WASM app runtime~~ — **done in v0.3, advanced in v0.4**: type
   checking, call_indirect/tables, multi-page memory, input + IPC.
   Next for apps: floats, larger modules, signed app bundles as objects.
3. **Local LLM service cell** behind the broker (quantized small model,
   READ+EXEC), with plan proposals rendered for approval — now genuinely
   confined by the MMU as well as by capabilities.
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
