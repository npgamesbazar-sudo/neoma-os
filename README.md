# Noema OS

**An intention-native operating system.** You don't launch apps. You state an
intention, and the system plans it in the open, checks permissions, and acts —
inside boundaries you can see, grant, expire, and revoke.

**Website & live demo:** https://npgamesbazar-sudo.github.io/neoma-os/
(boot Noema in your browser; screenshots and the full story are there)


Noema is a from-scratch OS: its own two-stage BIOS bootloader, its own
32-bit kernel (~356 KB; models live in a disk model store), native graphical desktop
(window manager, dock, launcher, nine native apps incl. a Browser) on a VESA framebuffer, preemptive
scheduler, **per-cell address spaces with ring-3 user cells**, capability
security model, semantic object store persisted to disk, PCI/ATA/e1000
drivers, a **virtio-net driver + isolated ring-3 network service**
(Ethernet/ARP/IPv4/ICMP/UDP/TCP/DHCP/DNS, capability-gated sockets),
a **from-scratch TLS 1.3 client** (ChaCha20-Poly1305, X25519, X.509 chain
validation + explicit certificate pinning) powering HTTPS and the Browser,
a **WebAssembly app runtime + SDK** (interpreter inside ring-3
cells, call_indirect + type checking, 256 KiB memory, input + IPC + GUI + sockets,
capability-gated host ABI), and a **local transformer AI service**
(int8 weights, KV cache, streaming, cancellation) in its own ring-3 cell, and a local AI broker
with an approval flow and audit journal. It boots from a 16 MiB disk image in QEMU, via BIOS or UEFI
(`esp.img` FAT16 ESP with `BOOTX64.EFI`, kernel embedded), installs
to a second disk from inside the OS (`install`), and applies
Ed25519-signed kernel updates with rollback (`update`).

The name is from Greek *νόημα* — a thought, an intention. That is the unit
of computing here.

## Why not another Windows/Linux/macOS?

Current operating systems share three deep assumptions Noema rejects:

1. **Apps are the unit of computing.** You manage windows, files, and
   settings across dozens of silos; the OS knows nothing about what you're
   trying to do. Noema's unit is the *intention*: "find files about
   security", "summarize architecture", "create a note called shopping
   saying buy oat milk". The system plans and executes, showing its plan.
2. **Ambient authority.** Any program you run can read your files, use the
   network, and persist itself. Sandboxes are bolted on per-app. In Noema
   there is no ambient authority: every principal — user, AI agent,
   sandboxed app cell — holds explicit *capabilities* (READ, WRITE, EXEC,
   NET, SYS, CLOUD). The AI starts with READ+EXEC only. It can look and
   plan; it cannot write, network, or call a cloud model until you grant
   that right, optionally with an expiry. Denials and sensitive uses are
   written to an audit journal you can read with `audit`.
3. **Files-and-folders storage.** Paths say where something is, not what it
   means. Noema stores *objects*: name, semantic tags, content hash,
   provenance (who created it). Search matches meaning across name, tags,
   and content. Objects persist to a checksummed region of the disk.

And one assumption about AI: assistants today are apps with either too much
access (unrestricted agents) or too little (chatbots that can't act). In
Noema the AI is a **broker service inside the OS**, behind the same
capability gates as everything else — local-first, offline-capable, with
cloud access as an explicit capability that is off by default.

> Honesty note: the default model (noema-mind) is a 629K-parameter BPE
> transformer trained on the Noema corpus — real inference, domain-flavored
> text, not general intelligence. Deterministic intent routing and the
> plan validator execute everything through capability gates; the model
> proposes and streams, it never acts directly.
> See `docs/ARCHITECTURE.md` and `models/README.md`.

## Quick start

Requirements: `gcc`, `binutils`, `make`, `python3`, and QEMU for running.

Binary assets (model weights, prebuilt WASM apps, screenshots) are stored
base64-encoded as `*.b64` files. Restore them once after cloning:

```sh
python3 tools/unpack_binaries.py
```

```sh
make            # build noema.img (16 MiB bootable disk image)
make run        # boot in QEMU with a window; serial mirror on stdio
make test       # automated end-to-end test: boots twice, drives the
                # console, verifies capability denials, network ping,
                # persistence across reboot, captures screenshot.png
```

No QEMU window? `make run-headless` gives you the same console over serial.

## A two-minute tour

At the `noema>` prompt (type directly, or just say what you want):

```
do find files about security
do summarize architecture
do create a note called shopping saying buy oat milk
```
The AI proposes the note but **holds it** — it doesn't hold WRITE. Then:

```
approve                  # execute the held action once, as you
grant ai write 60        # or let the agent write for 60 seconds
caps                     # who may do what, incl. expiry countdowns
sandbox                  # ring-3 app cell: denied write + network, then
                         # page-faults reading kernel memory and is killed
audit                    # the journal: grants, denials, sensitive uses
net ping                 # real ARP + ICMP through the e1000 driver
do ping the network      # denied: AI has no NET... until you grant it
spawn 5                  # worker cell with a 5 s CPU quota; ps; watch it reap
write ideas computing by intention
wasm list                # registered WASM apps (19)
wasm run dispatch        # call_indirect through a function table
wasm run bigmem          # multi-page memory growth
grant app input 60       # capabilities are explicit and expirable
wasm run calculator      # interactive app (keyboard input import)
grant app ipc 120
wasm start ipc-server    # two apps talking through kernel IPC queues
wasm run ipc-client
wasm memory | wasm tables | wasm ipc | wasm diag
ai status                # local model service (auto-loaded at boot)
ai ask "What is Noema?"  # streamed local generation, Ctrl-C cancels
ai chat                  # conversation with service-side context
ai diag                  # tokenizer, generation, cancel, crash recovery
grant app ai 60 && wasm run ai-hello   # WASM app using the AI service
desktop status           # windows, mouse, focus, fps
desktop open calculator  # native apps: terminal files monitor settings
                         # editor calculator ai (or click the dock)
desktop demo             # arranged desktop layout
desktop ask open settings  # AI assistant desktop action
grant app gui 60 && wasm start gui-hello  # WASM app with a real window
desktop diag             # window manager + GUI ABI diagnostics
net status               # virtio link, DHCP lease, counters, sockets
net dhcp | net dns example.com | net ping 10.0.2.2
net http 10.0.2.2 18082 /  # HTTP client over the service stack
net https example.com /    # HTTPS over TLS 1.3, cert validated
net tlsdiag                # crypto known-answer tests
desktop browse https://example.com/  # graphical Browser (HTML subset, links)
net diag                 # virtio/DHCP/ARP/ICMP/DNS/UDP/TCP checks
grant app network 60 && wasm run browser-demo  # DNS + HTTP from WASM
grant app network 60 && wasm start tcp-server  # listen 8080 (host 18080)
install                  # clone system to second IDE disk (confirm token)
update status            # signed-update version + signing key
update apply-disk        # apply Ed25519-signed bundle from slave disk
sync                     # persist objects to disk (survives reboot)
diag                     # self-diagnostics, also run at every boot
help                     # everything else
```

## What's real, what's next

| Area | Status in v1.1 |
|---|---|
| Bootloader (BIOS, e820, VESA, protected mode) | ✅ real, from scratch |
| Kernel: IDT/PIC/PIT, keyboard, serial, paging, frame allocator, heap | ✅ real |
| Preemptive cell scheduler (quotas, sleep/wait, reaping) | ✅ real |
| Per-cell address spaces: own page directory, ring-3 user cells, syscall gate, fault kills only the cell | ✅ real |
| Graphical desktop | ✅ double-buffered compositor, window manager (move/resize/min/max/close/focus/z-order), dock, launcher, taskbar pills, desktop icons, notifications, RTC clock, PS/2 mouse + keyboard shortcuts |
| Capability security + audit journal + approval flow | ✅ real |
| Semantic object store + disk persistence (checksummed) | ✅ real |
| PCI enumeration, ATA PIO disk, e1000 + ARP + ICMP | ✅ real, polling drivers |
| AI broker: intent → plan → gate → approve → audit | ✅ real architecture |
| Native desktop apps | ✅ Terminal, Files, System Monitor, Settings, Text Editor, Calculator, AI Assistant, Network, Browser (address bar, back/reload, clickable links, trust prompt) |
| Networking | ✅ virtio-net legacy PCI driver (virtqueues, IRQ), protocol stack in isolated ring-3 service cell: Ethernet, ARP, IPv4 routing, ICMP, UDP, TCP client+server with retransmission, DHCP client, DNS resolver, HTTP/HTTPS clients; e1000 fallback device |
| TLS + web | ✅ TLS 1.3 client from scratch: SHA-256/HMAC/HKDF, ChaCha20-Poly1305, X25519, RSA-PSS + ECDSA P-256 verify, X.509 validation vs small built-in root store, explicit fingerprint pinning for unknown roots (never silent bypass), redirects + chunked decoding, Browser app, WASM https_get |
| Socket API | ✅ capability-gated (NET) create/bind/listen/accept/connect/send/recv/sendto/recvfrom/close + DNS for ring-3/WASM apps, per-owner limits, dead-owner reaping, audit |
| Local AI service | ✅ BPE transformer (noema-mind, 629K params, ctx 192) + legacy char models, disk model store, int8 weights, KV cache, repetition penalty, streaming + cancellation, crash recovery |
| AI plans + memory | ✅ model proposes structured plan steps; deterministic validator executes read-only steps, holds sensitive steps for approval, rejects malformed plans; explicit remember/forget long-term memory objects |
| WASM app runtime + SDK | ✅ interpreter in ring-3 cells, operand-stack type checking, call_indirect/tables, 256 KiB multi-page memory, fuel caps, input + IPC + AI + GUI + socket + HTTPS imports, 23 apps |
| UEFI boot | ✅ BOOTX64.EFI loader (GOP framebuffer, memory-map handoff, long-mode→32-bit transition), FAT16 ESP image; unsigned loader, no Secure Boot claim |
| Installer | ✅ `install confirm-erase-slave` clones system to second IDE disk, verified; installed disk boots standalone |
| Signed updates | ✅ Ed25519-verified bundles from slave disk, downgrade/tamper rejection, backup slot + `update rollback`, audited |
| Fuzzing/audit | ✅ ASan/UBSan host fuzz: 2000 mutated TLS flights + 200 Ed25519 forgeries + 600 mutated WASM modules, zero crashes (`tools/fuzz_parsers.py`, `docs/AUDIT.md`) |
| Hardware breadth | ✅ AHCI/SATA (DMA) + virtio-blk storage backends behind one interface, USB HID keyboard/mouse via UHCI, virtio-tablet absolute pointer (modern transport), ACPI S5 poweroff + reset on BIOS and UEFI; `hw` / `hw diag` commands |
| SMP, xHCI/EHCI, virtio-gpu, NVMe | 🔜 roadmap |

Full detail: `docs/ARCHITECTURE.md`. Phase-by-phase status against the
original 15-phase plan: `docs/ROADMAP.md`.

## Layout

```
boot/     stage1.S (boot sector) + stage2.S (e820, kernel load, VESA, PM)
kernel/   entry.S (interrupt/switch stubs), arch.c (GDT/TSS, paging,
          per-cell address spaces), sched.c, syscall.c, console.c,
          objects.c (capabilities + object store), drivers.c (PCI/ATA/e1000),
          intent.c (AI broker), gui.c (desktop/WM/apps), virtio_net.c,
          net_cmd.c (socket manager + web fetch), tls.c (TLS 1.3 + crypto),
          roots.h (built-in trust store), shell.c, main.c, lib.c, font.h
user/     ring-3 user programs (worker, sandbox, diagcell, wasmrt the
          WASM interpreter, ai_service, net_service protocol stack)
          + libnoema.h; linked at 0x40000000, embedded
          in the kernel, copied into each cell's private code pages
sdk/      WASM SDK: noema.h host ABI, README, example apps + manifests
          (registry generated from manifests at build time)
tools/    test_qemu.py (end-to-end tests), gen_font.py (bitmap font)
docs/     ARCHITECTURE.md, ROADMAP.md
```

## Design decisions in one paragraph

A capability-secured **hybrid kernel**: small trusted core (scheduling,
memory, capability checks, audit) with services as cells, because a pure
microkernel's IPC cost buys little before per-cell address spaces exist, and
a monolith would make the AI broker part of the trusted base — the opposite
of the point. Kernel in **freestanding C** today (the toolchain that exists
everywhere, no runtime surprises); the service layer is designed for
**Rust + WASM** cells where memory safety and capability imports matter most.
Kernel identity paging with per-cell user address spaces. Polling drivers
now, IRQ/virtio next. Every shortcut is labeled as one in the code and docs.

## License

Original code, written for this project. The bitmap font is generated from
DejaVu Sans Mono (free license) by `tools/gen_font.py`.
