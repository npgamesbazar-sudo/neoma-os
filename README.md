# Noema OS

**An intention-native operating system.** You don't launch apps. You state an
intention, and the system plans it in the open, checks permissions, and acts —
inside boundaries you can see, grant, expire, and revoke.

![Noema desktop](screenshot.png)

Noema is a from-scratch OS: its own two-stage BIOS bootloader, its own
32-bit kernel (~550 KB; models + JS renderer live in disk stores), native graphical desktop
(window manager, floating dock, launcher, nine native apps incl. a Browser) on a VESA
framebuffer with a **professional design system (premium tokens v3, matching the website)**: deep glass, layered depth,
surfaces, one accent, proportional anti-aliased UI font (Liberation Sans atlases,
OFL), seven semantic themes (incl. light Daylight/Papirus), harmonised Lucide icons,
and a clean empty desktop with a plain "Ask Noema" intention input, preemptive
scheduler, **per-cell address spaces with ring-3 user cells**, capability
security model, semantic object store persisted to disk, PCI/ATA/e1000
drivers, a **virtio-net driver + isolated ring-3 network service**
(Ethernet/ARP/IPv4/ICMP/UDP/TCP/DHCP/DNS, capability-gated sockets),
a **from-scratch TLS 1.3 + 1.2 client** (ChaCha20-Poly1305, AES-GCM,
X25519/P-256 ECDHE, X.509 chain validation + explicit certificate
pinning) and a **super powerful AI-powered web browser (v1.5 "Real
Web")**: CSS-subset layout, PNG/JPEG/GIF, forms, partitioned cookies,
tabs/private tabs, approved downloads, gzip/cache/keep-alive, QuickJS
JavaScript in a per-tab ring-3 renderer cell, local-AI sidebar with
cited summarize/ask/extract, semantic history, and agentic browsing
gated by a deterministic validator (sensitive actions always need
explicit approval; page instructions are untrusted data) — see
docs/BROWSER.md for the honest capability matrix,
a **WebAssembly app runtime + SDK** (interpreter inside ring-3
cells, call_indirect + type checking, 256 KiB memory, input + IPC + GUI + sockets,
capability-gated host ABI), and **real open-source AI models running
locally (v1.6 "Many Minds")**: nine bundled packs — SmolLM2-135M
(Q8_0/imatrix Q4_0), SmolLM2-360M, Qwen2.5-Coder-0.5B, Qwen3-0.6B
chat/code plus bge-small + all-MiniLM embeddings (Apache-2.0/MIT) —
each in its own ring-3 cell with
read-only shared weight pages and a demand-paged bounded KV cache, picked
by a deterministic router (`ai route`), installable only through
approval-gated SHA-256-verified `ai pull`, with semantic cited search
(`ai search`), per-cell token quotas, and the core noema-mind model as
offline fallback — see `docs/MODELS.md`. **v1.7 "Voice & Language"**
adds UTF-8 + Devanagari text everywhere (Noto Sans Devanagari OFL
atlas, cluster shaping with conjuncts, Romanized-Nepali IME,
English/Nepali UI), English speech in a ring-3 voice cell
(Whisper-tiny.en ASR pack, MIT; own formant TTS + CMUdict G2P,
round-trip WER ~21% host-measured) behind a default-deny
microphone capability (sensor session, top-bar indicator, audit,
revoke kills session; transcript only runs as an intention after
explicit confirm). Honest scope: English speech only, Nepali
read/type (Nepali ASR/TTS deferred — no permissive profile-fitting
model; ngo-nepali-asr catalogue entry is experimental/slow/
not-bundled, v1.8 fine-tune path in docs/MODELS.md), VM file-audio
WAV path (no mic/speaker hardware claimed), TCG speech is batch
not realtime. Voice cloning is not shipped. It boots from a 16 MiB core disk
image in QEMU (or the ~1.33 GiB full AI image, `make ai-image && make run-ai`; router picks per RAM profile: 256 MiB 135M-Q4, 512 MiB 360M/Coder, 640 MiB Qwen3 kv8 ctx1024, 768 MiB Qwen3 kv8 ctx2048, always + bge; Qwen3 needs total ≥561 MiB, 512-total still routes 360M),
via BIOS or UEFI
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

> Honesty note: SmolLM2-135M is a real open instruct model but a small
> one — coherent short answers, weak reasoning/code; the core noema-mind
> (629K params, Noema corpus) is domain-flavored text, not general
> intelligence. Deterministic routing and the plan validator execute
> everything through capability gates; models propose and stream, they
> never act directly. Under QEMU TCG (no KVM) generation is slow —
> `ai bench` measures it in-OS. See `docs/MODELS.md`.

## Quick start

Requirements: `gcc`, `binutils`, `make`, `python3`, and QEMU for running.

```sh
make            # build noema.img (16 MiB bootable disk image)
make run        # boot in QEMU with a window; serial mirror on stdio
make test       # automated end-to-end test: boots twice, drives the
                # console, verifies capability denials, network ping,
                # persistence across reboot, captures screenshot.png
make ai-image   # noema-ai.img: core + ALL seven packs bundled (1296 MiB
                # sparse, hash-verified; packs outside git, docs/MODELS.md)
make run-ai     # AI image at 512 MiB RAM (360M chat + bge autoload)
make run-ai-768 # AI image at 768 MiB (Qwen3 chat + bge autoload)
make run-ai-256 # AI image at 256 MiB (135M imatrix Q4 + bge autoload)
make test-ai    # AI suite at 512/768/640/256 MiB: router profiles, kv8, measured
                # generation per model, bge search, corrupt-v2 rejection
                # + restore, pull hash gate, quota, grounded ask
make test-browser # v1.5 Real Web suite: local test site (CSS flex,
                # images, forms, cookies, gzip, QuickJS DOM/fetch/
                # timer/sandbox, tabs/private, AI citations, agent
                # approval + injection denial, downloads, TLS 1.2+1.3,
                # parser fuzz) + screenshots; docs/BROWSER.md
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
ai ask when is the launch  # grounded retrieval, cites [object:name]
ai explain welcome         # explain an object with citation
ai chat                  # conversation with service-side context
ai diag                  # tokenizer, generation, cancel, crash recovery
ai models                # core + installed open packs + catalogue
ai route chat            # deterministic router verdicts (RAM/licence)
ai search permissions    # semantic search, cosine + [object:name] cites
ai bench 16              # measured in-OS prefill/generation tok/s
ai pull smollm2-135m-q8 <mirror-url> confirm   # hash-verified install
ai quota me 1000         # per-cell AI token budget
grant app ai 60 && wasm run ai-hello   # WASM app using the AI service
desktop status           # windows, mouse, focus, fps
desktop open calculator  # native apps: terminal files monitor settings
                         # editor calculator ai (or click the dock)
desktop demo             # arranged desktop layout
desktop ask open settings  # AI assistant desktop action
grant app gui 60 && wasm start gui-hello  # WASM app with a real window
desktop theme list       # aurora daylight ember forest graphite
desktop theme daylight   # whole GUI re-skins instantly (or: theme next)
desktop diag             # window manager + GUI ABI + theme/icon diagnostics
net status               # virtio link, DHCP lease, counters, sockets
net dhcp | net dns example.com | net ping 10.0.2.2
net http 10.0.2.2 18082 /  # HTTP client over the service stack
net https example.com /    # HTTPS over TLS 1.3, cert validated
net tlsdiag                # crypto known-answer tests
desktop browse https://example.com/  # graphical AI Browser (CSS/JS/images)
browser ai summary          # cited summary of current page [sN]
browser agent find the cheapest shoe and add it to cart  # approval-gated
browser agent snapshot         # v1.8 Rust agent cell: [ref=eN] snapshot
browser agent verdict <url>    # Rust SSRF/tracker policy verdict
browser diag                # browser selftests (validator/css/images)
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

| Area | Status in v1.7 |
|---|---|
| Bootloader (BIOS, e820, VESA, protected mode) | ✅ real, from scratch |
| Kernel: IDT/PIC/PIT, keyboard, serial, paging, frame allocator, heap | ✅ real |
| Preemptive cell scheduler (quotas, sleep/wait, reaping) | ✅ real |
| Per-cell address spaces: own page directory, ring-3 user cells, syscall gate, fault kills only the cell | ✅ real |
| Graphical desktop | ✅ **Premium tokens v3** (website language in the OS): deep blue-tinted glass panels (pre-blended + sheen, no blur), cached gradient wallpaper with accent/glow colour washes, floating pill top bar, hero empty desktop (chip + kinetic headline + glass Ask pill), magnifying glass dock, soft multi-layer shadows, bento Monitor/AI cards, spec-table Settings/Network, segmented AI tabs, pill buttons/inputs/chips, window/launcher rise-and-fade motion, close ghost; 7 themes re-skinning every surface, WCAG >=4.5 contrast diag + token lint (depth tokens allowed, glitter/violet-token/accent2/expensive gradient helpers banned); proportional AA font, harmonised Lucide icons, 4 desktop icons, sidebar Settings, switches, chat-bubble AI, semantic UI tree (`desktop ui-tree|ui-invoke ai|files`, audit-logged, input values never published), argument-bound approvals (argument swap denied and audited, max 3 pending). Double-buffered compositor, window manager (move/resize/min/max/close/focus/z-order), launcher, meaningful-event notifications, RTC clock, PS/2 + USB + virtio-tablet input. `desktop theme <name>` or Settings → Appearance |
| Capability security + audit journal + approval flow | ✅ real |
| Semantic object store + disk persistence (checksummed) | ✅ real |
| PCI enumeration, ATA PIO disk, e1000 + ARP + ICMP | ✅ real, polling drivers |
| AI broker: intent → plan → gate → approve → audit | ✅ real architecture |
| Native desktop apps | ✅ Terminal, Files, System Monitor, Settings, Text Editor, Calculator, AI Assistant, Network, **Browser v1.5 Real Web** (tabs/private, intention bar, AI sidebar, approval bar) |
| Networking | ✅ virtio-net legacy PCI driver (virtqueues, IRQ), protocol stack in isolated ring-3 service cell: Ethernet, ARP, IPv4 routing, ICMP, UDP, TCP client+server with retransmission, DHCP client, DNS resolver, HTTP/HTTPS clients; e1000 fallback device |
| TLS + web | ✅ **v1.5 Real Web**: TLS 1.3 (ChaCha20-Poly1305/X25519) + TLS 1.2 (ECDHE P-256/X25519, AES-128/256-GCM, SHA-384 PRF) from scratch, SNI/ALPN, X.509 validation vs small root store, explicit pinning (never silent bypass); browser engine CSS flex/block/inline, PNG/JPEG/GIF, forms, partitioned cookies, tabs, approved hashed downloads, gzip/cache/keep-alive, QuickJS in ring-3 renderer cells, local-AI sidebar (cited), semantic history, validator-gated agent; **v1.8 Rust agent cell** (Obscura-class, LBA 9216, IPC-only): snapshot `[ref=eN]`, cited markdown, SSRF/tracker policy, CSPRNG origin-bound approval tokens. Limits in docs/BROWSER.md (no YouTube/Gmail-class apps) |
| Socket API | ✅ capability-gated (NET) create/bind/listen/accept/connect/send/recv/sendto/recvfrom/close + DNS for ring-3/WASM apps, per-owner limits, dead-owner reaping, audit |
| Local AI service | ✅ **v1.6 Many Minds**: seven bundled packs (SmolLM2-135M Q8/Q4, SmolLM2-360M-Q4, Qwen2.5-Coder-0.5B-Q4 attn-bias, Qwen3-0.6B-Q4 QK-norm + empty think-block prefix, bge-small CLS + MiniLM mean embeddings; Apache-2.0/MIT, pinned + SHA-256 manifests, pack format v2) in ring-3 llm/embed cells, RO shared weight pages, demand-paged KV (fp16; Qwen3 kv8 int8 since v1.7.1, ctx1024@640-total/ctx2048@768-total), deterministic router by task+RAM budget (256→135M-Q4, 512→360M/Coder, 640→Qwen3 kv8, 768→Qwen3 kv8 ctx2048; budget=total−96, Qwen3 needs total ≥561 MiB) with core fallback, RAM-pressure eviction + previous-service restore, approval-gated hash+structure-verified `ai pull` (fuzz-hardened pack parser: overflow-safe bounds, exact tensor shapes, tokenizer id-space validation; 2.5M-exec post-fix campaign clean), corrupt-pack CRC rejection, per-model-threshold semantic cited search, per-cell token quotas, `ai bench`; plan validator authoritative; core noema-mind remains offline fallback. Full AI image 1296 MiB sparse; bundling ≠ loading |
| AI plans + memory | ✅ model proposes structured plan steps; deterministic validator executes read-only steps, holds sensitive steps for approval, rejects malformed plans; explicit remember/forget long-term memory objects |
| WASM app runtime + SDK | ✅ interpreter in ring-3 cells, operand-stack type checking, call_indirect/tables, 256 KiB multi-page memory, fuel caps, input + IPC + AI + GUI + socket + HTTPS imports, 23 apps |
| UEFI boot | ✅ BOOTX64.EFI loader (GOP framebuffer, memory-map handoff, long-mode→32-bit transition), FAT16 ESP image; unsigned loader, no Secure Boot claim |
| Installer | ✅ `install confirm-erase-slave` clones system to second IDE disk, verified; installed disk boots standalone |
| Signed updates | ✅ Ed25519-verified bundles from slave disk, downgrade/tamper rejection, backup slot + `update rollback`, audited |
| Fuzzing/audit | ✅ ASan/UBSan host fuzz: 2000 mutated TLS flights + 200 Ed25519 forgeries + 600 mutated WASM modules, zero crashes (`tools/fuzz_parsers.py`, `docs/AUDIT.md. Icons are [Lucide](https://lucide.dev) (ISC; Feather-derived MIT) and the UI font is Liberation Sans (OFL 1.1) — see docs/THIRD_PARTY.md`) |
| Hardware breadth | ✅ AHCI/SATA (DMA) + virtio-blk storage backends behind one interface, USB HID keyboard/mouse via UHCI, virtio-tablet absolute pointer (modern transport), ACPI S5 poweroff + reset on BIOS and UEFI; `hw` / `hw diag` commands |
| Voice & language | ✅ **v1.7**: UTF-8/Devanagari shaping + Romanized IME + EN/NE UI; Whisper-tiny.en ASR + Kitten nano native TTS (v1.8.1, 8 voices) with formant TTS/G2P fallback in ring-3 voice cell (disk-extent blob, hash-verified), mic default-deny + sensor indicator + audit + confirm-before-intent, AI Assistant Mic/Speak/Stop + Permissions/Models/Audit tabs, ai-services permission layer (116 tests). English speech only; Nepali read/type; VM WAV file-audio; TCG batch |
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
          WASM interpreter, ai_service, llm_service + embed_service
          open-model cells, net_service protocol stack)
          + libnoema.h; linked at 0x40000000, embedded
          in the kernel, copied into each cell's private code pages
sdk/      WASM SDK: noema.h host ABI, README, example apps + manifests
          (registry generated from manifests at build time)
tools/    test_qemu.py / test_ai.py (end-to-end tests), make_ai_image.py,
          convert_pack.py + gguf_to_pack.py (model pack converters),
          router.py, eval_models.py, gen_font.py (bitmap font)
models/   core .noem models + open-model manifests/catalogue (no weights)
docs/     ARCHITECTURE.md, ROADMAP.md, MODELS.md, AUDIT.md, THIRD_PARTY.md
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
DejaVu Sans Mono (free license) by `tools/gen_font.py`. Open-model packs
(SmolLM2-135M-Instruct, all-MiniLM-L6-v2) are Apache-2.0 — attribution,
pinned revisions and hashes in `docs/MODELS.md`, licence text in
`docs/LICENSE-apache-2.0.txt`; weights are never committed to git.
