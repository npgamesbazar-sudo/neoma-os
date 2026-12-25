# Noema architecture

## 1. First principles

An operating system is a mediator between human intention and machine
capability. Existing systems mediate at the wrong level: they expose
*mechanisms* (files, windows, processes, sockets) and make the human do the
planning, while granting every program near-total authority by default.

Noema inverts both:

- **Intention is the interface.** The primary surface is an intent console.
  Direct commands exist for precision, but natural language is not a mode —
  unknown multi-word input is treated as an intention automatically.
- **Authority is explicit and minimal.** No ambient authority anywhere.
  Every actor is a principal holding capabilities; the AI agent is a
  principal like any other, starting with almost nothing.
- **Meaning is the storage model.** Objects carry tags, hashes, and
  provenance; retrieval is semantic, not path-based.
- **Local-first, private by architecture.** The AI broker runs on-device.
  Cloud models are a capability (CLOUD), off until granted, and every use
  is audited. Long-term context lives in the user's object store, under the
  user's rights — not in a vendor's cloud.
- **The system explains itself.** Plans are shown before execution, denials
  say which capability is missing, health and diagnostics are first-class
  (`health`, `diag`, boot self-tests), and the audit journal is readable.

## 2. Kernel shape: capability hybrid

Options considered:

- **Monolithic** (Linux-style): fastest to build, but the AI broker, object
  store, and drivers would all be in the trusted base. A bug or a prompt
  injection reaching the broker would own the machine. Rejected on
  principle: the whole point is that the agent is *not* trusted.
- **Pure microkernel** (seL4-style): strongest isolation story, and seL4
  proves capability security can be formally verified. But without per-cell
  address spaces, IPC-heavy decomposition buys little today, and driver
  bring-up slows dramatically.
- **Chosen: capability hybrid.** A small trusted core — scheduler, memory,
  interrupt handling, capability checks, audit — with everything else
  structured as *cells* (own stack, own principal, own CPU quota) calling
  through checked APIs. This is the seL4 *security model* with a pragmatic
  implementation path: when per-cell address spaces land, cells become
  true isolated processes without changing the capability semantics above
  them.

### Cells

A cell is the unit of execution: stack, principal, quota accounting,
state (ready/running/sleeping/waiting/dead). The scheduler is preemptive
round-robin at 100 Hz; timer IRQ, voluntary yields, syscalls, and
exceptions share one stack-frame layout and one switch path
(`kernel/entry.S`, `kernel/sched.c`), so a cell preempted inside a syscall
resumes cleanly through any other path. Cells that exhaust their CPU quota
are reaped by the scheduler — try `spawn 5` and `ps`. A monitor cell
maintains the status bar, runs automations, and reaps dead cells.

**User cells run in ring 3 with their own page directory** (Phase 2). Each
gets private pages in a 4 MiB window at `0x40000000`: read-only code, a
read/write arena, a guard page, and a private stack. Kernel mappings are
shared into every address space but supervisor-only, so touching kernel
memory from ring 3 page-faults — and the fault handler kills only that
cell, audits it, and carries on (`sandbox` demonstrates the whole sequence
live). The scheduler switches CR3 and the TSS kernel-stack pointer on every
context switch. System cells (idle, monitor, intent console) remain ring-0
kernel cells; worker, sandbox, and the diagnostic cell are native ring-3
programs from `user/`, embedded in the kernel image and copied into private
code pages at spawn. Their only way in is the syscall gate (`int 0x80`,
`kernel/syscall.h`): every call is capability-checked against the cell's
principal, and every user pointer is validated by walking the cell's own
page table and copying through the physical frame — the kernel never
dereferences a user-supplied address. `diag` spawns a diagnostic user cell
that verifies all of this from inside ring 3 and reports via exit code.

### Capabilities

Rights: `READ WRITE EXEC NET SYS CLOUD`. Principals and defaults:

| Principal | Default rights | Rationale |
|---|---|---|
| kernel | all | trusted core |
| user | all | the owner |
| ai-agent | READ, EXEC | can look and plan; cannot mutate, network, or phone home |
| app-sandbox | READ | apps start nearly powerless |

Grants can carry an expiry (`grant ai write 60`); expiry is enforced on
every check and audited. Every denial is audited; every *sensitive* allowed
use (WRITE/NET/SYS/CLOUD) is audited too. The journal is a 128-entry ring
shown by `audit`. When the AI needs a right it doesn't hold, the action is
**held** — not failed — and the user can `approve` it once or grant the
right for a window. That approval flow is the core interaction of the OS.

Enforcement is now two-layer: capabilities gate every syscall, and the
MMU makes the gate unbypassable from ring 3 — a malicious native cell
cannot read kernel memory, another cell's pages (they simply aren't mapped
in its directory), or execute privileged instructions; attempts fault and
the cell dies alone. Remaining limits, stated plainly: kernel cells are
still trusted ring-0 code (the console and monitor), code pages are
read-only but executable-by-default (no NX bit without PAE), and the
syscall surface, while small and pointer-validated, is the trusted
computing base that future fuzzing should target first. WASM apps with
capability imports remain the plan for third-party code, now as a second
wall inside the first.

## 3. The AI broker

```
sentence ─▶ intent ─▶ visible plan ─▶ capability check (as ai-agent)
                                            │
                        ┌───────────────────┴───────────────────┐
                     held right                           missing right
                        │                                       │
                    execute                              hold for approval
                        │                                       │
                        └──────────────▶ audit journal ◀────────┘
```

The broker (`kernel/intent.c`) understands intentions such as search,
summarize (extractive: opening sentences + keyword frequency), create/delete
objects, health reports, memory compaction, network use, and automations
("automate a health check every 10 seconds" registers a recurring action
executed by the monitor cell and logged to audit).

**What the broker is not:** it is not a language model, and the docs and UI
say so. It is a deterministic local intent engine implementing the broker
contract. The next step is a local LLM running as a service cell with
READ+EXEC, proposing plans in the same format; a cloud model would sit
behind the CLOUD capability with the same gates. Because the gates are in
the kernel/object layer — not in the model — a smarter (or manipulated)
model still cannot exceed its rights. That separation is the security
argument for AI-native design done this way.

User-controlled context: the agent's knowledge of the user is the object
store itself — inspectable (`ls`, `cat`), editable, deletable, and synced
only where the user says.

## 4. Object store

Objects (`kernel/objects.c`): name (≤47 chars), tags, content (≤1 KiB in
v0), FNV-1a content hash, owner principal, creation tick. Search scores
name (10) > tags (6) > content (3) per query word. Persistence: a reserved
disk region at LBA 4096 with a superblock (magic, version, count, checksum
over the payload); `sync` writes it, boot validates and loads it, falling
back to seed objects if absent/corrupt. The 1 KiB content cap and fixed
table (48 objects) are v0 simplifications; the on-disk format is versioned
for the content-addressed, chunked store that replaces it.

## 5. Memory

- e820 map from stage 2 → bitmap frame allocator (up to 512 MiB managed).
- Paging on from early boot: kernel identity map with 4 MiB PSE pages
  (low 256 MiB + framebuffer + MMIO on demand, kept in sync across every
  cell page directory); user cells get a private 4 KiB-page table for
  their 4 MiB window.
- Kernel heap: 8 MiB address-ordered free list with splitting, coalescing,
  double-free/foreign-pointer guards, and stats (`mem`, `health`).
- Next: copy-on-write object mapping into cell address spaces, larger
  per-cell arenas, and PAE/NX so code and data pages separate fully.

## 6. Drivers and hardware abstraction

Polling-mode v0 drivers, chosen for auditability over speed:

- **PCI** enumeration (config space via 0xCF8/0xCFC), class decoding,
  bus-master enable for DMA devices. `pci` lists the bus.
- **ATA PIO** disk: IDENTIFY (model, capacity), LBA28 read/write, cache
  flush, timeouts everywhere so a missing disk can't hang boot. `disk`.
- **Intel e1000** NIC: MMIO rings for RX/TX, MAC readout, then a real
  network path — ARP resolution and ICMP echo to the gateway, gated by the
  NET capability (`net ping`; the AI attempting it is denied until granted).
- PS/2 keyboard (IRQ1, shift/caps), PIT timer (IRQ0, 100 Hz), serial COM1
  mirror of the console (also an input path — that's how the automated
  tests drive the OS), VESA linear framebuffer with VGA text fallback.

The HAL seam is the driver API in `kernel.h`; virtio (block/net/gpu) and
IRQ-driven operation are the next driver phase, then USB HID and NVMe.

## 7. Interface design — "quiet orbit"

One calm window on a deep-indigo field; a status bar with the orbit logo,
live uptime/memory/cells/objects, and an unsynced-changes indicator; a hint
line that teaches the intent language. No taskbar, no icon grid, no window
management burden — in the full design, *intent surfaces* (a summary card, a
plan awaiting approval, a health panel) appear and dissolve around the
console rather than overlapping windows the user must herd. Typography is a
bitmap rendering of DejaVu Sans Mono generated at build time
(`tools/gen_font.py`, committed as `kernel/font.h`). Palette: indigo field,
cyan accent, violet secondary, semantic green/amber/red used sparingly —
color means state, not decoration.

## 8. WASM application runtime

Apps are WebAssembly modules executed by an interpreter (`user/wasmrt.c`)
that runs **inside a ring-3 cell**, never in the kernel. The kernel's role
is lifecycle only: preload module + launch config (fuel, memory cap, mode)
into a fresh cell's arena and spawn the interpreter there. A parser bug or
hostile module can therefore only kill its own cell — the same isolation
story as native cells, with bytecode as a second wall inside the first.

The runtime parses and validates the module — sections, LEB
well-formedness, indices, duplicate exports, and operand-stack type
checking for the supported subset following the spec's validation
algorithm (including unreachable-code polymorphism) — rejects any import
outside the `noema` host ABI as unauthorized before executing an
instruction, then interprets a core integer MVP subset with explicit
frame/control stacks. Function tables and elem segments are supported:
`call_indirect` is bounds-checked and signature-checked at runtime
(`dispatch` runs through a function-pointer table; hand-crafted `badcall`
and `tableoob` fixtures trap on signature mismatch and table bounds).
Bulk memory/table ops and the i64 load/store family are included because
clang emits them. Every instruction costs fuel; linear memory is
multi-page up to the manifest cap (≤256 KiB, `memory.grow` within the cap,
`bigmem` proves growth and refusal past it); every memory access, table
access, index, branch, and stack operation is bounds-checked at runtime,
so safety does not depend on validator completeness. Traps end the app
cell with a distinct exit code and a printed reason.

Host imports (`print`, `ticks`, `getpid`, `sleep`, `yield`, `obj_read`,
`obj_create`, `net_ping`, `fuel_remaining`, `proc_exit`, `input`,
`ipc_send/recv/sender/find`) re-enter through the syscall gate under the
app-sandbox principal, so capabilities apply to WASM apps exactly as to
native cells. Two new rights gate the new surfaces: INPUT (line-buffered,
kernel-echoed keyboard input with timeout; the kernel owns routing, apps
never touch devices) and IPC (per-cell kernel message queues, depth 8,
≤128-byte messages, sender identification, name lookup, timeouts, exact
error codes for dead endpoints / full queues / oversized messages).
`greeter`, `calculator`, and `input-demo` are interactive; `ipc-server`
and `ipc-client` hold a ping/pong/quit conversation between two cells;
`ipcbad` verifies the IPC error contract. The SDK (`sdk/noema.h`,
manifests, 18 apps) builds with clang/wasm-ld; the kernel registry is
generated from manifests at build time. The interpreter also builds as a
host binary (`-DWASMRT_HOST_TEST`) for fuzzing mutated modules off-target
(600 cases, zero crashes), and ill-typed hand-crafted modules are rejected
by the type checker.

Not yet: floats, SIMD, multiple memories/tables, passive segments with
`table.init`, tail calls, multi-value block types, JIT, and full spec
compatibility (not claimed). The ABI only exposes interfaces the OS
implements.

## 9. Local AI service and hybrid broker

The AI broker is hybrid. Deterministic intent routing runs first and is
the only path that can execute actions, always through capability checks
and user approval for sensitive operations. When no deterministic intent
matches, the broker may ask the local model for an advisory suggestion;
the model cannot execute anything.

The model runs in `user/ai_service.c`, a native ring-3 cell with a
1.5 MiB private arena, holding only the ai-agent principal
(READ+EXEC+IPC). It is a genuine decoder-only transformer inference
engine: char tokenizer, token+position embeddings, multi-head causal
attention with KV cache, ReLU feed-forward, tied output head, int8
weights with per-output-channel scales, float32 activations on SSE
(the only float-using cell; kernel and other cells are built -mno-sse,
so no FPU state sharing exists). Sampling supports temperature, top-k
and top-p; responses stream over kernel IPC chunks; CANCEL is polled
between tokens; requests queue inside the service.

Models are `.noem` files (header with dims + FNV checksum, vocab,
quantized tensors) registered from `models/*.manifest`, embedded in the
kernel image, and preloaded into the service arena at spawn. The service
validates magic, version, dimension bounds, exact tensor sizes and
checksum before running; a corrupt model is rejected and the previous
service keeps running. `noema-tiny` (159,616 params, d64, 3 layers,
ctx 64) was trained on the project corpus with the numpy autograd
trainer in `tools/train_model.py` and quantized to int8. It is a small
char-level domain model, honest about its limits - not a general
assistant. The monitor cell restarts the service after a crash with
backoff. WASM apps reach it only through the AI capability
(`ai_ask`/`ai_recv` imports, one request in flight per app, prompt and
token limits); the shell uses `ai status|models|load|unload|ask|chat|
context|memory|cancel|diag`.

Hardware reality: x86-32, 254 MiB RAM in QEMU, no GPU, no KVM in the
dev environment (TCG emulation, ~130 tokens/s measured in-OS). The
design scales by arena size and model dims, not by assuming accelerators.

## 10. Graphical desktop and window manager (v0.6)

`kernel/gui.c` is a kernel compositor cell on the VESA framebuffer
(detected mode, 1024x768x32 in QEMU; capped at 1280x1024 for the
double buffer). It renders into a back buffer and blits: gradient/orbit
wallpaper, desktop icons, left orbit dock, top status bar with RTC
clock/date and AI/NET tray indicators, bottom window pills, launcher
overlay (native + WASM apps, searchable), and toast notifications.

The window manager owns up to 12 windows with move (title drag),
resize (corner grip), minimize, maximize/restore, close, focus and
z-order. Input is real hardware: PS/2 mouse on IRQ12 (packet decode,
overflow clamping, configurable speed) and PS/2 keyboard with
modifiers, arrows/function keys, Alt+Tab cycling, Alt+F4, Ctrl+Alt+T/A,
Super for the launcher. Keyboard routing is focus-based; while a WASM
app owns line input, keys go to that app instead, exactly as before.
The Terminal window renders the existing intent-console grid and
forwards keystrokes to the shell cell, so GUI and serial share one
session and every previous behaviour is preserved. Panic restores the
text console on screen.

Native apps (single-instance windows): Terminal, Files (semantic
object search, preview, open-in-editor, delete, new, sync), System
Monitor (memory/heap bars, cells, fps, mouse), Settings (accent,
wallpaper, mouse speed, icons, clock seconds — persisted to the
`desktop-settings` object and synced; app permission toggles for
GUI/AI/INPUT/IPC; network ping; display/system info; only settings
backed by real functionality are exposed), Text Editor (load/save
objects, cursor editing, Ctrl+S), Calculator (expression parser),
AI Assistant (streaming from the local model; deterministic desktop
actions — open app, search objects, system info; permission grants
and object deletion require an explicit Confirm click, never silent).

WASM graphical ABI: new `GUI` capability right. Syscalls
`SYS_GUI_CREATE/DRAW/IMAGE/POLL/CLOSE` behind the same gate; SDK
imports `gui_create/clear/rect/text/image/poll/close`. The kernel owns
every WASM window (max 2 per app), clips all draw commands to the
window content, caps stored commands at 64, caps images at 64x64
RGB332, queues validated mouse/key events, and removes windows when
the owning cell dies — verified by `desktop diag` and by killing
`gui-hello` in the QEMU suite. An app crash cannot crash the desktop.

Honest limits: native apps run in the desktop kernel cell (trusted
code, like the shell); only WASM windows are capability-isolated.
Rendering is CPU software blitting (no GPU/virtio-gpu), one workspace,
no window translucency or animations, 8x16 bitmap font only, mouse
wheel not decoded (3-byte PS/2 packets), resolution fixed at boot by
the VESA mode the bootloader selected.

## 11. Networking subsystem (v0.7)

Two halves with a hard boundary between them:

- **Kernel device driver** (`kernel/virtio_net.c`): legacy/transitional
  virtio-net over PCI I/O BAR. Device discovery, feature negotiation
  (MAC + STATUS accepted; checksum/GSO/mergeable-RX deliberately not,
  so frames carry a plain 10-byte virtio header and the stack checksums
  itself), RX/TX virtqueues (descriptor table + available/used rings,
  256-entry queues in QEMU, 24 pre-posted RX buffers), synchronous TX
  completion, IRQ handler that reads the ISR and counts interrupts.
  The Intel e1000 remains as a fallback raw-frame device.
- **Ring-3 network service cell** (`user/net_service.c`, principal
  `net-service` = NET+IPC): the entire protocol stack — Ethernet II,
  ARP cache/requests/replies, IPv4 validation/checksums/routing
  (local subnet direct, default via gateway, loopback deferred to the
  main loop), ICMP echo client/server, UDP datagram queues, TCP
  client and server (SYN/SYN-ACK, one segment in flight, retransmit
  timer with backoff, FIN/RST handling, accept queue), DHCP client
  (discover/offer/request/ack, renewal at half lease, static fallback
  after timeout), DNS A-record resolver with CNAME skipping. Malformed
  packets are dropped and counted; fragments are dropped.

Raw frames cross the boundary only through `SYS_NET_FRAME_SEND/RECV`
and `SYS_NET_LINK`, restricted to the net-service principal — no
application can touch hardware. Applications use capability-gated
socket syscalls (NET right): create/bind/listen/accept/connect/send/
recv/sendto/recvfrom/close plus DNS resolve. The kernel socket manager
(`kernel/net_cmd.c`) owns the handle table, per-owner limits (4),
ownership checks, dead-owner reaping, audit logging, service lifecycle
and monitor crash recovery, and forwards requests to the service over
IPC. WASM imports mirror the socket API (`browser-demo`, `tcp-server`
examples). The desktop Network app and tray indicator read cached
service status; `net` shell utilities cover status/interfaces/ip/dhcp/
dns/ping/udp/tcp/http/sockets/routes/arp/diag/start/stop/restart.

Testing note: the sandbox used for development blocks guest UDP egress
through QEMU user-net (ICMP net-unreachable) and its DNS proxy does not
answer, so the suite verifies DHCP/TCP/HTTP/hostfwd against QEMU
user-net plus a host HTTP server, and DHCP/DNS/UDP/ICMP/`net diag`
against a Python Ethernet peer on QEMU socket netdev — real frames on
the virtio wire in both cases. On a normal host, QEMU user-net DHCP
gives 10.0.2.15/24, gateway 10.0.2.2, DNS 10.0.2.3 and outbound TCP/UDP
NAT works through the same stack.

Honest limits: IPv4 only, no TLS (HTTP only, stated everywhere), TCP
is a correct-but-simple implementation (one segment in flight, no
SACK/window scaling/congestion control beyond retransmit backoff,
in-order receive only), 8 service sockets, 1024-byte socket transfers,
no IP fragmentation reassembly, one active interface (virtio preferred,
e1000 fallback), DHCP without authentication (as is standard).

## 12. Second Mind: BPE model, plans, memory (v0.8)

Model weights moved out of the kernel image into a **disk model store**
(LBA 2048–4095, before the object store): the registry generator assigns
LBAs from manifests, the image builder writes the weights there, and the
AI manager reads them via ATA at load time into the service cell arena
(now 3 MiB). The kernel shrank from ~517 KB to ~274 KB and models can
grow without touching the bootloader budget.

`.noem` format v2 adds a tokenizer declaration. `noema-mind` uses a
byte-fallback **BPE tokenizer** (512 merges learned word-level from the
corpus, vocab 768; any byte sequence encodes, decode is exact) with a
629,280-parameter transformer (d112, 4 layers, 4 heads, ctx 192,
ffn 352, int8 per-row scales, tied head). Training keeps a 90/10
train/validation split and reports validation loss; the trainer asserts
BPE round-trip including raw bytes. Legacy v1 char models
(noema-tiny/micro) still load through the same service. Inference adds
a repetition penalty over recent tokens; prompts up to 512 chars reach
the service (256 from WASM apps).

**Structured plan proposals:** `ai plan <intention>` primes the model
to emit numbered steps from a fixed verb set (search, read, summarize,
open, health, list-objects, ping, create-note, delete). A deterministic
kernel validator parses them: an unknown first verb rejects the whole
plan and nothing executes; read-only steps run immediately as the
ai-agent principal through capability checks; sensitive steps
(ping/create-note/delete) are held until `ai plan approve`, and
`ai plan cancel` discards them. Every step and decision is audited.
The model still holds no privileges and cannot call syscalls.

**Explicit memory:** `ai remember <text>` stores an `ai-memory-*`
object (user principal, synced); `ai memories` lists them; `ai forget
<id>` deletes one. Deterministic kernel code prepends memory text to
prompts. Nothing is remembered silently, and forgetting is immediate.

Honest limits: 629K parameters trained on ~43K BPE tokens of domain
text is a small domain model, not a general assistant; plan quality
depends on the model, which is exactly why validation is deterministic
and sensitive steps always need approval. Generation speed in QEMU TCG
is measured in the release notes, not assumed.

## 13. Open Web: TLS 1.3 and the Browser (v0.9)

`kernel/tls.c` is a from-scratch TLS 1.3 client, transport-agnostic so
the identical code runs in the kernel (over capability-gated sockets
into the ring-3 net service) and in a host harness against OpenSSL.
Primitives, all with known-answer tests (`net tlsdiag`): SHA-256,
HMAC/HKDF, ChaCha20-Poly1305 AEAD (RFC 8439 vector), X25519 (RFC 7748
vector), RSA PKCS#1 v1.5 and RSA-PSS verification, ECDSA P-256
verification (Jacobian point arithmetic). One cipher suite
(TLS_CHACHA20_POLY1305_SHA256), one group (X25519), signature
algorithms rsa_pss_rsae_sha256 + ecdsa_secp256r1_sha256.

X.509: DER parser, SAN hostname matching (incl. wildcard + IP SAN),
validity vs RTC date, chain signature verification up to a small
built-in root store (`kernel/roots.h`, generated by
`tools/gen_roots.py`: ISRG X1, DigiCert G2, GTS R1, Amazon 1,
GlobalSign R3, USERTrust RSA, Sectigo R46). Unknown roots are a hard
failure showing the leaf SHA-256 fingerprint; the user may explicitly
pin it (`net tls-trust <host> <fingerprint>` or the Browser trust
button), stored as an inspectable `tls-pin-<host>` object. There is
no silent bypass and no "proceed anyway" without that explicit,
audited action. CertificateVerify and Finished are always verified.

`web_fetch` (net_cmd.c) follows up to 3 redirects for HTTP and HTTPS;
the Browser app renders a bounded HTML subset (headings, paragraphs,
lists, links with click navigation, entities; script/style stripped,
no JavaScript), decodes chunked bodies, keeps back history, and shows
certificate errors with the fingerprint + Trust button. WASM apps get
`https_get` behind the NET capability (example: `https-demo`).

Honest limits: TLS 1.3 only (no 1.2), ChaCha suite only (servers must
offer it — most do), X25519 only, P-256 ECDSA only (no P-384), small
root store (many real chains will need pinning), no client certs, no
session resumption, one TLS connection at a time, HTML subset with no
CSS/JS/images, response caps (24 KiB browser / 8 KiB WASM). RNG seeds
from RDRAND when present plus rdtsc/timing; on QEMU TCG without
RDRAND the entropy is weaker and documented as such.

A real bug this phase exposed: the ring-3 IPC send cap (128 bytes)
silently dropped net-service responses carrying more than ~96 bytes
of TCP data — large HTTP responses arrived as 0 bytes. The cap now
applies to apps; the net-service principal may send internal messages
up to the IPC maximum.

## 14. Languages

- **Kernel: freestanding C17** (gcc, `-m32`, no libc, no libgcc helpers —
  the code avoids 64-bit division and floating point deliberately). C is
  the honest choice for bring-up: every toolchain targets it, and the
  trusted core is small enough to audit.
- **Apps: WASM** (shipped, §8) with capability imports as the only host
  interface — an app literally cannot name a resource it wasn't handed.
  Rust remains the plan for native service cells where memory safety pays.
- **Assembly** only where it must be: boot stages, interrupt/switch stubs.

## 15. Boot flow and disk layout

```
BIOS ─▶ stage1 (LBA0, 512B) ─▶ stage2 (LBA1..16: A20, e820, load kernel,
        VESA mode, protected mode) ─▶ kernel @0x100000 (relocated by stage 2) ─▶ subsystems up,
        boot self-diagnostics ─▶ scheduler: idle + monitor + intent console
Disk:   LBA 17..1168 kernel (≤576 KiB) · LBA 4096.. object store · 16 MiB total
```

## 16. Self-diagnostics and recovery

Every boot runs the diagnostic suite (heap pattern test, frame allocator,
paging bit, hash known-answer, object round-trip, capability consistency,
timer advance, ATA signature) and reports PASS/FAIL per check; `diag` from
the shell adds the scheduler cell test. CPU exceptions produce a panic
screen naming the fault, error code, EIP, faulting address (page faults),
and the responsible cell — and state what was *not* modified. `health`
scores the system from memory pressure, sync state, network, and cell
count. A watchdog cell and transactional object-store journaling (crash
recovery to last synced state) are the next reliability steps; today,
recovery is "reboot to the last `sync`", which the persistence test
verifies.


## 17. 1.0: UEFI, installer, signed updates, audit

**UEFI** (`boot/uefi.c`): a minimal x86-64 EFI application with the
kernel embedded. It reserves the kernel slot at 1 MiB, describes the
GOP framebuffer in the same `boot_info` contract BIOS stage2 fills,
converts the UEFI memory map to e820 entries (only ConventionalMemory
is usable, so firmware/loader pages are never handed out), calls
ExitBootServices with the map-key retry loop, then far-jumps into a
32-bit compatibility segment, disables paging/PAE/EFER.LME, and
enters the kernel exactly as stage2 does. `esp.img` is a
deterministic FAT16 ESP built by `tools/make_esp.py` (no mtools);
attach it as the second IDE disk with `noema.img` as primary data
disk (`make run-uefi`, verified under OVMF by `tools/test_uefi.py`).
The loader is unsigned: no Secure Boot verification is claimed.

**Installer** (`kernel/update.c`): `install confirm-erase-slave`
clones all 32768 sectors to the primary slave disk and verifies boot
signature + a model-store sector. Slave-vs-master makes overwriting
the running disk structurally impossible; the exact confirmation
token guards the destructive action. The clone includes the current
object store (documented, not hidden).

**Signed updates**: bundle disk at slave LBA 0 — magic, version,
kernel length, Ed25519 signature over header+kernel, kernel image.
SHA-512 + Ed25519 verification are implemented in `kernel/tls.c`
(RFC 8032 vector in `net tlsdiag`). The public key is embedded at
build time (`tools/gen_update_key.py`); the private key stays in
`build/` and never ships. Downgrades, oversized kernels, and bad
signatures are rejected and audited; the previous kernel is backed
up to LBA 1169..2047 before applying, read-back is verified, and
`update rollback` restores it. Update slot limit: 450 KiB kernel.
Nothing applies without the user typing the command.

**Audit**: `docs/AUDIT.md` records the v1.0 review scope, fuzz
campaigns (ASan/UBSan), and known residual risks honestly.


## 18. 1.1: hardware breadth

**Storage abstraction**: `ata_read/ata_write` dispatch to IDE PIO
when present, else **AHCI** (`kernel/storage.c`: PCI class 01/06/01,
ABAR MMIO, port command lists/FIS/PRDT DMA, IDENTIFY, READ/WRITE
DMA EXT, flush; drive 0/1 = first/second SATA disk so installer and
signed updates work unchanged on q35) or **virtio-blk** (legacy PCI
virtqueue, request header + data + status descriptors). Verified:
q35 SATA boot/persist/install/poweroff, installed SATA disk boots,
virtio-blk boot (`tools/test_hw.py`).

**USB HID** (`kernel/usb.c`): UHCI host controller (class 0C/03/00)
chosen over xHCI/EHCI for code size and QEMU default coverage;
frame list + control/interrupt QH/TD scheduling, enumeration
(reset, address, descriptors, boot protocol), HID keyboard/mouse
reports parsed with bounded, untrusted-input handling and merged
into the PS/2 input queues; polled at 50 Hz from the desktop task.
Verified by monitor sendkey typing into the shell and mouse_move
cursor tracking. Hubs, xHCI/EHCI, and hotplug re-enumeration are
not implemented.

**virtio-tablet** (`kernel/virtio_input.c`): modern virtio 1.0 PCI
capability transport, event virtqueue, absolute ABS_X/ABS_Y +
buttons range-checked before reaching the compositor. Verified via
QMP absolute input events landing at exact coordinates.

**ACPI** (`kernel/acpi.c`): RSDP scan (EBDA + 0xE0000), RSDT/FADT,
DSDT `_S5_` package parsing for SLP_TYP, PM1 control poweroff,
FADT reset register with 8042/triple-fault fallbacks, QEMU legacy
poweroff ports as last resort. `poweroff` exits QEMU cleanly on
BIOS q35 and UEFI; `hw` reports backend/ACPI/USB/tablet state.


## 19. 1.2: Third Mind (retrieval + fine-tune + measured plans)

**Grounded retrieval**: `ai ask` first runs deterministic semantic
search over objects in the kernel, injects the top two excerpts as
`Source [object:name]: ...` lines, and prints the source list before
generating. System/memory objects are excluded; retrieval is
audited; when nothing matches the shell prints `sources: none` so
the model never gets to invent a citation. `ai explain <object>`
grounds on exactly that object. The model still sees text only.

**Corpus + model**: `tools/gen_corpus.py` deterministically
expands the corpus (9.1 KB -> 16.7 KB) with curated Q&A, grounded
citation examples, and plan examples using only the real verb set.
The shipped `noema-mind` weights are unchanged in 1.2: a fine-tune
was interrupted by a VM restart that also lost the float weights,
and a from-scratch candidate on the expanded corpus reached
validation loss 5.48 at step 200 vs the shipped model's 4.09 on the
same split, so it was rejected rather than shipped worse. A larger
architecture also does not fit yet: the 1 MiB disk model store caps
a single model file at ~776 KiB alongside the fallback models.
Honest limit: generated prose is still weak/garbled; retrieval and
the deterministic plan compiler, not raw scale, are what make 1.2
answers grounded and plans reliable.

**Measured reliability**: `tools/eval_ai.py` boots the OS and
checks planted-object citation, honest no-source admission, explain
citation, and structured-plan validation rate over a fixed
intention set. Measured on the 1.2 build: retrieval citation,
no-source admission, and explain citation all pass; plans validate
6/6, all via the deterministic fallback compiler (model proposals
0/6, rejected safely). The fallback compiles common intentions
(open/find/health/list/summarize/delete/ping/read) into the same
structured steps and passes them through the identical validator,
labeled `fallback`, never disguised as model output. Validator
strictness is unchanged (unknown verb rejects everything, sensitive
steps held for approval).

## 20. 1.2: Aurora (theme, icon and whole-GUI overhaul)

**Theme engine** (`kernel/gui.c`): one `struct theme` (wallpaper
gradient, panel/panel2/sunken surfaces, edge, text/dim, accent/
accent2/on-accent, success/warn/danger, shadow) drives every draw
path through the `COL_*` aliases — windows, all nine native apps,
launcher, dock, top bar, taskbar, toasts, inputs, buttons and the
Browser page surface. Five themes ship: Aurora (dark cyan/violet,
default), Daylight (genuine light theme), Ember (warm dark), Forest
(emerald dark) and Graphite (high-contrast mono). Switching is
instant and total, via Settings → Appearance preview cards (mini
wallpaper/panel/accent swatches, selected ring + label) or
`desktop theme [list|<name>|next]`. The choice persists as
`theme=<name>` in the `desktop-settings` object; pre-1.2
`accent=`/`wallpaper=` values still load (accent 0–3 is an override
on the theme, `accent=4` means theme accent), unknown theme names
are ignored and every numeric value is clamped. No new capability:
theme switching is user Settings/shell only, parsing is bounded,
and the WASM GUI ABI/clipping are unchanged (WASM apps keep their
own colours; only the default surface follows the theme).

**Icons**: every app glyph is drawn in a 48×48 design space and
scaled by integer mapping — Terminal prompt+cursor, Files folder
with tab, Monitor pulse, Settings gear, Editor document with folded
corner, Calculator display+keys, AI orbit with electrons, Network
linked nodes, Browser globe with meridians, WASM cube — on a
gradient tile with top highlight and inner edge, correct at 20px
(title/taskbar), 44px (dock), 48px (desktop) and 52px (launcher).

**Polish**: per-theme aurora wallpaper (glow, orbit rings,
deterministic stars; grid/plain styles recolored by theme),
alpha-blended glass dock/top bar/taskbar/launcher/toasts, layered
soft window shadows, gradient title bars, accent focus ring plus
bold title (focus is never colour alone), dimmed unfocused windows,
drawn window-control symbols with hover states, floating dock with
hover lift/glow + tooltip + running pill, desktop label pills,
launcher glass card grid with search and hover/selected states,
gradient primary buttons, themed inputs/cards/calculator keys/
monitor bars, notification accent stripes, outlined cursor with
shadow. Hover-only feedback; no animation timers, dirty-redraw
model unchanged.

**Accessibility**: `desktop diag` computes WCAG contrast
(integer sRGB linearisation) for text/dim/on-accent in every theme
and fails below 4.5:1; status dots and focus carry text/weight
cues as well as colour. Diag also checks theme count + light
theme, applying each theme, persistence round-trip, settings
clamping/legacy keys, and per-app icon pixel-checksum distinctness
at 20px and 52px. QEMU suite covers `desktop theme`
list/next/set/unknown and a real mouse click on the Settings
Appearance Daylight card.

Honest limits: 8×16 bitmap font (headings are faux-bold/scaled),
no blur behind glass (alpha blend only), no window animation,
terminal/console boot screen keeps its own palette (the Terminal
window follows the theme), icon tiles stay saturated in all themes
by design for legibility.

## 20. Training ground: checkpoints + model store v2

**Checkpoints**: `tools/train_model.py` now saves resumable
checkpoints (weights, Adam state, step, RNG state, config) to
`models/checkpoints/<name>/latest.npz` in the workspace every N
steps, atomically via rename; `--resume` continues with identical
data order (verified: interrupted run resumed at the next step).
Final float weights also land in the checkpoint directory, never
`/tmp` - a VM restart can no longer lose a training run.

**Trainer speed**: lazy gradient allocation, 2D-flattened matmuls
for (batch,time,dim)@(dim,features), cached attention mask.
Step-1 loss is bit-identical before/after (6.688), so the math is
unchanged; throughput is roughly unchanged at batch 4 (~1.5 s/step
for d112/ctx192) because BLAS matmuls dominate - reported honestly
rather than claimed as a speedup. Larger batches use the machine
better (d144/ctx256/batch8 campaign below).

**Model store v2**: model region expanded to LBA 2048..8191
(3 MiB), object store relocated to LBA 8192. `objects_init`
detects the pre-v2 layout (objects at LBA 4096), loads it with
checksum verification, and migrates by syncing to the new
location. Verified by `tools/test_migration.py`: an object written
by the 1.1 image survives, and persists at LBA 8192 after the old
region is erased (7/7). Note: on an upgraded disk, models whose
registry LBA shifted (inserted manifests) need a reinstall to
refresh their bytes; the default model position is unchanged and
checksum validation fails safe.

**Campaign result (measured)**: `noema-mind2` (d144, ctx 256,
928,608 params) trained 480 steps batch 4->2 across two OOM kills,
resuming from workspace checkpoints both times with zero lost
progress; a third run with explicit `gc.collect()` at checkpoints
(autograd reference cycles were growing RSS) completed cleanly.
Validation loss: 5.77 @100, 5.40 @200, 5.44 @261, 5.10 @400 -
still well above the shipped `noema-mind` at 4.09 on the same
split, so the candidate was **not shipped**; its exported weights
are preserved at `models/checkpoints/noema-mind2/candidate-480.noem`
for future fine-tuning. Conclusion: at this corpus size (~66K
tokens) a larger model underfits the step budget; the path to a
better local model is more/better corpus and longer training on
this checkpoint infrastructure, or the open-model platform
(v1.4 "Open Mind"), not raw parameter count.

## 21. 1.4: Open Mind (open models, memory overhaul, pack store)

**Memory.** Cell VA window widened to 1 GiB (0x40000000-0x7fffffff,
PDEs 256-511) with page tables allocated on demand per PDE; PMM
manages up to 1 GiB RAM (32-bit identity map; RAM above 1 GiB is
not usable yet). A cell address space now has: private RO code,
eager RW arena, guard + stack, an optional **RO shared region**
(kernel-cache frames mapped read-only, not owned by the cell), and
a **demand region** (256 MiB reserved VA) whose pages materialize
zero-filled on first touch under a per-cell quota — quota or
protection faults kill only that cell. MMIO identity mappings are
refused into the user window PDEs.

**Pack store v2.** Disk layout v1.4: kernel LBA 17-1168 (576 KiB
cap), signed-update backup slot 1169-2320 (576 KiB — the old
450 KiB slot had ~7 KiB headroom under Aurora), core `.noem`
models 2321-8191, objects 8192+, pack directory at LBA 16384
(16 sectors, FNV-checksummed entries: name/task/licence/quant/
bytes/LBA/params/ctx/RAM/SHA-256/revision/state) with pack extents
from 16400 to end of disk. Core image stays 16 MiB (empty pack
store); AI image is 256 MiB with three packs. Installer clones
the whole boot disk, so AI images install to equal/larger targets.

**Model cells.** `user/llm_service.c` (Llama arch: RMSNorm, RoPE
rotate-half, GQA, SwiGLU, Q8_0/Q4_0 SSE2 matvec, byte-BPE GPT-2
pretokenizer, ChatML, bounded KV 256/512/1024 by RAM) and
`user/embed_service.c` (BERT WordPiece, mean-pool + L2, 384-dim)
run ring 3 as principal ai-agent (READ+EXEC+IPC; no write/net/
input). Weights are RO shared pages; KV/activations/tokenizer
tables live in the demand region. The cell verifies every tensor
CRC32 before serving; a corrupt pack exits and the kernel keeps
the previous service. IPC is the existing ai-service protocol
(PING/ASK/TOK/END/CANCEL/STATS/CTX) plus binary EMBV replies;
service principals may send internal IPC up to 1600 B, apps stay
capped at 128 B.

**Router + broker.** Deterministic router (task + RAM budget =
total - 96 MiB reserve + installed set + Apache/MIT licence
filter) picks packs; planned models never route; core
noema-mind/keyword retrieval is the fallback. The LLM is advisory:
plan proposals still go through the deterministic validator,
sensitive steps are held for approval, the deterministic plan
compiler fallback is unchanged, and every routing/pull/remove/
quota decision is audit-logged. `ai pull` requires an explicit
confirm token and installs only SHA-256-matching bytes (catalogue
hash or user-supplied), streaming over HTTP/TLS 1.3 to disk
sectors. Per-cell AI token quotas (`ai quota`) bound app/agent
generation. Embedding retrieval ranks objects by MiniLM cosine
with `[object:name]` citations; keyword retrieval remains the
labeled fallback. Provenance/licences/limits: `docs/MODELS.md`.
