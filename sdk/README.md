# Noema WASM SDK

Build applications for Noema OS as WebAssembly modules. Apps run in their
own ring-3 cell with their own page directory; the interpreter runs inside
that cell too, so even a hostile module can only kill itself.

## Quick start

An app is one C file plus a manifest:

```c
#include "noema.h"

NOEMA_MAIN {
    noema_print_str("hello from a WASM app\n");
    return 0;
}
```

```
# hello.manifest
name=hello
version=1.0
description=Hello World
capabilities=
memory_kb=64
fuel=2000000
source=hello.c
```

Build with clang + wasm-ld:

```sh
clang --target=wasm32 -O2 -nostdlib -fno-builtin -I sdk \
  -Wl,--no-entry -Wl,-z,stack-size=4096 \
  -Wl,--initial-memory=65536 -Wl,--strip-all \
  -o hello.wasm hello.c
```

In the OS tree, dropping `hello.c` + `hello.manifest` into `sdk/apps/` and
running `make` registers the app automatically (the registry is generated
from manifests). Prebuilt modules in `sdk/apps/prebuilt/` are used when
clang/wasm-ld are unavailable.

Run it from the intent console:

```
wasm list
wasm info hello
wasm load hello     # validate only, in a ring-3 cell
wasm run hello      # foreground
wasm start spinner  # background, returns a pid
wasm stop 4
wasm memory         # per-app limits + running-cell accounting
wasm tables dispatch
wasm ipc            # queue status
wasm diag           # runtime + isolation diagnostics
```

## Host ABI (module "noema")

Only these imports exist. Anything else is rejected at load time as an
unauthorized import, before any instruction executes.

| Import | Signature | Capability | Notes |
|---|---|---|---|
| `print` | `(ptr, len) -> i32` | — | console output |
| `ticks` | `() -> i32` | — | 100 Hz since boot |
| `getpid` | `() -> i32` | — | app cell id |
| `sleep` | `(ticks) -> i32` | — | sleep the cell |
| `yield` | `() -> i32` | — | cooperative yield |
| `obj_read` | `(name, name_len, buf, buf_len) -> i32` | READ | object store read |
| `obj_create` | `(name, name_len, content, content_len) -> i32` | WRITE | object store create |
| `net_ping` | `() -> i32` | NET | ARP+ICMP gateway probe |
| `fuel_remaining` | `() -> i32` | — | instruction budget left |
| `proc_exit` | `(code) -> ()` | — | exit immediately |
| `input` | `(ptr, len, timeout_ticks) -> i32` | INPUT | line-buffered keyboard input, kernel-echoed; 0 = timeout |
| `ipc_send` | `(dst_pid, ptr, len) -> i32` | IPC | queue a message (≤128 B) |
| `ipc_recv` | `(ptr, len, timeout_ticks) -> i32` | IPC | receive; 0 = timeout (0 timeout polls) |
| `ipc_sender` | `() -> i32` | IPC | pid of last received message |
| `ipc_find` | `(name, name_len) -> i32` | IPC | resolve app name to cell pid |
| `ai_ask` | `(prompt, prompt_len, max_tokens) -> i32` | AI | request id; prompt ≤256 chars, one in flight per app |
| `ai_recv` | `(buf, buf_len, timeout_ticks) -> i32` | AI | streamed chunk; 0 timeout, -1 complete, -2 service gone |
| `gui_create` | `(title, title_len, w, h) -> i32` | GUI | kernel-owned window id; max 2 per app, 160-760 x 120-600 |
| `gui_clear` | `(win, color) -> i32` | GUI | clear window, resets draw commands |
| `gui_rect` | `(win, x, y, w, h, color) -> i32` | GUI | clipped rectangle, 0xRRGGBB |
| `gui_text` | `(win, x, y, text, len, color) -> i32` | GUI | 8x16 bitmap text, clipped |
| `gui_image` | `(win, x, y, w, h, pixels, len) -> i32` | GUI | RGB332 image, max 64x64 |
| `gui_poll` | `(win, timeout, event, 4) -> i32` | GUI | event type; fills {type,x,y,button/key} |
| `gui_close` | `(win) -> i32` | GUI | close own window |
| `sock_create` | `(proto) -> i32` | NET | 1=TCP 2=UDP; max 4 sockets per app |
| `sock_connect` | `(sock, ip, port) -> i32` | NET | TCP connect; ip host-order |
| `sock_send` | `(sock, buf, len) -> i32` | NET | TCP/UDP send, len <= 1024 |
| `sock_recv` | `(sock, buf, len, timeout) -> i32` | NET | bytes, 0 timeout, -1 EOF |
| `sock_close` | `(sock) -> i32` | NET | close; TCP FIN handshake in service |
| `sock_bind` | `(sock, port) -> i32` | NET | bind local port |
| `sock_listen` | `(sock) -> i32` | NET | TCP listen |
| `sock_accept` | `(sock, timeout) -> i32` | NET | new socket handle |
| `sock_sendto` | `(sock, ip, port, buf, len) -> i32` | NET | UDP datagram |
| `sock_recvfrom` | `(sock, buf, len, timeout) -> i32` | NET | UDP datagram |
| `sock_from_ip` / `sock_from_port` | `() -> i32` | NET | sender of last recvfrom |
| `dns_resolve` | `(name, len) -> i32` | NET | IPv4 host-order or negative |

There is deliberately no filesystem-path, socket, or process-spawn import
yet: the ABI only exposes interfaces the OS actually implements.
IPC error codes: `-2` dead/unknown endpoint, `-6` queue full (depth 8),
`-7` message too large, `-3` capability denied.

Negative returns: `-1` fault/bad pointer, `-2` not found, `-3` capability
denied. Declaring a capability in the manifest documents intent; it does
not grant it. Grants are the user's: `grant app write 60` in the console,
revocable and expirable, with denials in the audit journal.

## Limits (manifest-enforced)

- **Fuel**: every executed instruction costs 1. Exhaustion traps the app
  (`wasm run spinner 100000` demonstrates). Default 2,000,000.
- **Linear memory**: capped at `memory_kb` (4–256 KiB, up to four WASM
  pages). `memory.grow` works within the cap and returns -1 past it;
  accesses outside current size trap. `wasm memory` shows accounting.
- **Module size**: ≤ 16 KiB.
- **Call depth** ≤ 32, value stack and locals pools bounded; overflow traps.

## Language subset (runtime v1)

Core integer MVP: i32/i64 arithmetic, comparisons, structured control flow
(block/loop/if/br/br_table), calls and `call_indirect` through a funcref
table (function pointers work; bounds and signature checked at runtime),
locals/globals, one linear memory, data/elem segments, `memory.size/grow`,
bulk memory/table ops, i64 load/store family, sign-extension and
wrap/extend conversions. Rejected at validation: floats, SIMD, threads,
multiple memories/tables, passive segments with `table.init`, tail calls,
multi-value block types.

Validation includes operand-stack type checking for the supported subset
(spec-style, with unreachable-code polymorphism), plus sections, encodings,
indices, duplicate exports, and import authorization. Full spec
compatibility is not claimed. Safety does not rely on the validator: the
interpreter bounds-checks every memory/table access, index, branch, and
stack operation at runtime, and fuel bounds execution. The runtime was
fuzzed with mutated modules on the host (600 cases, zero crashes) — build
the host harness with:

```sh
gcc -O2 -DWASMRT_HOST_TEST -Iuser -Ikernel user/wasmrt.c -o /tmp/wasmrt
/tmp/wasmrt sdk/apps/prebuilt/hello.wasm
```

## Example apps (`sdk/apps/`)

- `hello` — print + recursive fib.
- `sysinfo` / `sysmonitor` — pid, time, object read, sleep, fuel, pages.
- `greeter` — interactive Hello World (INPUT). `input-demo` — echo lines.
- `calculator` — expressions via function-pointer table (INPUT).
- `dispatch` — call_indirect through a table. `bigmem` — grow to 256 KiB.
- `ipc-server` + `ipc-client` — ping/pong/quit over kernel IPC (IPC).
- `spinner` — infinite loop; fuel exhaustion and `wasm stop` demo.
- `memhog` — grow past the cap denied, out-of-bounds store traps.
- `intruder` — legal imports, missing capabilities: denied, audited.
- `rogue` — imports a non-existent host function: rejected at load.
- `invalid` — corrupt bytes: rejected by the validator.
- `badcall` / `tableoob` — hand-crafted fixtures (`tools/make_fixtures.py`):
  indirect-call signature mismatch and table bounds traps.
- `ipcbad` — IPC error contract: oversized, dead endpoint, queue full.
- `ai-hello` — asks the local AI service, streams the reply (AI capability).
- `gui-hello` — real desktop window: draw commands, RGB332 image,
  mouse/key events (GUI capability; `grant app gui 60` first).
- `browser-demo` — DNS resolve + TCP HTTP fetch (NET capability;
  `grant app network 60` first).
- `https-demo` — HTTPS GET over TLS 1.3 via `noema_https_get`
  (NET capability; certificate validated against the built-in root
  store or an explicit user pin, -4 when untrusted).
- `tcp-server` — listen/accept/echo on port 8080 (NET capability;
  QEMU hostfwd maps host 18080 in `make run`).
