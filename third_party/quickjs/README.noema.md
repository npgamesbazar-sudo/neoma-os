# QuickJS in Noema (v1.5 "Real Web" renderer cell)

Pinned upstream release: **QuickJS 2026-06-04** (Fabrice Bellard /
Charlie Gordon), MIT licence (see `LICENSE` in this directory).

- Source tarball: `quickjs-2026-06-04.tar.xz`
  (https://bellard.org/quickjs/quickjs-2026-06-04.tar.xz)
- Tarball SHA-256:
  `b376e839b322978313d929fd20663b11ba58b75df5a46c126dd19ea2fa70ad2a`
  (verified against the prep copy in `~/workspace/noema-browser-prep/quickjs/`
  before vendoring)

## What is vendored

Only the engine core, exactly these upstream files:

`quickjs.c`, `libunicode.c`, `libregexp.c`, `dtoa.c`, `cutils.c` and the
headers they include (`quickjs.h`, `quickjs-atom.h`, `quickjs-opcode.h`,
`cutils.h`, `list.h`, `libregexp.h`, `libregexp-opcode.h`,
`libunicode.h`, `libunicode-table.h`, `dtoa.h`).

Deliberately **excluded**: `qjs.c`, `qjsc.c`, `quickjs-libc.c` — the
`std`/`os` modules are ambient authority page JavaScript must never get.
No `require`/`process`/Node globals are registered by `user/renderer.c`.

## Local patches (keep this list complete when updating)

1. `quickjs.c`: `CONFIG_ATOMICS` is **not** defined (upstream defines it
   everywhere except Emscripten). The renderer is a single-threaded
   ring-3 cell with no pthread layer; `Atomics` must not be exposed to
   page JS (browser main-thread semantics forbid `Atomics.wait` anyway).
   `user/renderer.c` additionally deletes the `SharedArrayBuffer` global
   that `JS_AddIntrinsicTypedArrays` registers unconditionally.
   `CONFIG_STACK_CHECK` stays enabled.

Everything else is unmodified upstream. The freestanding libc/libm the
core links against lives in `user/shim/`; the cell entry point, DOM
bindings, event loop and IPC protocol live in `user/renderer.c`.
Build with `tools/build_renderer.sh`.

Known engine limits in this configuration: no JIT (interpreter only),
no `Intl` (absent upstream), ES module imports are rejected by the
module loader in `user/renderer.c` (v1.5 scope), no workers, no
WebAssembly JS API.
