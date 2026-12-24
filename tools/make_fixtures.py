#!/usr/bin/env python3
"""Generate hand-crafted WASM security fixtures that C cannot express:
- badcall.wasm:  call_indirect with a declared type that does not match
  the table entry's actual signature -> runtime signature trap.
- tableoob.wasm: call_indirect with index 99 into a 1-entry table ->
  runtime table bounds trap.
Both modules are structurally valid and type-check; only the runtime
checks can catch them, which is exactly what they test."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "sdk/apps/prebuilt")

def leb(n):
    out = []
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)

def section(sid, payload):
    return bytes([sid]) + leb(len(payload)) + payload

def vec(items):
    return leb(len(items)) + b"".join(items)

def name(s):
    b = s.encode()
    return leb(len(b)) + b

I32 = b"\x7f"
TYPE_VOID_I32 = b"\x60\x00\x01" + I32          # () -> i32
TYPE_I32_I32 = b"\x60\x01" + I32 + b"\x01" + I32  # (i32) -> i32

def module(types, func_type_idxs, table_min, exports, elem_funcs, bodies):
    m = b"\x00asm\x01\x00\x00\x00"
    m += section(1, vec(types))
    m += section(3, vec([leb(i) for i in func_type_idxs]))
    m += section(4, vec([b"\x70\x00" + leb(table_min)]))
    m += section(5, vec([b"\x00\x01"]))
    m += section(7, vec([name(n) + bytes([k]) + leb(i) for n, k, i in exports]))
    m += section(9, vec([b"\x00\x41\x00\x0b" + vec([leb(i) for i in elem_funcs])]))
    code = []
    for body in bodies:
        full = b"\x00" + body + b"\x0b"   # no locals, expr, end
        code.append(leb(len(full)) + full)
    m += section(10, vec(code))
    return m

# badcall: f: ()->i32 in table[0]; main calls it as (i32)->i32
badcall = module(
    types=[TYPE_VOID_I32, TYPE_I32_I32],
    func_type_idxs=[0, 0],               # f, main
    table_min=1,
    exports=[("memory", 2, 0), ("main", 0, 1)],
    elem_funcs=[0],
    bodies=[
        b"\x41\x07",                     # f: i32.const 7
        b"\x41\x05\x41\x00\x11\x01\x00", # main: const5 const0 call_indirect type1
    ],
)
# tableoob: main calls table[99] as ()->i32
tableoob = module(
    types=[TYPE_VOID_I32],
    func_type_idxs=[0],
    table_min=1,
    exports=[("memory", 2, 0), ("main", 0, 0)],
    elem_funcs=[0],
    bodies=[b"\x41\x63\x11\x00\x00"],    # const99 call_indirect type0
)

os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "badcall.wasm"), "wb").write(badcall)
open(os.path.join(OUT, "tableoob.wasm"), "wb").write(tableoob)
print(f"badcall.wasm {len(badcall)} bytes, tableoob.wasm {len(tableoob)} bytes")
