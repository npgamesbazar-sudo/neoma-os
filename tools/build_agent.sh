#!/bin/sh
# Build build/agent.ubin: Rust Obscura-class agent cell (v1.8).
# Freestanding i686 link: cargo staticlib (i686-unknown-linux-gnu,
# no_std crates, zero external crates) + C trampoline, linked with
# user/user.ld at USER_BASE, --gc-sections, nm -u must be empty.
# Spike-proven 2026-12-26: stable rustc has no i686-unknown-none
# artifacts, but the linux-gnu staticlib links freestanding with
# only memcpy/memset/memmove/memcmp/bcmp supplied by the trampoline.
# If cargo/target is unavailable (bare CI image without network),
# emit an empty blob: kernel refuses to spawn (AGENT_BYTES=0) and
# the C validator/planner path remains. Never fake a blob.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build
ROOT=$PWD
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    echo "agent: cargo missing, Rust agent cell disabled" >&2
    : > build/agent.ubin
    exit 0
fi
if ! rustc --print target-libdir --target i686-unknown-linux-gnu >/dev/null 2>&1 \
   || [ ! -d "$(rustc --print target-libdir --target i686-unknown-linux-gnu 2>/dev/null)" ]; then
    if command -v rustup >/dev/null 2>&1; then
        rustup target add i686-unknown-linux-gnu || {
            echo "agent: i686 target unavailable, cell disabled" >&2
            : > build/agent.ubin; exit 0; }
    else
        echo "agent: i686 target missing, cell disabled" >&2
        : > build/agent.ubin; exit 0
    fi
fi
(cd user/agent && CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2} \
    RUSTFLAGS="-C relocation-model=static -C panic=abort -C force-unwind-tables=no" \
    cargo build --release -p noema-agent-cell \
        --target i686-unknown-linux-gnu \
        --target-dir "$ROOT/build/agent-target" 2>&1 | tail -2)
gcc -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra -ffreestanding \
    -fno-pie -fno-pic -fno-stack-protector -fno-builtin \
    -fno-math-errno -msse -msse2 -mfpmath=sse -nostdinc \
    -Ikernel -Iuser -ffunction-sections -fdata-sections \
    -c user/agent_service.c -o build/agent_service.u.o
ld -m elf_i386 --gc-sections -T user/user.ld \
    build/agent_service.u.o \
    build/agent-target/i686-unknown-linux-gnu/release/libnoema_agent_cell.a \
    -o build/agent_service.u.elf
undef=$(nm -u build/agent_service.u.elf || true)
if [ -n "$undef" ]; then
    echo "agent: undefined symbols remain:" >&2
    echo "$undef" >&2
    exit 1
fi
objcopy -O binary build/agent_service.u.elf build/agent.ubin
size=$(stat -c%s build/agent.ubin)
if [ "$size" -gt 524288 ]; then
    echo "agent cell exceeds 512 KiB disk extent" >&2
    exit 1
fi
echo "agent cell: $size bytes (Rust, SSE2)"
