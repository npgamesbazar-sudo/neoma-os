#!/bin/sh
# Build build/renderer.ubin: QuickJS renderer cell for Noema v1.5.
#
#   tools/build_renderer.sh              cell binary (default)
#   tools/build_renderer.sh --host-test  host smoke build + scripted run
#   tools/build_renderer.sh --test-libm  libm accuracy vs host libm
#   tools/build_renderer.sh --all        all of the above
#
# Cell: freestanding i686, linked with user/user.ld at USER_BASE
# (0x40000000), objcopy -O binary. Fails if the blob exceeds 1 MiB
# (USER_CODE_MAX as raised by the parent integration) or if any
# undefined symbols remain. Kernel integration (Makefile target,
# browser service, spawn options) is the parent's; this script is the
# standalone build the Makefile target should invoke or mirror.
set -eu
cd "$(dirname "$0")/.."

CC=${CC:-gcc}
LD=${LD:-ld}
OBJCOPY=${OBJCOPY:-objcopy}
mkdir -p build

QJS_SRCS="third_party/quickjs/quickjs.c third_party/quickjs/libunicode.c \
third_party/quickjs/libregexp.c third_party/quickjs/dtoa.c \
third_party/quickjs/cutils.c"
RENDERER_SRCS="$QJS_SRCS user/shim/shim.c user/shim/libm.c user/renderer.c"
COMMON_DEFS="-DCONFIG_VERSION=\"2026-06-04\""
INCLUDES="-Iuser/shim -Ikernel -Iuser -isystem third_party/quickjs"

build_cell() {
    objdir=build/renderer-obj
    mkdir -p "$objdir"
    # -Os: QuickJS text is the size driver; -ffunction-sections +
    # --gc-sections drops unused engine dump/debug helpers.
    CFLAGS="-m32 -march=i686 -Os -std=gnu17 -Wall -Wextra \
-ffreestanding -fno-pie -fno-pic -fno-stack-protector -fno-builtin \
-fno-math-errno -msse -msse2 -mfpmath=sse -nostdinc \
-fno-asynchronous-unwind-tables -fno-unwind-tables \
-ffunction-sections -fdata-sections $INCLUDES $COMMON_DEFS"
    objs=""
    pids=""
    for src in $RENDERER_SRCS; do
        obj="$objdir/$(echo "$src" | tr '/' '_').o"
        echo "CC  $src"
        # Upstream QuickJS is not -Wextra-clean; our code is.
        case "$src" in
            third_party/*) extra="-w" ;;
            *) extra="" ;;
        esac
        # shellcheck disable=SC2086
        $CC $CFLAGS $extra -c "$src" -o "$obj" &
        pids="$pids $!"
        objs="$objs $obj"
    done
    fail=0
    for pid in $pids; do
        wait "$pid" || fail=1
    done
    [ "$fail" -eq 0 ] || { echo "ERROR: compilation failed" >&2; exit 1; }
    echo "LD  build/renderer.u.elf"
    # shellcheck disable=SC2086
    $LD -m elf_i386 -T user/user.ld --gc-sections $objs -o build/renderer.u.elf
    undef=$(nm -u build/renderer.u.elf || true)
    if [ -n "$undef" ]; then
        echo "ERROR: undefined symbols in renderer.u.elf:" >&2
        echo "$undef" >&2
        exit 1
    fi
    echo "nm -u: no undefined symbols"
    size build/renderer.u.elf
    $OBJCOPY -O binary build/renderer.u.elf build/renderer.ubin
    bytes=$(stat -c%s build/renderer.ubin)
    echo "renderer.ubin: $bytes bytes (limit 1048576)"
    if [ "$bytes" -gt 1048576 ]; then
        echo "ERROR: renderer.ubin exceeds 1 MiB USER_CODE_MAX" >&2
        exit 1
    fi
}

build_host() {
    echo "CC  build/renderer_host (host smoke variant)"
    # Same sources, -DRENDERER_HOST_TEST: syscalls map to fd 0/1 line
    # protocol, arena is a static 32 MiB array. -nostdinc + shim
    # headers keep the cell code path identical; host libc only
    # provides write/read/open/close/poll/clock_gettime/_exit.
    # shellcheck disable=SC2086
    $CC -O2 -std=gnu17 -w -fno-builtin -fno-math-errno \
        -fno-stack-protector -DRENDERER_HOST_TEST \
        -nostdinc -Iuser/shim -Iuser -isystem third_party/quickjs \
        $COMMON_DEFS $RENDERER_SRCS -o build/renderer_host
}

host_smoke() {
    build_host
    dir=build/renderer-smoke
    mkdir -p "$dir"
    cat > "$dir/dom.txt" <<'EOF'
body	body		
title-el	title	head	Old title
msg	p	note	hello
btn	button		Click me
name	input		x
EOF
    cat > "$dir/page.js" <<'EOF'
console.log("boot", document.title, location.href, location.origin);
console.log("cookie=" + document.cookie);
console.log("globals", typeof require, typeof process,
            typeof SharedArrayBuffer, typeof Atomics, typeof Intl,
            typeof Buffer, typeof chrome, typeof Noema);
var msg = document.getElementById("msg");
msg.textContent = "set by JS";
console.log("qs", document.querySelector(".note").id,
            document.querySelectorAll("p").length,
            document.querySelector("button").id);
document.title = "New Title";
var d = document.createElement("div");
d.textContent = "created node";
document.body.appendChild(d);
document.cookie = "extra=1; Path=/";
console.log("cookie2=" + document.cookie);
console.log("math", Math.sin(1).toFixed(12), (10n ** 20n).toString(),
            /(?<w>\p{L}+)/u.exec("héllo").groups.w);
class Counter { #n = 41; inc() { return ++this.#n; } }
console.log("class", new Counter().inc());
document.getElementById("btn").addEventListener("click", function (e) {
  console.log("clicked", e.type, e.target.id);
  msg.textContent = "clicked!";
});
document.getElementById("name").addEventListener("input", function (e) {
  console.log("input", e.target.value);
});
setTimeout(function () { console.log("timer fired"); }, 0);
fetch("/api/data").then(function (r) {
  console.log("fetch status", r.status, r.ok);
  return r.text();
}).then(function (t) {
  console.log("fetch body", t);
  msg.textContent = "fetch done";
}).catch(function (e) { console.log("fetch error", String(e)); });
fetch("https://other.example/x").catch(function (e) {
  console.log("fetch2 rejected", String(e));
});
console.log("script end");
EOF
    printf '%s\n' \
        'COOKIES session=abc; theme=dark' \
        'FETCHRESP 1 200\nhello-fetch' \
        'FETCHRESP 2 0\n' \
        'CLICK btn' \
        'INPUT name Alice' \
        'STOP' > "$dir/in1.txt"
    echo "RUN host smoke 1 (DOM/timers/fetch/click/input)"
    timeout 15 ./build/renderer_host "$dir/page.js" "$dir/dom.txt" \
        "https://example.test/page.html" < "$dir/in1.txt" > "$dir/out1.txt"
    cat "$dir/out1.txt"
    for expect in \
        'IPC> LOG boot Old title https://example.test/page.html https://example.test' \
        'IPC> LOG cookie=session=abc; theme=dark' \
        'IPC> LOG globals undefined undefined undefined undefined undefined undefined undefined undefined' \
        'IPC> OP setText msg set by JS' \
        'IPC> LOG qs msg 1 btn' \
        'IPC> OP setTitle New Title' \
        'IPC> OP append body div created node' \
        'IPC> OP cookie-set extra=1; Path=/' \
        'IPC> LOG cookie2=session=abc; theme=dark; extra=1' \
        'IPC> LOG class 42' \
        'IPC> FETCH 1 https://example.test/api/data' \
        'IPC> DONE' \
        'IPC> LOG timer fired' \
        'IPC> LOG fetch status 200 true' \
        'IPC> LOG fetch body hello-fetch' \
        'IPC> OP setText msg fetch done' \
        'IPC> LOG fetch2 rejected Error: fetch failed (network or permission)' \
        'IPC> LOG clicked click btn' \
        'IPC> OP setText msg clicked!' \
        'IPC> LOG input Alice' \
        ; do
        grep -qF "$expect" "$dir/out1.txt" || {
            echo "SMOKE FAIL: missing: $expect" >&2; exit 1; }
    done
    grep -qF 'IPC> LOG math 0.841470984808 100000000000000000000 héllo' \
        "$dir/out1.txt" || { echo "SMOKE FAIL: math/bigint/regexp line" >&2; exit 1; }

    cat > "$dir/err.js" <<'EOF'
document.getElementById("btn").addEventListener("click", function () {
  console.log("still alive after error");
});
throw new Error("boom");
EOF
    printf '%s\n' 'COOKIES ' 'CLICK btn' 'STOP' > "$dir/in2.txt"
    echo "RUN host smoke 2 (script error, cell stays alive)"
    timeout 15 ./build/renderer_host "$dir/err.js" "$dir/dom.txt" \
        < "$dir/in2.txt" > "$dir/out2.txt"
    cat "$dir/out2.txt"
    grep -qF 'IPC> ERROR uncaught: Error: boom' "$dir/out2.txt" || {
        echo "SMOKE FAIL: ERROR line" >&2; exit 1; }
    grep -qF 'IPC> DONE' "$dir/out2.txt" || {
        echo "SMOKE FAIL: DONE after error" >&2; exit 1; }
    grep -qF 'IPC> LOG still alive after error' "$dir/out2.txt" || {
        echo "SMOKE FAIL: click after error" >&2; exit 1; }

    cat > "$dir/loop.js" <<'EOF'
console.log("before loop");
while (true) {}
EOF
    printf '%s\n' 'COOKIES ' 'STOP' > "$dir/in3.txt"
    echo "RUN host smoke 3 (fuel interrupt on infinite loop, ~5s)"
    timeout 20 ./build/renderer_host "$dir/loop.js" "$dir/dom.txt" \
        < "$dir/in3.txt" > "$dir/out3.txt"
    cat "$dir/out3.txt"
    grep -q 'IPC> ERROR uncaught: InternalError: interrupted' "$dir/out3.txt" || {
        echo "SMOKE FAIL: fuel interrupt" >&2; exit 1; }
    grep -qF 'IPC> DONE' "$dir/out3.txt" || {
        echo "SMOKE FAIL: DONE after interrupt" >&2; exit 1; }
    echo "HOST SMOKE PASS"
}

test_libm() {
    dir=build/renderer-smoke
    mkdir -p "$dir"
    echo "CC  libm host accuracy test"
    $CC -O2 -std=gnu17 -fno-builtin -fno-math-errno -nostdinc \
        -Iuser/shim -c user/shim/libm.c -o "$dir/libm_host.o"
    nm "$dir/libm_host.o" | awk '$2=="T"{print $3" nx_"$3}' > "$dir/redefine.txt"
    $OBJCOPY --redefine-syms="$dir/redefine.txt" \
        "$dir/libm_host.o" "$dir/libm_nx.o"
    $CC -O2 -std=gnu17 user/shim/libm_host_test.c "$dir/libm_nx.o" \
        -o "$dir/libm_test" -lm
    "$dir/libm_test"
}

case "${1:-}" in
    "") build_cell ;;
    --host-test) host_smoke ;;
    --test-libm) test_libm ;;
    --all) build_cell; test_libm; host_smoke ;;
    *) echo "usage: $0 [--host-test|--test-libm|--all]" >&2; exit 2 ;;
esac
