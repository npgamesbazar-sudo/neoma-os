# Noema OS build. Requirements: gcc + binutils (32-bit freestanding target),
# make, python3. QEMU only for `make run` / `make test`.
CC      = gcc
LD      = ld
OBJCOPY = objcopy
# Kernel stack boundary 4B: no SSE in kernel, entry/interrupt stacks
# are ours; saves several KiB of alignment padding in the slot.
CFLAGS  = -m32 -march=i686 -Os -std=gnu17 -Wall -Wextra \
          -ffunction-sections -fdata-sections \
          -ffreestanding -fno-pie -fno-stack-protector -fno-builtin \
          -mno-sse -mno-mmx -nostdinc -Ikernel \
          -mpreferred-stack-boundary=2
LDFLAGS = -m elf_i386

KERNEL_SRCS = kernel/lib.c kernel/console.c kernel/arch.c kernel/sched.c \
              kernel/objects.c kernel/drivers.c kernel/intent.c \
              kernel/shell.c kernel/main.c kernel/syscall.c kernel/wasm_cmd.c \
              kernel/ai_cmd.c kernel/gui.c kernel/virtio_net.c kernel/net_cmd.c \
              kernel/tls.c kernel/update.c kernel/acpi.c kernel/model_store.c \
              kernel/browser.c kernel/voice_cmd.c kernel/robot_cmd.c \
              kernel/storage.c kernel/usb.c kernel/virtio_input.c
KERNEL_OBJS = build/entry.o build/user_blobs.o build/wasm_registry.o \
              build/wasm_blobs.o build/model_registry.o \
              $(KERNEL_SRCS:kernel/%.c=build/%.o)

# WASM SDK apps: compiled with clang when available, else prebuilt modules
WASM_APPS = hello sysinfo spinner memhog intruder rogue invalid greeter \
            input-demo calculator sysmonitor ipc-server ipc-client \
            dispatch bigmem ipcbad badcall tableoob ai-hello gui-hello \
            browser-demo tcp-server https-demo
WASM_BINS = $(WASM_APPS:%=build/apps/%.wasm)

# Ring-3 user programs: freestanding, linked at USER_BASE, embedded as blobs
USER_CFLAGS = -m32 -march=i686 -Os -std=gnu17 -Wall -Wextra \
              -ffreestanding -fno-pie -fno-stack-protector -fno-builtin \
              -mno-sse -mno-mmx -nostdinc -Ikernel -Iuser
USER_PROGS  = worker sandbox diagcell wasmrt ai_service net_service \
              llm_service embed_service
USER_BINS   = $(USER_PROGS:%=build/%.ubin)

# Disk image layout v1.4 (512-byte sectors):
#   LBA 0         stage 1 boot sector
#   LBA 1..16     stage 2 (8 KiB)
#   LBA 17..1168  kernel (<= 576 KiB, enforced below)
#   LBA 1169..2320 signed-update backup slot (576 KiB, = kernel cap)
#   LBA 2321..8191 core .noem model store
#   LBA 8192..    object-store persistence region (payload < LBA 8306)
#   LBA 8704..8831 robot cell (64 KiB cap, hash-verified; gap before agent)
#   LBA 9216..10239 v1.8 Rust agent cell (512 KiB, hash-verified)
#   LBA 10240..12287  v1.7 voice cell (1 MiB, hash-verified)
#   LBA 12288..14335  v1.5 QuickJS renderer cell (1 MiB, hash-verified)
#   LBA 14336..16383  v1.5 approved-download region (1 MiB)
#   LBA 16384..   pack store v2 (.noempack directory + extents; AI image)
#   core total    16 MiB; AI image is larger (make ai-image)
IMAGE_SECTORS = 32768
KERNEL_MAX    = 589824

all: noema.img

build:
	mkdir -p build

build/%.o: kernel/%.c kernel/kernel.h kernel/font.h kernel/ui_font.h kernel/icon_atlas.h kernel/syscall.h | build
	$(CC) $(CFLAGS) -c $< -o $@

# v1.5 browser core: -Os (kernel slot budget) + renderer blob hash.
# The QuickJS renderer cell (~0.6 MiB) lives at LBA 12288 on the disk
# image, hash-verified by the kernel before every spawn; it cannot
# fit the 576 KiB kernel slot.
build/renderer.ubin: tools/build_renderer.sh user/renderer.c $(wildcard user/shim/*) $(wildcard third_party/quickjs/*) | build
	@if [ -f tools/build_renderer.sh ]; then \
		sh tools/build_renderer.sh; \
	else \
		echo "renderer: build script missing, JS disabled"; \
		: > $@; \
	fi
	@test $$(stat -c%s $@) -le 1048576 || { echo "renderer exceeds 1 MiB disk region"; exit 1; }
	@echo "renderer cell: $$(stat -c%s $@) bytes"

build/renderer_hash.h: build/renderer.ubin tools/gen_renderer_hash.py | build
	python3 tools/gen_renderer_hash.py build/renderer.ubin $@

# v1.8 Rust agent cell (Obscura-class): disk extent LBA 9216,
# hash-verified, IPC-only. Empty blob when cargo unavailable.
build/agent.ubin: tools/build_agent.sh user/agent_service.c $(wildcard user/agent/crates/*/src/*.rs) $(wildcard user/agent/crates/*/Cargo.toml) user/agent/Cargo.toml | build
	sh tools/build_agent.sh
	@test $$(stat -c%s $@) -le 524288 || { echo "agent exceeds 512 KiB disk region"; exit 1; }

build/agent_hash.h: build/agent.ubin tools/gen_agent_hash.py | build
	python3 tools/gen_agent_hash.py build/agent.ubin $@


build/browser.o: kernel/browser.c kernel/browser.h kernel/kernel.h kernel/syscall.h kernel/tls.h build/renderer_hash.h build/agent_hash.h | build
	$(CC) -m32 -march=i686 -Os -std=gnu17 -Wall -Wextra -ffreestanding -fno-pie -fno-stack-protector -fno-builtin -ffunction-sections -fdata-sections -mno-sse -mno-mmx -nostdinc -Ikernel -mpreferred-stack-boundary=2 -Ibuild -c $< -o $@

# Kernel/user/WASM code compiles -Os by default (CFLAGS/USER_CFLAGS
# above) so the kernel keeps real headroom under the 576 KiB
# signed-update slot across toolchain versions: at -O2 it was
# 584,104 B locally (5,720 B margin) and CI's older clang/gcc built
# it over budget. Hot paths stay -O2: GUI/compositor, TLS crypto,
# lib (memcpy/snprintf), the WASM interpreter cell below, and the
# SSE AI/LLM/embed cells (their own rules).
# v1.7: gui.c drops to -Os (text stack + AI tabs + voice_cmd pushed
# kernel to 581,040 B / 8,784 headroom at -O2; -Os saves ~13.8 KiB.
# Compositor perf tradeoff accepted for slot safety across toolchains.)
build/gui.o: build/%.o: kernel/%.c kernel/kernel.h kernel/font.h kernel/ui_font.h kernel/icon_atlas.h kernel/syscall.h kernel/tls.h | build
	$(CC) -m32 -march=i686 -Os -std=gnu17 -Wall -Wextra -ffreestanding -fno-pie -fno-stack-protector -fno-builtin -ffunction-sections -fdata-sections -mno-sse -mno-mmx -nostdinc -Ikernel -mpreferred-stack-boundary=2 -c $< -o $@
build/tls.o: build/%.o: kernel/%.c kernel/kernel.h kernel/font.h kernel/ui_font.h kernel/icon_atlas.h kernel/syscall.h kernel/tls.h | build
	$(CC) -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra -ffreestanding -fno-pie -fno-stack-protector -fno-builtin -ffunction-sections -fdata-sections -mno-sse -mno-mmx -nostdinc -Ikernel -mpreferred-stack-boundary=2 -c $< -o $@
# v1.8.3 slot trim: lib.c -Os; tls crypto stays -O2.
build/lib.o: build/%.o: kernel/%.c kernel/kernel.h kernel/font.h kernel/ui_font.h kernel/icon_atlas.h kernel/syscall.h kernel/tls.h | build
	$(CC) -m32 -march=i686 -Os -std=gnu17 -Wall -Wextra -ffreestanding -fno-pie -fno-stack-protector -fno-builtin -ffunction-sections -fdata-sections -mno-sse -mno-mmx -nostdinc -Ikernel -mpreferred-stack-boundary=2 -c $< -o $@

build/entry.o: kernel/entry.S | build
	$(CC) -m32 -c $< -o $@

# Float/SSE user cells: ai_service here, llm/embed below, voice_service
# further down, and the QuickJS renderer (tools/build_renderer.sh).
# Kernel and other cells are -mno-sse. Per-cell x87/SSE state is saved
# and restored eagerly with FXSAVE/FXRSTOR in sched_switch (sched.c);
# new cells start from a clean template, never a predecessor's XMM.
build/ai_service.ubin: user/ai_service.c user/libnoema.h kernel/syscall.h user/user.ld | build
	$(CC) -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra -ffreestanding \
	      -fno-pie -fno-stack-protector -fno-builtin -fno-math-errno \
	      -msse -msse2 -mfpmath=sse -nostdinc -Ikernel -Iuser \
	      -c $< -o build/ai_service.u.o
	$(LD) $(LDFLAGS) -T user/user.ld build/ai_service.u.o -o build/ai_service.u.elf
	$(OBJCOPY) -O binary build/ai_service.u.elf $@
	@test $$(stat -c%s $@) -le 65536 || { echo "ai_service exceeds 64 KiB code pages"; exit 1; }
	@echo "user cell ai_service: $$(stat -c%s $@) bytes (SSE)"

# Pack service cells (v1.4): SSE float like ai_service, code up to
# 256 KiB (USER_CODE_MAX), weights are RO shared pages not in the blob.
build/llm_service.ubin build/embed_service.ubin: build/%.ubin: user/%.c user/packrt.h user/libnoema.h kernel/syscall.h user/user.ld | build
	$(CC) -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra -ffreestanding \
	      -fno-pie -fno-stack-protector -fno-builtin -fno-math-errno \
	      -msse -msse2 -mfpmath=sse -nostdinc -Ikernel -Iuser \
	      -c $< -o build/$*.u.o
	$(LD) $(LDFLAGS) -T user/user.ld build/$*.u.o -o build/$*.u.elf
	$(OBJCOPY) -O binary build/$*.u.elf $@
	@test $$(stat -c%s $@) -le 262144 || { echo "user program $* exceeds 256 KiB code pages"; exit 1; }
	@echo "user cell $*: $$(stat -c%s $@) bytes (SSE pack service)"

# Voice cell (v1.7 ASR/formant + v1.8.1 Kitten native TTS):
# SSE float, blob on disk extent LBA 10240 hash-verified (kernel
# slot full). Kitten modules (user/kitten/) compile freestanding
# with their own shim headers; no malloc/OpenMP, arena state.
KITTEN_SRCS = user/kitten/kitten.c user/kitten/albert.c \
              user/kitten/textenc.c user/kitten/predictor.c \
              user/kitten/f0n.c user/kitten/decoder.c \
              user/kitten/generator.c user/kitten/gen_int8.c \
              user/kitten/g2p_port.c
KITTEN_OBJS = $(KITTEN_SRCS:user/kitten/%.c=build/kitten_%.u.o)
KOKORO_OBJS = build/kokoro_kokoro.u.o
build/kokoro_%.u.o: user/kokoro/%.c user/kokoro/kokoro.h user/kokoro/kokoro_weights.h | build
	$(CC) -m32 -march=pentium4 -O2 -ffast-math -std=gnu17 -Wall -Wextra -ffreestanding \
	      -fno-pie -fno-stack-protector -fno-builtin -fno-math-errno \
	      -msse -msse2 -mfpmath=sse -nostdinc \
	      -Iuser/kitten/shim -Iuser/kitten -Iuser/kokoro -c $< -o $@
build/kitten_%.u.o: user/kitten/%.c user/kitten/kitten.h | build
	$(CC) -m32 -march=pentium4 -O2 -ffast-math -std=gnu17 -Wall -Wextra -ffreestanding \
	      -fno-pie -fno-stack-protector -fno-builtin -fno-math-errno \
	      -msse -msse2 -mfpmath=sse -nostdinc \
	      -Iuser/kitten/shim -Iuser/kitten -c $< -o $@
build/voice_service.ubin: user/voice_service.c user/whisper.h user/tts.h user/g2p.h user/packrt.h user/libnoema.h user/kitten/kitten.h user/kokoro/kokoro.h kernel/syscall.h user/user.ld $(KITTEN_OBJS) $(KOKORO_OBJS) | build
	$(CC) -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra -ffreestanding \
	      -fno-pie -fno-stack-protector -fno-builtin -fno-math-errno \
	      -msse -msse2 -mfpmath=sse -nostdinc -Ikernel -Iuser \
	      -c $< -o build/voice_service.u.o
	$(LD) $(LDFLAGS) -T user/user.ld build/voice_service.u.o $(KITTEN_OBJS) $(KOKORO_OBJS) -o build/voice_service.u.elf
	$(OBJCOPY) -O binary build/voice_service.u.elf $@
	@test $$(stat -c%s $@) -le 262144 || { echo "voice_service exceeds 256 KiB code pages"; exit 1; }
	@echo "user cell voice_service: $$(stat -c%s $@) bytes (SSE voice+kitten+kokoro)"

build/voice_hash.h: build/voice_service.ubin tools/gen_voice_hash.py | build
	python3 tools/gen_voice_hash.py build/voice_service.ubin $@

build/voice_cmd.o: kernel/voice_cmd.c kernel/kernel.h kernel/syscall.h kernel/tls.h build/voice_hash.h | build
	$(CC) $(CFLAGS) -Ibuild -c $< -o $@

# Robot cell: disk extent LBA 8704 hash-verified (kernel slot budget;
# embedded blob would cost ~3.4 KiB of ~13 KiB headroom).
build/robot_service.ubin: user/robot_service.c user/libnoema.h kernel/syscall.h user/user.ld | build
	$(CC) $(USER_CFLAGS) -c $< -o build/robot_service.u.o
	$(LD) $(LDFLAGS) -T user/user.ld build/robot_service.u.o -o build/robot_service.u.elf
	$(OBJCOPY) -O binary build/robot_service.u.elf $@
	@test $$(stat -c%s $@) -le 65536 || { echo "robot_service exceeds 64 KiB extent"; exit 1; }
	@echo "user cell robot_service: $$(stat -c%s $@) bytes (disk extent)"

build/robot_hash.h: build/robot_service.ubin tools/gen_robot_hash.py | build
	python3 tools/gen_robot_hash.py build/robot_service.ubin $@

build/robot_cmd.o: kernel/robot_cmd.c kernel/kernel.h kernel/syscall.h kernel/tls.h build/robot_hash.h | build
	$(CC) $(CFLAGS) -Ibuild -c $< -o $@

build/wasmrt.ubin: user/wasmrt.c user/libnoema.h kernel/syscall.h user/user.ld | build
	$(CC) -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra -ffreestanding -fno-pie -fno-stack-protector -fno-builtin -mno-sse -mno-mmx -nostdinc -Ikernel -Iuser -c $< -o build/wasmrt.u.o
	$(LD) $(LDFLAGS) -T user/user.ld build/wasmrt.u.o -o build/wasmrt.u.elf
	$(OBJCOPY) -O binary build/wasmrt.u.elf $@
	@test $$(stat -c%s $@) -le 65536 || { echo "user program wasmrt exceeds 64 KiB code pages"; exit 1; }
	@echo "user cell wasmrt: $$(stat -c%s $@) bytes (interpreter, -O2)"

build/%.ubin: user/%.c user/libnoema.h kernel/syscall.h user/user.ld | build
	$(CC) $(USER_CFLAGS) -c $< -o build/$*.u.o
	$(LD) $(LDFLAGS) -T user/user.ld build/$*.u.o -o build/$*.u.elf
	$(OBJCOPY) -O binary build/$*.u.elf $@
	@test $$(stat -c%s $@) -le 65536 || { echo "user program $* exceeds 64 KiB code pages"; exit 1; }
	@echo "user cell $*: $$(stat -c%s $@) bytes"

build/user_blobs.o: kernel/user_blobs.S $(USER_BINS) | build
	$(CC) -m32 -c $< -o $@

build/apps:
	mkdir -p build/apps

build/apps/%.wasm: sdk/apps/%.c sdk/noema.h | build/apps
	@if command -v clang >/dev/null && command -v wasm-ld >/dev/null; then \
		clang --target=wasm32 -Os -nostdlib -fno-builtin -Isdk \
			-Wl,--no-entry -Wl,-z,stack-size=4096 \
			-Wl,--initial-memory=65536 -Wl,--strip-all -o $@ $<; \
		echo "wasm app $*: $$(stat -c%s $@) bytes (clang)"; \
	else \
		cp sdk/apps/prebuilt/$*.wasm $@; \
		echo "wasm app $*: prebuilt (no clang/wasm-ld found)"; \
	fi

# hand-crafted / corrupt fixtures have no C source: always prebuilt
build/apps/invalid.wasm build/apps/badcall.wasm build/apps/tableoob.wasm: \
        build/apps/%.wasm: sdk/apps/prebuilt/%.wasm | build/apps
	cp $< $@

build/wasm_registry.c: tools/gen_wasm_registry.py sdk/apps/*.manifest | build
	python3 tools/gen_wasm_registry.py

build/wasm_registry.o: build/wasm_registry.c kernel/kernel.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/wasm_blobs.o: build/wasm_registry.c $(WASM_BINS) | build
	$(CC) -m32 -c build/wasm_blobs.S -o $@

build/model_registry.c: tools/gen_model_registry.py models/*.manifest models/*.noem | build
	python3 tools/gen_model_registry.py

build/model_registry.o: build/model_registry.c kernel/kernel.h | build
	$(CC) $(CFLAGS) -c $< -o $@


build/stage1.bin: boot/stage1.S | build
	$(CC) -m32 -c $< -o build/stage1.o
	$(LD) $(LDFLAGS) -Ttext 0x7C00 --oformat binary build/stage1.o -o $@

build/stage2.bin: boot/stage2.S | build
	$(CC) -m32 -c $< -o build/stage2.o
	$(LD) $(LDFLAGS) -Ttext 0x8000 --oformat binary build/stage2.o -o $@
	@test $$(stat -c%s $@) -le 8192 || { echo "stage2 exceeds 8 KiB"; exit 1; }

build/kernel.elf: $(KERNEL_OBJS) kernel/kernel.ld
	$(LD) $(LDFLAGS) --gc-sections -T kernel/kernel.ld $(KERNEL_OBJS) -o $@

build/kernel.bin: build/kernel.elf
	$(OBJCOPY) -O binary $< $@
	@echo "kernel: $$(stat -c%s $@) bytes (budget $(KERNEL_MAX), headroom $$(( $(KERNEL_MAX) - $$(stat -c%s $@) )))"
	@test $$(stat -c%s $@) -le $(KERNEL_MAX) || { echo "kernel exceeds 576 KiB budget"; exit 1; }

build/update_pubkey.h: tools/gen_update_key.py | build
	python3 tools/gen_update_key.py build/update_key.pem $@

build/update.o: kernel/update.c kernel/kernel.h kernel/tls.h build/update_pubkey.h | build
	$(CC) $(CFLAGS) -Ibuild -c $< -o $@

noema.img: build/stage1.bin build/stage2.bin build/kernel.bin build/model_registry.c build/renderer.ubin build/voice_service.ubin build/agent.ubin build/robot_service.ubin models/*.noem
	dd if=/dev/zero of=$@ bs=512 count=$(IMAGE_SECTORS) status=none
	dd if=build/stage1.bin of=$@ bs=512 seek=0 conv=notrunc status=none
	dd if=build/stage2.bin of=$@ bs=512 seek=1 conv=notrunc status=none
	dd if=build/kernel.bin of=$@ bs=512 seek=17 conv=notrunc status=none
	@if [ -s build/agent.ubin ]; then \
		dd if=build/agent.ubin of=$@ bs=512 seek=9216 conv=notrunc status=none; \
		echo "agent cell written at LBA 9216"; \
	fi
	dd if=build/robot_service.ubin of=$@ bs=512 seek=8704 conv=notrunc status=none
	@echo "robot cell written at LBA 8704"
	dd if=build/voice_service.ubin of=$@ bs=512 seek=10240 conv=notrunc status=none
	@echo "voice cell written at LBA 10240"
	@if [ -s build/renderer.ubin ]; then \
		dd if=build/renderer.ubin of=$@ bs=512 seek=12288 conv=notrunc status=none; \
		echo "renderer cell written at LBA 12288"; \
	fi
	sh build/models.dd.sh
	@echo "built $@ (16 MiB bootable disk image)"

run: noema.img
	qemu-system-x86_64 -drive file=noema.img,format=raw,if=ide,index=0 \
		-boot c -m 256 -device e1000,netdev=net0 \
		-netdev user,id=net0 \
		-device virtio-net-pci,netdev=net1 \
		-netdev user,id=net1,hostfwd=tcp::18080-:8080 -serial stdio

run-headless: noema.img
	qemu-system-x86_64 -drive file=noema.img,format=raw,if=ide,index=0 \
		-boot c -m 256 -device e1000,netdev=net0 \
		-netdev user,id=net0 \
		-device virtio-net-pci,netdev=net1 \
		-netdev user,id=net1,hostfwd=tcp::18080-:8080 \
		-display none -serial stdio

# UEFI: BOOTX64.EFI embeds the kernel; esp.img is a FAT16 ESP.
# Boot with esp.img as second IDE disk + noema.img as primary (data).
build/BOOTX64.EFI: boot/uefi.c boot/kernel_blob.S build/kernel.bin | build
	clang --target=x86_64-unknown-windows -ffreestanding \
		-fno-stack-protector -mno-red-zone -O2 -Wall -Wextra \
		-c boot/uefi.c -o build/uefi.o
	clang --target=x86_64-unknown-windows -c boot/kernel_blob.S -o build/kernel_blob.o
	ld.lld -flavor link /subsystem:efi_application /entry:efi_main \
		/out:$@ build/uefi.o build/kernel_blob.o
	@echo "UEFI loader: $@"

esp.img: build/BOOTX64.EFI tools/make_esp.py
	python3 tools/make_esp.py build/BOOTX64.EFI $@

run-uefi: noema.img esp.img
	cp /usr/share/OVMF/OVMF_VARS_4M.fd build/ovmf_vars.fd
	qemu-system-x86_64 -m 256 \
		-drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
		-drive if=pflash,format=raw,file=build/ovmf_vars.fd \
		-drive file=noema.img,format=raw,if=ide,index=0 \
		-drive file=esp.img,format=raw,if=ide,index=1 \
		-device e1000,netdev=net0 -netdev user,id=net0 \
		-device virtio-net-pci,netdev=net1 \
		-netdev user,id=net1,hostfwd=tcp::18080-:8080 -serial stdio

# AI image: core + pack store v2, v1.7 full image bundling all nine
# packs (135M Q8/Q4, MiniLM, 360M, Coder, Qwen3, bge, whisper, g2p;
# hash-verified by tools/make_ai_image.py; packs live outside git).
# Router RAM budgets govern loading: 256 MiB -> 135M-Q4 + bge,
# 512 MiB -> 360M chat / Coder code + bge, 768 MiB -> Qwen3 chat.
ai-image: noema.img
	python3 tools/make_ai_image.py noema.img noema-ai.img

run-ai: ai-image
	qemu-system-x86_64 -drive file=noema-ai.img,format=raw,if=ide,index=0 \
		-boot c -m 512 -device e1000,netdev=net0 \
		-netdev user,id=net0 \
		-device virtio-net-pci,netdev=net1 \
		-netdev user,id=net1,hostfwd=tcp::18080-:8080 -serial stdio

# 768 MiB profile: router picks Qwen3-0.6B chat + bge embed.
run-ai-768: ai-image
	qemu-system-x86_64 -drive file=noema-ai.img,format=raw,if=ide,index=0 \
		-boot c -m 768 -device e1000,netdev=net0 \
		-netdev user,id=net0 \
		-device virtio-net-pci,netdev=net1 \
		-netdev user,id=net1,hostfwd=tcp::18080-:8080 -serial stdio

# 256 MiB profile: router picks the 135M imatrix Q4 pack + bge.
run-ai-256: ai-image
	qemu-system-x86_64 -drive file=noema-ai.img,format=raw,if=ide,index=0 \
		-boot c -m 256 -device e1000,netdev=net0 \
		-netdev user,id=net0 \
		-device virtio-net-pci,netdev=net1 \
		-netdev user,id=net1,hostfwd=tcp::18080-:8080 -serial stdio

test-ai: ai-image
	python3 -u tools/test_ai.py

test-browser: noema.img
	python3 -u tools/test_browser.py

test-voice: noema.img
	python3 -u tools/test_voice.py

test: noema.img
	python3 tools/test_qemu.py

test-robot: noema.img
	python3 -u tools/test_robot.py

test-uefi: noema.img esp.img
	python3 tools/test_uefi.py

test-release: noema.img esp.img
	python3 tools/test_release.py

test-hw: noema.img esp.img
	python3 tools/test_hw.py

# ai-services: permission-gated multimodal service layer (merged from the
# former Nexus Phase 19 ecosystem). Host-side Rust crate, zero external
# dependencies, tests pass with no model weights present. Not part of the
# kernel image; contracts map onto ring-3 cells + capability gates.
CARGO ?= $(shell command -v cargo 2>/dev/null || echo $$HOME/.cargo/bin/cargo)

test-ai-services:
	cd ai-services && $(CARGO) test --offline

audit-ai-services:
	cd ai-services && $(CARGO) run --release --offline --example security_demo

clean:
	rm -rf build noema.img esp.img noema-ai.img

.PHONY: test-robot all run run-headless run-uefi run-ai run-ai-256 run-ai-768 ai-image test test-ai test-browser test-voice test-uefi test-release test-hw test-ai-services audit-ai-services clean
