# Noema OS build. Requirements: gcc + binutils (32-bit freestanding target),
# make, python3. QEMU only for `make run` / `make test`.
CC      = gcc
LD      = ld
OBJCOPY = objcopy
CFLAGS  = -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra \
          -ffreestanding -fno-pie -fno-stack-protector -fno-builtin \
          -mno-sse -mno-mmx -nostdinc -Ikernel
LDFLAGS = -m elf_i386

KERNEL_SRCS = kernel/lib.c kernel/console.c kernel/arch.c kernel/sched.c \
              kernel/objects.c kernel/drivers.c kernel/intent.c \
              kernel/shell.c kernel/main.c kernel/syscall.c kernel/wasm_cmd.c \
              kernel/ai_cmd.c kernel/gui.c kernel/virtio_net.c kernel/net_cmd.c \
              kernel/tls.c kernel/update.c kernel/acpi.c \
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
USER_CFLAGS = -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra \
              -ffreestanding -fno-pie -fno-stack-protector -fno-builtin \
              -mno-sse -mno-mmx -nostdinc -Ikernel -Iuser
USER_PROGS  = worker sandbox diagcell wasmrt ai_service net_service
USER_BINS   = $(USER_PROGS:%=build/%.ubin)

# Disk image layout (512-byte sectors):
#   LBA 0        stage 1 boot sector
#   LBA 1..16    stage 2 (8 KiB)
#   LBA 17..1168 kernel (<= 576 KiB, enforced below)
#   LBA 4096..   object-store persistence region
#   total        16 MiB
IMAGE_SECTORS = 32768
KERNEL_MAX    = 589824

all: noema.img

build:
	mkdir -p build

build/%.o: kernel/%.c kernel/kernel.h kernel/font.h kernel/syscall.h | build
	$(CC) $(CFLAGS) -c $< -o $@

build/entry.o: kernel/entry.S | build
	$(CC) -m32 -c $< -o $@

# The AI service is the only float/SSE user cell (kernel and other cells
# are built -mno-sse, so no FPU state sharing exists to save/restore).
build/ai_service.ubin: user/ai_service.c user/libnoema.h kernel/syscall.h user/user.ld | build
	$(CC) -m32 -march=i686 -O2 -std=gnu17 -Wall -Wextra -ffreestanding \
	      -fno-pie -fno-stack-protector -fno-builtin -fno-math-errno \
	      -msse -msse2 -mfpmath=sse -nostdinc -Ikernel -Iuser \
	      -c $< -o build/ai_service.u.o
	$(LD) $(LDFLAGS) -T user/user.ld build/ai_service.u.o -o build/ai_service.u.elf
	$(OBJCOPY) -O binary build/ai_service.u.elf $@
	@test $$(stat -c%s $@) -le 65536 || { echo "ai_service exceeds 64 KiB code pages"; exit 1; }
	@echo "user cell ai_service: $$(stat -c%s $@) bytes (SSE)"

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
		clang --target=wasm32 -O2 -nostdlib -fno-builtin -Isdk \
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
	$(LD) $(LDFLAGS) -T kernel/kernel.ld $(KERNEL_OBJS) -o $@

build/kernel.bin: build/kernel.elf
	$(OBJCOPY) -O binary $< $@
	@test $$(stat -c%s $@) -le $(KERNEL_MAX) || { echo "kernel exceeds 576 KiB budget"; exit 1; }
	@echo "kernel: $$(stat -c%s $@) bytes (budget $(KERNEL_MAX))"

build/update_pubkey.h: tools/gen_update_key.py | build
	python3 tools/gen_update_key.py build/update_key.pem $@

build/update.o: kernel/update.c kernel/kernel.h kernel/tls.h build/update_pubkey.h | build
	$(CC) $(CFLAGS) -Ibuild -c $< -o $@

noema.img: build/stage1.bin build/stage2.bin build/kernel.bin build/model_registry.c models/*.noem
	dd if=/dev/zero of=$@ bs=512 count=$(IMAGE_SECTORS) status=none
	dd if=build/stage1.bin of=$@ bs=512 seek=0 conv=notrunc status=none
	dd if=build/stage2.bin of=$@ bs=512 seek=1 conv=notrunc status=none
	dd if=build/kernel.bin of=$@ bs=512 seek=17 conv=notrunc status=none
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

test: noema.img
	python3 tools/test_qemu.py

test-uefi: noema.img esp.img
	python3 tools/test_uefi.py

test-release: noema.img esp.img
	python3 tools/test_release.py

test-hw: noema.img esp.img
	python3 tools/test_hw.py

clean:
	rm -rf build noema.img esp.img

.PHONY: all run run-headless run-uefi test test-uefi test-release test-hw clean
