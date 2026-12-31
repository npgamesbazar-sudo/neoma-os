#!/usr/bin/env python3
"""UEFI boot test: OVMF firmware, esp.img (FAT16 ESP with
BOOTX64.EFI) as primary slave, noema.img as primary master data
disk. Verifies the UEFI loader hands off to the same kernel:
diagnostics pass, ATA/object store/AI/net/desktop come up."""
import os
import select
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    data = "/tmp/noema-uefi-data.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), data)
    shutil.copyfile("/usr/share/OVMF/OVMF_VARS_4M.fd", "/tmp/ovmf_vars.fd")
    proc = subprocess.Popen(
        ["qemu-system-x86_64", "-m", "256",
         "-drive", "if=pflash,format=raw,readonly=on,"
                   "file=/usr/share/OVMF/OVMF_CODE_4M.fd",
         "-drive", "if=pflash,format=raw,file=/tmp/ovmf_vars.fd",
         "-drive", f"file={data},format=raw,if=ide,index=0",
         "-drive", f"file={os.path.join(ROOT, 'esp.img')},format=raw,if=ide,index=1",
         "-device", "e1000,netdev=net0", "-netdev", "user,id=net0",
         "-device", "virtio-net-pci,netdev=net1",
         "-netdev", "user,id=net1,hostfwd=tcp::18080-:8080",
         "-display", "none", "-serial", "stdio", "-no-reboot"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT)
    buf = b""
    deadline = time.time() + 60
    sent = False
    try:
        while time.time() < deadline:
            r, _, _ = select.select([proc.stdout], [], [], 0.5)
            if r:
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                buf += chunk
            if b"Noema is ready" in buf and not sent:
                proc.stdin.write(b"desktop status\nupdate status\n")
                proc.stdin.flush()
                sent = True
            if sent and b"signing key" in buf and b"DHCP bound" in buf:
                break
    finally:
        proc.kill()
    text = buf.decode(errors="replace")
    checks = [
        ("UEFI loader started kernel",
         "intention-native operating system" in text),
        ("GOP framebuffer handed off", "framebuffer" in text),
        ("boot diagnostics pass under UEFI",
         "diagnostics: all checks passed" in text),
        ("ATA data disk visible",
         "storage" in text and "via IDE" in text),
        ("desktop up under UEFI", "desktop" in text and "window manager" in text),
        ("AI service ready", "service ready: model" in text),
        ("DHCP bound", "DHCP bound" in text),
        ("reaches ready prompt", "Noema is ready" in text),
        ("update status works", "signing key" in text),
    ]
    failures = 0
    for name, ok in checks:
        print(("  PASS " if ok else "  FAIL ") + name)
        failures += 0 if ok else 1
    if failures:
        print(text[-3000:])
    print("UEFI TESTS " + ("FAILED" if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
