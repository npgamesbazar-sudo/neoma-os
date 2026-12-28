#!/usr/bin/env python3
"""Hardware breadth test (v1.1): q35/AHCI boot + installer + ACPI
poweroff, USB HID keyboard/mouse via UHCI (monitor sendkey /
mouse_move), virtio-blk boot, UEFI ACPI poweroff."""
import os
import json
import re
import select
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MON = "/tmp/noema-hw-monitor.sock"
failures = []


def check(name, ok):
    print(("  PASS " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


class VM:
    def __init__(self, args):
        if os.path.exists(MON):
            os.unlink(MON)
        self.proc = subprocess.Popen(
            ["qemu-system-x86_64", "-m", "256"] + args +
            ["-display", "none", "-serial", "stdio",
             "-monitor", f"unix:{MON},server,nowait", "-no-reboot"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT)
        self.buf = b""
        self.pos = 0

    def expect(self, needle, timeout=40):
        end = time.time() + timeout
        while time.time() < end:
            idx = self.buf.find(needle.encode(), self.pos)
            if idx >= 0:
                self.pos = idx + len(needle)
                return True
            r, _, _ = select.select([self.proc.stdout], [], [], 0.5)
            if r:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                self.buf += chunk
            if self.proc.poll() is not None:
                break
        print("---- serial tail ----")
        print(self.buf[-2000:].decode(errors="replace"))
        return False

    def cmd(self, line, needle, timeout=40, name=None):
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()
        time.sleep(0.15)
        check(name or line, self.expect(needle, timeout))

    def capture(self, line, timeout=15):
        start = len(self.buf)
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()
        end = time.time() + timeout
        while time.time() < end:
            r, _, _ = select.select([self.proc.stdout], [], [], 0.3)
            if r:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if chunk:
                    self.buf += chunk
            seg = self.buf[start:]
            echo = seg.find(line.encode())
            if echo >= 0 and b"noema> " in seg[echo + len(line):]:
                break
        self.pos = len(self.buf)
        return self.buf[start:].decode(errors="replace")

    def monitor(self, command):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(MON)
        s.settimeout(5)
        try:
            s.recv(4096)
        except OSError:
            pass
        s.sendall((command + "\n").encode())
        time.sleep(0.3)
        s.close()

    def wait_exit(self, timeout=20):
        try:
            self.proc.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def sata_args(master, slave=None):
    args = ["-machine", "q35", "-device", "ahci,id=ahci0",
            "-drive", f"file={master},format=raw,if=none,id=d0",
            "-device", "ide-hd,drive=d0,bus=ahci0.0"]
    if slave:
        args += ["-drive", f"file={slave},format=raw,if=none,id=d1",
                 "-device", "ide-hd,drive=d1,bus=ahci0.1"]
    args += ["-device", "e1000,netdev=net0", "-netdev", "user,id=net0"]
    return args


def main():
    print("== q35 AHCI + installer + ACPI poweroff ==")
    sys_img = "/tmp/noema-hw-sys.img"
    target = "/tmp/noema-hw-target.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), sys_img)
    with open(target, "wb") as fh:
        fh.truncate(16 * 1024 * 1024)
    vm = VM(sata_args(sys_img, target))
    check("AHCI boot ready", vm.expect("Noema is ready", 40))
    check("storage backend is AHCI", b"via AHCI/SATA" in vm.buf)
    vm.cmd("hw", "storage: AHCI/SATA backend", name="hw reports AHCI")
    vm.cmd("hw diag", "hw diagnostics: all checks passed",
           name="hw diagnostics (HID parser + ACPI)")
    vm.cmd("write sata-note persisted-on-sata", "saved 'sata-note'")
    vm.cmd("sync", "synced to disk", name="object sync on SATA")
    vm.cmd("install confirm-erase-slave", "install: complete. Slave disk boots",
           timeout=120, name="installer clones to second SATA disk")
    vm.proc.stdin.write(b"poweroff\n")
    vm.proc.stdin.flush()
    check("ACPI poweroff exits QEMU (q35/BIOS)", vm.wait_exit(25))
    vm.stop()

    vm = VM(sata_args(target))
    check("installed SATA disk boots", vm.expect("Noema is ready", 40))
    vm.cmd("cat sata-note", "persisted-on-sata",
           name="object persisted through SATA install")
    vm.stop()

    print("== USB HID via UHCI ==")
    usb_img = "/tmp/noema-hw-usb.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), usb_img)
    vm = VM(["-drive", f"file={usb_img},format=raw,if=ide,index=0",
             "-device", "piix3-usb-uhci,id=usb",
             "-device", "usb-kbd,bus=usb.0,port=1",
             "-device", "usb-mouse,bus=usb.0,port=2",
             "-device", "e1000,netdev=net0", "-netdev", "user,id=net0"])
    check("USB boot ready", vm.expect("Noema is ready", 40))
    vm.cmd("hw", "keyboard USB HID, mouse USB HID",
           name="USB keyboard + mouse enumerated")
    # type through the USB keyboard via QEMU monitor sendkey
    for key in ["e", "c", "h", "o", "spc", "u", "s", "b", "minus",
                "w", "o", "r", "k", "s", "ret"]:
        vm.monitor(f"sendkey {key}")
        time.sleep(0.35)   # USB HID poll runs in the GUI task loop
    check("USB keyboard types into shell",
          vm.expect("usb-works", 20))
    out = vm.capture("desktop status")
    m1 = re.search(r"mouse (\d+),(\d+)", out)
    vm.monitor("mouse_move 120 60")
    time.sleep(0.8)
    out = vm.capture("desktop status")
    m2 = re.search(r"mouse (\d+),(\d+)", out)
    moved = bool(m1 and m2 and (m1.groups() != m2.groups()))
    check(f"USB mouse moves cursor ({m1.groups() if m1 else '?'} -> "
          f"{m2.groups() if m2 else '?'})", moved)
    vm.stop()

    print("== virtio-blk ==")
    vblk_img = "/tmp/noema-hw-vblk.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), vblk_img)
    vm = VM(["-drive", f"file={vblk_img},format=raw,if=none,id=d0",
             "-device", "virtio-blk-pci,drive=d0",
             "-device", "e1000,netdev=net0", "-netdev", "user,id=net0"])
    check("virtio-blk boot ready", vm.expect("Noema is ready", 40))
    check("storage backend is virtio-blk", b"via virtio-blk" in vm.buf)
    vm.cmd("hw", "storage: virtio-blk backend", name="hw reports virtio-blk")
    vm.stop()

    print("== virtio-tablet ==")
    tab_img = "/tmp/noema-hw-tablet.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), tab_img)
    if os.path.exists("/tmp/qmp.sock"):
        os.unlink("/tmp/qmp.sock")
    vm = VM(["-drive", f"file={tab_img},format=raw,if=ide,index=0",
             "-device", "virtio-tablet-pci,id=tablet0",
             "-qmp", "unix:/tmp/qmp.sock,server,nowait",
             "-device", "e1000,netdev=net0", "-netdev", "user,id=net0"])
    check("tablet boot ready", vm.expect("Noema is ready", 40))
    vm.cmd("hw", "tablet: virtio-input present",
           name="virtio-tablet enumerated")
    # QMP absolute input event (HMP mouse_move routes to PS/2 first)
    qmp = socket.socket(socket.AF_UNIX)
    qmp.connect("/tmp/qmp.sock")
    qf = qmp.makefile("rw")
    qf.readline()
    qf.write(json.dumps({"execute": "qmp_capabilities"}) + "\n")
    qf.flush(); qf.readline()
    events = [{"type": "abs", "data": {"axis": "x", "value": 8192}},
              {"type": "abs", "data": {"axis": "y", "value": 8192}}]
    qf.write(json.dumps({"execute": "input-send-event",
                         "arguments": {"events": events}}) + "\n")
    qf.flush(); qf.readline()
    time.sleep(1.0)
    out = vm.capture("hw")
    m = re.search(r"events (\d+), last abs (\d+),(\d+)", out)
    events = int(m.group(1)) if m else 0
    ax, ay = (int(m.group(2)), int(m.group(3))) if m else (0, 0)
    # QMP sent absolute (8192,8192); tablet report is ground truth.
    check(f"tablet events {events}, last abs ({ax},{ay}) near (8192,8192)",
          events > 0 and abs(ax - 8192) < 600 and abs(ay - 8192) < 600)
    vm.stop()

    print("== UEFI ACPI poweroff ==")
    uefi_img = "/tmp/noema-hw-uefi.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), uefi_img)
    shutil.copyfile("/usr/share/OVMF/OVMF_VARS_4M.fd", "/tmp/ovmf_vars.fd")
    vm = VM(["-drive", "if=pflash,format=raw,readonly=on,"
                        "file=/usr/share/OVMF/OVMF_CODE_4M.fd",
             "-drive", "if=pflash,format=raw,file=/tmp/ovmf_vars.fd",
             "-drive", f"file={uefi_img},format=raw,if=ide,index=0",
             "-drive", f"file={os.path.join(ROOT, 'esp.img')},"
                       "format=raw,if=ide,index=1",
             "-device", "e1000,netdev=net0", "-netdev", "user,id=net0"])
    check("UEFI boot ready", vm.expect("Noema is ready", 60))
    vm.proc.stdin.write(b"poweroff\n")
    vm.proc.stdin.flush()
    check("ACPI poweroff exits QEMU (UEFI)", vm.wait_exit(25))
    vm.stop()

    print("HW TESTS " + ("FAILED: " + ", ".join(failures)
                         if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
