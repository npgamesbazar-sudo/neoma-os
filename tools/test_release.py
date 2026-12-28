#!/usr/bin/env python3
"""Release test: installer clone to slave disk + standalone boot of
the installed disk; signed update bundle (tampered rejected, valid
applied, rollback restores). Drives QEMU over the serial mirror."""
import os
import select
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failures = []


def check(name, ok):
    print(("  PASS " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


class VM:
    def __init__(self, master, slave=None):
        args = ["qemu-system-x86_64", "-m", "256",
                "-drive", f"file={master},format=raw,if=ide,index=0"]
        if slave:
            args += ["-drive", f"file={slave},format=raw,if=ide,index=1"]
        args += ["-display", "none", "-serial", "stdio", "-no-reboot"]
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE,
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
        print("---- serial tail ----")
        print(self.buf[-2500:].decode(errors="replace"))
        return False

    def cmd(self, line, needle, timeout=40, name=None):
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()
        time.sleep(0.15)
        check(name or line, self.expect(needle, timeout))

    def stop(self):
        self.proc.kill()
        self.proc.wait()


def main():
    sys_img = "/tmp/noema-release-sys.img"
    target = "/tmp/noema-release-target.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), sys_img)
    with open(target, "wb") as fh:
        fh.truncate(16 * 1024 * 1024)

    print("== installer ==")
    vm = VM(sys_img, target)
    check("installer boot ready", vm.expect("Noema is ready", 40))
    vm.cmd("install", "Type exactly: install confirm-erase-slave",
           name="installer requires explicit confirmation")
    vm.cmd("install confirm-erase-slave", "install: complete. Slave disk boots",
           timeout=120, name="installer clones system to slave disk")
    vm.stop()

    vm = VM(target)
    check("installed disk boots standalone",
          vm.expect("Noema is ready", 40))
    vm.cmd("cat welcome", "welcome", name="installed object store present")
    vm.stop()

    print("== signed updates ==")
    bundle = "/tmp/noema-bundle.img"
    subprocess.run([sys.executable,
                    os.path.join(ROOT, "tools", "make_update.py"),
                    os.path.join(ROOT, "build", "update_key.pem"),
                    "101", os.path.join(ROOT, "build", "kernel.bin"),
                    bundle], check=True, capture_output=True)
    tampered = "/tmp/noema-bundle-tampered.img"
    data = bytearray(open(bundle, "rb").read())
    data[5000] ^= 0xFF
    open(tampered, "wb").write(data)

    vm = VM(sys_img, tampered)
    check("update boot ready", vm.expect("Noema is ready", 40))
    vm.cmd("update status", "version 1.00", name="update status v1.00")
    vm.cmd("update apply-disk", "SIGNATURE INVALID",
           timeout=60, name="tampered bundle rejected")
    vm.cmd("update status", "version 1.00",
           name="system unchanged after tamper")
    vm.stop()

    vm = VM(sys_img, bundle)
    check("valid bundle boot ready", vm.expect("Noema is ready", 40))
    vm.cmd("update apply-disk", "update: applied",
           timeout=60, name="signed bundle applied")
    vm.cmd("update status", "version 1.01", name="version advanced")
    vm.stop()

    vm = VM(sys_img)
    check("updated system reboots", vm.expect("Noema is ready", 40))
    vm.cmd("update rollback", "rolled back to version 1.00",
           timeout=60, name="rollback restores previous kernel")
    vm.cmd("update status", "version 1.00", name="version restored")
    vm.stop()

    print("RELEASE TESTS " + ("FAILED: " + ", ".join(failures)
                              if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
