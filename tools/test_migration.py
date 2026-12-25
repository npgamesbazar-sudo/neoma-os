#!/usr/bin/env python3
"""Model-store v2 migration test: objects written by a pre-v2 image
(object store at LBA 4096) must load under the new kernel and be
migrated to LBA 8192 without loss."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "hw", os.path.join(ROOT, "tools", "test_hw.py"))
hw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw)
failures = []


def check(name, ok):
    print(("  PASS " if ok else "  FAIL ") + name)
    if not ok:
        failures.append(name)


def main():
    old_img = "/tmp/noema-old-layout.img"
    with tarfile.open(os.path.join(ROOT, "..", "noema-os-1.1.tar.gz")) as tar:
        src = tar.extractfile("noema-os/noema.img")
        with open(old_img, "wb") as fh:
            shutil.copyfileobj(src, fh)
    vm = hw.VM(["-drive", f"file={old_img},format=raw,if=ide,index=0"])
    check("old-layout image boots", vm.expect("Noema is ready", 40))
    vm.cmd("write migrate-note survived-the-layout-change",
           "saved 'migrate-note'", name="write object on old layout")
    vm.cmd("sync", "synced to disk", name="sync to old LBA 4096")
    vm.stop()

    new_img = "/tmp/noema-new-layout.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), new_img)
    with open(old_img, "rb") as fh:
        fh.seek(4096 * 512)
        old_region = fh.read(64 * 512)
    with open(new_img, "r+b") as fh:
        fh.seek(4096 * 512)
        fh.write(old_region)
        fh.seek(8192 * 512)
        fh.write(b"\0" * 64 * 512)

    vm = hw.VM(["-drive", f"file={new_img},format=raw,if=ide,index=0"])
    check("new kernel boots on old-layout disk",
          vm.expect("Noema is ready", 40))
    vm.cmd("cat migrate-note", "survived-the-layout-change",
           name="object migrated from LBA 4096")
    vm.stop()

    # erase the old region: object must now come from LBA 8192
    with open(new_img, "r+b") as fh:
        fh.seek(4096 * 512)
        fh.write(b"\0" * 64 * 512)
    vm = hw.VM(["-drive", f"file={new_img},format=raw,if=ide,index=0"])
    check("reboot after migration", vm.expect("Noema is ready", 40))
    vm.cmd("cat migrate-note", "survived-the-layout-change",
           name="object persisted at LBA 8192")
    vm.stop()
    print("MIGRATION TESTS " + ("FAILED: " + ", ".join(failures)
                                if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
