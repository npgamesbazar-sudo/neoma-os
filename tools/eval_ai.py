#!/usr/bin/env python3
"""AI evaluation (v1.2): grounded retrieval with citations, honest
no-source answer, explain, and structured-plan reliability over a
fixed intention set. Reports measured rates; generation quality is
judged by citation/source behavior, not vibes."""
import importlib.util
import os
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "hw", os.path.join(ROOT, "tools", "test_hw.py"))
hw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw)

PLANS = [
    "open the calculator",
    "find my security notes",
    "is the system healthy",
    "list my objects",
    "summarize the roadmap",
    "delete the old draft",
]


def main():
    img = "/tmp/noema-eval.img"
    shutil.copyfile(os.path.join(ROOT, "noema.img"), img)
    vm = hw.VM(["-drive", f"file={img},format=raw,if=ide,index=0",
                "-device", "e1000,netdev=net0", "-netdev", "user,id=net0",
                "-device", "virtio-net-pci,netdev=net1",
                "-netdev", "user,id=net1"])
    failures = []
    def check(name, ok):
        print(("  PASS " if ok else "  FAIL ") + name)
        if not ok:
            failures.append(name)

    check("boot ready", vm.expect("Noema is ready", 40))
    vm.cmd("write launch-notes the launch is scheduled for friday morning",
           "saved 'launch-notes'", name="plant source object")
    out = vm.capture("ai ask when is the launch scheduled", timeout=120)
    check("grounded ask cites planted object",
          "[object:launch-notes]" in out)
    print("    answer excerpt:", " ".join(out.split())[:220])
    out = vm.capture("ai ask what is the capital of the moon", timeout=120)
    check("unanswerable ask admits no source",
          "sources: none" in out)
    out = vm.capture("ai explain welcome", timeout=120)
    check("explain cites the object", "[object:welcome]" in out)

    validated = rejected = held = model_ok = fallback_ok = 0
    for intention in PLANS:
        out = vm.capture(f"ai plan {intention}", timeout=120)
        if "step(s) validated" in out:
            validated += 1
        if re.search(r"ai plan \(model\): \d+ step", out):
            model_ok += 1
        if re.search(r"ai plan \(fallback\): \d+ step", out):
            fallback_ok += 1
        if "rejected" in out and "validated" not in out:
            rejected += 1
        if "held" in out:
            held += 1
        vm.capture("ai plan cancel", timeout=30)
        print(f"    plan '{intention}': "
              f"{'validated' if 'validated' in out else 'rejected'}")
    print(f"plan eval: {validated}/{len(PLANS)} validated "
          f"(model {model_ok}, deterministic fallback {fallback_ok}), "
          f"{rejected} rejected outright, {held} with held steps")
    check("at least half of plans validate", validated >= len(PLANS) // 2)
    vm.stop()
    print("AI EVAL " + ("FAILED: " + ", ".join(failures)
                        if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
