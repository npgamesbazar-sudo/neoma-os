#!/usr/bin/env python3
"""Deterministic corpus expansion for noema-mind fine-tuning.
Templated-but-curated Noema dialogue: Q&A, grounded retrieval
answers with [object:name] citations, and structured plan examples
using only the real plan verb set. Appends to models/corpus.txt
once (marker-guarded)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARKER = "# --- generated expansion v1.2 (tools/gen_corpus.py) ---"

FACTS = [
    ("What is Noema?",
     "Noema is an intention-native operating system. You state what you "
     "want, a broker plans in the open, and capabilities decide what may run."),
    ("What is a cell?",
     "A cell is an isolated unit of execution with its own stack, principal, "
     "and CPU quota. User cells run in ring 3 with a private page directory."),
    ("What are objects?",
     "Objects replace files and folders. Each object has a name, semantic "
     "tags, a content hash, and provenance. You search by meaning."),
    ("How does the AI stay safe?",
     "The model only proposes text. Deterministic kernel code validates "
     "plans, capability checks gate every step, sensitive steps wait for "
     "your approval, and denials are written to the audit journal."),
    ("What is a capability?",
     "A capability is a named right such as READ, WRITE, NET, or AI, held "
     "by a principal. Grants can expire and can be revoked."),
    ("How do I install Noema?",
     "Attach a blank second disk and run: install confirm-erase-slave. "
     "The installer clones the system and verifies the copy."),
    ("How do updates work?",
     "Update bundles are signed with Ed25519. The kernel verifies the "
     "signature, rejects downgrades and tampering, backs up the current "
     "kernel, and update rollback restores it."),
    ("Does Noema need the cloud?",
     "No. The model runs locally in an isolated cell. Cloud access is a "
     "capability that stays off until you grant it."),
    ("What is the Browser?",
     "The Browser is a native desktop app that fetches pages over real "
     "TLS 1.3, validates certificates, and renders an HTML subset. "
     "JavaScript does not run."),
    ("How does networking work?",
     "The kernel owns the device and exposes raw frames only to an "
     "isolated network service cell, which runs Ethernet, ARP, IPv4, "
     "ICMP, UDP, TCP, DHCP, and DNS in ring 3."),
    ("What storage does Noema support?",
     "IDE, AHCI SATA with DMA, and virtio-blk, behind one storage "
     "interface. The object store, installer, and updates work on all three."),
    ("What input devices work?",
     "PS/2 keyboard and mouse, USB HID keyboard and mouse through UHCI, "
     "and the virtio-tablet absolute pointer."),
    ("How do I power off?",
     "Run poweroff. Noema uses ACPI S5 when tables are present and "
     "falls back to legacy ports otherwise."),
    ("What is WASM used for?",
     "Applications are WebAssembly modules running in ring-3 cells. "
     "Host imports are capability-gated, so an app only gets the rights "
     "you grant it."),
    ("How is memory protected?",
     "Each user cell has its own page directory. Kernel memory is not "
     "mapped into cells, and a fault kills only the faulting cell."),
    ("What does the audit journal do?",
     "It records capability denials and sensitive operations so you can "
     "inspect exactly what the system refused and what it allowed."),
]

PLANS = [
    ("open the calculator", ["open calculator"]),
    ("show me the network app", ["open network"]),
    ("find my security notes", ["search security", "read security-model"]),
    ("look for architecture documents", ["search architecture",
                                         "read architecture"]),
    ("is the system healthy", ["health"]),
    ("list my objects", ["list-objects"]),
    ("summarize the roadmap", ["summarize roadmap"]),
    ("read the welcome object", ["read welcome"]),
    ("ping the gateway", ["ping 10.0.2.2"]),
    ("write a note about the meeting", ["create-note meeting"]),
    ("delete the old draft", ["delete draft"]),
    ("find files about updates", ["search update"]),
    ("open settings", ["open settings"]),
    ("check system health and list objects", ["health", "list-objects"]),
    ("search for ai memories", ["search ai-memory"]),
    ("read the security model", ["read security-model"]),
]

GROUNDED = [
    ("project-notes", "The launch is scheduled for Friday morning.",
     "When is the launch?", "According to [object:project-notes], the "
     "launch is scheduled for Friday morning."),
    ("wifi", "The office wifi password is stored in the vault object.",
     "Where is the wifi password?", "According to [object:wifi], the "
     "office wifi password is stored in the vault object."),
    ("budget", "The hardware budget is 400 dollars for this quarter.",
     "What is the hardware budget?", "According to [object:budget], "
     "the hardware budget is 400 dollars for this quarter."),
    ("travel", "The train to the conference leaves at 7 in the morning.",
     "When does the train leave?", "According to [object:travel], the "
     "train leaves at 7 in the morning."),
]


def main():
    path = os.path.join(ROOT, "models", "corpus.txt")
    text = open(path).read()
    if MARKER in text:
        print("corpus expansion already present")
        return
    out = ["\n" + MARKER + "\n"]
    for question, answer in FACTS:
        out.append(f"User: {question}\nNoema: {answer}\n")
        out.append(f"User: {question.lower()}\nNoema: {answer}\n")
    for intention, steps in PLANS:
        plan = "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
        out.append(f"User: {intention}\nPlan:\n{plan}\n")
    for name, content, question, answer in GROUNDED:
        out.append(f"Source [object:{name}]: {content}\n"
                   f"User: {question}\nNoema: {answer}\n")
    out.append(
        "User: What is the capital of the moon?\n"
        "Noema: I have no source object for that, so I cannot answer "
        "from your objects.\n")
    out.append(
        "Noema answers from retrieved objects when they exist and cites "
        "them as [object:name]. When no object matches, Noema says it "
        "has no source instead of inventing one.\n")
    with open(path, "a") as fh:
        fh.write("\n".join(out))
    print(f"corpus expanded: {len(text)} -> {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    main()
