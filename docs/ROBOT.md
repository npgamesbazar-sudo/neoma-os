# Robert: robot capability

Noema is the brain; a ring-3 **robot cell** (`user/robot_service.c`,
principal `robot-cell`) is the body-side state machine; the body is
either **virtual** (default) or a real Arduino Uno on **COM2 serial**
running the Robert firmware (separate `robert-robot/` package:
L298N 2WD, HC-SR04, servo). Noema does not run on the Uno — 32 KB
flash / 2 KB RAM cannot hold an x86-64 kernel — the Uno is muscle
and senses, Noema decides.

## Commands

```
robot ping|status|dist                 sense, no approval
robot forward|back|left|right|scan     motion, held for approval
robot reset                            clear ESTOP, held for approval
robot approve                          execute held motion (expires)
robot stop|estop                       always allowed, never gated
robot serial                           switch to COM2 body (approval)
robot virtual                          switch back to virtual body
robot simdist <cm>                     virtual body obstacle distance
```

Motion compiles to one bounded protocol line (e.g. `forward` →
`DRIVE 140 140 1200`). Held approvals use the shared approval-expiry
mechanism capped at 30 s: approved late means dropped, not executed
stale. Every command, hold, refusal and outcome is audit-logged.

## Safety rules (cell + firmware, same rules both sides)

- Motors stopped on boot; every drive is a lease ≤3000 ms.
- Forward refused, and stopped mid-drive, with obstacle <18 cm.
- `ESTOP` latches until `RESET`; `RESET` never restarts motors.
- Malformed / out-of-range / unknown commands are refused, and in
  serial mode nothing unvalidated is forwarded to the body.
- A dead cell or pulled cable means a stopped body (lease expiry).

## Rights and transport honesty

`RIGHT_ROBOT` (0x8000, sensitive) gates the `SYS_ROBOT_SEND/RECV`
syscalls; only the robot principal holds it (plus `RIGHT_IPC`), and
it is revocable/expirable through the normal capability path.
Denials are audited at the syscall; allowed use is audited per
command in `kernel/robot_cmd.c`.

The cell blob (3,368 B) lives on disk extent **LBA 8704**
(hash-verified before spawn, like voice/renderer) because embedding
it would cost ~3.4 KiB of kernel-slot headroom. The extent is clear
of the object store (payload ends < LBA 8306) and the agent extent
at 9216. Installer clones the whole 16 MiB image and the AI image
is a sparse copy of the core image, so both carry the extent;
signed updates replace only the kernel slot (same limitation as
voice/agent extents), so a kernel expecting a new robot blob on
an old disk refuses spawn on hash mismatch rather than running
stale code.

COM2 (0x2F8) is polled, no IRQ. QEMU exposes it as the second
`-serial` device, which can bridge to a host tty. **USB CDC-ACM is
not implemented** (`kernel/usb.c` is HID-only), so a bare Uno on USB
cannot be reached from Noema yet; use a COM2 UART / USB-serial
adapter presented as a COM port, or the host bridge in the
`robert-robot/` package. Virtual replies are labelled
`(virtual body)`, serial replies `(serial COM2)` — never confuse
the two.

## Tests

`make test-robot` (`tools/test_robot.py`): QEMU boot, virtual-body
approval/obstacle/ESTOP/expiry negative controls, diag safety
check, then COM2 socket loopback with a scripted Uno stand-in.
That loopback exercises the real serial path; it is not a physical
Uno. `diag` also runs the virtual safety sequence in-OS.
