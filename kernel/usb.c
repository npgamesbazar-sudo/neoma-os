/* USB HID via UHCI host controller (QEMU piix3-usb-uhci, class
 * 0C/03/00): enumeration, boot-protocol keyboard + mouse on
 * interrupt endpoints, polled from the desktop task at 50 Hz and
 * merged into the same input queues as PS/2. Reports are treated as
 * untrusted: fixed-size buffers, bounded descriptor parsing, every
 * transfer timed out. xHCI/EHCI are not implemented (documented);
 * UHCI covers QEMU's default USB and older hardware. */
#include "kernel.h"

void usb_key_deliver(int ch, int code, int mods);   /* arch.c */

static u16 uhci_io;
static int uhci_present;
static u32 frame_list[1024] __attribute__((aligned(4096)));

struct uhci_td {
    u32 link, status, token, buffer;
} __attribute__((aligned(16)));
struct uhci_qh {
    u32 head, element;
} __attribute__((aligned(16)));

#define TD_ACTIVE   (1u << 23)
#define TD_STALLED  (1u << 22)
#define TD_ERRORS   (0x7Fu << 17)
#define TD_LS       (1u << 26)
#define PID_SETUP   0x2D
#define PID_IN      0x69
#define PID_OUT     0xE1

static struct uhci_qh ctrl_qh;
static struct uhci_td ctrl_tds[16];
static u8 setup_packet[8] __attribute__((aligned(16)));

struct hid_dev {
    int present;
    int is_mouse;
    int addr;
    int endpoint;
    int max_packet;
    int low_speed;
    int toggle;
    struct uhci_qh qh;
    struct uhci_td td;
    u8 report[8] __attribute__((aligned(16)));
    u8 prev_keys[6];
};
static struct hid_dev hid_kbd, hid_mouse;
static int next_addr = 2;
static int enum_stage[2];
static u8 last_desc[64];
static int last_desc_len;

static void wait_ms(int ms) {
    u32 deadline = ticks + (u32)(ms / 10) + 1;
    while ((i32)(ticks - deadline) < 0) __asm__ volatile("hlt");
}

static u32 td_token(int pid, int addr, int ep, int toggle, int len) {
    u32 maxlen = len == 0 ? 0x7FF : (u32)(len - 1);
    return (u32)pid | ((u32)addr << 8) | ((u32)ep << 15) |
           ((u32)toggle << 19) | (maxlen << 21);
}

/* Control transfer on endpoint 0. Returns bytes transferred or -1. */
static int usb_control(int addr, int low_speed, u8 bm_req, u8 req,
                       u16 wvalue, u16 windex, void *data, int len) {
    int in = (bm_req & 0x80) != 0;
    setup_packet[0] = bm_req;
    setup_packet[1] = req;
    setup_packet[2] = (u8)wvalue;
    setup_packet[3] = (u8)(wvalue >> 8);
    setup_packet[4] = (u8)windex;
    setup_packet[5] = (u8)(windex >> 8);
    setup_packet[6] = (u8)len;
    setup_packet[7] = (u8)(len >> 8);
    int ntd = 0;
    int max_packet = 8;
    /* setup stage */
    ctrl_tds[ntd].token = td_token(PID_SETUP, addr, 0, 0, 8);
    ctrl_tds[ntd].buffer = (u32)setup_packet;
    ctrl_tds[ntd].status = TD_ACTIVE | (3u << 27) |
                           (low_speed ? TD_LS : 0);
    ntd++;
    /* data stage */
    int toggle = 1;
    for (int done = 0; done < len;) {
        int chunk = len - done > max_packet ? max_packet : len - done;
        if (ntd >= 15) return -1;
        ctrl_tds[ntd].token = td_token(in ? PID_IN : PID_OUT, addr, 0,
                                       toggle, chunk);
        ctrl_tds[ntd].buffer = (u32)((u8 *)data + done);
        ctrl_tds[ntd].status = TD_ACTIVE | (3u << 27) |
                               (low_speed ? TD_LS : 0);
        toggle ^= 1;
        done += chunk;
        ntd++;
    }
    /* status stage */
    ctrl_tds[ntd].token = td_token(in ? PID_OUT : PID_IN, addr, 0, 1, 0);
    ctrl_tds[ntd].buffer = 0;
    ctrl_tds[ntd].status = TD_ACTIVE | (3u << 27) |
                           (low_speed ? TD_LS : 0);
    ntd++;
    for (int i = 0; i < ntd; i++)
        ctrl_tds[i].link = i + 1 < ntd ?
            ((u32)&ctrl_tds[i + 1] | 4) : 1;            /* depth-first */
    ctrl_qh.element = (u32)&ctrl_tds[0];
    u32 deadline = ticks + 200;
    while (ctrl_tds[ntd - 1].status & TD_ACTIVE) {
        if ((i32)(ticks - deadline) >= 0) {
            ctrl_qh.element = 1;
            return -1;
        }
        __asm__ volatile("hlt");
    }
    ctrl_qh.element = 1;
    for (int i = 0; i < ntd; i++)
        if (ctrl_tds[i].status & (TD_STALLED | TD_ERRORS)) return -1;
    if (in && len > 0) {
        int total = 0;
        for (int i = 1; i < ntd - 1; i++) {
            u32 act = ctrl_tds[i].status & 0x7FF;
            total += act == 0x7FF ? 0 : (int)act + 1;
        }
        return total;
    }
    return len;
}

static void hid_arm(struct hid_dev *dev) {
    dev->td.link = 1;
    dev->td.token = td_token(PID_IN, dev->addr, dev->endpoint,
                             dev->toggle, dev->max_packet);
    dev->td.buffer = (u32)dev->report;
    dev->td.status = TD_ACTIVE | (3u << 27) |
                     (dev->low_speed ? TD_LS : 0);
    __asm__ volatile("" ::: "memory");
    dev->qh.element = (u32)&dev->td;
}

/* ---- HID report parsing (bounded, untrusted input) ---- */
static const char usage_lo[] =
    "\0\0\0\0abcdefghijklmnopqrstuvwxyz1234567890\n\033\b\t -=[]\\#;'`,./";
static const char usage_hi[] =
    "\0\0\0\0ABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()\n\033\b\t _+{}|~:\"~<>?";
static int parse_kbd_report(const u8 *report, int len, u8 *prev_keys,
                            int deliver) {
    if (len < 8) return -1;
    int mods = report[0];
    int shift = (mods & 0x22) != 0;
    int ctrl = (mods & 0x11) != 0;
    int alt = (mods & 0x44) != 0;
    int decoded = 0;
    for (int i = 2; i < 8; i++) {
        u8 usage = report[i];
        if (usage < 4) continue;
        int was_down = 0;
        for (int j = 0; j < 6; j++)
            if (prev_keys[j] == usage) was_down = 1;
        if (was_down) continue;
        decoded++;
        if (!deliver) continue;
        int ch = 0, code = 0;
        if (usage < sizeof(usage_lo) - 1)
            ch = (shift ? usage_hi : usage_lo)[usage];
        else if (usage >= 58 && usage <= 69)
            code = 0x110 + (usage - 58);                /* F1..F12 */
        else switch (usage) {
            case 74: code = 0x105; break;               /* Home */
            case 75: code = 0x108; break;               /* PgUp */
            case 76: code = 0x109; break;               /* Del */
            case 77: code = 0x106; break;               /* End */
            case 78: code = 0x107; break;               /* PgDn */
            case 79: code = 0x103; break;               /* Right */
            case 80: code = 0x104; break;               /* Left */
            case 81: code = 0x102; break;               /* Down */
            case 82: code = 0x101; break;               /* Up */
            default: break;
        }
        if (ctrl && ch >= 'a' && ch <= 'z') ch = ch - 'a' + 1;
        if (ch || code)
            usb_key_deliver(ch, code,
                            (shift ? 1 : 0) | (ctrl ? 2 : 0) | (alt ? 4 : 0));
    }
    for (int j = 0; j < 6; j++) prev_keys[j] = report[2 + j];
    return decoded;
}
static int parse_mouse_report(const u8 *report, int len, int deliver) {
    if (len < 3) return -1;
    if (deliver)
        gui_mouse_event((i8)report[1], (i8)report[2], report[0] & 7);
    return 1;
}

void usb_poll(void) {
    if (!uhci_present) return;
    struct hid_dev *devs[2] = { &hid_kbd, &hid_mouse };
    for (int i = 0; i < 2; i++) {
        struct hid_dev *dev = devs[i];
        if (!dev->present) continue;
        if (dev->td.status & TD_ACTIVE) continue;
        u32 act = dev->td.status & 0x7FF;
        int len = act == 0x7FF ? 0 : (int)act + 1;
        if (!(dev->td.status & (TD_STALLED | TD_ERRORS)) && len > 0) {
            if (dev->is_mouse)
                parse_mouse_report(dev->report, len, 1);
            else
                parse_kbd_report(dev->report, len, dev->prev_keys, 1);
            dev->toggle ^= 1;
        }
        hid_arm(dev);
    }
}
int usb_kbd_present(void) { return hid_kbd.present; }
int usb_mouse_present(void) { return hid_mouse.present; }

/* ---- enumeration ---- */
static int enumerate_port(int port) {
    u16 portsc_reg = (u16)(uhci_io + 0x10 + port * 2);
    u16 portsc = inw(portsc_reg);
    if (!(portsc & 1)) { enum_stage[port]=11; return -1; }
    outw(portsc_reg, (u16)(portsc | (1 << 9)));         /* reset */
    wait_ms(60);
    outw(portsc_reg, (u16)(inw(portsc_reg) & ~(1 << 9)));
    wait_ms(20);
    portsc = inw(portsc_reg);
    outw(portsc_reg, (u16)(portsc | 0x0A));             /* clear change bits */
    portsc = inw(portsc_reg);
    if (!(portsc & 1)) { enum_stage[port]=13; return -1; }
    if (!(portsc & 4)) {                               /* enable */
        outw(portsc_reg, (u16)(portsc | 4));
        wait_ms(20);
        portsc = inw(portsc_reg);
        if (!(portsc & 4)) { enum_stage[port]=14; return -1; }
    }
    int low_speed = (portsc & (1 << 8)) != 0;
    static u8 desc[256] __attribute__((aligned(16)));
    int got = usb_control(0, low_speed, 0x80, 6, 0x0100, 0, desc, 8);
    if (got < 8) { enum_stage[port]=15; return -1; }
    int addr = next_addr++;
    if (usb_control(0, low_speed, 0x00, 5, (u16)addr, 0, 0, 0) < 0)
        { enum_stage[port]=16; return -1; }
    wait_ms(20);
    got = usb_control(addr, low_speed, 0x80, 6, 0x0100, 0, desc, 18);
    if (got < 18) { enum_stage[port]=17; return -1; }
    got = usb_control(addr, low_speed, 0x80, 6, 0x0200, 0, desc, 9);
    if (got < 9) { enum_stage[port]=18; return -1; }
    int total_len = desc[2] | (desc[3] << 8);
    if (total_len > (int)sizeof desc) total_len = sizeof desc;
    got = usb_control(addr, low_speed, 0x80, 6, 0x0200, 0, desc, total_len);
    if (got < 9) { enum_stage[port]=19; return -1; }
    int config_value = desc[5];
    last_desc_len = got;
    for (int i = 0; i < got && i < 64; i++) last_desc[i] = desc[i];
    /* walk descriptors for a HID boot interface + interrupt IN ep */
    int iface = -1, protocol = -1, endpoint = -1, ep_max = 8;
    for (int off = 0; off + 2 <= got;) {
        int dlen = desc[off];
        int dtype = desc[off + 1];
        if (dlen < 2 || off + dlen > got) break;
        if (dtype == 4 && dlen >= 9) {                  /* interface */
            if (desc[off + 5] == 3 && desc[off + 6] == 1) {
                iface = desc[off + 2];
                protocol = desc[off + 7];
            } else {
                iface = -1;
            }
        } else if (dtype == 5 && dlen >= 7 && iface >= 0) {
            if ((desc[off + 2] & 0x80) && (desc[off + 3] & 3) == 3) {
                endpoint = desc[off + 2] & 0x0F;
                ep_max = desc[off + 4] | (desc[off + 5] << 8);
            }
        }
        off += dlen;
    }
    if (iface < 0 || endpoint < 0 || (protocol != 1 && protocol != 2))
        { enum_stage[port]=20; return -1; }
    if (usb_control(addr, low_speed, 0x00, 9, (u16)config_value, 0, 0, 0) < 0)
        { enum_stage[port]=21; return -1; }
    /* boot protocol + idle 0 (class requests; ignore failures) */
    usb_control(addr, low_speed, 0x21, 0x0B, 0, (u16)iface, 0, 0);
    usb_control(addr, low_speed, 0x21, 0x0A, 0, (u16)iface, 0, 0);
    struct hid_dev *dev = protocol == 2 ? &hid_mouse : &hid_kbd;
    if (dev->present) { enum_stage[port]=22; return -1; }
    dev->present = 1;
    dev->is_mouse = protocol == 2;
    dev->addr = addr;
    dev->endpoint = endpoint;
    dev->max_packet = ep_max > 8 ? 8 : ep_max;
    dev->low_speed = low_speed;
    dev->toggle = 0;
    memset(dev->prev_keys, 0, sizeof dev->prev_keys);
    hid_arm(dev);
    return 0;
}

int usb_init(void) {
    uhci_present = 0;
    hid_kbd.present = 0;
    hid_mouse.present = 0;
    for (int bus = 0; bus < 4 && !uhci_present; bus++)
        for (int dev = 0; dev < 32 && !uhci_present; dev++)
            for (int func = 0; func < 8; func++) {
                u32 id = pci_read32(bus, dev, func, 0);
                if ((id & 0xFFFF) == 0xFFFF) continue;
                u32 cls = pci_read32(bus, dev, func, 0x08);
                if ((cls >> 8) != 0x0C0300) continue;   /* serial/USB/UHCI */
                u32 bar4 = pci_read32(bus, dev, func, 0x20);
                if (!(bar4 & 1)) continue;
                uhci_io = (u16)(bar4 & ~0x1Fu);
                u32 cmd = pci_read32(bus, dev, func, 0x04);
                pci_write32(bus, dev, func, 0x04, cmd | 0x05);
                uhci_present = 1;
                break;
            }
    if (!uhci_present) return -1;
    /* reset controller, set up frame list + QH chain */
    outw(uhci_io + 0x00, 0x0004);                       /* GRESET */
    wait_ms(20);
    outw(uhci_io + 0x00, 0);
    ctrl_qh.head = ((u32)&hid_kbd.qh) | 2;
    ctrl_qh.element = 1;
    hid_kbd.qh.head = ((u32)&hid_mouse.qh) | 2;
    hid_kbd.qh.element = 1;
    hid_mouse.qh.head = 1;
    hid_mouse.qh.element = 1;
    for (int i = 0; i < 1024; i++)
        frame_list[i] = ((u32)&ctrl_qh) | 2;
    outl(uhci_io + 0x08, (u32)frame_list);
    outw(uhci_io + 0x06, 0);                            /* frame number */
    outw(uhci_io + 0x04, 0);                            /* no interrupts: poll */
    outw(uhci_io + 0x00, 0x0001);                       /* RUN */
    wait_ms(20);
    int found = 0;
    for (int port = 0; port < 2; port++)
        if (enumerate_port(port) == 0) found++;
    return found ? 0 : -1;
}

/* ---- hw shell command ---- */
void hw_command(char *rest) {
    if (!strcmp(rest, "diag")) {
        int fails = 0;
        u8 prev[6] = {0};
        u8 kbd_report[8] = {0, 0, 4, 0, 0, 0, 0, 0};   /* 'a' down */
        int ok = parse_kbd_report(kbd_report, 8, prev, 0) == 1;
        ok = ok && parse_kbd_report(kbd_report, 8, prev, 0) == 0;
        u8 short_report[3] = {0, 0, 4};
        ok = ok && parse_kbd_report(short_report, 3, prev, 0) == -1;
        u8 mouse_report[3] = {1, 5, (u8)-3};
        ok = ok && parse_mouse_report(mouse_report, 3, 0) == 1;
        ok = ok && parse_mouse_report(mouse_report, 2, 0) == -1;
        kprintf("  [%s] HID report parser vectors\n", ok ? "PASS" : "FAIL");
        fails += !ok;
        ok = acpi_present();
        kprintf("  [%s] ACPI tables parsed (OEM %s, poweroff %s)\n",
                ok ? "PASS" : "FAIL", acpi_oem_id(),
                acpi_can_poweroff() ? "ready" : "fallback");
        fails += !ok;
        kprintf("hw diagnostics: %s (%d failures)\n",
                fails ? "ISSUES" : "all checks passed", fails);
        return;
    }
    kprintf("storage: %s backend, disk %s (%u MiB), slave %u MiB\n",
            storage_present() ? storage_name() : "IDE",
            ata_model(), ata_sectors() / 2048, ata_slave_sectors() / 2048);
    kprintf("acpi: %s (OEM %s), S5 poweroff %s\n",
            acpi_present() ? "present" : "absent", acpi_oem_id(),
            acpi_can_poweroff() ? "ready" : "fallback ports");
    if(uhci_present)
        kprintf("usb ports: portsc0=%04x portsc1=%04x enum=%d,%d\n",
                inw(uhci_io+0x10),inw(uhci_io+0x12),
                enum_stage[0],enum_stage[1]);
    { int tx=0,ty=0; virtio_tablet_last(&tx,&ty);
      kprintf("tablet: virtio-input %s, events %d, last abs %d,%d\n",
              virtio_tablet_present()?"present":"absent",
              virtio_tablet_events(),tx,ty);
      int st,qs,qe,us,av; virtio_tablet_debug(&st,&qs,&qe,&us,&av);
      kprintf("tablet queue: status %d qsize %d enable %d used %d avail %d\n",
              st,qs,qe,us,av); }
    kprintf("usb: UHCI %s, keyboard %s, mouse %s (PS/2 mouse %s)\n",
            uhci_present ? "present" : "absent",
            hid_kbd.present ? "USB HID" : "none",
            hid_mouse.present ? "USB HID" : "none",
            mouse_present() ? "present" : "absent");
}
