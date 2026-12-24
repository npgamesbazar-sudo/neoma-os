/* virtio-input tablet (modern virtio 1.0 PCI transport): absolute
 * pointer events into the desktop. PCI vendor-capability discovery
 * for common/notify config, one event virtqueue with pre-posted
 * 8-byte event buffers, polled from the desktop task. Events are
 * untrusted: type/code/value are range-checked before use. */
#include "kernel.h"

static void barrier(void) { __asm__ volatile("" ::: "memory"); }

static volatile u8 *common_cfg;
static volatile u8 *notify_cfg;
static u32 notify_mult;
static int tablet_present;
static int abs_x, abs_y, abs_buttons;
static int tablet_events;
int virtio_tablet_events(void){ return tablet_events; }
void virtio_tablet_last(int*x,int*y){ *x=abs_x; *y=abs_y; }

#define QUEUE_SIZE 32
#define QUEUE_MEM 8192
static u8 queue_mem[QUEUE_MEM] __attribute__((aligned(4096)));
struct vdesc { u32 addr_lo, addr_hi, len; u16 flags, next; }
    __attribute__((packed));
struct vevent { u16 type, code; u32 value; } __attribute__((packed));
static struct vevent event_bufs[QUEUE_SIZE] __attribute__((aligned(16)));
static u16 avail_shadow, used_shadow;

static u32 cfg_rd32(int off) { return *(volatile u32 *)(common_cfg + off); }
static void cfg_wr32(int off, u32 v) { *(volatile u32 *)(common_cfg + off) = v; }
static u16 cfg_rd16(int off) { return *(volatile u16 *)(common_cfg + off); }
static void cfg_wr16(int off, u16 v) { *(volatile u16 *)(common_cfg + off) = v; }

static struct vdesc *descs(void) { return (struct vdesc *)queue_mem; }
static volatile u16 *avail_idx(void) {
    return (volatile u16 *)(queue_mem + 16 * QUEUE_SIZE + 2);
}
static volatile u16 *avail_ring(void) {
    return (volatile u16 *)(queue_mem + 16 * QUEUE_SIZE + 4);
}
static u32 used_off(void) {
    return (16 * QUEUE_SIZE + 6 + 2 * QUEUE_SIZE + 4095) & ~4095u;
}
static volatile u16 *used_idx(void) {
    return (volatile u16 *)(queue_mem + used_off() + 2);
}
static volatile u32 *used_ring(void) {
    return (volatile u32 *)(queue_mem + used_off() + 4);
}

static void post_buffer(int id) {
    descs()[id].addr_lo = (u32)&event_bufs[id];
    descs()[id].addr_hi = 0;
    descs()[id].len = sizeof(struct vevent);
    descs()[id].flags = 2;                              /* device writes */
    descs()[id].next = 0;
    barrier();
    avail_ring()[avail_shadow % QUEUE_SIZE] = (u16)id;
    barrier();
    avail_shadow++;
    *avail_idx() = avail_shadow;
}

int virtio_tablet_init(void) {
    tablet_present = 0;
    u8 bus, dev, func;
    if (pci_find(0x1AF4, 0x1052, &bus, &dev, &func) != 0) return -1;
    /* walk PCI capabilities for virtio vendor caps */
    u32 cap_ptr = pci_read32(bus, dev, func, 0x34) & 0xFF;
    volatile u8 *notify_base = 0;
    u32 notify_off = 0;
    for (int guard = 0; cap_ptr && guard < 48; guard++) {
        u32 cap = pci_read32(bus, dev, func, (u8)cap_ptr);
        u8 cap_id = cap & 0xFF;
        u8 next = (cap >> 8) & 0xFF;
        if (cap_id == 0x09) {                           /* vendor-specific */
            u8 cfg_type = (cap >> 24) & 0xFF;
            u32 bar = pci_read32(bus, dev, func, (u8)(cap_ptr + 4)) & 0xFF;
            u32 offset = pci_read32(bus, dev, func, (u8)(cap_ptr + 8));
            u32 bar_addr = pci_read32(bus, dev, func,
                                      (u8)(0x10 + bar * 4)) & ~0xFu;
            if (bar_addr) {
                paging_map_mmio(bar_addr);
                if (cfg_type == 1)
                    common_cfg = (volatile u8 *)(bar_addr + offset);
                else if (cfg_type == 2) {
                    notify_base = (volatile u8 *)(bar_addr + offset);
                    notify_mult = pci_read32(bus, dev, func,
                                             (u8)(cap_ptr + 16));
                }
            }
        }
        cap_ptr = next;
    }
    if (!common_cfg || !notify_base) return -1;
    u32 cmd = pci_read32(bus, dev, func, 0x04);
    pci_write32(bus, dev, func, 0x04, cmd | 0x06);      /* MEM + bus master */
    /* device init sequence */
    common_cfg[0x14] = 0;                               /* reset */
    barrier();
    common_cfg[0x14] = 1;                               /* ACK */
    common_cfg[0x14] = 1 | 2;                           /* + DRIVER */
    cfg_wr32(0x00, 1);                                  /* feature select hi */
    u32 feat_hi = cfg_rd32(0x04);
    cfg_wr32(0x08, 1);
    cfg_wr32(0x0C, feat_hi & 1);                        /* VERSION_1 only */
    cfg_wr32(0x00, 0);
    cfg_wr32(0x08, 0);
    cfg_wr32(0x0C, 0);
    common_cfg[0x14] = 1 | 2 | 8;                       /* + FEATURES_OK */
    barrier();
    if (!(common_cfg[0x14] & 8)) return -1;
    /* event queue 0 */
    cfg_wr16(0x16, 0);                                  /* queue_select */
    u16 qsize = cfg_rd16(0x18);
    if (qsize == 0) return -1;
    if (qsize > QUEUE_SIZE) cfg_wr16(0x18, QUEUE_SIZE);
    notify_off = cfg_rd16(0x1E);
    memset(queue_mem, 0, sizeof queue_mem);
    u32 desc_addr = (u32)queue_mem;
    u32 avail_addr = desc_addr + 16 * QUEUE_SIZE;
    u32 used_addr = desc_addr + used_off();
    cfg_wr32(0x20, desc_addr); cfg_wr32(0x24, 0);
    cfg_wr32(0x28, avail_addr); cfg_wr32(0x2C, 0);
    cfg_wr32(0x30, used_addr); cfg_wr32(0x34, 0);
    cfg_wr16(0x1C, 1);                                  /* queue_enable */
    common_cfg[0x14] = 1 | 2 | 8 | 4;                   /* DRIVER_OK */
    notify_cfg = notify_base + notify_off * notify_mult;
    avail_shadow = 0;
    used_shadow = 0;
    for (int i = 0; i < QUEUE_SIZE; i++) post_buffer(i);
    barrier();
    *(volatile u16 *)notify_cfg = 0;
    tablet_present = 1;
    return 0;
}

int virtio_tablet_present(void) { return tablet_present; }
void virtio_tablet_debug(int*status,int*qsize,int*qenable,int*used,int*avail){
    *status=common_cfg?common_cfg[0x14]:-1;
    *qsize=common_cfg?cfg_rd16(0x18):-1;
    *qenable=common_cfg?cfg_rd16(0x1C):-1;
    *used=tablet_present?*used_idx():-1;
    *avail=avail_shadow;
}

void virtio_tablet_poll(void) {
    if (!tablet_present) return;
    *(volatile u16 *)notify_cfg = 0;   /* kick: buffers are posted */
    int dirty = 0;
    while (*used_idx() != used_shadow) {
        u32 id = used_ring()[(used_shadow % QUEUE_SIZE) * 2];
        used_shadow++;
        if (id >= QUEUE_SIZE) continue;
        struct vevent e = event_bufs[id];
        tablet_events++;
        if (e.type == 0x03 && e.code == 0 && e.value <= 32767) {
            abs_x = (int)e.value; dirty = 1;
        } else if (e.type == 0x03 && e.code == 1 && e.value <= 32767) {
            abs_y = (int)e.value; dirty = 1;
        } else if (e.type == 0x01 && e.code >= 0x110 && e.code <= 0x112) {
            int bit = 1 << (e.code - 0x110);
            if (e.value) abs_buttons |= bit;
            else abs_buttons &= ~bit;
            dirty = 1;
        } else if (e.type == 0x00) {                    /* SYN: flush */
            if (dirty) {
                gui_mouse_abs_event(abs_x, abs_y, abs_buttons);
                dirty = 0;
            }
        }
        post_buffer((int)id);
    }
    if (dirty) {
        gui_mouse_abs_event(abs_x, abs_y, abs_buttons);
        barrier();
        *(volatile u16 *)notify_cfg = 0;
    }
}
