/* Modern storage backends behind the existing ata_* interface:
 * AHCI/SATA (DMA, PRDT, polling completion) and virtio-blk (legacy
 * PCI virtqueue). The object store, model store, installer and
 * signed updates keep calling ata_read/ata_write; drivers.c
 * dispatches here when no IDE disk is present. Drive 0 = first disk
 * on the backend, drive 1 = second (installer/update target).
 * DMA buffers are identity-mapped kernel memory; transfer sizes are
 * bounded by the caller's u8 sector count and chunked to 32. */
#include "kernel.h"

static void barrier(void) { __asm__ volatile("" ::: "memory"); }

/* ---------------- AHCI ---------------- */
#define AHCI_MAX_DISKS 2
struct ahci_disk {
    int present;
    int port;
    u32 sectors;
    char model[44];
};
static volatile u32 *ahci_abar;
static struct ahci_disk ahci_disks[AHCI_MAX_DISKS];
static int ahci_count;
static u8 ahci_cmdlist[1024] __attribute__((aligned(1024)));
static u8 ahci_fis[256] __attribute__((aligned(256)));
static u8 ahci_cmdtable[512] __attribute__((aligned(128)));

static volatile u32 *ahci_port_regs(int port) {
    return (volatile u32 *)((u8 *)ahci_abar + 0x100 + port * 0x80);
}
#define PR_CLB   0x00
#define PR_FB    0x08
#define PR_IS    0x10
#define PR_CMD   0x18
#define PR_TFD   0x20
#define PR_SIG   0x24
#define PR_SSTS  0x28
#define PR_SERR  0x30
#define PR_CI    0x38

static int ahci_port_start(int port) {
    volatile u32 *pr = ahci_port_regs(port);
    /* stop command engine */
    pr[PR_CMD / 4] &= ~1u;                              /* ST off */
    for (int i = 0; i < 500000 && (pr[PR_CMD / 4] & (1u << 15)); i++) {}
    pr[PR_CMD / 4] &= ~(1u << 4);                       /* FRE off */
    for (int i = 0; i < 500000 && (pr[PR_CMD / 4] & (1u << 14)); i++) {}
    memset(ahci_cmdlist, 0, sizeof ahci_cmdlist);
    memset(ahci_fis, 0, sizeof ahci_fis);
    pr[PR_CLB / 4] = (u32)ahci_cmdlist;
    pr[PR_CLB / 4 + 1] = 0;
    pr[PR_FB / 4] = (u32)ahci_fis;
    pr[PR_FB / 4 + 1] = 0;
    pr[PR_SERR / 4] = 0xFFFFFFFFu;
    pr[PR_IS / 4] = 0xFFFFFFFFu;
    barrier();
    pr[PR_CMD / 4] |= (1u << 4) | (1u << 1);            /* FRE + SUD */
    pr[PR_CMD / 4] |= 1u;                               /* ST */
    return 0;
}

/* One ATA command via slot 0. data may be NULL when bytes==0. */
static int ahci_command(int port, u8 cmd, u32 lba, u16 count,
                        void *data, u32 bytes, int write) {
    volatile u32 *pr = ahci_port_regs(port);
    for (int i = 0; i < 1000000; i++)
        if (!(pr[PR_TFD / 4] & 0x88)) break;            /* BSY|DRQ clear */
        else if (i == 999999) return -1;
    memset(ahci_cmdtable, 0, sizeof ahci_cmdtable);
    u8 *fis = ahci_cmdtable;
    fis[0] = 0x27;                                      /* H2D */
    fis[1] = 0x80;                                      /* command bit */
    fis[2] = cmd;
    fis[4] = (u8)lba;
    fis[5] = (u8)(lba >> 8);
    fis[6] = (u8)(lba >> 16);
    fis[7] = 0x40;                                      /* LBA mode */
    fis[8] = (u8)(lba >> 24);
    fis[12] = (u8)count;
    fis[13] = (u8)(count >> 8);
    u32 prdtl = 0;
    if (bytes) {
        prdtl = 1;
        u32 *prdt = (u32 *)(ahci_cmdtable + 128);
        prdt[0] = (u32)data;
        prdt[1] = 0;
        prdt[2] = 0;
        prdt[3] = (bytes - 1) | (1u << 31);
    }
    u32 *hdr = (u32 *)ahci_cmdlist;
    hdr[0] = 5 | (write ? (1u << 6) : 0) | (prdtl << 16);
    hdr[1] = 0;
    hdr[2] = (u32)ahci_cmdtable;
    hdr[3] = 0;
    pr[PR_IS / 4] = 0xFFFFFFFFu;
    barrier();
    pr[PR_CI / 4] = 1;
    for (int i = 0; i < 5000000; i++) {
        if (!(pr[PR_CI / 4] & 1)) {
            return (pr[PR_IS / 4] & (1u << 30)) ? -1 : 0;  /* TFES */
        }
    }
    return -1;
}

static int ahci_identify(struct ahci_disk *disk) {
    static u8 id[512] __attribute__((aligned(16)));
    memset(id, 0, sizeof id);
    if (ahci_command(disk->port, 0xEC, 0, 0, id, 512, 0) != 0) return -1;
    u16 *w = (u16 *)id;
    int j = 0;
    for (int i = 27; i < 47; i++) {
        disk->model[j++] = (char)(w[i] >> 8);
        disk->model[j++] = (char)(w[i] & 0xFF);
    }
    disk->model[j] = 0;
    while (j > 0 && disk->model[j - 1] == ' ') disk->model[--j] = 0;
    u32 sectors = ((u32)w[61] << 16) | w[60];
    u32 sectors48 = (u32)w[100] | ((u32)w[101] << 16);
    if (sectors48) sectors = sectors48;
    disk->sectors = sectors;
    return sectors ? 0 : -1;
}

static int ahci_init(void) {
    ahci_count = 0;
    for (int bus = 0; bus < 4; bus++)
        for (int dev = 0; dev < 32; dev++)
            for (int func = 0; func < 8; func++) {
                u32 id = pci_read32(bus, dev, func, 0);
                if ((id & 0xFFFF) == 0xFFFF) continue;
                u32 cls = pci_read32(bus, dev, func, 0x08);
                if ((cls >> 8) != 0x010601) continue;   /* mass storage/SATA/AHCI */
                u32 bar5 = pci_read32(bus, dev, func, 0x24);
                if (!bar5 || (bar5 & 1)) continue;
                u32 cmd = pci_read32(bus, dev, func, 0x04);
                pci_write32(bus, dev, func, 0x04, cmd | 0x06);  /* MEM + bus master */
                ahci_abar = (volatile u32 *)(bar5 & ~0xFu);
                paging_map_mmio((u32)ahci_abar);
                ahci_abar[0x04 / 4] |= (1u << 31);      /* GHC.AE */
                u32 pi = ahci_abar[0x0C / 4];
                for (int port = 0; port < 32 && ahci_count < AHCI_MAX_DISKS; port++) {
                    if (!(pi & (1u << port))) continue;
                    volatile u32 *pr = ahci_port_regs(port);
                    u32 ssts = pr[PR_SSTS / 4];
                    if ((ssts & 0x0F) != 3) continue;   /* device present + PHY up */
                    if (pr[PR_SIG / 4] != 0x00000101u) continue;  /* SATA disk */
                    struct ahci_disk *disk = &ahci_disks[ahci_count];
                    disk->port = port;
                    disk->present = 1;
                    ahci_port_start(port);
                    if (ahci_identify(disk) == 0) ahci_count++;
                    else disk->present = 0;
                }
                return ahci_count ? 0 : -1;
            }
    return -1;
}

static int ahci_xfer(int drive, u32 lba, u8 count, void *buf, int write) {
    if (drive >= ahci_count) return -1;
    int port = ahci_disks[drive].port;
    u8 *p = buf;
    for (u32 done = 0; done < count;) {
        u32 chunk = count - done > 32 ? 32 : count - done;
        int rc = ahci_command(port, write ? 0x35 : 0x25, lba + done,
                              (u16)chunk, p + done * 512, chunk * 512, write);
        if (rc != 0) return -1;
        done += chunk;
    }
    if (write)
        ahci_command(port, 0xEA, 0, 0, 0, 0, 0);        /* FLUSH CACHE EXT */
    return 0;
}

/* ---------------- virtio-blk (legacy) ---------------- */
#define VBLK_QUEUE_MEM 16384
struct vblk_desc { u32 addr_lo, addr_hi, len; u16 flags, next; }
    __attribute__((packed));
static int vblk_present;
static u16 vblk_io;
static u32 vblk_sectors;
static u8 vblk_queue_mem[VBLK_QUEUE_MEM] __attribute__((aligned(4096)));
static int vblk_qsize;
static u16 vblk_avail_shadow, vblk_used_shadow;
struct vblk_req_hdr { u32 type; u32 reserved; u64 sector; }
    __attribute__((packed));
static struct vblk_req_hdr vblk_hdr __attribute__((aligned(16)));
static u8 vblk_status;

static int vblk_init(void) {
    u8 bus, dev, func;
    if (pci_find(0x1AF4, 0x1001, &bus, &dev, &func) != 0) return -1;
    u32 bar0 = pci_read32(bus, dev, func, 0x10);
    if (!(bar0 & 1)) return -1;
    vblk_io = (u16)(bar0 & ~3u);
    u32 cmd = pci_read32(bus, dev, func, 0x04);
    pci_write32(bus, dev, func, 0x04, cmd | 0x05);      /* IO + bus master */
    outb(vblk_io + 0x12, 0);                            /* reset */
    outb(vblk_io + 0x12, 1);                            /* ACK */
    outb(vblk_io + 0x12, 1 | 2);                        /* + DRIVER */
    outl(vblk_io + 0x04, 0);                            /* no features */
    outw(vblk_io + 0x0E, 0);                            /* queue 0 */
    vblk_qsize = inw(vblk_io + 0x0C);
    if (vblk_qsize <= 0 || vblk_qsize > 256) return -1;
    memset(vblk_queue_mem, 0, sizeof vblk_queue_mem);
    barrier();
    outl(vblk_io + 0x08, (u32)vblk_queue_mem >> 12);
    outb(vblk_io + 0x12, 1 | 2 | 4);                    /* DRIVER_OK */
    /* capacity at config offset 0x14 (u64 sectors) */
    vblk_sectors = inl(vblk_io + 0x14);
    vblk_present = vblk_sectors > 0;
    return vblk_present ? 0 : -1;
}

static int vblk_xfer(u32 lba, u8 count, void *buf, int write) {
    if (!vblk_present) return -1;
    struct vblk_desc *desc = (struct vblk_desc *)vblk_queue_mem;
    u32 avail_off = 16 * (u32)vblk_qsize;
    volatile u16 *avail_idx = (volatile u16 *)(vblk_queue_mem + avail_off + 2);
    volatile u16 *avail_ring = (volatile u16 *)(vblk_queue_mem + avail_off + 4);
    u32 used_off = (avail_off + 6 + 2 * (u32)vblk_qsize + 4095) & ~4095u;
    volatile u16 *used_idx = (volatile u16 *)(vblk_queue_mem + used_off + 2);
    vblk_hdr.type = write ? 1 : 0;                      /* OUT=1, IN=0 */
    vblk_hdr.reserved = 0;
    vblk_hdr.sector = lba;
    vblk_status = 0xFF;
    desc[0].addr_lo = (u32)&vblk_hdr; desc[0].addr_hi = 0;
    desc[0].len = 16; desc[0].flags = 1; desc[0].next = 1;
    desc[1].addr_lo = (u32)buf; desc[1].addr_hi = 0;
    desc[1].len = (u32)count * 512;
    desc[1].flags = 1 | (write ? 0 : 2); desc[1].next = 2;
    desc[2].addr_lo = (u32)&vblk_status; desc[2].addr_hi = 0;
    desc[2].len = 1; desc[2].flags = 2; desc[2].next = 0;
    barrier();
    avail_ring[vblk_avail_shadow % vblk_qsize] = 0;
    barrier();
    vblk_avail_shadow++;
    *avail_idx = vblk_avail_shadow;
    barrier();
    outw(vblk_io + 0x10, 0);                            /* notify */
    for (int i = 0; i < 5000000; i++) {
        if (*used_idx != vblk_used_shadow) {
            vblk_used_shadow = *used_idx;
            return vblk_status == 0 ? 0 : -1;
        }
    }
    return -1;
}

/* ---------------- backend dispatch ---------------- */
static int storage_backend;   /* 0 none, 1 AHCI, 2 virtio-blk */
int storage_init(void) {
    if (ahci_init() == 0) { storage_backend = 1; return 0; }
    if (vblk_init() == 0) { storage_backend = 2; return 0; }
    storage_backend = 0;
    return -1;
}
int storage_present(void) { return storage_backend != 0; }
const char *storage_name(void) {
    return storage_backend == 1 ? "AHCI/SATA" :
           storage_backend == 2 ? "virtio-blk" : "IDE";
}
const char *storage_model(void) {
    if (storage_backend == 1 && ahci_count) return ahci_disks[0].model;
    if (storage_backend == 2) return "virtio-blk disk";
    return "(none)";
}
u32 storage_sectors(int drive) {
    if (storage_backend == 1)
        return drive < ahci_count ? ahci_disks[drive].sectors : 0;
    if (storage_backend == 2)
        return drive == 0 ? vblk_sectors : 0;
    return 0;
}
int storage_read(int drive, u32 lba, u8 count, void *buf) {
    if (storage_backend == 1) return ahci_xfer(drive, lba, count, buf, 0);
    if (storage_backend == 2)
        return drive == 0 ? vblk_xfer(lba, count, buf, 0) : -1;
    return -1;
}
int storage_write(int drive, u32 lba, u8 count, const void *buf) {
    if (storage_backend == 1)
        return ahci_xfer(drive, lba, count, (void *)buf, 1);
    if (storage_backend == 2)
        return drive == 0 ? vblk_xfer(lba, count, (void *)buf, 1) : -1;
    return -1;
}
