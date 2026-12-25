/* ACPI: RSDP scan, RSDT/FADT parsing, S5 poweroff, reset register.
 * Works on both BIOS (SeaBIOS) and UEFI (OVMF) boots: both publish
 * an RSDP in low memory. Falls back to QEMU's legacy poweroff ports
 * and the 8042 reset pulse when ACPI tables are absent, and says so. */
#include "kernel.h"

static int acpi_found;
static u32 pm1a_cnt, pm1b_cnt;
static int slp_typa = -1, slp_typb = -1;
static u32 reset_port;
static u8 reset_value;
static char acpi_oem[8];

static u32 rd32(const u8 *p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
static int checksum_ok(const u8 *p, int len) {
    u8 sum = 0;
    for (int i = 0; i < len; i++) sum = (u8)(sum + p[i]);
    return sum == 0;
}

/* Parse an AML integer at p (BytePrefix/WordPrefix/DWordPrefix/raw). */
static int aml_int(const u8 *p, const u8 *end, int *value) {
    if (p >= end) return -1;
    if (*p == 0x0A && p + 1 < end) { *value = p[1]; return 2; }
    if (*p == 0x0B && p + 2 < end) { *value = p[1] | (p[2] << 8); return 3; }
    if (*p == 0x0C && p + 4 < end) { *value = (int)rd32(p + 1); return 5; }
    if (*p == 0x00) { *value = 0; return 1; }          /* ZeroOp */
    if (*p == 0x01) { *value = 1; return 1; }          /* OneOp */
    *value = *p;
    return 1;
}

static void parse_s5(const u8 *dsdt, u32 len) {
    if (len < 36 || memcmp(dsdt, "DSDT", 4)) return;
    for (u32 i = 36; i + 8 < len; i++) {
        if (memcmp(dsdt + i, "_S5_", 4)) continue;
        const u8 *p = dsdt + i + 4;
        const u8 *end = dsdt + len;
        if (*p != 0x12) continue;                       /* PackageOp */
        p++;
        /* PkgLength: top two bits = extra bytes */
        int extra = (*p >> 6) & 3;
        p += 1 + extra;
        if (p >= end) return;
        p++;                                            /* NumElements */
        int used = aml_int(p, end, &slp_typa);
        if (used < 0) return;
        p += used;
        aml_int(p, end, &slp_typb);
        return;
    }
}

static void parse_fadt(const u8 *fadt, u32 len) {
    if (len < 116) return;
    u32 dsdt = rd32(fadt + 40);
    pm1a_cnt = rd32(fadt + 64);
    pm1b_cnt = rd32(fadt + 68);
    if (len >= 129) {
        u32 flags = rd32(fadt + 112);
        /* RESET_REG at 116: GAS {space, width, offset, access, addr64} */
        if ((flags & (1u << 10)) && fadt[116] == 1 /* system I/O */) {
            reset_port = rd32(fadt + 120);
            reset_value = fadt[128];
        }
    }
    if (dsdt) {
        const u8 *d = (const u8 *)dsdt;
        u32 dlen = rd32(d + 4);
        if (dlen > 36 && dlen < 4 * 1024 * 1024) parse_s5(d, dlen);
    }
}

int acpi_init(void) {
    acpi_found = 0;
    const u8 *rsdp = 0;
    /* EBDA first 1 KiB, then 0xE0000..0xFFFFF, 16-byte aligned */
    u16 ebda_seg; memcpy(&ebda_seg,(const void*)0x40E,2);
    u32 ebda = ((u32)ebda_seg) << 4;
    for (u32 base = ebda; base && base < ebda + 1024 && !rsdp; base += 16)
        if (!memcmp((const void *)base, "RSD PTR ", 8) &&
            checksum_ok((const u8 *)base, 20))
            rsdp = (const u8 *)base;
    for (u32 base = 0xE0000; base < 0x100000 && !rsdp; base += 16)
        if (!memcmp((const void *)base, "RSD PTR ", 8) &&
            checksum_ok((const u8 *)base, 20))
            rsdp = (const u8 *)base;
    if (!rsdp) return -1;
    memcpy(acpi_oem, rsdp + 9, 6);
    acpi_oem[6] = 0;
    u32 rsdt_addr = rd32(rsdp + 16);
    if (!rsdt_addr || rsdt_addr >= (1u<<30)) return -1;
    const u8 *rsdt = (const u8 *)rsdt_addr;
    if (memcmp(rsdt, "RSDT", 4)) return -1;
    u32 len = rd32(rsdt + 4);
    if (len < 36 || len > 65536) return -1;
    for (u32 off = 36; off + 4 <= len; off += 4) {
        const u8 *table = (const u8 *)rd32(rsdt + off);
        if (!table || (u32)table >= (1u<<30)) continue;
        if (!memcmp(table, "FACP", 4)) {
            parse_fadt(table, rd32(table + 4));
            acpi_found = 1;
        }
    }
    return acpi_found ? 0 : -1;
}

int acpi_present(void) { return acpi_found; }
const char *acpi_oem_id(void) { return acpi_oem[0] ? acpi_oem : "(none)"; }
int acpi_can_poweroff(void) { return acpi_found && pm1a_cnt && slp_typa >= 0; }

void acpi_poweroff(void) {
    cli();
    if (acpi_can_poweroff()) {
        outw((u16)pm1a_cnt, (u16)((slp_typa << 10) | (1 << 13)));
        if (pm1b_cnt && slp_typb >= 0)
            outw((u16)pm1b_cnt, (u16)((slp_typb << 10) | (1 << 13)));
    }
    /* QEMU legacy fallbacks (i440fx 0xB004, q35/newer 0x604) */
    outw(0x604, 0x2000);
    outw(0xB004, 0x2000);
    for (;;) __asm__ volatile("hlt");
}

void acpi_reboot(void) {
    cli();
    if (reset_port) outb((u16)reset_port, reset_value);
    /* 8042 keyboard-controller reset pulse */
    u8 good = 0x02;
    for (int i = 0; i < 100000 && (good & 0x02); i++) good = inb(0x64);
    outb(0x64, 0xFE);
    /* last resort: triple fault via null IDT */
    struct { u16 limit; u32 base; } __attribute__((packed)) null_idt = {0, 0};
    __asm__ volatile("lidt %0; int3" :: "m"(null_idt));
    for (;;) __asm__ volatile("hlt");
}
