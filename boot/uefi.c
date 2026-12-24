/* Noema UEFI loader (x86-64): a minimal EFI application that hands the
 * existing 32-bit kernel the same boot_info contract the BIOS stage2
 * provides: e820-style map at 0x1000, boot_info at 0x0500, kernel at
 * 0x100000, GOP framebuffer described as lfb/pitch/width/height/bpp.
 * The kernel binary is embedded in this application (.incbin), so the
 * ESP needs exactly one file: EFI/BOOT/BOOTX64.EFI. The Noema data
 * disk (object store + model store) stays on the primary IDE disk,
 * exactly as with BIOS boot.
 *
 * Transition: ExitBootServices, load a flat 32-bit GDT, far-jump into
 * a 32-bit compatibility segment, disable paging + PAE + EFER.LME,
 * set the stack stage2 would set, jump to the kernel with ebx=0x0500.
 * No Secure Boot verification is claimed: this loader is unsigned;
 * firmware Secure Boot would need it signed with an enrolled key. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef u64 efi_status;
typedef void *efi_handle;

#define EFI_SUCCESS 0
#define ALLOCATE_ADDRESS 2
#define LOADER_DATA 2
#define CONVENTIONAL 7

struct efi_table_header { u64 sig; u32 rev, size, crc, reserved; };
typedef efi_status (*efi_locate_protocol)(void *guid, void *reg, void **iface);
typedef efi_status (*efi_allocate_pages)(u32 type, u32 mem_type, u64 pages, u64 *addr);
typedef efi_status (*efi_get_memory_map)(u64 *size, void *map, u64 *key,
                                         u64 *desc_size, u32 *desc_ver);
typedef efi_status (*efi_exit_boot_services)(efi_handle image, u64 key);
typedef efi_status (*efi_allocate_pool)(u32 type, u64 size, void **buf);
typedef efi_status (*efi_free_pool)(void *buf);

struct efi_boot_services {
    struct efi_table_header hdr;
    void *raise_tpl, *restore_tpl;
    efi_allocate_pages allocate_pages;
    void *free_pages;
    efi_get_memory_map get_memory_map;
    efi_allocate_pool allocate_pool;
    efi_free_pool free_pool;
    void *create_event, *set_timer, *wait_for_event, *signal_event;
    void *close_event, *check_event, *install_protocol, *reinstall_protocol;
    void *uninstall_protocol, *handle_protocol, *reserved;
    void *register_protocol_notify, *locate_handle, *locate_device_path;
    void *install_config_table, *load_image, *start_image, *exit;
    void *unload_image;
    efi_exit_boot_services exit_boot_services;
    void *get_next_monotonic, *stall, *set_watchdog;
    void *connect_controller, *disconnect_controller;
    void *open_protocol, *close_protocol, *open_protocol_info;
    void *protocols_per_handle, *locate_handle_buffer;
    efi_locate_protocol locate_protocol;
};

struct efi_system_table {
    struct efi_table_header hdr;
    u16 *firmware_vendor;
    u32 firmware_revision, pad;
    efi_handle console_in_handle;
    void *con_in;
    efi_handle console_out_handle;
    void *con_out;
    efi_handle standard_error_handle;
    void *std_err;
    void *runtime_services;
    struct efi_boot_services *boot_services;
    u64 number_of_table_entries;
    void *configuration_table;
};

struct gop_mode_info {
    u32 version, width, height, pixel_format;
    u32 red_mask, green_mask, blue_mask, reserved_mask;
    u32 pixels_per_scanline;
};
struct gop_mode {
    u32 max_mode, mode;
    struct gop_mode_info *info;
    u64 size_of_info;
    u64 frame_buffer_base;
    u64 frame_buffer_size;
};
struct gop {
    void *query_mode, *set_mode, *blt;
    struct gop_mode *mode;
};
/* EFI_GRAPHICS_OUTPUT_PROTOCOL_GUID */
static const u8 gop_guid[16] = {
    0xde, 0xa9, 0x42, 0x90, 0xdc, 0x23, 0x38, 0x4a,
    0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a
};

extern const u8 kernel_blob_start[], kernel_blob_end[];

/* boot_info layout must match kernel/kernel.h */
struct boot_info {
    u32 magic, mem_map_count, mem_map_addr, lfb, pitch;
    u32 width, height, bpp, boot_drive;
};
struct e820_entry { u32 base_lo, base_hi, len_lo, len_hi, type, acpi; };

static void mem_set(void *dst, u8 v, u64 n) {
    u8 *d = dst; while (n--) *d++ = v;
}
static void mem_copy(void *dst, const void *src, u64 n) {
    u8 *d = dst; const u8 *s = src; while (n--) *d++ = *s++;
}

/* Flat GDT for the 32-bit kernel entry (same descriptors as stage2). */
static const u64 gdt[3] = {
    0x0000000000000000ULL,
    0x00CF9A000000FFFFULL,   /* 0x08 flat 4 GiB code */
    0x00CF92000000FFFFULL    /* 0x10 flat 4 GiB data */
};
struct __attribute__((packed)) gdtr { u16 limit; u64 base; };

/* 32-bit landing pad: paging off, PAE off, long mode off, then jump.
 * Entered via far return into selector 0x08 while still in long mode
 * (compatibility mode); identity mapping from firmware still active
 * until paging is disabled. */
__asm__(
    ".section .text\n"
    ".globl noema_uefi_enter32\n"
    "noema_uefi_enter32:\n"
    ".code32\n"
    "    cli\n"
    "    movw $0x10, %ax\n"
    "    movw %ax, %ds\n"
    "    movw %ax, %es\n"
    "    movw %ax, %ss\n"
    "    movw %ax, %fs\n"
    "    movw %ax, %gs\n"
    "    movl %cr0, %eax\n"
    "    andl $0x7FFFFFFF, %eax\n"      /* PG off */
    "    movl %eax, %cr0\n"
    "    movl %cr4, %eax\n"
    "    andl $0xFFFFFFCF, %eax\n"      /* PAE+PGE off */
    "    movl %eax, %cr4\n"
    "    movl $0xC0000080, %ecx\n"      /* EFER */
    "    rdmsr\n"
    "    andl $0xFFFFF6FF, %eax\n"      /* LME + NXE off */
    "    wrmsr\n"
    "    movl $0x9F000, %esp\n"
    "    movl $0x0500, %ebx\n"
    "    movl $0x100000, %eax\n"
    "    jmp *%eax\n"
    ".code64\n"
);

efi_status efi_main(efi_handle image, struct efi_system_table *st) {
    struct efi_boot_services *bs = st->boot_services;

    /* Reserve the kernel's home at 1 MiB before firmware uses it. */
    u64 kernel_addr = 0x100000;
    u64 kernel_len = (u64)(kernel_blob_end - kernel_blob_start);
    u64 kernel_pages = (kernel_len + 0xFFF) >> 12;
    if (kernel_pages < 144) kernel_pages = 144;   /* full 576 KiB slot */
    efi_status rc = bs->allocate_pages(ALLOCATE_ADDRESS, LOADER_DATA,
                                       kernel_pages, &kernel_addr);
    if (rc != EFI_SUCCESS) return rc;
    mem_set((void *)kernel_addr, 0, kernel_pages << 12);
    mem_copy((void *)kernel_addr, kernel_blob_start, kernel_len);

    /* GOP framebuffer (prefer current mode; BGRX is what the kernel's
     * 0xRRGGBB u32 pixels assume, matching VESA 32bpp layout). */
    struct boot_info *bi = (struct boot_info *)0x0500;
    mem_set(bi, 0, 64);
    bi->magic = 0x42454F4E;             /* 'NOEB' */
    bi->mem_map_addr = 0x1000;
    bi->boot_drive = 0x80;
    struct gop *gop = 0;
    if (bs->locate_protocol((void *)gop_guid, 0, (void **)&gop) == EFI_SUCCESS
        && gop && gop->mode && gop->mode->info
        && gop->mode->frame_buffer_base < 0x100000000ULL) {
        struct gop_mode_info *info = gop->mode->info;
        if (info->pixel_format <= 1 && info->width >= 640 && info->height >= 480) {
            bi->lfb = (u32)gop->mode->frame_buffer_base;
            bi->pitch = info->pixels_per_scanline * 4;
            bi->width = info->width;
            bi->height = info->height;
            bi->bpp = 32;
        }
    }

    /* Memory map -> e820 entries. Only ConventionalMemory is usable;
     * everything else (including this loader) is reserved, so the
     * kernel PMM can never hand out firmware or loader pages. Retry
     * loop because ExitBootServices invalidates the map key if the
     * map changes between GetMemoryMap and exit. */
    u8 *map = 0;
    u64 map_size = 0, map_key = 0, desc_size = 0;
    u32 desc_ver = 0;
    bs->get_memory_map(&map_size, 0, &map_key, &desc_size, &desc_ver);
    map_size += 4096;
    if (bs->allocate_pool(LOADER_DATA, map_size, (void **)&map) != EFI_SUCCESS)
        return 1;
    for (int attempt = 0; attempt < 4; attempt++) {
        u64 size = map_size;
        rc = bs->get_memory_map(&size, map, &map_key, &desc_size, &desc_ver);
        if (rc != EFI_SUCCESS) return rc;
        struct e820_entry *e820 = (struct e820_entry *)0x1000;
        u32 count = 0;
        for (u64 off = 0; off + desc_size <= size && count < 64; off += desc_size) {
            u8 *d = map + off;
            u32 type = *(u32 *)d;
            u64 base = *(u64 *)(d + 8);
            u64 pages = *(u64 *)(d + 24);
            if (base >= 0x100000000ULL || pages == 0) continue;
            u64 len = pages << 12;
            if (base + len > 0x100000000ULL) len = 0x100000000ULL - base;
            e820[count].base_lo = (u32)base;
            e820[count].base_hi = 0;
            e820[count].len_lo = (u32)len;
            e820[count].len_hi = (u32)(len >> 32);
            e820[count].type = (type == CONVENTIONAL) ? 1 : 2;
            e820[count].acpi = 1;
            count++;
        }
        bi->mem_map_count = count;
        rc = bs->exit_boot_services(image, map_key);
        if (rc == EFI_SUCCESS) break;
        if (attempt == 3) return rc;
    }

    /* Boot services are gone. Enter the 32-bit kernel. */
    __asm__ volatile("cli");
    struct gdtr gdtr = { sizeof(gdt) - 1, (u64)gdt };
    __asm__ volatile("lgdt %0" :: "m"(gdtr));
    extern void noema_uefi_enter32(void);
    __asm__ volatile(
        "pushq $0x08\n"
        "pushq %0\n"
        "lretq\n"
        :: "r"((u64)noema_uefi_enter32));
    for (;;) __asm__ volatile("hlt");
    return 0;
}
