/* Noema stage 2 (loaded at 0x8000, 8 KiB budget).
 * Jobs, in order (all BIOS work must precede the VESA mode set):
 *   1. enable A20
 *   2. collect the e820 memory map to 0x1000, boot_info struct at 0x0500
 *   3. load the kernel image (1152 sectors from LBA 17) to a low buffer
 *      at 0x10000, then copy it to 0x100000 in protected mode (the
 *      kernel outgrew conventional memory once models were embedded)
 *   4. set a 32bpp VESA linear-framebuffer mode (1024x768 preferred)
 *   5. enter 32-bit protected mode with flat segments, jump to the kernel
 * If VESA is unavailable the kernel falls back to VGA text mode. */
    .code16
    .globl _start
_start:
    cli
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw $0x7C00, %sp
    sti
    movb %dl, boot_drive

    movw $msg_load, %si
    call print

    /* ---- A20 via fast gate (port 0x92), preserving bit 0 ---- */
    inb $0x92, %al
    orb $0x02, %al
    andb $0xFE, %al
    outb %al, $0x92

    /* ---- zero boot_info at 0x0500, set magic 'NOEB' ---- */
    movw $0x0500, %di
    xorw %ax, %ax
    movw $32, %cx
    rep stosw
    movl $0x42454F4E, 0x0500        /* 'NOEB' little-endian */
    movzbw boot_drive, %ax
    movw %ax, 0x0520                /* boot_info.boot_drive (offset 32) */

    /* ---- e820 memory map -> 0x1000 ---- */
    xorw %ax, %ax
    movw %ax, %es
    movw $0x1000, %di
    xorl %ebx, %ebx
    xorw %bp, %bp                   /* entry count */
e820_loop:
    movl $0x0000E820, %eax
    movl $0x534D4150, %edx          /* 'SMAP' */
    movl $24, %ecx
    int $0x15
    jc e820_done
    cmpl $0x534D4150, %eax
    jne e820_done
    testl %ecx, %ecx
    jz e820_next
    incw %bp
    addw $24, %di
    cmpw $64, %bp
    jae e820_done
e820_next:
    testl %ebx, %ebx
    jnz e820_loop
e820_done:
    movw %bp, 0x0504                /* mem_map_count */
    movl $0x1000, 0x0508            /* mem_map_addr */

    /* ---- load kernel: 36 chunks x 32 sectors, LBA 17 -> 0x10000 ---- */
    movw $36, %bp
load_loop:
    movb boot_drive, %dl
    movw $dap, %si
    movb $0x42, %ah
    int $0x13
    jc disk_error
    addw $0x0400, dap_seg           /* +16 KiB */
    addl $32, dap_lba
    decw %bp
    jnz load_loop

    /* ---- VESA: scan modes 0x100..0x1FF for a 32bpp linear framebuffer.
       Mode numbers vary by BIOS (SeaBIOS reports the classic 0x118 as
       24bpp and offers 1024x768x32 as 0x144), so never hardcode them.
       Prefer exactly 1024x768; else take the first suitable mode. ---- */
    movw $0x0100, scan_mode
scan_loop:
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw $0x2000, %di
    movw scan_mode, %cx
    movw $0x4F01, %ax
    int $0x10
    cmpw $0x004F, %ax
    jne scan_next
    xorw %ax, %ax
    movw %ax, %ds
    cmpb $32, 0x2019                /* 32 bits per pixel */
    jne scan_next
    cmpl $0, 0x2028                 /* linear framebuffer present */
    je scan_next
    cmpw $800, 0x2012               /* width 800..1920 */
    jb scan_next
    cmpw $1920, 0x2012
    ja scan_next
    cmpw $600, 0x2014               /* height >= 600 */
    jb scan_next
    cmpw $1024, 0x2012
    jne scan_fallback
    cmpw $768, 0x2014
    jne scan_fallback
    movw scan_mode, %ax             /* exact match: take it */
    movw %ax, best_mode
    jmp scan_done
scan_fallback:
    cmpw $0, best_mode
    jne scan_next
    movw scan_mode, %ax
    movw %ax, best_mode
scan_next:
    incw scan_mode
    cmpw $0x0200, scan_mode
    jb scan_loop
scan_done:
    cmpw $0, best_mode
    je pm_enter                     /* no suitable VESA: text fallback */
    movw best_mode, %cx
    call try_vesa
    jc pm_enter
vesa_ok:
    xorw %ax, %ax
    movw %ax, %ds
    /* mode info block at 0x2000: pitch +0x10, width +0x12, height +0x14,
       bpp +0x19, physbase +0x28 */
    movl 0x2028, %eax
    movl %eax, 0x050C               /* lfb */
    movzwl 0x2010, %eax
    movl %eax, 0x0510               /* pitch */
    movzwl 0x2012, %eax
    movl %eax, 0x0514               /* width */
    movzwl 0x2014, %eax
    movl %eax, 0x0518               /* height */
    movzbw 0x2019, %ax
    movw %ax, 0x051C                /* bpp */

pm_enter:
    cli
    xorw %ax, %ax
    movw %ax, %ds
    .byte 0x0F, 0x01, 0x16          /* lgdt [gdt_desc] */
    .word gdt_desc
    movl %cr0, %eax
    orl $1, %eax
    movl %eax, %cr0
    .byte 0x66, 0xEA                /* ljmp $0x08, $pm_entry (32-bit) */
    .long pm_entry
    .word 0x0008

    .code32
pm_entry:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw %ax, %fs
    movw %ax, %gs
    movl $0x9F000, %esp
    /* relocate kernel buffer 0x10000 -> 0x100000 (576 KiB) */
    movl $0x10000, %esi
    movl $0x100000, %edi
    movl $147456, %ecx              /* dwords */
    cld
    rep movsl
    movl $0x0500, %ebx              /* boot_info pointer for the kernel */
    movl $0x100000, %eax
    jmp *%eax

    .code16
/* try_vesa: CX = mode. Returns carry clear on success (mode set). */
try_vesa:
    pushw %cx
    xorw %ax, %ax
    movw %ax, %ds
    movw %ax, %es
    movw $0x2000, %di
    movw $0x4F01, %ax
    int $0x10
    cmpw $0x004F, %ax
    jne vesa_fail
    xorw %ax, %ax
    movw %ax, %ds
    cmpb $32, 0x2019                /* bits per pixel */
    jne vesa_fail
    cmpl $0, 0x2028                 /* linear framebuffer present */
    je vesa_fail
    popw %bx
    orw $0x4000, %bx                /* request linear framebuffer */
    movw $0x4F02, %ax
    int $0x10
    cmpw $0x004F, %ax
    jne vesa_fail2
    clc
    ret
vesa_fail:
    popw %cx
vesa_fail2:
    stc
    ret

print:
    lodsb
    testb %al, %al
    jz 1f
    movb $0x0E, %ah
    int $0x10
    jmp print
1:  ret

disk_error:
    movw $msg_err, %si
    call print
2:  hlt
    jmp 2b

msg_load: .asciz "Loading Noema kernel...\r\n"
msg_err:  .asciz "Disk read error\r\n"
boot_drive: .byte 0
scan_mode: .word 0
best_mode: .word 0
    .balign 4
dap:
    .byte 16
    .byte 0
    .word 32                        /* sectors per chunk */
    .word 0x0000                    /* offset */
dap_seg:
    .word 0x1000                    /* segment -> 0x10000, +0x400 per chunk */
dap_lba:
    .long 17
    .long 0

    .balign 8
gdt:
    .quad 0x0000000000000000        /* null */
    .quad 0x00CF9A000000FFFF        /* 0x08: flat 4 GiB code */
    .quad 0x00CF92000000FFFF        /* 0x10: flat 4 GiB data */
gdt_end:
gdt_desc:
    .word gdt_end - gdt - 1
    .long gdt

    .section .note.GNU-stack,"",@progbits
