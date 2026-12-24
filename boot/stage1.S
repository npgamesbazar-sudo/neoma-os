/* Noema stage-1 boot sector: load stage 2 (16 sectors from LBA 1) to 0x8000.
 * Linked at 0x7C00, exactly 512 bytes with 0xAA55 signature. */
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

    movw $msg, %si
1:  lodsb
    testb %al, %al
    jz 2f
    movb $0x0E, %ah
    int $0x10
    jmp 1b
2:
    /* BIOS LBA extensions read: DAP describes 16 sectors -> 0x0800:0x0000 */
    movb boot_drive, %dl
    movw $dap, %si
    movb $0x42, %ah
    int $0x13
    jc disk_error

    movb boot_drive, %dl
    ljmp $0x0000, $0x8000

disk_error:
    movb $'E', %al
    movb $0x0E, %ah
    int $0x10
3:  hlt
    jmp 3b

msg: .asciz "Noema\r\n"
boot_drive: .byte 0
    .balign 4
dap:
    .byte 16          /* packet size */
    .byte 0
    .word 16          /* sector count */
    .word 0x0000      /* offset */
    .word 0x0800      /* segment -> 0x8000 */
    .long 1           /* LBA low */
    .long 0           /* LBA high */

    .org 510
    .word 0xAA55

    .section .note.GNU-stack,"",@progbits
