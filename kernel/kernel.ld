/* Noema kernel: flat binary relocated by stage 2 to physical 0x100000.
 * Budget: 1152 sectors = 576 KiB (enforced by the Makefile). */
ENTRY(_start)
SECTIONS
{
    . = 0x100000;
    .text : {
        *(.text*)
    }
    .rodata : {
        *(.rodata*)
    }
    .data : {
        *(.data*)
    }
    .bss : {
        __bss_start = .;
        *(.bss*)
        *(COMMON)
        __bss_end = .;
    }
    kernel_end = .;
    ASSERT(kernel_end <= 0x1400000,
           "kernel BSS overlaps heap at 20 MiB")
    /DISCARD/ : {
        *(.note*)
        *(.eh_frame*)
        *(.comment)
    }
}
