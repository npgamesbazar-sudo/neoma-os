/* User cells link at USER_BASE and are copied into private code pages.
 * Code+rodata only: writable state lives on the stack or in the arena,
 * because code pages are mapped read-only. */
ENTRY(_start)
SECTIONS
{
    . = 0x40000000;
    .text : {
        *(.text._start)
        *(.text*)
    }
    .rodata : {
        *(.rodata*)
    }
    .data : {
        *(.data*)
    }
    .bss : {
        *(.bss*)
        *(COMMON)
    }
    /DISCARD/ : {
        *(.note*)
        *(.eh_frame*)
        *(.comment)
    }
}
