/* Kernel entry + interrupt stubs.
 * The timer/yield stubs are the heart of preemptive scheduling: they save the
 * full register frame with pusha, ask sched_switch() (args in eax/edx, result
 * in eax - deliberately stack-neutral so a resumed task's frame is intact)
 * which task runs next, then restore that task's frame and iret into it. */
    .section .text
    .globl _start
_start:
    cld
    movl $0x9F000, %esp
    /* zero BSS (the flat binary on disk does not carry it) */
    movl $__bss_start, %edi
    movl $__bss_end, %ecx
    subl %edi, %ecx
    xorl %eax, %eax
    rep stosb
    movl $stack_top, %esp
    pushl %ebx                  /* boot_info* from stage 2 */
    call kmain
    cli
1:  hlt
    jmp 1b

/* ---- CPU exceptions 0..31 ---- */
.macro ISR_NOERR n
    .globl isr\n
isr\n:
    pushl $0
    pushl $\n
    jmp isr_common
.endm
.macro ISR_ERR n
    .globl isr\n
isr\n:
    pushl $\n
    jmp isr_common
.endm
ISR_NOERR 0
ISR_NOERR 1
ISR_NOERR 2
ISR_NOERR 3
ISR_NOERR 4
ISR_NOERR 5
ISR_NOERR 6
ISR_NOERR 7
ISR_ERR   8
ISR_NOERR 9
ISR_ERR   10
ISR_ERR   11
ISR_ERR   12
ISR_ERR   13
ISR_ERR   14
ISR_NOERR 15
ISR_NOERR 16
ISR_ERR   17
ISR_NOERR 18
ISR_NOERR 19
ISR_NOERR 20
ISR_NOERR 21
ISR_NOERR 22
ISR_NOERR 23
ISR_NOERR 24
ISR_NOERR 25
ISR_NOERR 26
ISR_NOERR 27
ISR_NOERR 28
ISR_NOERR 29
ISR_NOERR 30
ISR_NOERR 31
isr_common:
    pusha
    movl 32(%esp), %edx         /* int number */
    movl 36(%esp), %ecx         /* error code */
    movl %esp, %eax             /* frame pointer */
    call exception_entry        /* returns esp to resume (may switch cells) */
    movl %eax, %esp
    popa
    addl $8, %esp               /* int number + error code */
    /* Data segments must match the ring we iret to: cells run with
     * the user data selector (0x23), kernel with 0x10. Leaving the
     * kernel selector loaded in ring 3 faults on strict CPUs and
     * emulators (v86) even though QEMU tolerates it. */
    pushl %eax
    movl 8(%esp), %eax          /* saved CS */
    testl $3, %eax
    movw $0x10, %ax
    jz 1f
    movw $0x23, %ax
1:  movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    popl %eax
    iret

/* ---- IRQ0 timer: preemptive context switch ---- */
    .globl irq0_timer
irq0_timer:
    pushl $0
    pushl $0
    pusha
    movl %esp, %eax
    movl $1, %edx               /* is_timer = 1 */
    call sched_switch
    movl %eax, %esp
    popa
    addl $8, %esp
    pushl %eax
    movl 8(%esp), %eax
    testl $3, %eax
    movw $0x10, %ax
    jz 1f
    movw $0x23, %ax
1:  movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    popl %eax
    iret

/* ---- int 0x81: voluntary yield, same frame discipline ---- */
    .globl yield_stub
yield_stub:
    pushl $0
    pushl $0
    pusha
    movl %esp, %eax
    xorl %edx, %edx             /* is_timer = 0 */
    call sched_switch
    movl %eax, %esp
    popa
    addl $8, %esp
    pushl %eax
    movl 8(%esp), %eax
    testl $3, %eax
    movw $0x10, %ax
    jz 1f
    movw $0x23, %ax
1:  movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    popl %eax
    iret

/* ---- int 0x80: syscall gate for ring-3 cells (DPL 3) ---- */
    .globl syscall_stub
syscall_stub:
    pushl $0
    pushl $0
    pusha
    movl %esp, %eax
    call syscall_entry          /* returns esp to resume (may switch cells) */
    movl %eax, %esp
    popa
    addl $8, %esp
    pushl %eax
    movl 8(%esp), %eax
    testl $3, %eax
    movw $0x10, %ax
    jz 1f
    movw $0x23, %ax
1:  movw %ax, %ds
    movw %ax, %es
    movw %ax, %fs
    movw %ax, %gs
    popl %eax
    iret

/* ---- IRQ1 keyboard ---- */
    .globl irq1_keyboard
irq1_keyboard:
    pusha
    call keyboard_irq
    popa
    iret

/* ---- IRQ12 PS/2 mouse ---- */
    .globl irq12_mouse
irq12_mouse:
    pusha
    call mouse_irq
    popa
    iret

/* ---- IRQ4 serial: drain UART into the input queue ---- */
    .globl irq4_serial
irq4_serial:
    pusha
    call serial_irq
    popa
    iret

/* ---- all other IRQs: acknowledge and ignore ---- */
.macro IRQ_GENERIC n
    .globl irq\n
irq\n:
    pusha
    pushl $\n
    call irq_dispatch
    addl $4, %esp
    popa
    iret
.endm
IRQ_GENERIC 2
IRQ_GENERIC 3
IRQ_GENERIC 5
IRQ_GENERIC 6
IRQ_GENERIC 7
IRQ_GENERIC 8
IRQ_GENERIC 9
IRQ_GENERIC 10
IRQ_GENERIC 11
IRQ_GENERIC 12
IRQ_GENERIC 13
IRQ_GENERIC 14
IRQ_GENERIC 15

    .section .bss
    .balign 16
    .globl stack_bottom
    .globl stack_top
stack_bottom:
    .skip 65536
stack_top:

    .section .note.GNU-stack,"",@progbits
