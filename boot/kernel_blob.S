    .section .rodata
    .globl kernel_blob_start
    .globl kernel_blob_end
kernel_blob_start:
    .incbin "build/kernel.bin"
kernel_blob_end:
