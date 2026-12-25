/* Embedded ring-3 user programs, built from user/*.c by the Makefile and
 * copied into each cell's private code pages at spawn time. */
    .section .rodata
    .balign 16
    .globl user_worker_start, user_worker_end
user_worker_start:
    .incbin "build/worker.ubin"
user_worker_end:
    .balign 16
    .globl user_sandbox_start, user_sandbox_end
user_sandbox_start:
    .incbin "build/sandbox.ubin"
user_sandbox_end:
    .balign 16
    .globl user_diagcell_start, user_diagcell_end
user_diagcell_start:
    .incbin "build/diagcell.ubin"
user_diagcell_end:

    .balign 16
    .globl user_wasmrt_start, user_wasmrt_end
user_wasmrt_start:
    .incbin "build/wasmrt.ubin"
user_wasmrt_end:

    .balign 16
    .globl user_ai_service_start, user_ai_service_end
user_ai_service_start:
    .incbin "build/ai_service.ubin"
user_ai_service_end:

    .balign 16
    .globl user_net_service_start, user_net_service_end
user_net_service_start:
    .incbin "build/net_service.ubin"
user_net_service_end:

    .balign 16
    .globl user_llm_service_start, user_llm_service_end
user_llm_service_start:
    .incbin "build/llm_service.ubin"
user_llm_service_end:

    .balign 16
    .globl user_embed_service_start, user_embed_service_end
user_embed_service_start:
    .incbin "build/embed_service.ubin"
user_embed_service_end:

    .section .note.GNU-stack,"",@progbits
