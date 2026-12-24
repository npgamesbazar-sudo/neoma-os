/* Memhog: asks for far more memory than its manifest limit, then writes
 * outside the linear memory cap. Expected: grow returns -1, the store
 * traps, the runtime reports a memory trap and the cell ends. */
#include "noema.h"

NOEMA_MAIN {
    int before = __builtin_wasm_memory_size(0);
    int grew = __builtin_wasm_memory_grow(0, 16);  /* +1 MiB: over the cap */
    noema_print_str("[memhog] memory pages=");
    noema_print_int(before);
    noema_print_str(" grow(16) returned ");
    noema_print_int(grew);
    noema_print_str("\n[memhog] writing at 200000 (outside the cap)...\n");
    volatile char *p = (volatile char *)200000;
    *p = 42;   /* out of bounds: trap */
    noema_print_str("[memhog] write succeeded - LIMIT BROKEN\n");
    return 1;
}
