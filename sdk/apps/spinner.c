/* Spinner: infinite loop. Exists to prove fuel exhaustion and independent
 * termination (`wasm stop <pid>`) - it never exits on its own. */
#include "noema.h"

NOEMA_MAIN {
    noema_print_str("[spinner] looping forever; fuel or `wasm stop` ends me\n");
    volatile int acc = 0;
    for(;;) acc += 1;
    return acc;
}
