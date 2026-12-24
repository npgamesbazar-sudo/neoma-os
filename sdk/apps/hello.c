/* Hello World for Noema: print, compute, exit code. */
#include "noema.h"

static int fib(int n){ return n<2 ? n : fib(n-1)+fib(n-2); }

NOEMA_MAIN {
    noema_print_str("hello from a WASM app in its own ring-3 cell\n");
    noema_print_str("fib(15) = ");
    noema_print_int(fib(15));
    noema_print_str("\n");
    return 0;
}
