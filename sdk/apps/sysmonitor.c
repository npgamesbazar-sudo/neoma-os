/* System monitor: samples pid, uptime ticks, fuel and linear memory
 * pages over a few seconds. Read-only, no special capability. */
#include "noema.h"

NOEMA_MAIN {
    noema_print_str("[sysmonitor] cell pid=");
    noema_print_int(noema_getpid());
    noema_print_str(" memory pages=");
    noema_print_int(__builtin_wasm_memory_size(0));
    noema_print_str("\n");
    int start = noema_ticks();
    for(int i=0;i<3;i++){
        noema_print_str("[sysmonitor] uptime ticks=");
        noema_print_int(noema_ticks());
        noema_print_str(" elapsed=");
        noema_print_int(noema_ticks()-start);
        noema_print_str(" fuel remaining=");
        noema_print_int(noema_fuel_remaining());
        noema_print_str("\n");
        if(i<2) noema_sleep(50);
    }
    char buf[128];
    int n = noema_obj_read("roadmap", 7, buf, (int)sizeof(buf)-1);
    noema_print_str("[sysmonitor] roadmap object readable: ");
    noema_print_str(n>0?"yes\n":"no\n");
    return 0;
}
