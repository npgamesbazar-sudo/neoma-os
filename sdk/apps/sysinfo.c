/* Sysinfo: exercises several host interfaces - pid, time, object read,
 * sleep, fuel accounting. Needs only the default READ capability. */
#include "noema.h"

NOEMA_MAIN {
    char buf[256];
    int start = noema_ticks();
    noema_print_str("[sysinfo] cell pid=");
    noema_print_int(noema_getpid());
    noema_print_str(" ticks=");
    noema_print_int(start);
    noema_print_str("\n");

    int n = noema_obj_read("welcome", 7, buf, (int)sizeof(buf)-1);
    if(n > 0){
        buf[n] = 0;
        noema_print_str("[sysinfo] read object 'welcome': ");
        noema_print_int(n);
        noema_print_str(" bytes, starts with: ");
        int line = 0;
        while(line < n && buf[line] != '\n') line++;
        noema_print(buf, line);
        noema_print_str("\n");
    } else {
        noema_print_str("[sysinfo] obj_read failed rc=");
        noema_print_int(n);
        noema_print_str("\n");
        return 1;
    }

    noema_sleep(20);   /* 200 ms */
    noema_print_str("[sysinfo] slept, elapsed ticks=");
    noema_print_int(noema_ticks() - start);
    noema_print_str(" fuel remaining=");
    noema_print_int(noema_fuel_remaining());
    noema_print_str("\n");
    return 0;
}
