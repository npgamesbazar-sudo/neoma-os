/* Intruder: uses only legal imports, but tries operations its principal
 * has no capability for. Expected: both denied with NOEMA_DENIED, app
 * exits cleanly, denials are in the audit journal. Granting the app a
 * capability (`grant app write 60`) changes the first result - try it. */
#include "noema.h"

NOEMA_MAIN {
    int rc = noema_obj_create("pwned", 5, "wasm was here", 13);
    noema_print_str("[intruder] obj_create rc=");
    noema_print_int(rc);
    noema_print_str(rc == NOEMA_DENIED ? " (denied, as designed)\n" : " (allowed)\n");

    rc = noema_net_ping();
    noema_print_str("[intruder] net_ping rc=");
    noema_print_int(rc);
    noema_print_str(rc == NOEMA_DENIED ? " (denied, as designed)\n" : " (allowed)\n");
    return 0;
}
