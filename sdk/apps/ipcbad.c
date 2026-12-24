/* IPC security fixture: oversized message, terminated/unknown endpoint,
 * receive timeout. Expects exact error codes; exits 0 only if all match.
 * Needs IPC capability (the diag grants it temporarily). */
#include "noema.h"

NOEMA_MAIN {
    char big[200];
    for(int i=0;i<200;i++) big[i]='x';
    int fails=0;

    int rc = noema_ipc_send(noema_getpid(), big, 200);
    noema_print_str("[ipcbad] oversized send rc=");
    noema_print_int(rc);
    noema_print_str(rc==NOEMA_TOO_LARGE?" (too large, as designed)\n":" (WRONG)\n");
    if(rc!=NOEMA_TOO_LARGE) fails++;

    rc = noema_ipc_send(9999, "hello", 5);
    noema_print_str("[ipcbad] send to dead endpoint rc=");
    noema_print_int(rc);
    noema_print_str(rc==NOEMA_NOT_FOUND?" (not found, as designed)\n":" (WRONG)\n");
    if(rc!=NOEMA_NOT_FOUND) fails++;

    char buf[64];
    rc = noema_ipc_recv(buf, (int)sizeof(buf), 10);
    noema_print_str("[ipcbad] recv with empty queue rc=");
    noema_print_int(rc);
    noema_print_str(rc==0?" (timeout, as designed)\n":" (WRONG)\n");
    if(rc!=0) fails++;

    /* queue-full: fill own queue (depth 8), ninth send must refuse */
    int sent=0;
    for(int i=0;i<12;i++){
        if(noema_ipc_send(noema_getpid(),"m",1)==0) sent++;
        else break;
    }
    noema_print_str("[ipcbad] self-queue accepted ");
    noema_print_int(sent);
    noema_print_str(" messages before full\n");
    if(sent!=8) fails++;
    for(int i=0;i<sent;i++) noema_ipc_recv(buf,(int)sizeof(buf),0);

    return fails?1:0;
}
