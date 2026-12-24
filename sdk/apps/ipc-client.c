/* IPC client: finds ipc-server by name, sends a ping, prints the pong,
 * then tells the server to quit. Needs IPC capability. */
#include "noema.h"

NOEMA_MAIN {
    int server = noema_ipc_find("ipc-server", 10);
    if(server == NOEMA_DENIED){
        noema_print_str("[ipc-client] ipc denied: 'grant app ipc 120'\n");
        return 3;
    }
    if(server < 0){
        noema_print_str("[ipc-client] no ipc-server running (wasm start ipc-server)\n");
        return 2;
    }
    noema_print_str("[ipc-client] server is cell ");
    noema_print_int(server);
    noema_print_str(", sending ping\n");
    const char *msg="ping from client";
    int rc = noema_ipc_send(server, msg, noema_strlen(msg));
    if(rc!=0){
        noema_print_str("[ipc-client] send failed rc=");
        noema_print_int(rc);
        noema_print_str("\n");
        return 1;
    }
    char buf[128];
    int n = noema_ipc_recv(buf, (int)sizeof(buf)-1, 1000);
    if(n<=0){
        noema_print_str("[ipc-client] no reply (timeout)\n");
        return 1;
    }
    buf[n]=0;
    noema_print_str("[ipc-client] reply from cell ");
    noema_print_int(noema_ipc_sender());
    noema_print_str(": ");
    noema_print(buf,n);
    noema_print_str("\n");
    noema_ipc_send(server, "quit", 4);
    return 0;
}
