/* IPC server: waits for messages, replies "pong: <msg>", exits on "quit".
 * Needs IPC capability. Start it in the background:
 *   grant app ipc 120
 *   wasm start ipc-server
 *   wasm run ipc-client                                        */
#include "noema.h"

NOEMA_MAIN {
    char buf[128];
    noema_print_str("[ipc-server] pid=");
    noema_print_int(noema_getpid());
    noema_print_str(" waiting for messages\n");
    for(;;){
        int n = noema_ipc_recv(buf, (int)sizeof(buf)-1, 6000);
        if(n == NOEMA_DENIED){
            noema_print_str("[ipc-server] ipc denied: 'grant app ipc 120'\n");
            return 3;
        }
        if(n <= 0){ noema_print_str("[ipc-server] timeout, exiting\n"); return 0; }
        buf[n]=0;
        int from = noema_ipc_sender();
        noema_print_str("[ipc-server] from cell ");
        noema_print_int(from);
        noema_print_str(": ");
        noema_print(buf,n);
        noema_print_str("\n");
        if(n==4&&buf[0]=='q'&&buf[1]=='u'&&buf[2]=='i'&&buf[3]=='t'){
            noema_print_str("[ipc-server] quit received, exiting\n");
            return 0;
        }
        char reply[128];
        const char *pre="pong: ";
        int r=0;
        while(pre[r]&&r<120){ reply[r]=pre[r]; r++; }
        for(int i=0;i<n&&r<127;i++) reply[r++]=buf[i];
        int rc = noema_ipc_send(from, reply, r);
        if(rc!=0){
            noema_print_str("[ipc-server] reply failed rc=");
            noema_print_int(rc);
            noema_print_str("\n");
        }
    }
}
