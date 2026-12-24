/* tcp-server: listen on 8080, accept one client, echo with prefix.
 * Needs NET capability:  grant app network 60
 * QEMU hostfwd maps host 18080 -> guest 8080 in make run / tests. */
#include "noema.h"

NOEMA_MAIN {
    int listener=noema_sock_create(NOEMA_TCP);
    if(listener==NOEMA_DENIED){
        noema_print_str("[tcp-server] network denied: "
                        "'grant app network 60'\n");
        return 3;
    }
    if(listener<0||noema_sock_bind(listener,8080)!=0||
       noema_sock_listen(listener)!=0){
        noema_print_str("[tcp-server] bind/listen failed\n");
        return 1;
    }
    noema_print_str("[tcp-server] listening on 8080\n");
    int client=noema_sock_accept(listener,3000);
    if(client<0){
        noema_print_str("[tcp-server] accept timeout\n");
        noema_sock_close(listener);
        return 1;
    }
    noema_print_str("[tcp-server] client connected\n");
    char buf[256];
    int n=noema_sock_recv(client,buf,sizeof buf,1000);
    if(n>0){
        noema_print_str("[tcp-server] received: ");
        noema_print(buf,n);
        noema_print_str("\n");
        noema_sock_send(client,"echo from Noema tcp-server: ",28);
        noema_sock_send(client,buf,n);
    }
    noema_sock_close(client);
    noema_sock_close(listener);
    noema_print_str("[tcp-server] done\n");
    return 0;
}
