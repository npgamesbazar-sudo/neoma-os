/* browser-demo: DNS + TCP + HTTP through the net service cell.
 * Needs NET capability:  grant app network 60
 * Resolves example.com, then fetches HTTP from the QEMU host
 * (10.0.2.2:18082 in the test harness; falls back to example.com:80). */
#include "noema.h"

static void print_ip(int ip){
    noema_print_int((ip>>24)&255); noema_print_str(".");
    noema_print_int((ip>>16)&255); noema_print_str(".");
    noema_print_int((ip>>8)&255); noema_print_str(".");
    noema_print_int(ip&255);
}
static int http_fetch(int ip,int port,const char*host){
    int sock=noema_sock_create(NOEMA_TCP);
    if(sock<0) return sock;
    if(noema_sock_connect(sock,ip,port)!=0){
        noema_sock_close(sock);
        return -2;
    }
    char req[256];
    int n=0;
    const char*parts[5]={"GET / HTTP/1.0\r\nHost: ",host,
                         "\r\nUser-Agent: Noema/0.7\r\n"
                         "Connection: close\r\n\r\n",0,0};
    for(int i=0;parts[i];i++)
        for(int j=0;parts[i][j];j++) req[n++]=parts[i][j];
    noema_sock_send(sock,req,n);
    int total=0;
    for(;;){
        char buf[512];
        int got=noema_sock_recv(sock,buf,sizeof buf,500);
        if(got<=0) break;
        noema_print(buf,got);
        total+=got;
        if(total>4096) break;
    }
    noema_sock_close(sock);
    return total;
}
NOEMA_MAIN {
    const char*name="example.com";
    int ip=noema_dns_resolve(name,noema_strlen(name));
    if(ip==NOEMA_DENIED){
        noema_print_str("[browser-demo] network denied: "
                        "'grant app network 60'\n");
        return 3;
    }
    if(ip<0){
        noema_print_str("[browser-demo] DNS failed for example.com\n");
    } else {
        noema_print_str("[browser-demo] example.com -> ");
        print_ip(ip);
        noema_print_str("\n");
    }
    noema_print_str("[browser-demo] HTTP GET http://10.0.2.2:18082/\n");
    int total=http_fetch(NOEMA_IP(10,0,2,2),18082,"10.0.2.2");
    if(total<=0&&ip>0){
        noema_print_str("[browser-demo] host fetch failed, "
                        "trying example.com:80\n");
        total=http_fetch(ip,80,"example.com");
    }
    if(total<=0){
        noema_print_str("[browser-demo] HTTP fetch failed\n");
        return 1;
    }
    noema_print_str("\n[browser-demo] HTTP complete, ");
    noema_print_int(total);
    noema_print_str(" bytes\n");
    return 0;
}
