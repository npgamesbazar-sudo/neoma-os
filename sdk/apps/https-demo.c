/* https-demo: HTTPS GET over TLS 1.3 through the kernel TLS client.
 * Needs NET capability:  grant app network 60
 * Fetches https://10.0.2.2:18443/ (test harness TLS peer; pin its
 * certificate first with net tls-trust, or use a real CA-signed host). */
#include "noema.h"

NOEMA_MAIN {
    const char*url="https://10.0.2.2:18443/";
    static char buf[4096];
    noema_print_str("[https-demo] GET ");
    noema_print_str(url);
    noema_print_str("\n");
    int n=noema_https_get(url,noema_strlen(url),buf,sizeof buf-1);
    if(n==NOEMA_DENIED){
        noema_print_str("[https-demo] network denied: "
                        "'grant app network 60'\n");
        return 3;
    }
    if(n==-4){
        noema_print_str("[https-demo] untrusted certificate: "
                        "pin it with net tls-trust first\n");
        return 4;
    }
    if(n<=0){
        noema_print_str("[https-demo] HTTPS fetch failed rc=");
        noema_print_int(n);
        noema_print_str("\n");
        return 1;
    }
    buf[n]=0;
    noema_print(buf,n);
    noema_print_str("\n[https-demo] HTTPS complete, ");
    noema_print_int(n);
    noema_print_str(" bytes over TLS 1.3\n");
    return 0;
}
