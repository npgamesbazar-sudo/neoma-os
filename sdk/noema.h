/* Noema WASM SDK - the application-facing host ABI.
 *
 * A Noema app is a wasm32 module with:
 *   - an exported entry point:  NOEMA_MAIN { ... return exit_code; }
 *   - imports only from module "noema", only the functions declared here.
 *     Any other import is rejected at load time as unauthorized.
 *   - integer code only in runtime v1 (i32/i64; no floats, no SIMD,
 *     no threads, no function pointers / call_indirect yet).
 *   - linear memory capped by the app manifest (default 64 KiB, max
 *     256 KiB / four pages; memory.grow works up to the cap).
 *     Touching memory outside the cap traps and ends the app cell.
 *   - an instruction fuel budget from the manifest. Exhausting it traps.
 *
 * Capabilities: the app cell runs with the app-sandbox principal (READ by
 * default). obj_create needs WRITE, net_ping needs NET, input needs INPUT,
 * IPC needs IPC; without a user grant (`grant app input 60`) they return
 * NOEMA_DENIED. Declaring a capability in the manifest documents intent;
 * it does not grant anything by itself.
 * Function pointers / call_indirect work (tables + signature checks).
 *
 * Build (see sdk/README.md):
 *   clang --target=wasm32 -O2 -nostdlib -fno-builtin -I sdk \
 *     -Wl,--no-entry -Wl,-z,stack-size=4096 \
 *     -Wl,--initial-memory=65536 -Wl,--strip-all -o app.wasm app.c
 */
#ifndef NOEMA_SDK_H
#define NOEMA_SDK_H

#define NOEMA_DENIED (-3)
#define NOEMA_NOT_FOUND (-2)
#define NOEMA_FAULT (-1)
#define NOEMA_QUEUE_FULL (-6)
#define NOEMA_TOO_LARGE (-7)

#define NOEMA_IMPORT(name) \
    __attribute__((import_module("noema"), import_name(name)))

/* Console output. Returns bytes written or a negative error. */
NOEMA_IMPORT("print")      int noema_print(const char *ptr, int len);
/* Time: ticks since boot at 100 Hz. */
NOEMA_IMPORT("ticks")      int noema_ticks(void);
/* This app cell's id. */
NOEMA_IMPORT("getpid")     int noema_getpid(void);
/* Sleep / yield the cell. */
NOEMA_IMPORT("sleep")      int noema_sleep(int ticks);
NOEMA_IMPORT("yield")      int noema_yield(void);
/* Object store (Noema's storage). Read needs READ, create needs WRITE. */
NOEMA_IMPORT("obj_read")   int noema_obj_read(const char *name, int name_len,
                                              char *buf, int buf_len);
NOEMA_IMPORT("obj_create") int noema_obj_create(const char *name, int name_len,
                                                const char *content, int content_len);
/* Network probe (ARP+ICMP to gateway). Needs NET. */
NOEMA_IMPORT("net_ping")   int noema_net_ping(void);
/* Remaining instruction fuel for this run. */
NOEMA_IMPORT("fuel_remaining") int noema_fuel_remaining(void);
/* Exit immediately with a code (returning from main does the same). */
NOEMA_IMPORT("proc_exit")  void noema_exit(int code);
/* Line-buffered keyboard input, kernel-echoed. Needs INPUT capability.
 * Returns line length (no newline), 0 on timeout, NOEMA_DENIED without
 * the capability. timeout_ticks=0 waits forever. Apps never touch input
 * hardware; the kernel owns the queue and routing. */
NOEMA_IMPORT("input")      int noema_input(char *buf, int buf_len,
                                           int timeout_ticks);
/* IPC: per-cell message queues through the kernel. Needs IPC capability.
 * Messages <=128 bytes, queue depth 8. ipc_send returns 0, NOEMA_NOT_FOUND
 * (dead/unknown pid), NOEMA_QUEUE_FULL, NOEMA_TOO_LARGE or NOEMA_DENIED.
 * ipc_recv returns length, 0 on timeout (timeout_ticks=0 polls once).
 * ipc_sender is the pid of the last received message; ipc_find resolves
 * an app name (e.g. "ipc-server") to a running cell pid. */
NOEMA_IMPORT("ipc_send")   int noema_ipc_send(int dst_pid, const char *buf, int len);
NOEMA_IMPORT("ipc_recv")   int noema_ipc_recv(char *buf, int buf_len,
                                              int timeout_ticks);
NOEMA_IMPORT("ipc_sender") int noema_ipc_sender(void);
NOEMA_IMPORT("ipc_find")   int noema_ipc_find(const char *name, int name_len);
/* Local AI service. Needs AI capability (`grant app ai 60`); one request
 * in flight per app, prompt <= 256 chars, max_tokens <= 256.
 * ai_ask returns a request id, NOEMA_DENIED, NOEMA_NOT_FOUND (no model
 * loaded) or NOEMA_QUEUE_FULL (quota: previous request still running).
 * ai_recv streams response chunks: >0 chunk length, 0 timeout,
 * -1 generation complete, -2 service gone. Context is isolated per
 * request unless the shell chat owns it; apps get fresh context. */
NOEMA_IMPORT("ai_ask")     int noema_ai_ask(const char *prompt, int prompt_len,
                                            int max_tokens);
NOEMA_IMPORT("ai_recv")    int noema_ai_recv(char *buf, int buf_len,
                                             int timeout_ticks);

/* Graphical desktop windows. Needs GUI capability (`grant app gui 60`);
 * the kernel owns the window, clips all drawing to its content, caps
 * draw commands (64) and window count (2 per app), queues validated
 * input events, and removes the window when the app cell ends.
 * gui_create returns a window id or NOEMA_DENIED / NOEMA_QUEUE_FULL.
 * Colors are 0xRRGGBB. gui_image pixels are RGB332, max 64x64.
 * gui_poll fills event[4] = {type,x,y,button-or-key}; types:
 * 1 mouse press, 2 release, 3 key, 4 close requested, 5 mouse move.
 * Returns event type, 0 on timeout, -2 if the window is gone. */
NOEMA_IMPORT("gui_create") int noema_gui_create(const char *title,
                                                int title_len,int w,int h);
NOEMA_IMPORT("gui_clear")  int noema_gui_clear(int win,int color);
NOEMA_IMPORT("gui_rect")   int noema_gui_rect(int win,int x,int y,
                                              int w,int h,int color);
NOEMA_IMPORT("gui_text")   int noema_gui_text(int win,int x,int y,
                                              const char *text,int len,
                                              int color);
NOEMA_IMPORT("gui_image")  int noema_gui_image(int win,int x,int y,
                                               int w,int h,
                                               const unsigned char *pixels,
                                               int len);
NOEMA_IMPORT("gui_poll")   int noema_gui_poll(int win,int timeout_ticks,
                                              int *event,int event_len);
NOEMA_IMPORT("gui_close")  int noema_gui_close(int win);
#define NOEMA_EV_PRESS 1
#define NOEMA_EV_RELEASE 2
#define NOEMA_EV_KEY 3
#define NOEMA_EV_CLOSE 4
#define NOEMA_EV_MOVE 5

/* Networking through the isolated net service cell. Needs NET
 * capability (`grant app network 60`); apps never touch hardware.
 * IPs are host-order u32: NOEMA_IP(10,0,2,2). Sockets are owned by the
 * app cell, capped at 4 per app, and reaped when the cell ends.
 * sock_recv returns bytes, 0 on timeout, -1 on EOF. DNS resolves via
 * the DHCP-provided resolver. HTTP is plain TCP: no TLS yet. */
#define NOEMA_IP(a,b,c,d) (((a)<<24)|((b)<<16)|((c)<<8)|(d))
#define NOEMA_TCP 1
#define NOEMA_UDP 2
NOEMA_IMPORT("sock_create")  int noema_sock_create(int proto);
NOEMA_IMPORT("sock_connect") int noema_sock_connect(int sock,int ip,int port);
NOEMA_IMPORT("sock_send")    int noema_sock_send(int sock,const char *buf,int len);
NOEMA_IMPORT("sock_recv")    int noema_sock_recv(int sock,char *buf,int len,
                                                 int timeout_ticks);
NOEMA_IMPORT("sock_close")   int noema_sock_close(int sock);
NOEMA_IMPORT("sock_bind")    int noema_sock_bind(int sock,int port);
NOEMA_IMPORT("sock_listen")  int noema_sock_listen(int sock);
NOEMA_IMPORT("sock_accept")  int noema_sock_accept(int sock,int timeout_ticks);
NOEMA_IMPORT("sock_sendto")  int noema_sock_sendto(int sock,int ip,int port,
                                                   const char *buf,int len);
NOEMA_IMPORT("sock_recvfrom") int noema_sock_recvfrom(int sock,char *buf,
                                                      int len,
                                                      int timeout_ticks);
NOEMA_IMPORT("sock_from_ip")   int noema_sock_from_ip(void);
NOEMA_IMPORT("sock_from_port") int noema_sock_from_port(void);
/* HTTPS GET over TLS 1.3 (validated certificates or user-pinned
 * fingerprint). Returns raw HTTP response bytes or negative:
 * -3 no NET capability, -4 untrusted certificate. */
NOEMA_IMPORT("https_get")    int noema_https_get(const char *url,int url_len,
                                                 char *buf,int buf_len);
NOEMA_IMPORT("dns_resolve")  int noema_dns_resolve(const char *name,int len);

/* Entry point:  NOEMA_MAIN { ... return 0; } */
#define NOEMA_MAIN \
    __attribute__((export_name("main"))) int noema_main(void)

/* ---- small helpers (compiled into the app) ---- */
static int noema_strlen(const char *s){ int n=0; while(s[n]) n++; return n; }
static int noema_print_str(const char *s){ return noema_print(s, noema_strlen(s)); }
static void noema_print_int(int v){
    char buf[16]; int i=0;
    if(v<0){ noema_print_str("-"); v=-v; }
    if(v==0){ noema_print_str("0"); return; }
    while(v){ buf[i++]=(char)('0'+v%10); v/=10; }
    char out[16]; int j=0;
    while(i) out[j++]=buf[--i];
    out[j]=0;
    noema_print(out,j);
}

#endif
