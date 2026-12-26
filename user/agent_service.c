/* Noema v1.8 agent cell trampoline: Rust Obscura-class core
 * (user/agent/crates, zero external crates) in a ring-3 cell.
 *
 * Kernel preloads at USER_ARENA:
 *   struct { u32 magic='AGNT'; u32 cmd; u32 html_len; u32 parent_pid;
 *            char url[320]; char arg[320]; }
 *   html bytes (html_len, may be 0 for verdict/tools)
 * cmd: 1 snapshot, 2 markdown, 3 url-verdict (arg=url), 4 tool catalogue.
 * Replies by IPC to parent: "OUT <chunk>" (<=1400 B payload) then
 * "DONE <arena_used>". Verdict replies "VERDICT <0|1|-1>".
 * The cell has IPC rights only: no net, no objects, no ambient
 * authority. Page HTML is untrusted data; nothing here can act.
 * Rust arena + output buffer live in the demand region
 * (USER_DEMAND_VA): arena 0..4 MiB, output at +8 MiB (64 KiB).
 * Code pages are read-only; this file has no writable globals.
 * SSE2 codegen (rustc i686): per-cell FXSAVE/FXRSTOR covers it. */
#include "libnoema.h"

typedef long long i64;
extern i64 noema_agent_snapshot(const u8*,u32,const u8*,u32,u32,u8*,u32);
extern i64 noema_agent_markdown(const u8*,u32,const u8*,u32,u8*,u32);
extern int noema_agent_url_verdict(const u8*,u32);
extern i64 noema_agent_tool_catalogue(u8*,u32);
extern void noema_agent_reset(void);
extern u32 noema_agent_arena_used(void);

struct preload {
    u32 magic,cmd,html_len,parent_pid;
    char url[320];
    char arg[320];
};
#define AGNT_MAGIC 0x544E4741u
#define OUT_BUF ((u8*)(USER_DEMAND_VA+8u*1024u*1024u))
#define OUT_CAP (64u*1024u)

static int slen(const char*s){ int n=0; while(s[n]) n++; return n; }
static void send_chunk(int dst,const char*prefix,const u8*data,int len){
    char msg[1500];
    int o=0;
    while(prefix[o]){ msg[o]=prefix[o]; o++; }
    for(int i=0;i<len;i++) msg[o++]=(char)data[i];
    /* queue full: brief retry, parent drains concurrently */
    for(int t=0;t<200;t++){
        int rc=sys3(SYS_IPC_SEND,dst,(int)msg,o);
        if(rc==0) return;
        if(rc!=-6) return;
        sleep_ticks(1);
    }
}
static void send_done(int dst){
    char msg[40]; int o=0;
    const char*p="DONE ";
    while(p[o]){ msg[o]=p[o]; o++; }
    u32 v=noema_agent_arena_used();
    char num[12]; int n=0;
    if(!v) num[n++]='0';
    while(v){ num[n++]=(char)('0'+v%10); v/=10; }
    while(n) msg[o++]=num[--n];
    for(int t=0;t<200;t++){
        if(sys3(SYS_IPC_SEND,dst,(int)msg,o)==0) return;
        sleep_ticks(1);
    }
}

__attribute__((section(".text._start"),naked)) void _start(void){
    /* rustc i686 codegen uses movdqa on the stack: 16-byte align */
    __asm__ volatile("and $-16, %%esp\n\tcall agent_main\n\t1: jmp 1b"
                     :::"memory");
}
__attribute__((used)) void agent_main(void){
    struct preload*h=(struct preload*)USER_ARENA;
    if(h->magic!=AGNT_MAGIC) exit(2);
    int parent=(int)h->parent_pid;
    const u8*html=(const u8*)(USER_ARENA+sizeof(struct preload));
    noema_agent_reset();
    if(h->cmd==3){
        int v=noema_agent_url_verdict((const u8*)h->arg,
                                      (u32)slen(h->arg));
        char msg[16]; int o=0;
        const char*p="VERDICT ";
        while(p[o]){ msg[o]=p[o]; o++; }
        if(v<0){ msg[o++]='-'; msg[o++]='1'; }
        else msg[o++]=(char)('0'+v);
        sys3(SYS_IPC_SEND,parent,(int)msg,o);
        send_done(parent);
        exit(0);
    }
    i64 n=-1;
    if(h->cmd==1)
        n=noema_agent_snapshot(html,h->html_len,(const u8*)h->url,
                               (u32)slen(h->url),6000,OUT_BUF,OUT_CAP);
    else if(h->cmd==2)
        n=noema_agent_markdown(html,h->html_len,(const u8*)h->url,
                               (u32)slen(h->url),OUT_BUF,OUT_CAP);
    else if(h->cmd==4)
        n=noema_agent_tool_catalogue(OUT_BUF,OUT_CAP);
    if(n<0){
        send_chunk(parent,"ERROR agent core failed",NULL,0);
    } else {
        i64 off=0;
        while(off<n){
            int chunk=(int)((n-off)>1400?1400:(n-off));
            send_chunk(parent,"OUT ",OUT_BUF+off,chunk);
            off+=chunk;
        }
    }
    send_done(parent);
    exit(0);
}

/* freestanding memory primitives rustc/core may emit calls to */
void *memcpy(void*d,const void*s,u32 n){
    u8*a=d; const u8*b=s;
    for(u32 i=0;i<n;i++) a[i]=b[i];
    return d;
}
void *memset(void*d,int c,u32 n){
    u8*a=d;
    for(u32 i=0;i<n;i++) a[i]=(u8)c;
    return d;
}
void *memmove(void*d,const void*s,u32 n){
    u8*a=d; const u8*b=s;
    if(a<b) for(u32 i=0;i<n;i++) a[i]=b[i];
    else for(u32 i=n;i--;) a[i]=b[i];
    return d;
}
int memcmp(const void*a,const void*b,u32 n){
    const u8*x=a,*y=b;
    for(u32 i=0;i<n;i++) if(x[i]!=y[i]) return x[i]-y[i];
    return 0;
}
int bcmp(const void*a,const void*b,u32 n){ return memcmp(a,b,n); }
/* alloc (prebuilt for i686-linux) references unwind symbols on its
 * OOM/panic paths. Our crates are panic=abort with an in-cell panic
 * handler; these stubs contain any alloc unwind attempt by exiting
 * the cell (kernel watchdog respawns; no state escapes). */
void _Unwind_Resume(void){ exit(3); }
int rust_eh_personality(void){ return 0; }
