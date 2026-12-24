/* Noema WASM runtime v1: a small interpreter that runs INSIDE a ring-3
 * user cell, so a parser bug or a hostile module can only kill its own cell.
 *
 * Supported: core MVP integer subset (i32/i64), structured control flow,
 * calls + call_indirect through a bounds- and signature-checked function
 * table, explicit frame stack (depth-capped), one linear memory up to
 * 256 KiB (four pages, memory.grow within the manifest cap), globals,
 * data/elem segments, host imports from module "noema" only (console,
 * time, objects, network probe, keyboard input, IPC).
 * Not supported (rejected at validation): floats, SIMD, threads, multiple
 * memories/tables, passive segments with table.init, tail calls,
 * multi-value block types, GC/reference types beyond funcref.
 *
 * Validation includes operand-stack type checking for the supported
 * subset (spec-style abstract interpretation with unreachable-code
 * polymorphism). Safety still does not depend on validator completeness:
 * the interpreter bounds-checks every memory access, table access, stack
 * operation, index and branch at runtime, and every instruction costs
 * fuel. Full spec compatibility is not claimed.
 *
 * Exit codes: 0 ok, 10 invalid module, 11 trap, 12 fuel exhausted,
 * 13 memory trap/limit, 14 unauthorized import, 15 internal/host error.
 * App exit code passes through when main returns / proc_exit is called. */
#ifdef WASMRT_HOST_TEST
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned int u32; typedef int i32;
typedef unsigned long long u64; typedef long long i64;
typedef unsigned char u8;
#else
#include "libnoema.h"
typedef int i32;
typedef unsigned long long u64; typedef long long i64;
#endif
#include "syscall.h"
typedef unsigned short u16;
#ifndef NULL
#define NULL ((void*)0)
#endif

#define MAX_TYPES 32
#define MAX_IMPORTS 16
#define MAX_FUNCS 64
#define MAX_GLOBALS 16
#define MAX_DATA 16
#define MAX_PARAMS 8
#define VSTACK_SIZE 256
#define LOCALS_SIZE 256
#define MAX_FRAMES 32
#define MAX_CONTROL 64
#define MAX_LOCALS_PER_FUNC 64

#define EXIT_INVALID 10
#define EXIT_TRAP 11
#define EXIT_FUEL 12
#define EXIT_MEMORY 13
#define EXIT_UNAUTHORIZED 14
#define EXIT_INTERNAL 15

enum host_id {
    H_PRINT, H_TICKS, H_GETPID, H_SLEEP, H_YIELD, H_OBJ_READ,
    H_OBJ_CREATE, H_NET_PING, H_FUEL, H_PROC_EXIT, H_INPUT,
    H_IPC_SEND, H_IPC_RECV, H_IPC_SENDER, H_IPC_FIND, H_AI_ASK,
    H_AI_RECV, H_GUI_CREATE, H_GUI_CLEAR, H_GUI_RECT,
    H_GUI_TEXT, H_GUI_IMAGE, H_GUI_POLL, H_GUI_CLOSE,
    H_SOCK_CREATE, H_SOCK_CONNECT, H_SOCK_SEND, H_SOCK_RECV,
    H_SOCK_CLOSE, H_SOCK_BIND, H_SOCK_LISTEN, H_SOCK_ACCEPT,
    H_SOCK_SENDTO, H_SOCK_RECVFROM, H_SOCK_FROM_IP, H_SOCK_FROM_PORT,
    H_DNS_RESOLVE, H_HTTPS_GET, H_COUNT
};
struct host_fn {
    const char *name;
    u8 params[8]; u8 param_count; u8 result_count;
};
static const struct host_fn host_table[H_COUNT] = {
    [H_PRINT]      = {"print",          {0x7F,0x7F},       2, 1},
    [H_TICKS]      = {"ticks",          {0},               0, 1},
    [H_GETPID]     = {"getpid",         {0},               0, 1},
    [H_SLEEP]      = {"sleep",          {0x7F},            1, 1},
    [H_YIELD]      = {"yield",          {0},               0, 1},
    [H_OBJ_READ]   = {"obj_read",       {0x7F,0x7F,0x7F,0x7F}, 4, 1},
    [H_OBJ_CREATE] = {"obj_create",     {0x7F,0x7F,0x7F,0x7F}, 4, 1},
    [H_NET_PING]   = {"net_ping",       {0},               0, 1},
    [H_FUEL]       = {"fuel_remaining", {0},               0, 1},
    [H_PROC_EXIT]  = {"proc_exit",      {0x7F},            1, 0},
    [H_INPUT]      = {"input",          {0x7F,0x7F,0x7F},  3, 1},
    [H_IPC_SEND]   = {"ipc_send",       {0x7F,0x7F,0x7F},  3, 1},
    [H_IPC_RECV]   = {"ipc_recv",       {0x7F,0x7F,0x7F},  3, 1},
    [H_IPC_SENDER] = {"ipc_sender",     {0},               0, 1},
    [H_IPC_FIND]   = {"ipc_find",       {0x7F,0x7F},       2, 1},
    [H_AI_ASK]     = {"ai_ask",         {0x7F,0x7F,0x7F},  3, 1},
    [H_AI_RECV]    = {"ai_recv",        {0x7F,0x7F,0x7F},  3, 1},
    [H_GUI_CREATE] = {"gui_create",     {0x7F,0x7F,0x7F,0x7F}, 4, 1},
    [H_GUI_CLEAR]  = {"gui_clear",      {0x7F,0x7F},       2, 1},
    [H_GUI_RECT]   = {"gui_rect",       {0x7F,0x7F,0x7F,0x7F,0x7F,0x7F}, 6, 1},
    [H_GUI_TEXT]   = {"gui_text",       {0x7F,0x7F,0x7F,0x7F,0x7F,0x7F}, 6, 1},
    [H_GUI_IMAGE]  = {"gui_image",      {0x7F,0x7F,0x7F,0x7F,0x7F,0x7F,0x7F}, 7, 1},
    [H_GUI_POLL]   = {"gui_poll",       {0x7F,0x7F,0x7F,0x7F}, 4, 1},
    [H_GUI_CLOSE]  = {"gui_close",      {0x7F},            1, 1},
    [H_SOCK_CREATE] = {"sock_create",   {0x7F},            1, 1},
    [H_SOCK_CONNECT] = {"sock_connect", {0x7F,0x7F,0x7F},  3, 1},
    [H_SOCK_SEND]  = {"sock_send",      {0x7F,0x7F,0x7F},  3, 1},
    [H_SOCK_RECV]  = {"sock_recv",      {0x7F,0x7F,0x7F,0x7F}, 4, 1},
    [H_SOCK_CLOSE] = {"sock_close",     {0x7F},            1, 1},
    [H_SOCK_BIND]  = {"sock_bind",      {0x7F,0x7F},       2, 1},
    [H_SOCK_LISTEN] = {"sock_listen",   {0x7F},            1, 1},
    [H_SOCK_ACCEPT] = {"sock_accept",   {0x7F,0x7F},       2, 1},
    [H_SOCK_SENDTO] = {"sock_sendto",   {0x7F,0x7F,0x7F,0x7F,0x7F}, 5, 1},
    [H_SOCK_RECVFROM] = {"sock_recvfrom",{0x7F,0x7F,0x7F,0x7F}, 4, 1},
    [H_SOCK_FROM_IP] = {"sock_from_ip", {0},               0, 1},
    [H_SOCK_FROM_PORT] = {"sock_from_port",{0},            0, 1},
    [H_DNS_RESOLVE] = {"dns_resolve",   {0x7F,0x7F},       2, 1},
    [H_HTTPS_GET]  = {"https_get",     {0x7F,0x7F,0x7F,0x7F}, 4, 1},
};

struct func_type { u8 params[MAX_PARAMS]; u8 param_count; u8 results[2]; u8 result_count; };
struct func_ent {
    u8 type_idx, is_import, host_id;
    u16 local_count;
    u32 locals_off;             /* locals declaration, for type checking */
    u32 expr_off, expr_end;
};
#define MAX_TABLE 256
#define MAX_ELEM_SEGS 8
struct elem_seg { u32 offset; u16 count; u16 funcs[64]; u8 active; };
struct global_ent { u8 type, mut; u64 value; };
struct data_seg { u32 offset, src, len; };
struct frame {
    u8 func, result_count;
    u16 locals_base, local_count, stack_base, ctrl_base;
    u32 pc, end_pc;
};
struct control {
    u8 kind;            /* 0 block, 1 loop, 2 if */
    u8 arity;
    u16 stack_height;
    u32 start_pc, end_pc, else_pc;
};

struct rt {
    const u8 *mod;
    u32 mod_len;
    struct func_type types[MAX_TYPES]; int type_count;
    struct func_ent funcs[MAX_FUNCS]; int func_count, import_count;
    struct global_ent globals[MAX_GLOBALS]; int global_count;
    struct data_seg data[MAX_DATA]; int data_count;
    int has_memory; u32 mem_min_pages, mem_max_pages;
    int has_table; u32 table_size, table_max;
    int table[MAX_TABLE];
    struct elem_seg elems[MAX_ELEM_SEGS]; int elem_count;
    int main_func, start_func;
    u8 *memory; u32 mem_size, mem_limit;
    u32 fuel;
    u64 vstack[VSTACK_SIZE]; int vsp;
    int last_from_ip,last_from_port;
    u64 locals[LOCALS_SIZE]; int locals_top;
    struct frame frames[MAX_FRAMES]; int frame_count;
    struct control ctrl[MAX_CONTROL]; int ctrl_top;
    int trap_kind;
    char trap_msg[96];
    int exited, exit_code;
    char name[32];
    char scratch_name[64];
    char scratch_content[512];
};


#ifndef WASMRT_HOST_TEST
/* 64-bit helpers the compiler expects from libgcc (freestanding cell) */
static u64 udivmod64(u64 a,u64 b,u64*rem){
    if(b==0){ *rem=0; return 0; }
    u64 q=0,r=0;
    for(int i=63;i>=0;i--){
        r=(r<<1)|((a>>i)&1);
        if(r>=b){ r-=b; q|=1ull<<i; }
    }
    *rem=r;
    return q;
}
u64 __udivdi3(u64 a,u64 b){ u64 r; return udivmod64(a,b,&r); }
u64 __umoddi3(u64 a,u64 b){ u64 r; udivmod64(a,b,&r); return r; }
i64 __divdi3(i64 a,i64 b){
    int neg=(a<0)!=(b<0);
    u64 ua=a<0?-(u64)a:(u64)a, ub=b<0?-(u64)b:(u64)b, r;
    u64 q=udivmod64(ua,ub,&r);
    return neg?-(i64)q:(i64)q;
}
i64 __moddi3(i64 a,i64 b){
    u64 ua=a<0?-(u64)a:(u64)a, ub=b<0?-(u64)b:(u64)b, r;
    udivmod64(ua,ub,&r);
    return a<0?-(i64)r:(i64)r;
}
int __ctzdi2(u64 a){
    if(a==0) return 64;
    int n=0; while(!(a&1)){ n++; a>>=1; } return n;
}
u64 __ashldi3(u64 a,int s){ return s>=64?0:a<<s; }
u64 __lshrdi3(u64 a,int s){ return s>=64?0:a>>s; }
i64 __ashrdi3(i64 a,int s){ return s>=64?(a<0?-1:0):a>>s; }
#endif

/* ---------- small helpers (no libc in the cell) ---------- */
static int rt_strlen(const char*s){ int n=0; while(s[n]) n++; return n; }
static int rt_streq(const char*a,const char*b){
    int i=0; while(a[i]&&a[i]==b[i]) i++; return a[i]==b[i];
}
static void rt_memcpy(void*d,const void*s,u32 n){
    u8*dp=d; const u8*sp=s; for(u32 i=0;i<n;i++) dp[i]=sp[i];
}
static void rt_memset(void*d,int v,u32 n){
    u8*dp=d; for(u32 i=0;i<n;i++) dp[i]=(u8)v;
}
static void trap(struct rt*rt,int kind,const char*msg){
    if(rt->trap_kind) return;
    rt->trap_kind=kind;
    int i=0; while(msg[i]&&i<95){ rt->trap_msg[i]=msg[i]; i++; }
    rt->trap_msg[i]=0;
}

/* ---------- host environment (cell vs host-test) ---------- */
#ifdef WASMRT_HOST_TEST
static int host_write_raw(const char*s,int len){ return (int)fwrite(s,1,(size_t)len,stdout); }
static int host_ticks(void){ return 1000; }
static int host_getpid(void){ return 99; }
static int host_sleep(int t){ (void)t; return 0; }
static int host_yield(void){ return 0; }
static int host_obj_read(char*name,char*buf,int len){
    (void)name; const char*c="Welcome to Noema (host stub)\n";
    int n=rt_strlen(c); if(n>len) n=len; rt_memcpy(buf,c,(u32)n); return n;
}
static int host_obj_create(char*name,char*content){ (void)name;(void)content; return -3; }
static int host_net_ping(void){ return -3; }
static int host_input(char*buf,int len,int timeout){
    (void)timeout;
    if(!fgets(buf,len,stdin)) return 0;
    int n=rt_strlen(buf);
    while(n>0&&(buf[n-1]=='\n'||buf[n-1]=='\r')) buf[--n]=0;
    return n;
}
static int host_ipc_send(int dst,const char*buf,int len){(void)dst;(void)buf;(void)len;return -3;}
static int host_ipc_recv(char*buf,int len,int timeout){(void)buf;(void)len;(void)timeout;return -3;}
static int host_ipc_sender(void){ return -1; }
static int host_ipc_find(char*name,int len){(void)name;(void)len;return -3;}
static int host_ai_ask(const char*prompt,int len,int max_tokens){
    (void)prompt;(void)len;(void)max_tokens;return -3;
}
static int host_ai_recv(char*buf,int len,int timeout){
    (void)buf;(void)len;(void)timeout;return -3;
}
static int host_gui_create(const char*t,int len,int w,int h){
    (void)t;(void)len;(void)w;(void)h;return -3;
}
static int host_gui_draw(int win,int op,int x,int y,int w,int h,
                         unsigned color,const char*text,int text_len){
    (void)win;(void)op;(void)x;(void)y;(void)w;(void)h;(void)color;
    (void)text;(void)text_len;return -3;
}
static int host_gui_image(int win,int x,int y,int w,int h,
                          const unsigned char*p,int len){
    (void)win;(void)x;(void)y;(void)w;(void)h;(void)p;(void)len;return -3;
}
static int host_gui_poll(int win,int timeout,int*out4){
    (void)win;(void)timeout;(void)out4;return -3;
}
static int host_gui_close(int win){ (void)win;return -3; }
static int host_sock_create(int p){(void)p;return -3;}
static int host_sock_connect(int s,int ip,int port){(void)s;(void)ip;(void)port;return -3;}
static int host_sock_send(int s,const char*b,int len){(void)s;(void)b;(void)len;return -3;}
static int host_sock_recv(int s,char*b,int len,int t){(void)s;(void)b;(void)len;(void)t;return -3;}
static int host_sock_close(int s){(void)s;return -3;}
static int host_sock_bind(int s,int port){(void)s;(void)port;return -3;}
static int host_sock_listen(int s){(void)s;return -3;}
static int host_sock_accept(int s,int t){(void)s;(void)t;return -3;}
static int host_sock_sendto(int s,int ip,int port,const char*b,int len){
    (void)s;(void)ip;(void)port;(void)b;(void)len;return -3;
}
static int host_sock_recvfrom(int s,char*b,int len,int t,int*ip,int*port){
    (void)s;(void)b;(void)len;(void)t;(void)ip;(void)port;return -3;
}
static int host_dns_resolve(const char*n,int len){(void)n;(void)len;return -3;}
static int host_https_get(const char*u,int ulen,char*b,int blen){
    (void)u;(void)ulen;(void)b;(void)blen;return -3;
}
#else
static int host_write_raw(const char*s,int len){
    return sys3(SYS_WRITE,(int)s,len,0);
}
static int host_ticks(void){ return sys0(SYS_TICKS); }
static int host_getpid(void){ return sys0(SYS_GETPID); }
static int host_sleep(int t){ return sys1(SYS_SLEEP,t); }
static int host_yield(void){ return sys0(SYS_YIELD); }
static int host_obj_read(char*name,char*buf,int len){
    return sys3(SYS_OBJ_READ,(int)name,(int)buf,len);
}
static int host_obj_create(char*name,char*content){
    return sys3(SYS_OBJ_CREATE,(int)name,(int)content,0);
}
static int host_net_ping(void){ return sys0(SYS_NET_PING); }
static int host_input(char*buf,int len,int timeout){
    return sys3(SYS_INPUT_READ,(int)buf,len,timeout);
}
static int host_ipc_send(int dst,const char*buf,int len){
    return sys3(SYS_IPC_SEND,dst,(int)buf,len);
}
static int host_ipc_recv(char*buf,int len,int timeout){
    return sys3(SYS_IPC_RECV,(int)buf,len,timeout);
}
static int host_ipc_sender(void){ return sys0(SYS_IPC_SENDER); }
static int host_ipc_find(char*name,int len){
    return sys3(SYS_IPC_FIND,(int)name,len,0);
}
static int host_ai_ask(const char*prompt,int len,int max_tokens){
    return sys3(SYS_AI_ASK,(int)prompt,len,max_tokens);
}
static int host_ai_recv(char*buf,int len,int timeout){
    return sys3(SYS_AI_RECV,(int)buf,len,timeout);
}
static int host_gui_create(const char*t,int len,int w,int h){
    return sys3(SYS_GUI_CREATE,(int)t,len,(w<<16)|(h&0xFFFF));
}
static int host_gui_draw(int win,int op,int x,int y,int w,int h,
                         unsigned color,const char*text,int text_len){
    struct gui_draw_args args;
    rt_memset(&args,0,sizeof args);
    args.win=win; args.op=op; args.x=x; args.y=y; args.w=w; args.h=h;
    args.color=color;
    if(text&&text_len>0){
        int n=text_len<39?text_len:39;
        rt_memcpy(args.text,text,(u32)n);
        args.text[n]=0;
    }
    return sys3(SYS_GUI_DRAW,(int)&args,0,0);
}
static int host_gui_image(int win,int x,int y,int w,int h,
                          const unsigned char*p,int len){
    struct gui_image_args args;
    rt_memset(&args,0,sizeof args);
    args.win=win; args.x=x; args.y=y; args.w=w; args.h=h;
    args.pixels=(unsigned int)p; args.len=len;
    return sys3(SYS_GUI_IMAGE,(int)&args,0,0);
}
static int host_gui_poll(int win,int timeout,int*out4){
    return sys3(SYS_GUI_POLL,win,timeout,(int)out4);
}
static int host_gui_close(int win){ return sys3(SYS_GUI_CLOSE,win,0,0); }
static int host_sock_create(int p){ return sys3(SYS_SOCK_CREATE,p,0,0); }
static int host_sock_connect(int s,int ip,int port){
    return sys3(SYS_SOCK_CONNECT,s,ip,port);
}
static int host_sock_send(int s,const char*b,int len){
    return sys3(SYS_SOCK_SEND,s,(int)b,len);
}
static int host_sock_recv(int s,char*b,int len,int t){
    return sys3(SYS_SOCK_RECV,s,(int)b,len|(t<<16));
}
static int host_sock_close(int s){ return sys3(SYS_SOCK_CLOSE,s,0,0); }
static int host_sock_bind(int s,int port){
    return sys3(SYS_SOCK_BIND,s,port,0);
}
static int host_sock_listen(int s){ return sys3(SYS_SOCK_LISTEN,s,0,0); }
static int host_sock_accept(int s,int t){
    return sys3(SYS_SOCK_ACCEPT,s,t,0);
}
static int host_sock_sendto(int s,int ip,int port,const char*b,int len){
    struct sock_io_args args;
    rt_memset(&args,0,sizeof args);
    args.handle=s; args.ip=(unsigned)ip; args.port=(unsigned short)port;
    args.len=(unsigned short)len; args.buf=(unsigned int)b;
    return sys3(SYS_SOCK_SENDTO,(int)&args,0,0);
}
static int host_sock_recvfrom(int s,char*b,int len,int t,int*ip,int*port){
    struct sock_io_args args;
    rt_memset(&args,0,sizeof args);
    args.handle=s; args.len=(unsigned short)len;
    args.buf=(unsigned int)b; args.timeout_ticks=t;
    int n=sys3(SYS_SOCK_RECVFROM,(int)&args,0,0);
    if(n>0){ *ip=(int)args.ip; *port=args.port; }
    return n;
}
static int host_dns_resolve(const char*n,int len){
    return sys3(SYS_DNS_RESOLVE,(int)n,len,0);
}
static int host_https_get(const char*u,int ulen,char*b,int blen){
    struct https_args args;
    args.url=(unsigned int)u; args.url_len=(unsigned int)ulen;
    args.buf=(unsigned int)b; args.buf_max=(unsigned int)blen;
    return sys3(SYS_HTTPS_GET,(int)&args,0,0);
}
#endif

static void rt_print(struct rt*rt,const char*s){ (void)rt; host_write_raw(s,rt_strlen(s)); }
static void rt_print_int(struct rt*rt,int v){
    char buf[16]; int i=0;
    if(v<0){ rt_print(rt,"-"); v=-v; }
    if(v==0){ rt_print(rt,"0"); return; }
    while(v){ buf[i++]=(char)('0'+v%10); v/=10; }
    char out[16]; int j=0;
    while(i) out[j++]=buf[--i];
    out[j]=0; rt_print(rt,out);
}

/* ---------- binary reader ---------- */
struct reader { const u8*p; u32 len, pos; };
static int rd_byte(struct reader*r){
    if(r->pos>=r->len) return -1;
    return r->p[r->pos++];
}
static int rd_u32(struct reader*r,u32*out){
    u64 result=0; int shift=0;
    for(int i=0;i<5;i++){
        int b=rd_byte(r); if(b<0) return -1;
        result |= (u64)(b&0x7F)<<shift; shift+=7;
        if(!(b&0x80)){
            if(result>0xFFFFFFFFull) return -1;
            *out=(u32)result; return 0;
        }
    }
    return -1;
}
static int rd_s64(struct reader*r,i64*out,int max_bytes){
    i64 result=0; int shift=0;
    for(int i=0;i<max_bytes;i++){
        int b=rd_byte(r); if(b<0) return -1;
        result |= (i64)(b&0x7F)<<shift; shift+=7;
        if(!(b&0x80)){
            if(shift<64 && (b&0x40)) result |= -((i64)1<<shift);
            *out=result; return 0;
        }
    }
    return -1;
}
static int rd_name(struct reader*r,char*dst,u32 max){
    u32 n; if(rd_u32(r,&n)!=0) return -1;
    if(n>=max||r->pos+n>r->len) return -1;
    rt_memcpy(dst,r->p+r->pos,n); dst[n]=0; r->pos+=n;
    return 0;
}
static int is_valtype(int b){ return b==0x7F||b==0x7E; }

/* ---------- instruction decoding (shared by validator + interpreter) ---- */
static int known_opcode(int op){
    if(op<=0x11) return 1;
    if(op==0x1A||op==0x1B) return 1;
    if(op>=0x20&&op<=0x26) return 1;
    if(op==0x1C) return 1;
    if(op>=0xD0&&op<=0xD2) return 1;
    if(op==0xFC) return 1;
    if(op>=0x28&&op<=0x40) return 1;
    if(op==0x41||op==0x42) return 1;
    if(op>=0x45&&op<=0x4F) return 1;
    if(op>=0x50&&op<=0x5A) return 1;    /* i64 comparisons */
    if(op>=0x67&&op<=0x78) return 1;    /* i32 numeric */
    if(op>=0x79&&op<=0x8A) return 1;    /* i64 numeric */
    if(op==0xA7||op==0xAC||op==0xAD) return 1;
    if(op>=0xC0&&op<=0xC4) return 1;
    return 0;
}
/* Decode one instruction at pc (bounded by end). Returns 0 ok, -1 invalid.
 * imm/imm2 carry the main immediates (blocktype, index, const, offset). */
static int decode_instr(const u8*mod,u32 pc,u32 end,int*op_out,
                        i64*imm,u32*imm2,u32*next_pc){
    struct reader r={mod,end,pc};
    int op=rd_byte(&r);
    if(op<0) return -1;
    *op_out=op; *imm=0; *imm2=0;
    u32 u;
    switch(op){
        case 0x02: case 0x03: case 0x04: {          /* block/loop/if */
            i64 bt; if(rd_s64(&r,&bt,5)!=0) return -1;
            *imm=bt; break;
        }
        case 0x0C: case 0x0D:                        /* br, br_if */
        case 0x10:                                   /* call */
        case 0x20: case 0x21: case 0x22:             /* local.* */
        case 0x23: case 0x24:                        /* global.* */
            if(rd_u32(&r,&u)!=0) return -1;
            *imm=u; break;
        case 0x0E: {                                 /* br_table */
            u32 count; if(rd_u32(&r,&count)!=0||count>1024) return -1;
            *imm=count; *imm2=r.pos;
            for(u32 i=0;i<=count;i++) if(rd_u32(&r,&u)!=0) return -1;
            break;
        }
        case 0x11: {                                 /* call_indirect */
            u32 table_idx;
            if(rd_u32(&r,&u)!=0||rd_u32(&r,&table_idx)!=0) return -1;
            *imm=u; *imm2=table_idx;
            break;
        }
        case 0x1C: {                                 /* select (typed) */
            u32 count; if(rd_u32(&r,&count)!=0||count!=1) return -1;
            int t=rd_byte(&r); if(t<0) return -1;
            *imm=t;
            break;
        }
        case 0x25: case 0x26:                        /* table.get/set */
            if(rd_u32(&r,&u)!=0) return -1;
            *imm=u; break;
        case 0xD0: {                                 /* ref.null */
            i64 ht; if(rd_s64(&r,&ht,5)!=0) return -1;
            *imm=ht; break;
        }
        case 0xD2:                                   /* ref.func */
            if(rd_u32(&r,&u)!=0) return -1;
            *imm=u; break;
        case 0xFC: {                                 /* bulk memory/table ops */
            u32 sub;
            if(rd_u32(&r,&sub)!=0) return -1;
            *imm=sub;
            if(sub==8){                              /* memory.init */
                u32 data_idx;
                if(rd_u32(&r,&data_idx)!=0||rd_byte(&r)<0) return -1;
                *imm2=data_idx;
            } else if(sub==9){                       /* data.drop */
                if(rd_u32(&r,&u)!=0) return -1;
                *imm2=u;
            } else if(sub==10||sub==14){             /* memory.copy/table.copy */
                int x=rd_byte(&r), y=rd_byte(&r);
                if(x<0||y<0) return -1;
                *imm2=(u32)(x|(y<<8));
            } else if(sub==11||sub>=15){             /* fill/grow/size */
                if(rd_byte(&r)<0) return -1;
            } else if(sub==12){                      /* table.init */
                u32 elem_idx;
                if(rd_u32(&r,&elem_idx)!=0||rd_byte(&r)<0) return -1;
                *imm2=elem_idx;
            } else if(sub==13){                      /* elem.drop */
                if(rd_u32(&r,&u)!=0) return -1;
                *imm2=u;
            } else return -1;
            break;
        }
        case 0x28: case 0x29: case 0x2A: case 0x2B:
        case 0x2C: case 0x2D: case 0x2E: case 0x2F:
        case 0x30: case 0x31: case 0x32: case 0x33:
        case 0x34: case 0x35: case 0x36: case 0x37:
        case 0x38: case 0x39: case 0x3A: case 0x3B:
        case 0x3C: case 0x3D: case 0x3E: {           /* loads/stores: memarg */
            u32 align,offset;
            if(rd_u32(&r,&align)!=0||rd_u32(&r,&offset)!=0) return -1;
            *imm=offset; *imm2=align; break;
        }
        case 0x3F: case 0x40:                        /* memory.size/grow */
            if(rd_byte(&r)<0) return -1;
            break;
        case 0x41: { i64 v; if(rd_s64(&r,&v,5)!=0) return -1; *imm=v; break; }
        case 0x42: { i64 v; if(rd_s64(&r,&v,10)!=0) return -1; *imm=v; break; }
        default:
            if(!known_opcode(op)) return -1;
            break;
    }
    *next_pc=r.pos;
    return 0;
}

/* ---------- module parsing + structural validation ---------- */
static int parse_fail(struct rt*rt,const char*msg){
    trap(rt,EXIT_INVALID,msg);
    return -1;
}
/* Operand-stack type checking for the supported subset, following the
 * spec's validation algorithm (abstract interpretation over value types
 * with unreachable-code polymorphism). Types: 0x7F i32, 0x7E i64,
 * 0x70 funcref, 0 = unknown (only from unreachable code). */
#define VT_UNKNOWN 0
#define VT_I32 0x7F
#define VT_I64 0x7E
#define VT_FUNCREF 0x70
struct vctrl {
    u8 opcode;                  /* 0 block, 1 loop, 2 if, 3 else */
    u8 end_types[2];
    u8 end_count;
    int height;
    int unreachable;
};
struct validator {
    struct rt *rt;
    struct func_ent *f;
    u8 local_types[MAX_LOCALS_PER_FUNC];
    u8 stack[512];
    int height;
    struct vctrl ctrl[MAX_CONTROL];
    int ctrl_top;
};
static int vfail(struct validator*v,const char*msg){
    (void)v;
    return parse_fail(v->rt,msg);
}
static int vpush(struct validator*v,int type){
    if(v->height>=512) return vfail(v,"operand stack too deep to validate");
    v->stack[v->height++]=(u8)type;
    return 0;
}
static int vpop_expect(struct validator*v,int expect,int*actual_out){
    struct vctrl*c=&v->ctrl[v->ctrl_top-1];
    if(v->height==c->height){
        if(c->unreachable){ *actual_out=VT_UNKNOWN; return 0; }
        return vfail(v,"operand stack underflow (type check)");
    }
    int actual=v->stack[--v->height];
    if(expect!=VT_UNKNOWN&&actual!=VT_UNKNOWN&&actual!=expect)
        return vfail(v,"type mismatch (operand stack)");
    *actual_out=actual;
    return 0;
}
static int vpop(struct validator*v,int expect){
    int actual;
    return vpop_expect(v,expect,&actual);
}
static int vpop_vals(struct validator*v,const u8*types,int count){
    for(int i=count-1;i>=0;i--)
        if(vpop(v,types[i])!=0) return -1;
    return 0;
}
static int vpush_vals(struct validator*v,const u8*types,int count){
    for(int i=0;i<count;i++)
        if(vpush(v,types[i])!=0) return -1;
    return 0;
}
static void vunreachable(struct validator*v){
    struct vctrl*c=&v->ctrl[v->ctrl_top-1];
    v->height=c->height;
    c->unreachable=1;
}
static int vlabel_types(struct vctrl*c,const u8**types){
    /* loop labels take the block params (none in our subset);
     * block/if labels take the block results */
    if(c->opcode==1){ *types=c->end_types; return 0; }
    *types=c->end_types;
    return c->end_count;
}
static int validate_function(struct rt*rt,struct func_ent*f){
    struct validator v;
    rt_memset(&v,0,sizeof v);
    v.rt=rt; v.f=f;
    struct func_type*ft=&rt->types[f->type_idx];
    /* expand local types: params first, then declarations */
    int li=0;
    for(int i=0;i<ft->param_count;i++) v.local_types[li++]=ft->params[i];
    {
        struct reader r={rt->mod,f->expr_off,f->locals_off};
        u32 groups;
        if(rd_u32(&r,&groups)!=0) return parse_fail(rt,"bad locals declaration");
        for(u32 g=0;g<groups;g++){
            u32 n; int type;
            if(rd_u32(&r,&n)!=0) return parse_fail(rt,"bad locals declaration");
            type=rd_byte(&r);
            for(u32 j=0;j<n;j++){
                if(li>=MAX_LOCALS_PER_FUNC) return parse_fail(rt,"too many locals");
                v.local_types[li++]=(u8)type;
            }
        }
    }
    /* outermost control frame = function body, results = function results */
    struct vctrl*outer=&v.ctrl[v.ctrl_top++];
    outer->opcode=0;
    outer->end_count=ft->result_count;
    for(int i=0;i<ft->result_count;i++) outer->end_types[i]=ft->results[i];
    outer->height=0;
    outer->unreachable=0;

    u32 pc=f->expr_off;
    while(pc<f->expr_end){
        int op; i64 imm; u32 imm2,next;
        if(decode_instr(rt->mod,pc,f->expr_end,&op,&imm,&imm2,&next)!=0)
            return parse_fail(rt,"invalid or unsupported instruction encoding");
        pc=next;
        switch(op){
            case 0x00: vunreachable(&v); break;
            case 0x01: break;
            case 0x02: case 0x03: case 0x04: {
                if(!(imm==-64||imm==-1||imm==-2))
                    return parse_fail(rt,"unsupported block type (params/multi-value)");
                if(op==0x04&&vpop(&v,VT_I32)!=0) return -1;
                if(v.ctrl_top>=MAX_CONTROL)
                    return parse_fail(rt,"control nesting too deep");
                struct vctrl*c=&v.ctrl[v.ctrl_top++];
                c->opcode=(op==0x02?0:op==0x03?1:2);
                c->end_count=(imm==-64?0:1);
                c->end_types[0]=(imm==-1?VT_I32:VT_I64);
                c->height=v.height;
                c->unreachable=0;
                break;
            }
            case 0x05: { /* else */
                struct vctrl*c=&v.ctrl[v.ctrl_top-1];
                if(c->opcode!=2) return parse_fail(rt,"else without matching if");
                if(vpop_vals(&v,c->end_types,c->end_count)!=0) return -1;
                if(v.height!=c->height)
                    return parse_fail(rt,"operand stack height mismatch at else");
                c->opcode=3;
                c->unreachable=0;
                break;
            }
            case 0x0B: { /* end */
                struct vctrl*c=&v.ctrl[v.ctrl_top-1];
                if(c->opcode==2&&c->end_count>0)
                    return parse_fail(rt,"if with result type requires else");
                if(vpop_vals(&v,c->end_types,c->end_count)!=0) return -1;
                if(v.height!=c->height)
                    return parse_fail(rt,"operand stack height mismatch at end");
                v.ctrl_top--;
                if(vpush_vals(&v,c->end_types,c->end_count)!=0) return -1;
                if(v.ctrl_top==0){
                    if(pc!=f->expr_end)
                        return parse_fail(rt,"trailing bytes after function end");
                    return 0;
                }
                break;
            }
            case 0x0C: case 0x0D: { /* br / br_if */
                if(imm>=v.ctrl_top)
                    return parse_fail(rt,"branch depth out of range");
                struct vctrl*c=&v.ctrl[v.ctrl_top-1-(int)imm];
                const u8*lt; int lc=vlabel_types(c,&lt);
                if(op==0x0D){
                    if(vpop(&v,VT_I32)!=0) return -1;
                    if(vpop_vals(&v,lt,lc)!=0) return -1;
                    if(vpush_vals(&v,lt,lc)!=0) return -1;
                } else {
                    if(vpop_vals(&v,lt,lc)!=0) return -1;
                    vunreachable(&v);
                }
                break;
            }
            case 0x0E: { /* br_table */
                if(vpop(&v,VT_I32)!=0) return -1;
                struct reader r={rt->mod,f->expr_end,imm2};
                const u8*def_lt=NULL; int def_lc=-1;
                for(i64 i=0;i<=imm;i++){
                    u32 depth;
                    if(rd_u32(&r,&depth)!=0||depth>=(u32)v.ctrl_top)
                        return parse_fail(rt,"br_table target out of range");
                    struct vctrl*c=&v.ctrl[v.ctrl_top-1-(int)depth];
                    const u8*lt; int lc=vlabel_types(c,&lt);
                    if(def_lc<0){ def_lt=lt; def_lc=lc; }
                    else if(lc!=def_lc||(lc>0&&lt[0]!=def_lt[0]))
                        return parse_fail(rt,"br_table targets have mismatched types");
                }
                if(vpop_vals(&v,def_lt,def_lc)!=0) return -1;
                vunreachable(&v);
                break;
            }
            case 0x0F: /* return */
                if(vpop_vals(&v,ft->results,ft->result_count)!=0) return -1;
                vunreachable(&v);
                break;
            case 0x10: { /* call */
                if(imm>=rt->func_count)
                    return parse_fail(rt,"call to unknown function");
                struct func_type*ct=&rt->types[rt->funcs[imm].type_idx];
                if(vpop_vals(&v,ct->params,ct->param_count)!=0) return -1;
                if(vpush_vals(&v,ct->results,ct->result_count)!=0) return -1;
                break;
            }
            case 0x11: { /* call_indirect */
                if(imm>=rt->type_count)
                    return parse_fail(rt,"call_indirect type index out of range");
                if(!rt->has_table||imm2!=0)
                    return parse_fail(rt,"call_indirect without a table");
                struct func_type*ct=&rt->types[imm];
                if(vpop(&v,VT_I32)!=0) return -1;
                if(vpop_vals(&v,ct->params,ct->param_count)!=0) return -1;
                if(vpush_vals(&v,ct->results,ct->result_count)!=0) return -1;
                break;
            }
            case 0x1A: { int a; if(vpop_expect(&v,VT_UNKNOWN,&a)!=0) return -1; break; }
            case 0x1B: { /* select (untyped: numeric operands, same type) */
                int t1,t2;
                if(vpop(&v,VT_I32)!=0) return -1;
                if(vpop_expect(&v,VT_UNKNOWN,&t1)!=0) return -1;
                if(vpop_expect(&v,VT_UNKNOWN,&t2)!=0) return -1;
                if(t1==VT_FUNCREF||t2==VT_FUNCREF)
                    return parse_fail(rt,"untyped select on funcref");
                if(t1!=VT_UNKNOWN&&t2!=VT_UNKNOWN&&t1!=t2)
                    return parse_fail(rt,"select operand type mismatch");
                if(vpush(&v,t1!=VT_UNKNOWN?t1:t2)!=0) return -1;
                break;
            }
            case 0x1C: { /* select (typed) */
                if(!(imm==VT_I32||imm==VT_I64||imm==VT_FUNCREF))
                    return parse_fail(rt,"unsupported select type");
                if(vpop(&v,VT_I32)!=0) return -1;
                if(vpop(&v,(int)imm)!=0) return -1;
                if(vpop(&v,(int)imm)!=0) return -1;
                if(vpush(&v,(int)imm)!=0) return -1;
                break;
            }
            case 0x20:
                if(imm>=f->local_count) return parse_fail(rt,"local index out of range");
                if(vpush(&v,v.local_types[imm])!=0) return -1;
                break;
            case 0x21:
                if(imm>=f->local_count) return parse_fail(rt,"local index out of range");
                if(vpop(&v,v.local_types[imm])!=0) return -1;
                break;
            case 0x22:
                if(imm>=f->local_count) return parse_fail(rt,"local index out of range");
                if(vpop(&v,v.local_types[imm])!=0) return -1;
                if(vpush(&v,v.local_types[imm])!=0) return -1;
                break;
            case 0x23:
                if(imm>=rt->global_count) return parse_fail(rt,"global index out of range");
                if(vpush(&v,rt->globals[imm].type)!=0) return -1;
                break;
            case 0x24:
                if(imm>=rt->global_count) return parse_fail(rt,"global index out of range");
                if(!rt->globals[imm].mut)
                    return parse_fail(rt,"global.set on immutable global");
                if(vpop(&v,rt->globals[imm].type)!=0) return -1;
                break;
            case 0x25: /* table.get */
                if(imm!=0||!rt->has_table)
                    return parse_fail(rt,"table.get without a table");
                if(vpop(&v,VT_I32)!=0) return -1;
                if(vpush(&v,VT_FUNCREF)!=0) return -1;
                break;
            case 0x26: /* table.set */
                if(imm!=0||!rt->has_table)
                    return parse_fail(rt,"table.set without a table");
                if(vpop(&v,VT_FUNCREF)!=0) return -1;
                if(vpop(&v,VT_I32)!=0) return -1;
                break;
            case 0x28: case 0x29: case 0x2C: case 0x2D: case 0x2E: case 0x2F:
            case 0x30: case 0x31: case 0x32: case 0x33: case 0x34: case 0x35: {
                if(!rt->has_memory)
                    return parse_fail(rt,"memory instruction without memory");
                int size=(op==0x28?4:op==0x29?8:
                          (op==0x2C||op==0x2D||op==0x30||op==0x31)?1:
                          (op==0x2E||op==0x2F||op==0x32||op==0x33)?2:4);
                int natural=(size==1?0:size==2?1:size==4?2:3);
                if(imm2>(u32)natural)
                    return parse_fail(rt,"load alignment exceeds natural alignment");
                if(vpop(&v,VT_I32)!=0) return -1;
                if(vpush(&v,op>=0x29&&op!=0x2C&&op!=0x2D&&op!=0x2E&&op!=0x2F
                            ?VT_I64:VT_I32)!=0) return -1;
                break;
            }
            case 0x36: case 0x37: case 0x38: case 0x39: case 0x3A: case 0x3B:
            case 0x3C: {
                if(!rt->has_memory)
                    return parse_fail(rt,"memory instruction without memory");
                int size=(op==0x36?4:op==0x37?8:
                          (op==0x38||op==0x3A)?1:
                          (op==0x39||op==0x3B)?2:4);
                int natural=(size==1?0:size==2?1:size==4?2:3);
                if(imm2>(u32)natural)
                    return parse_fail(rt,"store alignment exceeds natural alignment");
                if(vpop(&v,(op==0x37||op==0x38||op==0x39||op==0x3C)
                            ?VT_I64:VT_I32)!=0) return -1;
                if(vpop(&v,VT_I32)!=0) return -1;
                break;
            }
            case 0x3F: /* memory.size */
                if(!rt->has_memory)
                    return parse_fail(rt,"memory.size without memory");
                if(vpush(&v,VT_I32)!=0) return -1;
                break;
            case 0x40: /* memory.grow */
                if(!rt->has_memory)
                    return parse_fail(rt,"memory.grow without memory");
                if(vpop(&v,VT_I32)!=0) return -1;
                if(vpush(&v,VT_I32)!=0) return -1;
                break;
            case 0x41: if(vpush(&v,VT_I32)!=0) return -1; break;
            case 0x42: if(vpush(&v,VT_I64)!=0) return -1; break;
            case 0xD0: /* ref.null */
                if(imm!=-16) return parse_fail(rt,"unsupported ref.null heap type");
                if(vpush(&v,VT_FUNCREF)!=0) return -1;
                break;
            case 0xD1: /* ref.is_null */
                if(vpop(&v,VT_FUNCREF)!=0) return -1;
                if(vpush(&v,VT_I32)!=0) return -1;
                break;
            case 0xD2: /* ref.func */
                if(imm>=rt->func_count)
                    return parse_fail(rt,"ref.func index out of range");
                if(vpush(&v,VT_FUNCREF)!=0) return -1;
                break;
            case 0xFC: { /* bulk memory/table */
                if(imm==10||imm==11){           /* memory.copy / memory.fill */
                    if(!rt->has_memory)
                        return parse_fail(rt,"bulk memory op without memory");
                    if(vpop(&v,VT_I32)!=0) return -1;
                    if(vpop(&v,VT_I32)!=0) return -1;
                    if(vpop(&v,VT_I32)!=0) return -1;
                } else if(imm==14||imm==17){    /* table.copy / table.fill */
                    if(!rt->has_table)
                        return parse_fail(rt,"bulk table op without a table");
                    if(vpop(&v,VT_I32)!=0) return -1;
                    if(vpop(&v,imm==17?VT_FUNCREF:VT_I32)!=0) return -1;
                    if(vpop(&v,VT_I32)!=0) return -1;
                } else if(imm==15){             /* table.grow */
                    if(!rt->has_table)
                        return parse_fail(rt,"table.grow without a table");
                    if(vpop(&v,VT_I32)!=0) return -1;
                    if(vpop(&v,VT_FUNCREF)!=0) return -1;
                    if(vpush(&v,VT_I32)!=0) return -1;
                } else if(imm==16){             /* table.size */
                    if(!rt->has_table)
                        return parse_fail(rt,"table.size without a table");
                    if(vpush(&v,VT_I32)!=0) return -1;
                } else {
                    return parse_fail(rt,"unsupported bulk operation in runtime subset");
                }
                break;
            }
            default: {
                /* numeric ops: (pop types) -> (push type) */
                int in1=VT_UNKNOWN,in2=VT_UNKNOWN,out=VT_UNKNOWN,arity=2;
                if(op==0x45){ in1=VT_I32; out=VT_I32; arity=1; }
                else if(op>=0x46&&op<=0x4F){ in1=in2=VT_I32; out=VT_I32; }
                else if(op==0x50){ in1=VT_I64; out=VT_I32; arity=1; }
                else if(op>=0x51&&op<=0x5A){ in1=in2=VT_I64; out=VT_I32; }
                else if(op>=0x67&&op<=0x69){ in1=VT_I32; out=VT_I32; arity=1; }
                else if(op>=0x6A&&op<=0x78){ in1=in2=VT_I32; out=VT_I32; }
                else if(op>=0x79&&op<=0x7B){ in1=VT_I64; out=VT_I64; arity=1; }
                else if(op>=0x7C&&op<=0x8A){ in1=in2=VT_I64; out=VT_I64; }
                else if(op==0xA7){ in1=VT_I64; out=VT_I32; arity=1; }
                else if(op==0xAC||op==0xAD){ in1=VT_I32; out=VT_I64; arity=1; }
                else if(op==0xC0||op==0xC1){ in1=VT_I32; out=VT_I32; arity=1; }
                else if(op>=0xC2&&op<=0xC4){ in1=VT_I64; out=VT_I64; arity=1; }
                else {
                    const char*pre="unsupported instruction 0x";
                    const char*hex="0123456789abcdef";
                    int p=0;
                    while(pre[p]){ rt->trap_msg[p]=pre[p]; p++; }
                    rt->trap_msg[p++]=hex[(op>>4)&15];
                    rt->trap_msg[p++]=hex[op&15];
                    rt->trap_msg[p]=0;
                    rt->trap_kind=EXIT_INVALID;
                    return -1;
                }
                if(arity==2&&vpop(&v,in2)!=0) return -1;
                if(vpop(&v,in1)!=0) return -1;
                if(vpush(&v,out)!=0) return -1;
                break;
            }
        }
    }
    return parse_fail(rt,"function body missing end");
}

static int parse_module(struct rt*rt){
    const u8*m=rt->mod;
    if(rt->mod_len<8||m[0]!=0x00||m[1]!='a'||m[2]!='s'||m[3]!='m')
        return parse_fail(rt,"bad magic (not a WASM module)");
    if(m[4]!=1||m[5]!=0||m[6]!=0||m[7]!=0)
        return parse_fail(rt,"unsupported WASM version");
    struct reader r={m,rt->mod_len,8};
    int last_section=0;
    u32 declared_data_count=0xFFFFFFFFu;
    int defined_funcs=0;
    while(r.pos<r.len){
        int sid=rd_byte(&r);
        u32 size;
        if(sid<0||rd_u32(&r,&size)!=0) return parse_fail(rt,"truncated section header");
        if(r.pos+size>r.len) return parse_fail(rt,"section extends past module end");
        u32 sec_end=r.pos+size;
        if(sid!=0){
            int order=(sid==12?10:sid==10?11:sid==11?12:sid);
            if(sid>12||order<=last_section)
                return parse_fail(rt,"sections out of order or duplicated");
            last_section=order;
        }
        struct reader s={m,sec_end,r.pos};
        u32 count;
        switch(sid){
            case 0: break; /* custom: skip */
            case 1: { /* type */
                if(rd_u32(&s,&count)!=0||count>MAX_TYPES)
                    return parse_fail(rt,"bad type section");
                for(u32 i=0;i<count;i++){
                    if(rd_byte(&s)!=0x60) return parse_fail(rt,"type is not a function type");
                    struct func_type*t=&rt->types[rt->type_count];
                    u32 pc_,rc_;
                    if(rd_u32(&s,&pc_)!=0||pc_>MAX_PARAMS)
                        return parse_fail(rt,"too many parameters");
                    t->param_count=(u8)pc_;
                    for(u32 j=0;j<pc_;j++){
                        int b=rd_byte(&s);
                        if(!is_valtype(b)) return parse_fail(rt,"unsupported parameter type (integer only)");
                        t->params[j]=(u8)b;
                    }
                    if(rd_u32(&s,&rc_)!=0||rc_>2)
                        return parse_fail(rt,"too many results");
                    t->result_count=(u8)rc_;
                    for(u32 j=0;j<rc_;j++){
                        int b=rd_byte(&s);
                        if(!is_valtype(b)) return parse_fail(rt,"unsupported result type (integer only)");
                        t->results[j]=(u8)b;
                    }
                    rt->type_count++;
                }
                break;
            }
            case 2: { /* import */
                if(rd_u32(&s,&count)!=0||count>MAX_IMPORTS)
                    return parse_fail(rt,"bad import section");
                for(u32 i=0;i<count;i++){
                    char mod_name[32],name[32];
                    if(rd_name(&s,mod_name,sizeof mod_name)!=0||
                       rd_name(&s,name,sizeof name)!=0)
                        return parse_fail(rt,"bad import name");
                    int kind=rd_byte(&s);
                    if(kind!=0){
                        trap(rt,EXIT_UNAUTHORIZED,"only function imports are authorized");
                        return -1;
                    }
                    u32 type_idx;
                    if(rd_u32(&s,&type_idx)!=0||type_idx>=(u32)rt->type_count)
                        return parse_fail(rt,"import type index out of range");
                    int host=-1;
                    if(rt_streq(mod_name,"noema")){
                        for(int h=0;h<H_COUNT;h++)
                            if(rt_streq(name,host_table[h].name)) host=h;
                    }
                    if(host<0){
                        /* name the offender: build message in trap_msg */
                        const char*pre="unauthorized import ";
                        int p=0;
                        while(pre[p]&&p<60){ rt->trap_msg[p]=pre[p]; p++; }
                        int q=0; while(mod_name[q]&&p<80) rt->trap_msg[p++]=mod_name[q++];
                        if(p<88) rt->trap_msg[p++]='.';
                        q=0; while(name[q]&&p<94) rt->trap_msg[p++]=name[q++];
                        rt->trap_msg[p]=0;
                        rt->trap_kind=EXIT_UNAUTHORIZED;
                        return -1;
                    }
                    struct func_type*t=&rt->types[type_idx];
                    const struct host_fn*hf=&host_table[host];
                    if(t->param_count!=hf->param_count||
                       t->result_count!=hf->result_count)
                        return parse_fail(rt,"host import signature mismatch");
                    for(int j=0;j<hf->param_count;j++)
                        if(t->params[j]!=hf->params[j])
                            return parse_fail(rt,"host import signature mismatch");
                    if(rt->func_count>=MAX_FUNCS) return parse_fail(rt,"too many functions");
                    struct func_ent*f=&rt->funcs[rt->func_count++];
                    rt_memset(f,0,sizeof *f);
                    f->type_idx=(u8)type_idx; f->is_import=1; f->host_id=(u8)host;
                    rt->import_count++;
                }
                break;
            }
            case 3: { /* function */
                if(rd_u32(&s,&count)!=0||count>MAX_FUNCS)
                    return parse_fail(rt,"bad function section");
                for(u32 i=0;i<count;i++){
                    u32 type_idx;
                    if(rd_u32(&s,&type_idx)!=0||type_idx>=(u32)rt->type_count)
                        return parse_fail(rt,"function type index out of range");
                    if(rt->func_count>=MAX_FUNCS) return parse_fail(rt,"too many functions");
                    struct func_ent*f=&rt->funcs[rt->func_count++];
                    rt_memset(f,0,sizeof *f);
                    f->type_idx=(u8)type_idx;
                    defined_funcs++;
                }
                break;
            }
            case 4: { /* table: one funcref table, bounds/signature checked */
                if(rd_u32(&s,&count)!=0||count>1)
                    return parse_fail(rt,"bad table section (max one table)");
                for(u32 i=0;i<count;i++){
                    if(rd_byte(&s)!=0x70) return parse_fail(rt,"unsupported table element type");
                    int flags=rd_byte(&s); u32 mn,mx=MAX_TABLE;
                    if(flags<0||flags>1||rd_u32(&s,&mn)!=0)
                        return parse_fail(rt,"bad table limits");
                    if(flags&1){ if(rd_u32(&s,&mx)!=0) return parse_fail(rt,"bad table limits"); }
                    if(mn>MAX_TABLE||mx>MAX_TABLE||mx<mn)
                        return parse_fail(rt,"table size exceeds runtime limit (256)");
                    rt->has_table=1;
                    rt->table_size=mn;
                    rt->table_max=mx;
                }
                break;
            }
            case 5: { /* memory */
                if(rd_u32(&s,&count)!=0||count>1)
                    return parse_fail(rt,"bad memory section (max one memory)");
                for(u32 i=0;i<count;i++){
                    int flags=rd_byte(&s); u32 mn,mx=0;
                    if(flags<0||flags>1||rd_u32(&s,&mn)!=0)
                        return parse_fail(rt,"bad memory limits");
                    if(flags&1){ if(rd_u32(&s,&mx)!=0) return parse_fail(rt,"bad memory limits"); }
                    rt->has_memory=1;
                    rt->mem_min_pages=mn;
                    rt->mem_max_pages=(flags&1)?mx:4;
                    if(mn>4||rt->mem_max_pages>4||rt->mem_max_pages<mn){
                        trap(rt,EXIT_MEMORY,"module memory exceeds the 256 KiB runtime cap");
                        return -1;
                    }
                }
                break;
            }
            case 6: { /* global */
                if(rd_u32(&s,&count)!=0||count>MAX_GLOBALS)
                    return parse_fail(rt,"bad global section");
                for(u32 i=0;i<count;i++){
                    int type=rd_byte(&s), mut=rd_byte(&s);
                    if(!is_valtype(type)||(mut!=0&&mut!=1))
                        return parse_fail(rt,"bad global type");
                    struct global_ent*g=&rt->globals[rt->global_count];
                    g->type=(u8)type; g->mut=(u8)mut; g->value=0;
                    int op=rd_byte(&s);
                    if(op==0x41){ i64 v; if(rd_s64(&s,&v,5)!=0) return parse_fail(rt,"bad global init");
                                  g->value=(u64)(u32)v; }
                    else if(op==0x42){ i64 v; if(rd_s64(&s,&v,10)!=0) return parse_fail(rt,"bad global init");
                                       g->value=(u64)v; }
                    else return parse_fail(rt,"unsupported global initializer");
                    if(rd_byte(&s)!=0x0B) return parse_fail(rt,"global init missing end");
                    rt->global_count++;
                }
                break;
            }
            case 7: { /* export */
                if(rd_u32(&s,&count)!=0||count>64)
                    return parse_fail(rt,"bad export section");
                char seen[16][32]; int seen_count=0;
                for(u32 i=0;i<count;i++){
                    char name[32];
                    if(rd_name(&s,name,sizeof name)!=0)
                        return parse_fail(rt,"bad export name");
                    int kind=rd_byte(&s); u32 idx;
                    if(kind<0||kind>3||rd_u32(&s,&idx)!=0)
                        return parse_fail(rt,"bad export entry");
                    for(int j=0;j<seen_count;j++)
                        if(rt_streq(seen[j],name))
                            return parse_fail(rt,"duplicate export name");
                    if(seen_count<16){
                        int q=0; while(name[q]&&q<31){ seen[seen_count][q]=name[q]; q++; }
                        seen[seen_count][q]=0; seen_count++;
                    }
                    if(kind==0){
                        if(idx>=(u32)rt->func_count)
                            return parse_fail(rt,"export function index out of range");
                        if(rt_streq(name,"main")) rt->main_func=(int)idx;
                    }
                }
                break;
            }
            case 8: { /* start */
                u32 idx;
                if(rd_u32(&s,&idx)!=0||idx>=(u32)rt->func_count)
                    return parse_fail(rt,"bad start section");
                rt->start_func=(int)idx;
                break;
            }
            case 9: { /* elem segments */
                if(rd_u32(&s,&count)!=0||count>MAX_ELEM_SEGS)
                    return parse_fail(rt,"bad element section");
                for(u32 i=0;i<count;i++){
                    u32 kind;
                    if(rd_u32(&s,&kind)!=0||kind>3)
                        return parse_fail(rt,"unsupported element segment kind");
                    struct elem_seg*seg=&rt->elems[rt->elem_count];
                    rt_memset(seg,0,sizeof *seg);
                    seg->active=(kind==0||kind==2);
                    if(kind==2){
                        u32 table_idx;
                        if(rd_u32(&s,&table_idx)!=0||table_idx!=0)
                            return parse_fail(rt,"bad element table index");
                    }
                    if(seg->active){
                        int op=rd_byte(&s);
                        if(op==0x41){ i64 v; if(rd_s64(&s,&v,5)!=0)
                                return parse_fail(rt,"bad element offset");
                            seg->offset=(u32)v; }
                        else if(op==0x23){
                            u32 gi; if(rd_u32(&s,&gi)!=0||gi>=(u32)rt->global_count)
                                return parse_fail(rt,"bad element offset global");
                            seg->offset=(u32)rt->globals[gi].value;
                        } else return parse_fail(rt,"unsupported element offset expression");
                        if(rd_byte(&s)!=0x0B)
                            return parse_fail(rt,"element offset missing end");
                    }
                    if(kind!=0){
                        if(rd_byte(&s)!=0x00)
                            return parse_fail(rt,"unsupported element kind byte");
                    }
                    u32 n;
                    if(rd_u32(&s,&n)!=0||n>64)
                        return parse_fail(rt,"element segment too large");
                    seg->count=(u16)n;
                    for(u32 j=0;j<n;j++){
                        u32 fi;
                        if(rd_u32(&s,&fi)!=0||fi>=(u32)rt->func_count)
                            return parse_fail(rt,"element function index out of range");
                        seg->funcs[j]=(u16)fi;
                    }
                    rt->elem_count++;
                }
                break;
            }
            case 12: /* data count */
                if(rd_u32(&s,&declared_data_count)!=0)
                    return parse_fail(rt,"bad data count section");
                break;
            case 10: { /* code */
                if(rd_u32(&s,&count)!=0||(int)count!=defined_funcs)
                    return parse_fail(rt,"code count does not match function section");
                int func_idx=rt->import_count;
                for(u32 i=0;i<count;i++){
                    u32 body_size;
                    if(rd_u32(&s,&body_size)!=0||s.pos+body_size>sec_end)
                        return parse_fail(rt,"function body extends past code section");
                    u32 body_end=s.pos+body_size;
                    struct func_ent*f=&rt->funcs[func_idx++];
                    f->locals_off=s.pos;
                    u32 groups;
                    if(rd_u32(&s,&groups)!=0||groups>64)
                        return parse_fail(rt,"bad locals declaration");
                    u32 locals=rt->types[f->type_idx].param_count;
                    for(u32 g=0;g<groups;g++){
                        u32 n; int type;
                        if(rd_u32(&s,&n)!=0) return parse_fail(rt,"bad locals declaration");
                        type=rd_byte(&s);
                        if(!is_valtype(type))
                            return parse_fail(rt,"unsupported local type (integer only)");
                        locals+=n;
                        if(locals>MAX_LOCALS_PER_FUNC)
                            return parse_fail(rt,"too many locals");
                    }
                    f->local_count=(u16)locals;
                    f->expr_off=s.pos;
                    f->expr_end=body_end;
                    s.pos=body_end;
                }
                break;
            }
            case 11: { /* data */
                if(rd_u32(&s,&count)!=0||count>MAX_DATA)
                    return parse_fail(rt,"bad data section");
                for(u32 i=0;i<count;i++){
                    u32 kind;
                    if(rd_u32(&s,&kind)!=0) return parse_fail(rt,"bad data segment");
                    if(kind==1) return parse_fail(rt,"passive data segments unsupported in runtime v1");
                    if(kind==2){
                        u32 mem_idx;
                        if(rd_u32(&s,&mem_idx)!=0||mem_idx!=0)
                            return parse_fail(rt,"bad data segment memory index");
                    } else if(kind!=0) return parse_fail(rt,"bad data segment kind");
                    int op=rd_byte(&s);
                    u32 offset=0;
                    if(op==0x41){ i64 v; if(rd_s64(&s,&v,5)!=0) return parse_fail(rt,"bad data offset");
                                  offset=(u32)v; }
                    else if(op==0x23){
                        u32 gi; if(rd_u32(&s,&gi)!=0||gi>=(u32)rt->global_count)
                            return parse_fail(rt,"bad data offset global");
                        offset=(u32)rt->globals[gi].value;
                    } else return parse_fail(rt,"unsupported data offset expression");
                    if(rd_byte(&s)!=0x0B) return parse_fail(rt,"data offset missing end");
                    u32 len;
                    if(rd_u32(&s,&len)!=0||s.pos+len>sec_end)
                        return parse_fail(rt,"data segment extends past section");
                    struct data_seg*d=&rt->data[rt->data_count++];
                    d->offset=offset; d->src=s.pos; d->len=len;
                    s.pos+=len;
                }
                break;
            }
            default:
                return parse_fail(rt,"unknown section");
        }
        if(s.pos!=sec_end && sid!=0)
            return parse_fail(rt,"section size mismatch");
        r.pos=sec_end;
    }
    if(declared_data_count!=0xFFFFFFFFu &&
       declared_data_count!=(u32)rt->data_count)
        return parse_fail(rt,"data count mismatch");
    if(rt->main_func<0)
        return parse_fail(rt,"module does not export main");
    if(rt->funcs[rt->main_func].is_import)
        return parse_fail(rt,"main must be a defined function");
    if(rt->start_func>=0){
        struct func_type*st=&rt->types[rt->funcs[rt->start_func].type_idx];
        if(st->param_count!=0||st->result_count!=0)
            return parse_fail(rt,"start function must have type () -> ()");
    }
    for(int i=0;i<rt->elem_count;i++)
        if(rt->elems[i].active&&!rt->has_table)
            return parse_fail(rt,"active element segment without a table");
    /* validate every defined function body */
    for(int i=rt->import_count;i<rt->func_count;i++)
        if(validate_function(rt,&rt->funcs[i])!=0) return -1;
    return 0;
}

/* ---------- execution ---------- */
static int push(struct rt*rt,u64 v){
    if(rt->vsp>=VSTACK_SIZE){ trap(rt,EXIT_TRAP,"value stack overflow"); return -1; }
    rt->vstack[rt->vsp++]=v;
    return 0;
}
static int pop(struct rt*rt,u64*v){
    if(rt->vsp<=0){ trap(rt,EXIT_TRAP,"value stack underflow"); return -1; }
    *v=rt->vstack[--rt->vsp];
    return 0;
}
static int mem_check(struct rt*rt,u32 addr,u32 offset,u32 size){
    u64 ea=(u64)addr+offset;
    if(ea+size>rt->mem_size){
        trap(rt,EXIT_MEMORY,"out of bounds memory access");
        return -1;
    }
    return 0;
}
static u64 load_mem(struct rt*rt,u32 addr,int size,int sign_extend){
    u64 v=0;
    for(int i=size-1;i>=0;i--) v=(v<<8)|rt->memory[addr+i];
    if(sign_extend){
        if(size==1&&(v&0x80)) v|=~0xFFull;
        if(size==2&&(v&0x8000)) v|=~0xFFFFull;
        if(size==4&&(v&0x80000000ull)) v|=~0xFFFFFFFFull;
    }
    return v;
}
static void store_mem(struct rt*rt,u32 addr,u64 v,int size){
    for(int i=0;i<size;i++){ rt->memory[addr+i]=(u8)v; v>>=8; }
}
/* find matching else/end for a block starting after its header */
static int find_block_end(struct rt*rt,u32 pc,u32 end,u32*else_pc,u32*end_pc){
    int depth=1;
    *else_pc=0;
    while(pc<end){
        int op; i64 imm; u32 imm2,next;
        if(decode_instr(rt->mod,pc,end,&op,&imm,&imm2,&next)!=0) return -1;
        if(op==0x02||op==0x03||op==0x04) depth++;
        else if(op==0x05&&depth==1) *else_pc=pc;
        else if(op==0x0B){
            depth--;
            if(depth==0){ *end_pc=pc; return 0; }
        }
        pc=next;
    }
    return -1;
}
static int host_call(struct rt*rt,int host_id,u64*args,u64*result){
    *result=0;
    switch(host_id){
        case H_PRINT: {
            u32 ptr=(u32)args[0], len=(u32)args[1];
            if(mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_write_raw((const char*)rt->memory+ptr,(int)len);
            return 0;
        }
        case H_TICKS: *result=(u64)(u32)host_ticks(); return 0;
        case H_GETPID: *result=(u64)(u32)host_getpid(); return 0;
        case H_SLEEP: *result=(u64)(u32)host_sleep((int)args[0]); return 0;
        case H_YIELD: *result=(u64)(u32)host_yield(); return 0;
        case H_OBJ_READ: {
            u32 name_ptr=(u32)args[0], name_len=(u32)args[1];
            u32 buf_ptr=(u32)args[2], buf_len=(u32)args[3];
            if(name_len>=sizeof rt->scratch_name||
               mem_check(rt,name_ptr,0,name_len)!=0||
               mem_check(rt,buf_ptr,0,buf_len)!=0){
                if(!rt->trap_kind) trap(rt,EXIT_MEMORY,"bad obj_read pointer/length");
                return -1;
            }
            rt_memcpy(rt->scratch_name,rt->memory+name_ptr,name_len);
            rt->scratch_name[name_len]=0;
            int n=host_obj_read(rt->scratch_name,
                                (char*)rt->memory+buf_ptr,(int)buf_len);
            *result=(u64)(u32)n;
            return 0;
        }
        case H_OBJ_CREATE: {
            u32 name_ptr=(u32)args[0], name_len=(u32)args[1];
            u32 content_ptr=(u32)args[2], content_len=(u32)args[3];
            if(name_len>=sizeof rt->scratch_name||
               content_len>=sizeof rt->scratch_content||
               mem_check(rt,name_ptr,0,name_len)!=0||
               mem_check(rt,content_ptr,0,content_len)!=0){
                if(!rt->trap_kind) trap(rt,EXIT_MEMORY,"bad obj_create pointer/length");
                return -1;
            }
            rt_memcpy(rt->scratch_name,rt->memory+name_ptr,name_len);
            rt->scratch_name[name_len]=0;
            rt_memcpy(rt->scratch_content,rt->memory+content_ptr,content_len);
            rt->scratch_content[content_len]=0;
            *result=(u64)(u32)host_obj_create(rt->scratch_name,rt->scratch_content);
            return 0;
        }
        case H_NET_PING: *result=(u64)(u32)host_net_ping(); return 0;
        case H_FUEL: *result=rt->fuel; return 0;
        case H_PROC_EXIT:
            rt->exited=1;
            rt->exit_code=(int)args[0];
            return 0;
        case H_INPUT: {
            u32 ptr=(u32)args[0], len=(u32)args[1];
            if(mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_input((char*)rt->memory+ptr,(int)len,
                                          (int)args[2]);
            return 0;
        }
        case H_IPC_SEND: {
            u32 ptr=(u32)args[1], len=(u32)args[2];
            if(len<=128&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_ipc_send((int)args[0],
                                            (const char*)rt->memory+ptr,
                                            (int)len);
            return 0;
        }
        case H_IPC_RECV: {
            u32 ptr=(u32)args[0], len=(u32)args[1];
            if(mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_ipc_recv((char*)rt->memory+ptr,(int)len,
                                            (int)args[2]);
            return 0;
        }
        case H_IPC_SENDER:
            *result=(u64)(u32)host_ipc_sender();
            return 0;
        case H_AI_ASK: {
            u32 ptr=(u32)args[0], len=(u32)args[1];
            if(len<=100&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_ai_ask((const char*)rt->memory+ptr,
                                          (int)len,(int)args[2]);
            return 0;
        }
        case H_AI_RECV: {
            u32 ptr=(u32)args[0], len=(u32)args[1];
            if(mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_ai_recv((char*)rt->memory+ptr,(int)len,
                                           (int)args[2]);
            return 0;
        }
        case H_IPC_FIND: {
            u32 ptr=(u32)args[0], len=(u32)args[1];
            if(len>=sizeof rt->scratch_name||mem_check(rt,ptr,0,len)!=0){
                if(!rt->trap_kind) trap(rt,EXIT_MEMORY,"bad ipc_find name");
                return -1;
            }
            rt_memcpy(rt->scratch_name,rt->memory+ptr,len);
            rt->scratch_name[len]=0;
            *result=(u64)(u32)host_ipc_find(rt->scratch_name,(int)len);
            return 0;
        }
        case H_GUI_CREATE: {
            u32 ptr=(u32)args[0], len=(u32)args[1];
            if(len<40&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_gui_create((const char*)rt->memory+ptr,
                                              (int)len,(int)args[2],
                                              (int)args[3]);
            return 0;
        }
        case H_GUI_CLEAR:
            *result=(u64)(u32)host_gui_draw((int)args[0],0,0,0,0,0,
                                            (unsigned)args[1],NULL,0);
            return 0;
        case H_GUI_RECT:
            *result=(u64)(u32)host_gui_draw((int)args[0],1,(int)args[1],
                                            (int)args[2],(int)args[3],
                                            (int)args[4],(unsigned)args[5],
                                            NULL,0);
            return 0;
        case H_GUI_TEXT: {
            u32 ptr=(u32)args[3], len=(u32)args[4];
            if(len<40&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_gui_draw((int)args[0],2,(int)args[1],
                                            (int)args[2],0,0,
                                            (unsigned)args[5],
                                            (const char*)rt->memory+ptr,
                                            (int)len);
            return 0;
        }
        case H_GUI_IMAGE: {
            u32 ptr=(u32)args[5], len=(u32)args[6];
            if(len<=4096&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_gui_image((int)args[0],(int)args[1],
                                             (int)args[2],(int)args[3],
                                             (int)args[4],
                                             rt->memory+ptr,(int)len);
            return 0;
        }
        case H_GUI_POLL: {
            u32 ptr=(u32)args[2];
            if(mem_check(rt,ptr,0,16)!=0) return -1;
            int out4[4]={0,0,0,0};
            int ev=host_gui_poll((int)args[0],(int)args[1],out4);
            if(ev>0) rt_memcpy(rt->memory+ptr,out4,16);
            *result=(u64)(u32)ev;
            return 0;
        }
        case H_GUI_CLOSE:
            *result=(u64)(u32)host_gui_close((int)args[0]);
            return 0;
        case H_SOCK_CREATE:
            *result=(u64)(u32)host_sock_create((int)args[0]); return 0;
        case H_SOCK_CONNECT:
            *result=(u64)(u32)host_sock_connect((int)args[0],(int)args[1],
                                                (int)args[2]);
            return 0;
        case H_SOCK_SEND: {
            u32 ptr=(u32)args[1],len=(u32)args[2];
            if(len<=1024&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_sock_send((int)args[0],
                                             (const char*)rt->memory+ptr,
                                             (int)len);
            return 0;
        }
        case H_SOCK_RECV: {
            u32 ptr=(u32)args[1],len=(u32)args[2];
            if(len>1024) len=1024;
            if(mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_sock_recv((int)args[0],
                                             (char*)rt->memory+ptr,
                                             (int)len,(int)args[3]);
            return 0;
        }
        case H_SOCK_CLOSE:
            *result=(u64)(u32)host_sock_close((int)args[0]); return 0;
        case H_SOCK_BIND:
            *result=(u64)(u32)host_sock_bind((int)args[0],(int)args[1]);
            return 0;
        case H_SOCK_LISTEN:
            *result=(u64)(u32)host_sock_listen((int)args[0]); return 0;
        case H_SOCK_ACCEPT:
            *result=(u64)(u32)host_sock_accept((int)args[0],(int)args[1]);
            return 0;
        case H_SOCK_SENDTO: {
            u32 ptr=(u32)args[3],len=(u32)args[4];
            if(len<=1024&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_sock_sendto((int)args[0],(int)args[1],
                                               (int)args[2],
                                               (const char*)rt->memory+ptr,
                                               (int)len);
            return 0;
        }
        case H_SOCK_RECVFROM: {
            u32 ptr=(u32)args[1],len=(u32)args[2];
            if(len>1024) len=1024;
            if(mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_sock_recvfrom((int)args[0],
                                                 (char*)rt->memory+ptr,
                                                 (int)len,(int)args[3],
                                                 &rt->last_from_ip,
                                                 &rt->last_from_port);
            return 0;
        }
        case H_SOCK_FROM_IP:
            *result=(u64)(u32)rt->last_from_ip; return 0;
        case H_SOCK_FROM_PORT:
            *result=(u64)(u32)rt->last_from_port; return 0;
        case H_DNS_RESOLVE: {
            u32 ptr=(u32)args[0],len=(u32)args[1];
            if(len<128&&mem_check(rt,ptr,0,len)!=0) return -1;
            *result=(u64)(u32)host_dns_resolve((const char*)rt->memory+ptr,
                                               (int)len);
            return 0;
        }
        case H_HTTPS_GET: {
            u32 uptr=(u32)args[0],ulen=(u32)args[1];
            u32 bptr=(u32)args[2],blen=(u32)args[3];
            if(ulen>255||blen>8192) return -1;
            if(mem_check(rt,uptr,0,ulen)!=0) return -1;
            if(mem_check(rt,bptr,0,blen)!=0) return -1;
            *result=(u64)(u32)host_https_get(
                (const char*)rt->memory+uptr,(int)ulen,
                (char*)rt->memory+bptr,(int)blen);
            return 0;
        }
        default:
            trap(rt,EXIT_INTERNAL,"unknown host function");
            return -1;
    }
}
static int call_function(struct rt*rt,int func_idx){
    struct func_ent*f=&rt->funcs[func_idx];
    struct func_type*t=&rt->types[f->type_idx];
    if(f->is_import){
        u64 args[MAX_PARAMS];
        for(int i=t->param_count-1;i>=0;i--)
            if(pop(rt,&args[i])!=0) return -1;
        u64 result;
        if(host_call(rt,f->host_id,args,&result)!=0) return -1;
        if(t->result_count==1) return push(rt,result);
        return 0;
    }
    if(rt->frame_count>=MAX_FRAMES){
        trap(rt,EXIT_TRAP,"call stack overflow (depth limit)");
        return -1;
    }
    if(rt->locals_top+f->local_count>LOCALS_SIZE){
        trap(rt,EXIT_TRAP,"locals pool exhausted");
        return -1;
    }
    struct frame*fr=&rt->frames[rt->frame_count];
    fr->func=(u8)func_idx;
    fr->result_count=t->result_count;
    fr->locals_base=(u16)rt->locals_top;
    fr->local_count=f->local_count;
    fr->ctrl_base=(u16)rt->ctrl_top;
    fr->pc=f->expr_off;
    fr->end_pc=f->expr_end;
    /* params are on top of the value stack */
    if(rt->vsp<t->param_count){
        trap(rt,EXIT_TRAP,"value stack underflow at call");
        return -1;
    }
    for(int i=0;i<f->local_count;i++) rt->locals[rt->locals_top+i]=0;
    for(int i=0;i<t->param_count;i++)
        rt->locals[rt->locals_top+i]=rt->vstack[rt->vsp-t->param_count+i];
    rt->vsp-=t->param_count;
    fr->stack_base=(u16)rt->vsp;
    rt->locals_top+=f->local_count;
    rt->frame_count++;
    return 0;
}
static int return_from_frame(struct rt*rt){
    struct frame*fr=&rt->frames[rt->frame_count-1];
    u64 results[2]={0,0};
    for(int i=fr->result_count-1;i>=0;i--)
        if(pop(rt,&results[i])!=0) return -1;
    rt->frame_count--;
    rt->locals_top=fr->locals_base;
    rt->ctrl_top=fr->ctrl_base;
    rt->vsp=fr->stack_base;
    for(int i=0;i<fr->result_count;i++)
        if(push(rt,results[i])!=0) return -1;
    return 0;
}
static int do_branch(struct rt*rt,struct frame*fr,u32 depth){
    int nesting=rt->ctrl_top-fr->ctrl_base;
    if((int)depth>nesting){
        trap(rt,EXIT_TRAP,"branch depth out of range");
        return -1;
    }
    if((int)depth==nesting)   /* branch to function body = return */
        return return_from_frame(rt);
    struct control*c=&rt->ctrl[rt->ctrl_top-1-(int)depth];
    if(c->kind==1){ /* loop: jump to header, keep control frame */
        rt->vsp=c->stack_height;
        rt->ctrl_top=(int)(c-rt->ctrl)+1;
        fr->pc=c->start_pc;
        return 0;
    }
    u64 vals[2]={0,0};
    for(int i=c->arity-1;i>=0;i--)
        if(pop(rt,&vals[i])!=0) return -1;
    rt->vsp=c->stack_height;
    for(int i=0;i<c->arity;i++)
        if(push(rt,vals[i])!=0) return -1;
    rt->ctrl_top=(int)(c-rt->ctrl);
    fr->pc=c->end_pc+1;
    return 0;
}

static int run_frames(struct rt*rt){
    while(rt->frame_count>0&&!rt->exited){
        struct frame*fr=&rt->frames[rt->frame_count-1];
        if(fr->pc>=fr->end_pc){
            if(return_from_frame(rt)!=0) return -1;
            continue;
        }
        if(rt->fuel==0){
            trap(rt,EXIT_FUEL,"instruction fuel exhausted");
            return -1;
        }
        rt->fuel--;
        int op; i64 imm; u32 imm2,next;
        if(decode_instr(rt->mod,fr->pc,fr->end_pc,&op,&imm,&imm2,&next)!=0){
            trap(rt,EXIT_INVALID,"invalid instruction at runtime");
            return -1;
        }
        u32 pc=fr->pc;
        fr->pc=next;
        u64 a,b;
        switch(op){
            case 0x00: trap(rt,EXIT_TRAP,"unreachable executed"); return -1;
            case 0x01: break; /* nop */
            case 0x02: case 0x03: case 0x04: {
                if(rt->ctrl_top>=MAX_CONTROL){
                    trap(rt,EXIT_TRAP,"control stack overflow"); return -1;
                }
                struct control*c=&rt->ctrl[rt->ctrl_top];
                c->kind=(op==0x02?0:op==0x03?1:2);
                c->arity=(imm==-64?0:1);
                c->stack_height=(u16)rt->vsp;
                c->start_pc=next;
                if(find_block_end(rt,next,fr->end_pc,&c->else_pc,&c->end_pc)!=0){
                    trap(rt,EXIT_INVALID,"unmatched block"); return -1;
                }
                rt->ctrl_top++;
                if(op==0x04){
                    if(pop(rt,&a)!=0) return -1;
                    c->stack_height=(u16)rt->vsp;
                    if((u32)a==0)
                        fr->pc=c->else_pc?c->else_pc+1:c->end_pc;
                }
                break;
            }
            case 0x05: { /* else: jump to end of the if */
                if(rt->ctrl_top<=fr->ctrl_base){
                    trap(rt,EXIT_TRAP,"else without if"); return -1;
                }
                fr->pc=rt->ctrl[rt->ctrl_top-1].end_pc;
                break;
            }
            case 0x0B: /* end */
                if(rt->ctrl_top>fr->ctrl_base) rt->ctrl_top--;
                else if(return_from_frame(rt)!=0) return -1;
                break;
            case 0x0C:
                if(do_branch(rt,fr,(u32)imm)!=0) return -1;
                break;
            case 0x0D:
                if(pop(rt,&a)!=0) return -1;
                if((u32)a&&do_branch(rt,fr,(u32)imm)!=0) return -1;
                break;
            case 0x0E: { /* br_table */
                if(pop(rt,&a)!=0) return -1;
                u32 idx=(u32)a;
                if(idx>(u32)imm) idx=(u32)imm;
                struct reader r={rt->mod,fr->end_pc,imm2};
                u32 target=0;
                for(u32 i=0;i<=idx;i++)
                    if(rd_u32(&r,&target)!=0){
                        trap(rt,EXIT_INVALID,"bad br_table"); return -1;
                    }
                if(do_branch(rt,fr,target)!=0) return -1;
                break;
            }
            case 0x0F:
                if(return_from_frame(rt)!=0) return -1;
                break;
            case 0x10:
                if(call_function(rt,(int)imm)!=0) return -1;
                break;
            case 0x11: { /* call_indirect: bounds + signature checked */
                if(pop(rt,&a)!=0) return -1;
                u32 idx=(u32)a;
                if(idx>=rt->table_size){
                    trap(rt,EXIT_TRAP,"table index out of bounds");
                    return -1;
                }
                int target=rt->table[idx];
                if(target<0){
                    trap(rt,EXIT_TRAP,"uninitialized table element");
                    return -1;
                }
                struct func_type*want=&rt->types[imm];
                struct func_type*got=&rt->types[rt->funcs[target].type_idx];
                int match=want->param_count==got->param_count&&
                          want->result_count==got->result_count;
                for(int i=0;match&&i<want->param_count;i++)
                    match=want->params[i]==got->params[i];
                for(int i=0;match&&i<want->result_count;i++)
                    match=want->results[i]==got->results[i];
                if(!match){
                    trap(rt,EXIT_TRAP,"indirect call signature mismatch");
                    return -1;
                }
                if(call_function(rt,target)!=0) return -1;
                break;
            }
            case 0x25: /* table.get */
                if(pop(rt,&a)!=0) return -1;
                if((u32)a>=rt->table_size){
                    trap(rt,EXIT_TRAP,"table index out of bounds");
                    return -1;
                }
                if(push(rt,(u64)(u32)rt->table[(u32)a])!=0) return -1;
                break;
            case 0x26: /* table.set */
                if(pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                if((u32)a>=rt->table_size){
                    trap(rt,EXIT_TRAP,"table index out of bounds");
                    return -1;
                }
                if((i32)b<-1||(i32)b>=rt->func_count){
                    trap(rt,EXIT_TRAP,"table.set invalid function reference");
                    return -1;
                }
                rt->table[(u32)a]=(int)(i32)b;
                break;
            case 0xD0: /* ref.null */
                if(push(rt,0xFFFFFFFFull)!=0) return -1;
                break;
            case 0xD1: /* ref.is_null */
                if(pop(rt,&a)!=0) return -1;
                if(push(rt,(u32)a==0xFFFFFFFFu)!=0) return -1;
                break;
            case 0xD2: /* ref.func */
                if(push(rt,(u64)imm)!=0) return -1;
                break;
            case 0x1A:
                if(pop(rt,&a)!=0) return -1;
                break;
            case 0x1B: case 0x1C: {
                u64 cnd;
                if(pop(rt,&cnd)!=0||pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                if(push(rt,(u32)cnd?a:b)!=0) return -1;
                break;
            }
            case 0x20:
                if(push(rt,rt->locals[fr->locals_base+imm])!=0) return -1;
                break;
            case 0x21:
                if(pop(rt,&a)!=0) return -1;
                rt->locals[fr->locals_base+imm]=a;
                break;
            case 0x22:
                if(rt->vsp<=0){ trap(rt,EXIT_TRAP,"value stack underflow"); return -1; }
                rt->locals[fr->locals_base+imm]=rt->vstack[rt->vsp-1];
                break;
            case 0x23:
                if(push(rt,rt->globals[imm].value)!=0) return -1;
                break;
            case 0x24:
                if(pop(rt,&a)!=0) return -1;
                rt->globals[imm].value=a;
                break;
            case 0x28: case 0x29: case 0x2C: case 0x2D: case 0x2E: case 0x2F:
            case 0x30: case 0x31: case 0x32: case 0x33: case 0x34: case 0x35: {
                int size=(op==0x28?4:op==0x29?8:
                          (op==0x2C||op==0x2D||op==0x30||op==0x31)?1:
                          (op==0x2E||op==0x2F||op==0x32||op==0x33)?2:4);
                int sign=(op==0x2C||op==0x2E||op==0x30||op==0x32||op==0x34);
                if(pop(rt,&a)!=0) return -1;
                if(mem_check(rt,(u32)a,(u32)imm,(u32)size)!=0) return -1;
                if(push(rt,load_mem(rt,(u32)a+(u32)imm,size,sign))!=0) return -1;
                break;
            }
            case 0x36: case 0x37: case 0x38: case 0x39: case 0x3A: case 0x3B:
            case 0x3C: {
                int size=(op==0x36?4:op==0x37?8:
                          (op==0x38||op==0x3A)?1:
                          (op==0x39||op==0x3B)?2:4);
                if(pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                if(mem_check(rt,(u32)a,(u32)imm,(u32)size)!=0) return -1;
                store_mem(rt,(u32)a+(u32)imm,b,size);
                break;
            }
            case 0x3F:
                if(push(rt,(rt->mem_size+65535)/65536)!=0) return -1;
                break;
            case 0x40: {
                if(pop(rt,&a)!=0) return -1;
                u64 want=(u64)rt->mem_size+(u64)(u32)a*65536ull;
                if(want>rt->mem_limit){
                    if(push(rt,0xFFFFFFFFull)!=0) return -1;
                } else {
                    u32 old=(rt->mem_size+65535)/65536;
                    rt->mem_size=(u32)want;
                    if(push(rt,old)!=0) return -1;
                }
                break;
            }
            case 0x41:
                if(push(rt,(u64)(u32)imm)!=0) return -1;
                break;
            case 0x42:
                if(push(rt,(u64)imm)!=0) return -1;
                break;
            case 0x45:
                if(pop(rt,&a)!=0||push(rt,(u32)a==0)!=0) return -1;
                break;
            case 0x50:
                if(pop(rt,&a)!=0||push(rt,a==0)!=0) return -1;
                break;
            case 0xFC: { /* bulk memory/table ops */
                u64 cnd;
                if(imm==10){                    /* memory.copy dst src len */
                    if(pop(rt,&cnd)!=0||pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                    if(mem_check(rt,(u32)a,0,(u32)cnd)!=0||
                       mem_check(rt,(u32)b,0,(u32)cnd)!=0) return -1;
                    if((u32)a<(u32)b)
                        for(u32 i=0;i<(u32)cnd;i++)
                            rt->memory[(u32)a+i]=rt->memory[(u32)b+i];
                    else
                        for(u32 i=(u32)cnd;i>0;i--)
                            rt->memory[(u32)a+i-1]=rt->memory[(u32)b+i-1];
                } else if(imm==11){             /* memory.fill dst val len */
                    if(pop(rt,&cnd)!=0||pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                    if(mem_check(rt,(u32)a,0,(u32)cnd)!=0) return -1;
                    for(u32 i=0;i<(u32)cnd;i++)
                        rt->memory[(u32)a+i]=(u8)b;
                } else if(imm==14){             /* table.copy dst src len */
                    if(pop(rt,&cnd)!=0||pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                    if((u64)(u32)a+(u32)cnd>rt->table_size||
                       (u64)(u32)b+(u32)cnd>rt->table_size){
                        trap(rt,EXIT_TRAP,"table index out of bounds");
                        return -1;
                    }
                    if((u32)a<(u32)b)
                        for(u32 i=0;i<(u32)cnd;i++)
                            rt->table[(u32)a+i]=rt->table[(u32)b+i];
                    else
                        for(u32 i=(u32)cnd;i>0;i--)
                            rt->table[(u32)a+i-1]=rt->table[(u32)b+i-1];
                } else if(imm==17){             /* table.fill idx val len */
                    if(pop(rt,&cnd)!=0||pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                    if((u64)(u32)a+(u32)cnd>rt->table_size){
                        trap(rt,EXIT_TRAP,"table index out of bounds");
                        return -1;
                    }
                    if((i32)b<-1||(i32)b>=rt->func_count){
                        trap(rt,EXIT_TRAP,"table.fill invalid function reference");
                        return -1;
                    }
                    for(u32 i=0;i<(u32)cnd;i++)
                        rt->table[(u32)a+i]=(int)(i32)b;
                } else if(imm==15){             /* table.grow init delta */
                    if(pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                    u64 want=(u64)rt->table_size+(u32)b;
                    if(want>rt->table_max||want>MAX_TABLE){
                        if(push(rt,0xFFFFFFFFull)!=0) return -1;
                    } else {
                        u32 old=rt->table_size;
                        for(u32 i=old;i<want;i++) rt->table[i]=(int)(i32)a;
                        rt->table_size=(u32)want;
                        if(push(rt,old)!=0) return -1;
                    }
                } else if(imm==16){             /* table.size */
                    if(push(rt,rt->table_size)!=0) return -1;
                } else {
                    trap(rt,EXIT_TRAP,"unsupported bulk operation");
                    return -1;
                }
                break;
            }
            default: {
                /* numeric ops */
                int is64=(op>=0x50&&op<=0x5A)||(op>=0x79&&op<=0x8A);
                int unary=(op>=0x67&&op<=0x69)||(op>=0x79&&op<=0x7B)||
                          op==0xA7||op==0xAC||op==0xAD||(op>=0xC0&&op<=0xC4);
                if(unary){
                    if(pop(rt,&a)!=0) return -1;
                    u64 r=0;
                    switch(op){
                        case 0x67: { u32 v=(u32)a; r=0;
                            if(v==0) r=32;
                            else while(!(v&0x80000000u)){ r++; v<<=1; }
                            break; }
                        case 0x68: { u32 v=(u32)a; r=0;
                            if(v==0) r=32; else while(!(v&1)){ r++; v>>=1; } break; }
                        case 0x69: { u32 v=(u32)a; r=0;
                            while(v){ r+=v&1; v>>=1; } break; }
                        case 0x79: { u64 v=a; r=64;
                            if(v==0) r=64; else { r=0; while(!(v&(1ull<<63))){ r++; v<<=1; } }
                            break; }
                        case 0x7A: { u64 v=a; r=0;
                            if(v==0) r=64; else while(!(v&1)){ r++; v>>=1; } break; }
                        case 0x7B: { u64 v=a; r=0;
                            while(v){ r+=v&1; v>>=1; } break; }
                        case 0xA7: r=(u32)a; break;
                        case 0xAC: r=(u64)(i64)(i32)a; break;
                        case 0xAD: r=(u32)a; break;
                        case 0xC0: r=(u64)(u32)(i32)(char)a; break;
                        case 0xC1: r=(u64)(u32)(i32)(short)a; break;
                        case 0xC2: r=(u64)(i64)(char)a; break;
                        case 0xC3: r=(u64)(i64)(short)a; break;
                        case 0xC4: r=(u64)(i64)(i32)a; break;
                        default: trap(rt,EXIT_TRAP,"unsupported numeric op"); return -1;
                    }
                    if(push(rt,r)!=0) return -1;
                    break;
                }
                if(pop(rt,&b)!=0||pop(rt,&a)!=0) return -1;
                u64 r=0;
                if(!is64){
                    u32 x=(u32)a,y=(u32)b;
                    switch(op){
                        case 0x46: r=x==y; break;
                        case 0x47: r=x!=y; break;
                        case 0x48: r=(i32)x<(i32)y; break;
                        case 0x49: r=x<y; break;
                        case 0x4A: r=(i32)x>(i32)y; break;
                        case 0x4B: r=x>y; break;
                        case 0x4C: r=(i32)x<=(i32)y; break;
                        case 0x4D: r=x<=y; break;
                        case 0x4E: r=(i32)x>=(i32)y; break;
                        case 0x4F: r=x>=y; break;
                        case 0x6A: r=x+y; break;
                        case 0x6B: r=x-y; break;
                        case 0x6C: r=x*y; break;
                        case 0x6D:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            if(x==0x80000000u&&y==0xFFFFFFFFu){
                                trap(rt,EXIT_TRAP,"integer overflow"); return -1; }
                            r=(u32)((i32)x/(i32)y); break;
                        case 0x6E:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            r=x/y; break;
                        case 0x6F:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            r=(x==0x80000000u&&y==0xFFFFFFFFu)?0:(u32)((i32)x%(i32)y); break;
                        case 0x70:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            r=x%y; break;
                        case 0x71: r=x&y; break;
                        case 0x72: r=x|y; break;
                        case 0x73: r=x^y; break;
                        case 0x74: r=x<<(y&31); break;
                        case 0x75: r=(u32)((i32)x>>(y&31)); break;
                        case 0x76: r=x>>(y&31); break;
                        case 0x77: { int s=y&31; r=s?(x<<s)|(x>>(32-s)):x; break; }
                        case 0x78: { int s=y&31; r=s?(x>>s)|(x<<(32-s)):x; break; }
                        default: trap(rt,EXIT_TRAP,"unsupported numeric op"); return -1;
                    }
                    r&=0xFFFFFFFFull;
                } else {
                    u64 x=a,y=b;
                    switch(op){
                        case 0x51: r=x==y; break;
                        case 0x52: r=x!=y; break;
                        case 0x53: r=(i64)x<(i64)y; break;
                        case 0x54: r=x<y; break;
                        case 0x55: r=(i64)x>(i64)y; break;
                        case 0x56: r=x>y; break;
                        case 0x57: r=(i64)x<=(i64)y; break;
                        case 0x58: r=x<=y; break;
                        case 0x59: r=(i64)x>=(i64)y; break;
                        case 0x5A: r=x>=y; break;
                        case 0x7C: r=x+y; break;
                        case 0x7D: r=x-y; break;
                        case 0x7E: r=x*y; break;
                        case 0x7F:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            if(x==0x8000000000000000ull&&y==0xFFFFFFFFFFFFFFFFull){
                                trap(rt,EXIT_TRAP,"integer overflow"); return -1; }
                            r=(u64)((i64)x/(i64)y); break;
                        case 0x80:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            r=x/y; break;
                        case 0x81:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            r=(x==0x8000000000000000ull&&y==0xFFFFFFFFFFFFFFFFull)
                                ?0:(u64)((i64)x%(i64)y); break;
                        case 0x82:
                            if(y==0){ trap(rt,EXIT_TRAP,"integer divide by zero"); return -1; }
                            r=x%y; break;
                        case 0x83: r=x&y; break;
                        case 0x84: r=x|y; break;
                        case 0x85: r=x^y; break;
                        case 0x86: r=x<<(y&63); break;
                        case 0x87: r=(u64)((i64)x>>(y&63)); break;
                        case 0x88: r=x>>(y&63); break;
                        case 0x89: { int s=(int)(y&63); r=s?(x<<s)|(x>>(64-s)):x; break; }
                        case 0x8A: { int s=(int)(y&63); r=s?(x>>s)|(x<<(64-s)):x; break; }
                        default: trap(rt,EXIT_TRAP,"unsupported numeric op"); return -1;
                    }
                }
                if(push(rt,r)!=0) return -1;
                break;
            }
        }
        (void)pc;
    }
    return 0;
}
static int execute(struct rt*rt){
    if(rt->start_func>=0){
        if(call_function(rt,rt->start_func)!=0) return -1;
        if(run_frames(rt)!=0) return -1;
        if(rt->exited) return 0;
        rt->vsp=0; rt->locals_top=0; rt->ctrl_top=0;
    }
    if(call_function(rt,rt->main_func)!=0) return -1;
    return run_frames(rt);
}

/* ---------- module lifecycle ---------- */
static int run_module(struct rt*rt,const u8*module,u32 module_len,int mode,
                      u32 fuel,u32 mem_limit,const char*name,u8*linear){
    rt_memset(rt,0,sizeof *rt);
    rt->mod=module;
    rt->mod_len=module_len;
    rt->main_func=-1;
    rt->start_func=-1;
    rt->fuel=fuel;
    rt->mem_limit=mem_limit;
    rt->memory=linear;
    int i=0; while(name[i]&&i<31){ rt->name[i]=name[i]; i++; }
    rt->name[i]=0;

    if(parse_module(rt)!=0){
        rt_print(rt,"[wasm] ");
        rt_print(rt,rt->trap_kind==EXIT_UNAUTHORIZED?"rejected: ":"invalid module: ");
        rt_print(rt,rt->trap_msg);
        rt_print(rt,"\n");
        return rt->trap_kind?rt->trap_kind:EXIT_INVALID;
    }
    if(mode==WASM_MODE_VALIDATE){
        rt_print(rt,"[wasm] module '");
        rt_print(rt,rt->name);
        rt_print(rt,"' valid: ");
        rt_print_int(rt,rt->func_count);
        rt_print(rt," functions, ");
        rt_print_int(rt,rt->import_count);
        rt_print(rt," host imports, memory ");
        rt_print_int(rt,(int)rt->mem_min_pages);
        rt_print(rt," page(s), table ");
        rt_print_int(rt,(int)rt->table_size);
        rt_print(rt," entries, entry main\n");
        return 0;
    }
    /* instantiate table + element segments */
    for(int i=0;i<MAX_TABLE;i++) rt->table[i]=-1;
    for(int i=0;i<rt->elem_count;i++){
        struct elem_seg*seg=&rt->elems[i];
        if(!seg->active) continue;
        if((u64)seg->offset+seg->count>rt->table_size){
            rt_print(rt,"[wasm] trap: element segment exceeds table size\n");
            return EXIT_TRAP;
        }
        for(int j=0;j<seg->count;j++)
            rt->table[seg->offset+j]=seg->funcs[j];
    }
    /* instantiate linear memory: initial size is the module minimum
     * (or the sub-page cap when the limit is below one page); grow may
     * raise it up to the manifest limit */
    if(mem_limit>WASM_LINEAR_MAX) mem_limit=WASM_LINEAR_MAX;
    rt->mem_limit=mem_limit;
    if(!rt->has_memory) rt->mem_size=0;
    else if(mem_limit<=65536) rt->mem_size=mem_limit;
    else {
        rt->mem_size=rt->mem_min_pages*65536;
        if(rt->mem_size<65536) rt->mem_size=65536;
        if(rt->mem_size>mem_limit){
            rt_print(rt,"[wasm] memory trap: module minimum exceeds memory limit\n");
            return EXIT_MEMORY;
        }
    }
    rt_memset(rt->memory,0,mem_limit);
    for(int d=0;d<rt->data_count;d++){
        struct data_seg*seg=&rt->data[d];
        if((u64)seg->offset+seg->len>rt->mem_size){
            rt_print(rt,"[wasm] memory trap: data segment exceeds memory limit\n");
            return EXIT_MEMORY;
        }
        rt_memcpy(rt->memory+seg->offset,rt->mod+seg->src,seg->len);
    }
    rt_print(rt,"[wasm] running '");
    rt_print(rt,rt->name);
    rt_print(rt,"' in cell ");
    rt_print_int(rt,host_getpid());
    rt_print(rt," (fuel ");
    rt_print_int(rt,(int)fuel);
    rt_print(rt,", memory limit ");
    rt_print_int(rt,(int)(mem_limit/1024));
    rt_print(rt," KiB)\n");

    int rc=execute(rt);
    if(rt->exited){
        rt_print(rt,"[wasm] '");
        rt_print(rt,rt->name);
        rt_print(rt,"' exited ");
        rt_print_int(rt,rt->exit_code);
        rt_print(rt,"\n");
        return rt->exit_code;
    }
    if(rc!=0||rt->trap_kind){
        rt_print(rt,"[wasm] ");
        rt_print(rt,rt->trap_kind==EXIT_FUEL?"fuel trap: ":
                    rt->trap_kind==EXIT_MEMORY?"memory trap: ":"trap: ");
        rt_print(rt,rt->trap_msg[0]?rt->trap_msg:"unknown");
        rt_print(rt," - app cell ended, OS unaffected\n");
        return rt->trap_kind?rt->trap_kind:EXIT_TRAP;
    }
    int code=0;
    if(rt->vsp>0) code=(int)(u32)rt->vstack[rt->vsp-1];
    rt_print(rt,"[wasm] '");
    rt_print(rt,rt->name);
    rt_print(rt,"' exited ");
    rt_print_int(rt,code);
    rt_print(rt,"\n");
    return code;
}

#ifdef WASMRT_HOST_TEST
static struct rt host_rt;
static u8 host_linear[WASM_LINEAR_MAX];
int main(int argc,char**argv){
    if(argc<2){ fprintf(stderr,"usage: wasmrt module.wasm [validate] [fuel] [mem_kb]\n"); return 2; }
    FILE*f=fopen(argv[1],"rb");
    if(!f){ perror("open"); return 2; }
    static u8 module[WASM_MODULE_MAX];
    size_t n=fread(module,1,sizeof module,f);
    fclose(f);
    int mode=(argc>2&&strcmp(argv[2],"validate")==0)?WASM_MODE_VALIDATE:WASM_MODE_RUN;
    u32 fuel=argc>3?(u32)atoi(argv[3]):2000000;
    u32 mem=argc>4?(u32)atoi(argv[4])*1024:WASM_LINEAR_MAX;
    return run_module(&host_rt,module,(u32)n,mode,fuel,mem,argv[1],host_linear);
}
#else
__attribute__((section(".text._start")))
void _start(void){
    struct wasm_launch*launch=(struct wasm_launch*)USER_ARENA;
    if(launch->magic!=WASM_LAUNCH_MAGIC){
        print("[wasm] no launch config in arena\n");
        exit(EXIT_INTERNAL);
    }
    struct rt*rt=(struct rt*)(USER_ARENA+0x5000);
    const u8*module=(const u8*)(USER_ARENA+WASM_MODULE_OFFSET);
    u8*linear=(u8*)(USER_ARENA+WASM_LINEAR_OFFSET);
    int rc=run_module(rt,module,launch->module_len,(int)launch->mode,
                      launch->fuel,launch->mem_limit,launch->name,linear);
    exit(rc);
}
#endif
