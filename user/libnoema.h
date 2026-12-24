/* Minimal user-cell runtime: syscall wrappers + printing.
 * User cells are freestanding ring-3 programs linked at USER_BASE.
 * They have no libc and no direct kernel access - only int 0x80. */
#ifndef LIBNOEMA_H
#define LIBNOEMA_H
#include "syscall.h"

typedef unsigned int u32;
typedef unsigned short u16;
typedef short i16;
typedef int i32;
typedef unsigned char u8;
#ifndef NULL
#define NULL ((void*)0)
#endif

__attribute__((unused)) static inline int sys3(int num,int a,int b,int c){
    int ret;
    __asm__ volatile("int $0x80":"=a"(ret):"a"(num),"b"(a),"c"(b),"d"(c):"memory");
    return ret;
}
__attribute__((unused)) static inline int sys1(int num,int a){ return sys3(num,a,0,0); }
__attribute__((unused)) static inline int sys0(int num){ return sys3(num,0,0,0); }

__attribute__((unused)) static int u_strlen(const char*s){ int n=0; while(s[n]) n++; return n; }
__attribute__((unused)) static void print(const char*s){ sys3(SYS_WRITE,(int)s,u_strlen(s),0); }
__attribute__((unused)) static void print_int(int v){
    char buf[16]; int i=0;
    if(v<0){ print("-"); v=-v; }
    if(v==0){ print("0"); return; }
    while(v){ buf[i++]=(char)('0'+v%10); v/=10; }
    char out[16]; int j=0;
    while(i) out[j++]=buf[--i];
    out[j]=0;
    print(out);
}
__attribute__((unused)) static void print_hex(u32 v){
    char out[11]; out[0]='0'; out[1]='x';
    for(int i=0;i<8;i++){
        int d=(int)((v>>((7-i)*4))&0xF);
        out[2+i]=(char)(d<10?'0'+d:'a'+d-10);
    }
    out[10]=0;
    print(out);
}
__attribute__((unused)) static void exit(int code){ sys1(SYS_EXIT,code); for(;;){} }
__attribute__((unused)) static void sleep_ticks(int n){ sys1(SYS_SLEEP,n); }
__attribute__((unused)) static int ticks(void){ return sys0(SYS_TICKS); }
__attribute__((unused)) static int getpid(void){ return sys0(SYS_GETPID); }

#endif
