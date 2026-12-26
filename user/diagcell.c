/* Diagnostic user cell: verifies isolation from the inside and reports via
 * exit code (42 = all checks passed). Run by the `diag` command.
 * Checks: object read allowed, object create denied, bad user pointer to a
 * syscall rejected instead of crashing the kernel, private arena writable.
 * With an "FXS1"+seed preload it instead checks per-cell FPU/SSE state:
 * seed!=0 loads XMM0-7 with a seed-derived pattern and a non-default
 * MXCSR, sleeps (another diagcell overwrites XMM meanwhile), then
 * verifies both survived; seed==0 verifies a fresh cell starts with
 * zeroed XMM and default MXCSR. Exit 10=XMM, 11=MXCSR, 12=not clean.
 * Built -mno-sse like other user cells; XMM touched only via asm. */
#include "libnoema.h"

static int xmm_diag(char *buf,u8 seed){
    u8 *pat=(u8*)buf+256,*out=(u8*)buf+512;
    u32 mxcsr_want=seed?(0x1F80u|0x8000u|((seed&1)?0x6000u:0)):0x1F80u;
    if(seed){
        for(int i=0;i<128;i++) pat[i]=(u8)(seed^(u8)i);
        __asm__ volatile(
            "movdqu 0(%0),%%xmm0\n\t"   "movdqu 16(%0),%%xmm1\n\t"
            "movdqu 32(%0),%%xmm2\n\t"  "movdqu 48(%0),%%xmm3\n\t"
            "movdqu 64(%0),%%xmm4\n\t"  "movdqu 80(%0),%%xmm5\n\t"
            "movdqu 96(%0),%%xmm6\n\t"  "movdqu 112(%0),%%xmm7\n\t"
            "ldmxcsr %1"
            ::"r"(pat),"m"(mxcsr_want):"memory");
        sleep_ticks(5);   /* peer diagcell + shell run meanwhile */
    }
    u32 mxcsr_got=0;
    __asm__ volatile(
        "movdqu %%xmm0,0(%0)\n\t"   "movdqu %%xmm1,16(%0)\n\t"
        "movdqu %%xmm2,32(%0)\n\t"  "movdqu %%xmm3,48(%0)\n\t"
        "movdqu %%xmm4,64(%0)\n\t"  "movdqu %%xmm5,80(%0)\n\t"
        "movdqu %%xmm6,96(%0)\n\t"  "movdqu %%xmm7,112(%0)\n\t"
        "stmxcsr %1"
        ::"r"(out),"m"(mxcsr_got):"memory");
    for(int i=0;i<128;i++)
        if(out[i]!=(seed?(u8)(seed^(u8)i):0)) return seed?10:12;
    if(mxcsr_got!=mxcsr_want) return seed?11:12;
    return 42;
}

__attribute__((section(".text._start")))
void _start(void){
    char *buf=(char*)USER_ARENA;
    if(buf[0]=='F'&&buf[1]=='X'&&buf[2]=='S'&&buf[3]=='1')
        exit(xmm_diag(buf,(u8)buf[4]));
    buf[0]='x';                       /* private arena must be writable */
    if(buf[0]!='x') exit(1);
    int n=sys3(SYS_OBJ_READ,(int)"welcome",(int)buf,64);
    if(n<=0) exit(2);                 /* READ capability must work */
    int rc=sys3(SYS_OBJ_CREATE,(int)"__diag_pwned__",(int)"x",0);
    if(rc!=-3) exit(3);               /* WRITE must be denied */
    rc=sys3(SYS_WRITE,0x100000,16,0);  /* kernel pointer as user buffer */
    if(rc!=-1) exit(4);               /* must be rejected, not followed */
    rc=sys3(SYS_OBJ_READ,(int)"welcome",0x100000,64);
    if(rc!=-1) exit(5);               /* kernel output buffer must be rejected */
    print("[diagcell] isolation checks passed from ring 3\n");
    exit(42);
}
