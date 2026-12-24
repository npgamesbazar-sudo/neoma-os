/* Sandbox demo: a ring-3 app cell (principal app-sandbox, READ only) that
 * tries, in order:
 *   1. reading an object          -> allowed by capability
 *   2. creating an object         -> denied by capability gate
 *   3. using the network          -> denied by capability gate
 *   4. reading kernel memory directly at 0x100000
 *      -> page fault: the MMU kills this cell, the OS carries on.
 * Step 4 is the Phase-2 proof: isolation is enforced by hardware now,
 * not just by API checks. */
#include "libnoema.h"

__attribute__((section(".text._start")))
void _start(void){
    sleep_ticks(5);
    print("[sandbox] ring-3 app cell, own page directory, principal=app-sandbox\n");

    char *buf=(char*)USER_ARENA;
    int n=sys3(SYS_OBJ_READ,(int)"welcome",(int)buf,200);
    print("[sandbox] read object 'welcome' via syscall: ");
    if(n>0){ print("allowed ("); print_int(n); print(" bytes)\n"); }
    else { print("denied (rc="); print_int(n); print(")\n"); }

    int rc=sys3(SYS_OBJ_CREATE,(int)"pwned",(int)"sandbox was here",0);
    print("[sandbox] create object 'pwned' via syscall: ");
    if(rc==-3) print("DENIED by capability gate (as designed)\n");
    else { print("rc="); print_int(rc); print(" - unexpected\n"); }

    rc=sys0(SYS_NET_PING);
    print("[sandbox] network ping via syscall: ");
    if(rc==-3) print("DENIED by capability gate (as designed)\n");
    else { print("rc="); print_int(rc); print("\n"); }

    print("[sandbox] now reading kernel memory directly at 0x100000...\n");
    sleep_ticks(10);   /* let the line above reach the screen first */
    volatile u32 *kernel_text=(volatile u32*)0x100000;
    u32 leaked=*kernel_text;   /* supervisor page from ring 3: page fault */
    print("[sandbox] LEAKED kernel word ");
    print_hex(leaked);
    print(" - ISOLATION BROKEN\n");
    exit(1);
}
