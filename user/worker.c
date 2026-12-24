/* Worker: a ring-3 user cell doing CPU-bound work in its own address space.
 * Spawned by `spawn [seconds]`; the scheduler quota or `kill` ends it. */
#include "libnoema.h"

__attribute__((section(".text._start")))
void _start(void){
    print("[cell ");
    print_int(getpid());
    print("] worker started in ring 3, own address space (hash churn)\n");
    u32 acc=0x12345678u;
    int last_report=ticks();
    for(u32 iter=0;;iter++){
        for(int i=0;i<20000;i++){ acc^=acc<<5; acc+=iter+(u32)i; acc*=2654435761u; }
        int now=ticks();
        if(now-last_report>=200){
            last_report=now;
            print("[cell ");
            print_int(getpid());
            print("] ");
            print_int((int)iter);
            print(" rounds, checksum ");
            print_hex(acc);
            print("\n");
        }
        sys0(SYS_YIELD);
    }
}
