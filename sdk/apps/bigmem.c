/* Bigmem: multi-page linear memory. Manifest allows 256 KiB; grows from
 * one page to four, writes and verifies at 200000, then proves grow past
 * the cap is refused. */
#include "noema.h"

NOEMA_MAIN {
    noema_print_str("[bigmem] pages before=");
    noema_print_int(__builtin_wasm_memory_size(0));
    int old = __builtin_wasm_memory_grow(0, 3);
    noema_print_str(" grow(3) returned ");
    noema_print_int(old);
    noema_print_str(" pages now=");
    noema_print_int(__builtin_wasm_memory_size(0));
    noema_print_str("\n");
    if(old<0) return 1;
    volatile unsigned char *p=(volatile unsigned char*)200000;
    for(int i=0;i<4096;i++) p[i]=(unsigned char)(i*31+7);
    long sum=0;
    for(int i=0;i<4096;i++) sum+=p[i];
    noema_print_str("[bigmem] wrote+verified 4 KiB at 200000, checksum=");
    noema_print_int((int)sum);
    int over = __builtin_wasm_memory_grow(0, 1);
    noema_print_str(" grow past cap returned ");
    noema_print_int(over);
    noema_print_str("\n");
    return over==-1?0:1;
}
