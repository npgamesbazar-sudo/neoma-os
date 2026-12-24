/* Interactive Hello World: asks your name through the input import.
 * Needs the INPUT capability: `grant app input 60` first. Without it the
 * kernel denies the read and this exits 3 - try both ways. */
#include "noema.h"

NOEMA_MAIN {
    char name[64];
    noema_print_str("hello! what is your name? ");
    int n = noema_input(name, (int)sizeof(name)-1, 3000);
    if(n == NOEMA_DENIED){
        noema_print_str("\n[greeter] input denied: grant it with 'grant app input 60'\n");
        return 3;
    }
    if(n <= 0){
        noema_print_str("[greeter] no input received\n");
        return 1;
    }
    name[n] = 0;
    noema_print_str("hello, ");
    noema_print(name, n);
    noema_print_str(" - welcome to Noema\n");
    return 0;
}
