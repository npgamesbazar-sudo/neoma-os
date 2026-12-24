/* Dispatch: function-pointer table -> table + elem segment + call_indirect
 * with runtime signature checking. */
#include "noema.h"

typedef int (*op_fn)(int,int);
static int op_add(int a,int b){ return a+b; }
static int op_mul(int a,int b){ return a*b; }
static int op_sub(int a,int b){ return a-b; }
static op_fn volatile ops[3] = {op_add,op_mul,op_sub};

NOEMA_MAIN {
    int total=0;
    noema_print_str("[dispatch] indirect calls:");
    for(int i=0;i<3;i++){
        op_fn f = ops[i];
        int v = f(6,7);
        noema_print_str(" ");
        noema_print_int(v);
        total += v;
    }
    noema_print_str(" total=");
    noema_print_int(total);
    noema_print_str("\n");
    return total==54?0:1;
}
