/* Diagnostic user cell: verifies isolation from the inside and reports via
 * exit code (42 = all checks passed). Run by the `diag` command.
 * Checks: object read allowed, object create denied, bad user pointer to a
 * syscall rejected instead of crashing the kernel, private arena writable. */
#include "libnoema.h"

__attribute__((section(".text._start")))
void _start(void){
    char *buf=(char*)USER_ARENA;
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
