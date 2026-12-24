/* Input demo: reads lines, echoes them uppercased with a length count,
 * until "quit". Needs INPUT capability. */
#include "noema.h"

static int is_quit(const char*s,int n){
    return n==4&&s[0]=='q'&&s[1]=='u'&&s[2]=='i'&&s[3]=='t';
}
NOEMA_MAIN {
    char line[128];
    noema_print_str("[input-demo] type lines, 'quit' ends\n");
    for(;;){
        noema_print_str("input> ");
        int n = noema_input(line, (int)sizeof(line)-1, 3000);
        if(n == NOEMA_DENIED){
            noema_print_str("\n[input-demo] input denied: 'grant app input 60'\n");
            return 3;
        }
        if(n <= 0){ noema_print_str("[input-demo] timeout, bye\n"); return 0; }
        if(is_quit(line,n)){ noema_print_str("[input-demo] bye\n"); return 0; }
        noema_print_str("echo(");
        noema_print_int(n);
        noema_print_str("): ");
        for(int i=0;i<n;i++){
            char c=line[i];
            if(c>='a'&&c<='z') c=(char)(c-'a'+'A');
            noema_print(&c,1);
        }
        noema_print_str("\n");
    }
}
