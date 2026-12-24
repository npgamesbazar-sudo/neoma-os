/* Calculator: reads "a op b" expressions (+ - * / %) until "quit".
 * Operations dispatch through a function-pointer table, so this also
 * exercises call_indirect. Needs INPUT capability. */
#include "noema.h"

typedef int (*op_fn)(int,int);
static int op_add(int a,int b){ return a+b; }
static int op_sub(int a,int b){ return a-b; }
static int op_mul(int a,int b){ return a*b; }
static int op_div(int a,int b){ return b?a/b:0; }
static int op_mod(int a,int b){ return b?a%b:0; }
static op_fn volatile ops[5] = {op_add,op_sub,op_mul,op_div,op_mod};
static const char op_chars[5] = {'+','-','*','/','%'};

static int parse_int(const char*s,int n,int*i){
    int sign=1, v=0, any=0;
    while(*i<n&&s[*i]==' ') (*i)++;
    if(*i<n&&s[*i]=='-'){ sign=-1; (*i)++; }
    while(*i<n&&s[*i]>='0'&&s[*i]<='9'){ v=v*10+(s[*i]-'0'); (*i)++; any=1; }
    return any?sign*v:0;
}
NOEMA_MAIN {
    char line[96];
    noema_print_str("[calculator] expressions like 6*7, 'quit' ends\n");
    for(;;){
        noema_print_str("calc> ");
        int n = noema_input(line, (int)sizeof(line)-1, 3000);
        if(n == NOEMA_DENIED){
            noema_print_str("\n[calculator] input denied: 'grant app input 60'\n");
            return 3;
        }
        if(n <= 0){ noema_print_str("[calculator] timeout, bye\n"); return 0; }
        if(n==4&&line[0]=='q'&&line[1]=='u'&&line[2]=='i'&&line[3]=='t'){
            noema_print_str("[calculator] bye\n");
            return 0;
        }
        int i=0;
        int a=parse_int(line,n,&i);
        while(i<n&&line[i]==' ') i++;
        int op=-1;
        if(i<n){
            for(int k=0;k<5;k++) if(line[i]==op_chars[k]) op=k;
            i++;
        }
        int b=parse_int(line,n,&i);
        if(op<0){ noema_print_str("? expected: number op number\n"); continue; }
        if((op==3||op==4)&&b==0){ noema_print_str("? divide by zero\n"); continue; }
        op_fn f = ops[op];
        noema_print_str("= ");
        noema_print_int(f(a,b));
        noema_print_str("\n");
    }
}
