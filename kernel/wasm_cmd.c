/* `wasm` shell commands: lifecycle management for WASM app cells.
 * The kernel never parses or executes bytecode. It preloads the module and
 * launch config into a fresh ring-3 cell's arena and spawns the interpreter
 * (user/wasmrt.c) there; validation, execution, fuel and memory limits all
 * happen inside that cell, and host imports re-enter through the syscall
 * gate under the app-sandbox principal. */
#include "kernel.h"
#include "syscall.h"

extern u8 user_wasmrt_start[], user_wasmrt_end[];

static char *skip_spaces(char*p){ while(*p&&isspace((u8)*p)) p++; return p; }
static char *next_token(char**pp){
    char*p=skip_spaces(*pp);
    if(!*p){ *pp=p; return NULL; }
    char*start=p;
    while(*p&&!isspace((u8)*p)) p++;
    if(*p) *p++=0;
    *pp=p;
    return start;
}
static const struct wasm_app *find_app(const char*name){
    char buf[32];
    strncpy(buf,name,sizeof buf-1); buf[sizeof buf-1]=0;
    int len=(int)strlen(buf);
    if(len>5&&strcmp(buf+len-5,".wasm")==0) buf[len-5]=0;
    for(int i=0;i<wasm_app_count;i++)
        if(strcasecmp(wasm_apps[i].name,buf)==0) return &wasm_apps[i];
    return NULL;
}
static int is_wasm_cell(struct task*t){
    return t->is_user && strncmp(t->name,"wasm-",5)==0 &&
           t->state!=TASK_UNUSED;
}
static int launch_app(const struct wasm_app*app,int mode,u32 fuel,u32 mem_kb){
    u32 blob_len=(u32)(app->blob_end-app->blob);
    if(blob_len>WASM_MODULE_MAX){
        kprintf("module too large for runtime (%u > %u bytes)\n",
                blob_len,WASM_MODULE_MAX);
        return -1;
    }
    if(fuel<1000) fuel=1000;
    if(fuel>100000000u) fuel=100000000u;
    if(mem_kb<4) mem_kb=4;
    if(mem_kb>256) mem_kb=256;
    u32 preload_len=WASM_MODULE_OFFSET+blob_len;
    u8 *preload=kcalloc(preload_len);
    if(!preload){ kprintf("out of memory\n"); return -1; }
    struct wasm_launch*launch=(struct wasm_launch*)preload;
    launch->magic=WASM_LAUNCH_MAGIC;
    launch->mode=(u32)mode;
    launch->module_len=blob_len;
    launch->fuel=fuel;
    launch->mem_limit=mem_kb*1024;
    strncpy(launch->name,app->name,sizeof launch->name-1);
    memcpy(preload+WASM_MODULE_OFFSET,app->blob,blob_len);
    char task_name[20];
    snprintf(task_name,sizeof task_name,"wasm-%s",app->name);
    /* manifest capabilities become the cell's rights ceiling: a later
     * principal grant (e.g. grant app net) cannot widen an app that
     * never declared net. Default budgets bound a runaway app cell
     * even if its fuel accounting were bypassed; interactive apps
     * block on input (not counted as running ticks). */
    struct cell_spawn opts; memset(&opts,0,sizeof opts);
    opts.preload=preload; opts.preload_len=preload_len;
    opts.rights_ceiling=app->rights_ceiling;
    opts.quota_ticks=6000;          /* 60 s of running CPU */
    opts.syscall_budget=250000;
    int pid=task_create_user2(task_name,user_wasmrt_start,
                              (u32)(user_wasmrt_end-user_wasmrt_start),
                              PR_APP,&opts);
    kfree(preload);
    if(pid>0){
        tasks[pid].wasm_mem_kb=mem_kb;
        tasks[pid].wasm_fuel=fuel;
    }
    if(pid>0) audit_log(PR_USER,mode==WASM_MODE_VALIDATE?
                        "wasm validate app":"wasm launch app",1);
    return pid;
}
int wasm_launch_named(const char*name){
    const struct wasm_app*app=find_app(name);
    if(!app) return -1;
    return launch_app(app,WASM_MODE_RUN,app->fuel,app->memory_kb);
}
/* Wait for a cell to die; returns exit code or -999 on timeout. */
static int wait_cell(int pid,int timeout_ticks){
    int waited=0;
    while(waited<timeout_ticks){
        if(tasks[pid].state==TASK_DEAD||tasks[pid].state==TASK_UNUSED)
            return tasks[pid].exit_code;
        sleep_ticks(1);
        waited++;
    }
    return -999;
}
static void print_runtime_status(void){
    console_set_color(COL_VIOLET);
    kprintf("Noema WASM runtime v1\n");
    console_set_color(COL_FG);
    kprintf("  engine       interpreter inside a ring-3 cell (never in kernel)\n");
    kprintf("  subset       core integer MVP (i32/i64), structured control flow,\n"
            "               call_indirect + tables, operand-stack type checking\n");
    kprintf("  limits       module <= %u KiB, linear memory <= %u KiB, fuel-metered\n",
            WASM_MODULE_MAX/1024,WASM_LINEAR_MAX/1024);
    kprintf("  host ABI     noema.print ticks getpid sleep yield obj_read\n"
            "               obj_create net_ping fuel_remaining proc_exit\n"
            "               input (INPUT) ipc_send/recv/sender/find (IPC)\n");
    kprintf("  security     unauthorized imports rejected at load; capabilities\n"
            "               checked per syscall; traps end only the app cell\n");
    int running=0;
    for(int i=0;i<MAX_TASKS;i++)
        if(is_wasm_cell(&tasks[i])&&tasks[i].state!=TASK_DEAD) running++;
    kprintf("  apps         %d registered, %d running\n",wasm_app_count,running);
    kprintf("commands: wasm list | wasm info <app> | wasm load <app> |\n"
            "          wasm run <app> [fuel] [mem_kb] | wasm start <app> [fuel] |\n"
            "          wasm stop <pid> | wasm memory | wasm tables [app] |\n"
            "          wasm ipc | wasm diag\n");
}
static void print_app_list(void){
    console_set_color(COL_VIOLET);
    kprintf("registered WASM apps\n");
    console_set_color(COL_FG);
    for(int i=0;i<wasm_app_count;i++){
        const struct wasm_app*a=&wasm_apps[i];
        console_set_color(COL_ACCENT);
        kprintf("  %-12s",a->name);
        console_set_color(COL_DIM);
        kprintf(" v%-5s %5u B  mem %u KiB  fuel %u  caps: %s\n",
                a->version,(u32)(a->blob_end-a->blob),a->memory_kb,a->fuel,
                a->capabilities[0]?a->capabilities:"(none)");
        console_set_color(COL_FG);
        kprintf("               %s\n",a->description);
    }
    for(int i=0;i<MAX_TASKS;i++)
        if(is_wasm_cell(&tasks[i])&&tasks[i].state!=TASK_DEAD)
            kprintf("  running: pid %d (%s)\n",tasks[i].id,tasks[i].name);
}
static int diag_expect(const char*what,const char*app_name,int mode,
                       u32 fuel,int expected){
    const struct wasm_app*app=find_app(app_name);
    if(!app){ kprintf("  [FAIL] %s (app missing)\n",what); return 1; }
    int pid=launch_app(app,mode,fuel?fuel:app->fuel,app->memory_kb);
    int rc=pid>0?wait_cell(pid,1500):-998;
    int pass=(rc==expected);
    console_set_color(pass?COL_GREEN:COL_RED);
    kprintf("  [%s] ",pass?"PASS":"FAIL");
    console_set_color(COL_FG);
    kprintf("%s (exit %d, expected %d)\n",what,rc,expected);
    return pass?0:1;
}
static void wasm_diag(void){
    console_set_color(COL_VIOLET);
    kprintf("WASM runtime diagnostics\n");
    console_set_color(COL_FG);
    int fails=0;
    fails+=diag_expect("valid module loads","hello",WASM_MODE_VALIDATE,0,0);
    fails+=diag_expect("corrupt module rejected","invalid",WASM_MODE_VALIDATE,0,10);
    fails+=diag_expect("unauthorized import rejected","rogue",WASM_MODE_VALIDATE,0,14);
    fails+=diag_expect("memory limit traps","memhog",WASM_MODE_RUN,0,13);
    fails+=diag_expect("fuel exhaustion traps","spinner",WASM_MODE_RUN,100000,12);
    fails+=diag_expect("capability denials inside app","intruder",WASM_MODE_RUN,0,0);
    fails+=diag_expect("call_indirect through function table","dispatch",WASM_MODE_RUN,0,0);
    fails+=diag_expect("indirect call signature mismatch traps","badcall",WASM_MODE_RUN,0,11);
    fails+=diag_expect("table index out of bounds traps","tableoob",WASM_MODE_RUN,0,11);
    fails+=diag_expect("multi-page memory grow + verify","bigmem",WASM_MODE_RUN,0,0);
    /* input/IPC authorization: revoke first so the check is deterministic,
     * restore the user's grants afterwards */
    u32 saved_rights=cap_rights_of(PR_APP);
    cap_revoke(PR_APP,RIGHT_INPUT|RIGHT_IPC);
    fails+=diag_expect("unauthorized keyboard input denied","input-demo",WASM_MODE_RUN,0,3);
    fails+=diag_expect("unauthorized IPC denied","ipc-client",WASM_MODE_RUN,0,3);
    cap_grant(PR_APP,RIGHT_IPC,0);
    {
        const struct wasm_app*server=find_app("ipc-server");
        const struct wasm_app*client=find_app("ipc-client");
        int server_pid=launch_app(server,WASM_MODE_RUN,server->fuel,server->memory_kb);
        sleep_ticks(25);
        int client_pid=launch_app(client,WASM_MODE_RUN,client->fuel,client->memory_kb);
        int client_rc=client_pid>0?wait_cell(client_pid,1500):-998;
        int server_rc=server_pid>0?wait_cell(server_pid,500):-998;
        int pass=(client_rc==0&&server_rc==0);
        console_set_color(pass?COL_GREEN:COL_RED);
        kprintf("  [%s] ",pass?"PASS":"FAIL");
        console_set_color(COL_FG);
        kprintf("two apps communicate over IPC (ping/pong/quit)\n");
        if(!pass) fails++;
    }
    fails+=diag_expect("IPC oversized/dead-endpoint/queue-full","ipcbad",WASM_MODE_RUN,0,0);
    cap_revoke(PR_APP,RIGHT_INPUT|RIGHT_IPC);
    if(saved_rights&RIGHT_INPUT) cap_grant(PR_APP,RIGHT_INPUT,0);
    if(saved_rights&RIGHT_IPC) cap_grant(PR_APP,RIGHT_IPC,0);
    /* manifest ceiling vs principal grant: intruder declares no caps,
     * so even with WRITE+NET granted to PR_APP its ceiling (READ)
     * must deny both attempts, audited as ceiling denials. Without
     * ceiling enforcement obj_create would succeed (allowed audit). */
    {
        u32 saved2=cap_rights_of(PR_APP);
        cap_grant(PR_APP,RIGHT_WRITE|RIGHT_NET,0);
        int rc2=diag_expect("manifest ceiling vs grant",
                            "intruder",WASM_MODE_RUN,0,0);
        int denied_create=diag_audit_seen("ceiling: create object",0,40);
        int denied_ping=diag_audit_seen("ceiling: network ping",0,40);
        if(!(saved2&RIGHT_WRITE)) cap_revoke(PR_APP,RIGHT_WRITE);
        if(!(saved2&RIGHT_NET)) cap_revoke(PR_APP,RIGHT_NET);
        obj_delete(PR_USER,"pwned");    /* cleanup if it leaked */
        int pass2=(rc2==0&&denied_create&&denied_ping);
        console_set_color(pass2?COL_GREEN:COL_RED);
        kprintf("  [%s] ",pass2?"PASS":"FAIL");
        console_set_color(COL_FG);
        kprintf("ceiling denials audited (write+net)\n");
        if(!pass2) fails++;
    }
    /* concurrent independent apps + independent termination */
    const struct wasm_app*spinner=find_app("spinner");
    const struct wasm_app*hello=find_app("hello");
    int spin_pid=launch_app(spinner,WASM_MODE_RUN,50000000,spinner->memory_kb);
    sleep_ticks(20);
    int hello_pid=launch_app(hello,WASM_MODE_RUN,hello->fuel,hello->memory_kb);
    int hello_rc=hello_pid>0?wait_cell(hello_pid,1500):-998;
    int stopped=0;
    if(spin_pid>0&&task_kill(spin_pid)==0){
        sleep_ticks(10);
        stopped=(tasks[spin_pid].state==TASK_DEAD);
    }
    int pass=(hello_rc==0&&stopped);
    console_set_color(pass?COL_GREEN:COL_RED);
    kprintf("  [%s] ",pass?"PASS":"FAIL");
    console_set_color(COL_FG);
    kprintf("concurrent apps independent, spinner stopped by pid\n");
    if(!pass) fails++;
    /* cleanup: no wasm cell left running */
    sleep_ticks(10);
    int active=0;
    for(int i=0;i<MAX_TASKS;i++)
        if(is_wasm_cell(&tasks[i])&&tasks[i].state!=TASK_DEAD) active++;
    pass=(active==0);
    console_set_color(pass?COL_GREEN:COL_RED);
    kprintf("  [%s] ",pass?"PASS":"FAIL");
    console_set_color(COL_FG);
    kprintf("runtime cleanup after traps/crashes (%d cells left)\n",active);
    if(!pass) fails++;
    console_set_color(fails?COL_RED:COL_GREEN);
    kprintf("wasm diagnostics: %s (%d failure%s)\n",
            fails?"ISSUES FOUND":"all checks passed",fails,fails==1?"":"s");
    console_set_color(COL_FG);
}

void wasm_command(char*rest){
    char *p=rest;
    char *sub=next_token(&p);
    if(!sub||!strcmp(sub,"status")){ print_runtime_status(); return; }
    if(!strcmp(sub,"list")){ print_app_list(); return; }
    if(!strcmp(sub,"diag")){ wasm_diag(); return; }
    if(!strcmp(sub,"memory")){
        console_set_color(COL_VIOLET);
        kprintf("WASM memory accounting\n");
        console_set_color(COL_FG);
        kprintf("  runtime cap: 256 KiB linear (4 pages) per app, grow within\n"
                "  manifest limit; each app cell arena is private frames\n");
        for(int i=0;i<wasm_app_count;i++)
            kprintf("  %-12s limit %3u KiB  fuel %u\n",
                    wasm_apps[i].name,wasm_apps[i].memory_kb,wasm_apps[i].fuel);
        int any=0;
        for(int i=0;i<MAX_TASKS;i++){
            struct task*t=&tasks[i];
            if(is_wasm_cell(t)&&t->state!=TASK_DEAD){
                any=1;
                kprintf("  running pid %d %s: linear cap %u KiB, arena %u KiB\n",
                        t->id,t->name,t->wasm_mem_kb,
                        (u32)t->as.frame_count*4);
            }
        }
        if(!any) kprintf("  no WASM apps running\n");
        return;
    }
    if(!strcmp(sub,"tables")){
        char *name=next_token(&p);
        console_set_color(COL_VIOLET);
        kprintf("WASM function tables\n");
        console_set_color(COL_FG);
        kprintf("  one funcref table per app, <=256 entries; call_indirect is\n"
                "  bounds-checked and signature-checked at runtime; elem\n"
                "  segments populate it at instantiation.\n"
                "  try: wasm run dispatch | wasm run badcall | wasm run tableoob\n");
        if(name){
            const struct wasm_app*a=find_app(name);
            if(!a){ kprintf("no app named '%s'\n",name); return; }
            int pid=launch_app(a,WASM_MODE_VALIDATE,a->fuel,a->memory_kb);
            if(pid>0) wait_cell(pid,1000);
        }
        return;
    }
    if(!strcmp(sub,"ipc")){
        console_set_color(COL_VIOLET);
        kprintf("WASM IPC\n");
        console_set_color(COL_FG);
        kprintf("  per-cell queues: depth %d, message <= %d bytes, through the\n"
                "  kernel only; needs IPC capability (grant app ipc 120).\n",
                IPC_QUEUE_LEN,IPC_MAX_MSG);
        kprintf("  app-sandbox IPC right: %s\n",
                (cap_rights_of(PR_APP)&RIGHT_IPC)?"granted":"withheld");
        int any=0;
        for(int i=0;i<MAX_TASKS;i++){
            struct task*t=&tasks[i];
            if(is_wasm_cell(t)&&t->state!=TASK_DEAD){
                any=1;
                kprintf("  pid %d %s: queue %d/%d, last sender %d\n",
                        t->id,t->name,t->ipc_count,IPC_QUEUE_LEN,
                        t->ipc_last_sender);
            }
        }
        if(!any) kprintf("  no WASM apps running (wasm start ipc-server)\n");
        return;
    }
    if(!strcmp(sub,"info")){
        char *name=next_token(&p);
        if(!name){ print_runtime_status(); return; }
        const struct wasm_app*a=find_app(name);
        if(!a){ kprintf("no app named '%s' (try 'wasm list')\n",name); return; }
        u32 len=(u32)(a->blob_end-a->blob);
        console_set_color(COL_VIOLET);
        kprintf("%s %s\n",a->name,a->version);
        console_set_color(COL_FG);
        kprintf("  description  %s\n",a->description);
        kprintf("  module       %u bytes, fnv1a %08x\n",len,fnv1a(a->blob,len));
        kprintf("  limits       memory %u KiB, fuel %u instructions\n",
                a->memory_kb,a->fuel);
        kprintf("  capabilities requested: %s (rights ceiling; grants: 'caps')\n",
                a->capabilities[0]?a->capabilities:"(none)");
        kprintf("  validate it with: wasm load %s\n",a->name);
        return;
    }
    if(!strcmp(sub,"load")||!strcmp(sub,"run")||!strcmp(sub,"start")){
        char *name=next_token(&p);
        if(!name){ kprintf("usage: wasm %s <app> [fuel] [mem_kb]\n",sub); return; }
        const struct wasm_app*a=find_app(name);
        if(!a){ kprintf("no app named '%s' (try 'wasm list')\n",name); return; }
        char *fuel_s=next_token(&p);
        char *mem_s=next_token(&p);
        u32 fuel=fuel_s?(u32)atoi(fuel_s):a->fuel;
        u32 mem_kb=mem_s?(u32)atoi(mem_s):a->memory_kb;
        int mode=!strcmp(sub,"load")?WASM_MODE_VALIDATE:WASM_MODE_RUN;
        int pid=launch_app(a,mode,fuel,mem_kb);
        if(pid<0){ kprintf("could not launch app cell\n"); return; }
        if(!strcmp(sub,"start")){
            kprintf("started '%s' as cell %d (stop it with: wasm stop %d)\n",
                    a->name,pid,pid);
            sleep_ticks(15);
            return;
        }
        int rc=wait_cell(pid,3000);
        if(rc==-999)
            kprintf("'%s' still running as cell %d (wasm stop %d ends it)\n",
                    a->name,pid,pid);
        return;
    }
    if(!strcmp(sub,"stop")){
        char *pid_s=next_token(&p);
        int pid=pid_s?atoi(pid_s):-1;
        if(pid<0||pid>=MAX_TASKS||!is_wasm_cell(&tasks[pid])){
            kprintf("no running WASM app with pid %d (see 'wasm list')\n",pid);
            return;
        }
        char name[20];
        strncpy(name,tasks[pid].name,sizeof name-1); name[sizeof name-1]=0;
        if(task_kill(pid)!=0){
            kprintf("cell %d is not running\n",pid);
            return;
        }
        audit_log(PR_USER,"wasm stop app",1);
        sleep_ticks(10);
        kprintf("stopped %s (cell %d)%s\n",name,pid,
                tasks[pid].state==TASK_DEAD?"":" - still shutting down");
        return;
    }
    kprintf("unknown wasm subcommand '%s'. try 'wasm' for status and commands\n",sub);
}
