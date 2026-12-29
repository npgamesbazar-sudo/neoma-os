/* The intent console shell: direct commands for precision, natural language
 * for everything else. Unknown multi-word input is treated as an intention
 * and handed to the AI broker - there is no mode switch to remember. */
#include "kernel.h"
#include "browser.h"

/* embedded ring-3 user programs from the user directory */
extern u8 user_worker_start[], user_worker_end[];
extern u8 user_sandbox_start[], user_sandbox_end[];
extern u8 user_diagcell_start[], user_diagcell_end[];

static void heading(const char*s){
    console_set_color(COL_VIOLET); kprintf("%s\n",s); console_set_color(COL_FG);
}
static void ok_line(const char*s){
    console_set_color(COL_GREEN); kprintf("  [ok] "); console_set_color(COL_FG);
    kprintf("%s\n",s);
}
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
static void cpu_brand(char*out){
    u32 regs[4];
    __asm__ volatile("cpuid":"=a"(regs[0]):"a"(0x80000000u):"ebx","ecx","edx");
    if(regs[0]<0x80000004u){ strcpy(out,"x86 (brand unavailable)"); return; }
    u32 *dst=(u32*)out;
    for(u32 leaf=0x80000002u;leaf<=0x80000004u;leaf++){
        u32 a,b,c,d;
        __asm__ volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"a"(leaf));
        *dst++=a; *dst++=b; *dst++=c; *dst++=d;
    }
    out[48]=0;
    while(*out==' ') memmove(out,out+1,strlen(out));
}

/* ---------------- health & diagnostics ---------------- */
void health_print(void){
    u32 total_kb,used_kb,heap_total,heap_used,free_blocks;
    pmm_stats(&total_kb,&used_kb);
    heap_stats(&heap_total,&heap_used,&free_blocks);
    int score=100;
    if(total_kb && used_kb*100/total_kb>85) score-=20;
    if(heap_used*100/heap_total>85) score-=20;
    if(obj_dirty()) score-=5;
    if(!net_present()) score-=5;
    heading("system health");
    kprintf("  score        %d/100\n",score);
    kprintf("  uptime       %u min %u s (%u ticks @100Hz)\n",
            ticks/6000,(ticks/100)%60,ticks);
    kprintf("  memory       %u / %u MiB frames used, heap %u / %u KiB (%u free blocks)\n",
            used_kb/1024,total_kb/1024,heap_used/1024,heap_total/1024,free_blocks);
    kprintf("  cells        %d active\n",task_count_active());
    kprintf("  objects      %d stored%s\n",obj_count(),
            obj_dirty()?" (unsynced changes - 'sync' persists)":" (synced)");
    kprintf("  network      %s\n",net_present()?"e1000 up":"no NIC");
    kprintf("  audit        %u entries in journal\n",audit_count());
    if(score>=90) ok_line("all core subsystems nominal");
}

static volatile int diag_flag;
static void diag_cell(void*arg){ (void)arg; diag_flag=1; }
static int diag_check(const char*name,int pass){
    console_set_color(pass?COL_GREEN:COL_RED);
    kprintf("  [%s] ",pass?"PASS":"FAIL");
    console_set_color(COL_FG);
    kprintf("%s\n",name);
    return pass?0:1;
}
/* audit scan for diag negative controls: an entry with this exact
 * action+allowed flag among the newest `window` entries */
int diag_audit_seen(const char*action,int allowed,int window){
    int n=0;
    for(int i=0;i<window;i++){
        char buf[44]; int al=-1;
        if(audit_at(i,NULL,NULL,&al,buf,sizeof buf)!=0) break;
        if(al==allowed&&strcmp(buf,action)==0) n++;
    }
    return n;
}
static int diag_spawn_wait(const char*name,const u8*blob,u32 len,
                           struct cell_spawn*o){
    int id=task_create_user2(name,blob,len,PR_APP,o),w=0;
    while(id>0&&tasks[id].state!=TASK_DEAD&&w++<500) sleep_ticks(1);
    return id>0&&tasks[id].state==TASK_DEAD?tasks[id].exit_code:-1;
}
int diag_run(int verbose){
    int fails=0;
    if(verbose) heading("self-diagnostics");
    /* heap */
    u8 *p=kmalloc(4096);
    int heap_ok=p!=NULL;
    if(p){ for(int i=0;i<4096;i++) p[i]=(u8)(i*7);
           for(int i=0;i<4096;i++) if(p[i]!=(u8)(i*7)) heap_ok=0;
           kfree(p); }
    fails+=diag_check("heap alloc/write/read/free",heap_ok);
    /* frames */
    u32 f1=frame_alloc(),f2=frame_alloc();
    int frame_ok=f1&&f2&&f1!=f2;
    if(f1) frame_free(f1);
    if(f2) frame_free(f2);
    fails+=diag_check("physical frame allocator",frame_ok);
    /* paging */
    fails+=diag_check("paging enabled (CR0.PG)",(read_cr0()&0x80000000u)!=0);
    /* hash known-answer */
    fails+=diag_check("FNV-1a hash known answer",
                      fnv1a("",0)==2166136261u && fnv1a("a",1)==0xE40C292Cu);
    /* object store round-trip */
    int was_dirty=obj_dirty();
    obj_delete(PR_USER,"__diag__");
    int rc=obj_create(PR_USER,"__diag__","diagprobe","diagprobe payload");
    int idx[2]; int found=obj_search("diagprobe",idx,2);
    int obj_ok=(rc==0&&found>0&&obj_find("__diag__")!=NULL);
    obj_delete(PR_USER,"__diag__");
    if(!was_dirty) obj_restore_clean();
    fails+=diag_check("object store create/search/delete",obj_ok);
    /* capability gate consistency */
    u32 ai=cap_rights_of(PR_AI);
    fails+=diag_check("ai-agent holds READ (gate readable)",(ai&RIGHT_READ)!=0);
    if(verbose)
        kprintf("       ai-agent WRITE currently %s\n",
                (ai&RIGHT_WRITE)?"GRANTED by user":"withheld (default)");
    /* timer */
    u32 eflags; __asm__ volatile("pushf; pop %0":"=r"(eflags));
    if(eflags&0x200){
        u32 start=ticks; int guard=0;
        while(ticks-start<3 && guard++<1000) __asm__ volatile("hlt");
        fails+=diag_check("timer interrupt advancing",ticks-start>=3);
    } else if(verbose) kprintf("  [skip] timer\n");
    /* scheduler */
    if(current_task && current_task->id!=0){
        diag_flag=0;
        int id=task_create("diag",diag_cell,NULL,PR_KERNEL);
        int waited=0;
        while(!diag_flag && waited++<100) sleep_ticks(1);
        fails+=diag_check("scheduler runs a spawned cell",id>0&&diag_flag);
    } else if(verbose) kprintf("  [skip] scheduler cell\n");
    /* ring-3 isolation: diagcell verifies from inside its own address space
     * (read allowed, write denied, kernel pointers rejected) and exits 42 */
    if(current_task && current_task->id!=0){
        int id=task_create_user("diagcell",user_diagcell_start,
                                (u32)(user_diagcell_end-user_diagcell_start),PR_APP);
        int waited=0;
        while(id>0 && tasks[id].state!=TASK_DEAD && waited++<200) sleep_ticks(1);
        fails+=diag_check("ring-3 cell isolation (own page directory, syscall gate)",
                          id>0 && tasks[id].state==TASK_DEAD && tasks[id].exit_code==42);
        if(verbose && id>0)
            kprintf("       diagcell state=%d exit_code=%d (42 = pass)\n",
                    tasks[id].state,tasks[id].exit_code);
    } else if(verbose) kprintf("  [skip] ring-3 isolation\n");
    /* per-cell FPU/SSE state: two diagcells load distinct XMM patterns
     * (+ non-default MXCSR), sleep over each other, and verify their
     * registers survived; a third verifies a fresh cell starts clean.
     * Without FXSAVE/FXRSTOR in sched_switch the first cell resumes
     * with the second's pattern and exits 10. */
    if(current_task && current_task->id!=0 && cpu_has_sse()){
        static const u8 pre_a[8]={'F','X','S','1',0xA5,0,0,0};
        static const u8 pre_b[8]={'F','X','S','1',0x5A,0,0,0};
        static const u8 pre_c[8]={'F','X','S','1',0,0,0,0};
        u32 blob_len=(u32)(user_diagcell_end-user_diagcell_start);
        int a=task_create_user_data("diagxmm-a",user_diagcell_start,
                                    blob_len,pre_a,8,PR_APP);
        int b=task_create_user_data("diagxmm-b",user_diagcell_start,
                                    blob_len,pre_b,8,PR_APP);
        int waited=0;
        while(waited++<200 &&
              ((a>0&&tasks[a].state!=TASK_DEAD)||
               (b>0&&tasks[b].state!=TASK_DEAD))) sleep_ticks(1);
        /* capture codes now: spawning c may reuse a dead slot (alloc_slot
         * recycles TASK_DEAD immediately) and overwrite tasks[a]. */
        int ea=a>0&&tasks[a].state==TASK_DEAD?tasks[a].exit_code:-1;
        int eb=b>0&&tasks[b].state==TASK_DEAD?tasks[b].exit_code:-1;
        int c=task_create_user_data("diagxmm-c",user_diagcell_start,
                                    blob_len,pre_c,8,PR_APP);
        waited=0;
        while(c>0 && tasks[c].state!=TASK_DEAD && waited++<200)
            sleep_ticks(1);
        int ec=c>0&&tasks[c].state==TASK_DEAD?tasks[c].exit_code:-1;
        fails+=diag_check("per-cell SSE state preserved (FXSAVE/FXRSTOR, clean spawn)",
                          ea==42&&eb==42&&ec==42);
        if(verbose)
            kprintf("       diagxmm exits a=%d b=%d c=%d (42 = pass)\n",
                    ea,eb,ec);
    } else if(verbose) kprintf("  [skip] SSE state\n");
    /* per-cell rights ceiling + budgets (merge tranche item 2).
     * Negative controls: diagcell exits 42 only if obj_create is
     * DENIED; here PR_APP is temporarily granted WRITE, so only the
     * spawn-time ceiling (READ) can deny it - without ceiling
     * enforcement the create succeeds and diagcell exits 3. Budget
     * cells are workers that would run forever without enforcement. */
    if(current_task && current_task->id!=0){
        u32 saved=cap_rights_of(PR_APP);
        cap_grant(PR_APP,RIGHT_WRITE,0);
        struct cell_spawn o; memset(&o,0,sizeof o);
        o.rights_ceiling=RIGHT_READ;
        int ec=diag_spawn_wait("diagceil",user_diagcell_start,
            (u32)(user_diagcell_end-user_diagcell_start),&o);
        if(!(saved&RIGHT_WRITE)) cap_revoke(PR_APP,RIGHT_WRITE);
        obj_delete(PR_USER,"__diag_pwned__");
        fails+=diag_check("rights ceiling denies beyond manifest",
            ec==42&&diag_audit_seen("ceiling: create object",0,32));
        /* budget/quota: worker would run forever without enforcement */
        static const struct {int budget;int exit;const char*audit,*name;}
        bk[2]={{1,-14,"syscall budget exceeded","syscall budget kill audited"},
               {0,-13,"cell quota exhausted - reaped",
                "tick quota kill audited once"}};
        for(int i=0;i<2;i++){
            memset(&o,0,sizeof o);
            if(bk[i].budget) o.syscall_budget=5; else o.quota_ticks=5;
            u32 ac0=audit_count();
            ec=diag_spawn_wait("diagbudget",user_worker_start,
                (u32)(user_worker_end-user_worker_start),&o);
            int seen=diag_audit_seen(bk[i].audit,0,(int)(audit_count()-ac0));
            fails+=diag_check(bk[i].name,ec==bk[i].exit&&seen==1);
        }
    } else if(verbose) kprintf("  [skip] ceiling/budget\n");
    /* approval stamp: fresh passes once; expired/wrong-generation
     * denied + audited (tranche item 3) */
    {
        static struct approval_stamp st;
        approval_stamp_set(&st,approval_deadline_tick(0));
        int fresh=approval_stamp_check(&st,"diag approval")==0;
        int replay=approval_stamp_check(&st,"diag approval")!=0;
        approval_stamp_set(&st,approval_deadline_tick(0));
        st.expiry_tick=1;
        int expired=approval_stamp_check(&st,"diag approval")!=0&&
            diag_audit_seen("approval expired: diag approval",0,8);
        approval_stamp_set(&st,approval_deadline_tick(0));
        st.requester_generation^=0xFFFFu;
        int wrong=approval_stamp_check(&st,"diag approval")!=0&&
            diag_audit_seen("approval requester gone: diag approval",0,8);
        fails+=diag_check("approval expiry+requester binding",
                          fresh&&replay&&expired&&wrong);
        /* argument-bound: approve A, check B denied+audited;
         * same args once; dedupe same slot; cap 3 pending */
        static struct approval_stamp a,b,c,d;
        memset(&a,0,sizeof a); memset(&b,0,sizeof b);
        memset(&c,0,sizeof c); memset(&d,0,sizeof d);
        int armed=approval_stamp_set_args(&a,
            approval_deadline_tick(0),"delete alpha")==0;
        int dedupe=approval_stamp_set_args(&a,
            approval_deadline_tick(0),"delete alpha")==1;
        int swap=approval_stamp_check_args(&a,"diag approval",
            "delete beta")!=0&&
            diag_audit_seen("approval argument swap: diag approval",0,8);
        int same=approval_stamp_set_args(&a,
            approval_deadline_tick(0),"delete alpha")==0&&
            approval_stamp_check_args(&a,"diag approval",
            "delete alpha")==0;
        approval_stamp_set_args(&a,approval_deadline_tick(0),"one");
        approval_stamp_set_args(&b,approval_deadline_tick(0),"two");
        approval_stamp_set_args(&c,approval_deadline_tick(0),"three");
        int capped=approval_stamp_set_args(&d,
            approval_deadline_tick(0),"four")<0&&
            diag_audit_seen("approval queue full",0,8);
        approval_stamp_check_args(&a,"diag approval","one");
        int after=approval_stamp_set_args(&d,
            approval_deadline_tick(0),"four")==0;
        approval_stamp_check_args(&b,"diag approval","two");
        approval_stamp_check_args(&c,"diag approval","three");
        approval_stamp_check_args(&d,"diag approval","four");
        fails+=diag_check("argument-bound approvals swap/dedupe/cap",
                          armed&&dedupe&&swap&&same&&capped&&after);
    }
    /* robot cell safety (virtual body): obstacle refusal, lease
     * expiry, ESTOP latch, malformed/unknown refusal. Approval
     * gating lives in robot_cmd.c above the cell and is covered
     * by shell-level tests (tools/test_robot.py). Placed after the
     * tranche items 2+3 diag blocks on rebase; both preserved. */
    if(current_task && current_task->id!=0){
        fails+=diag_check("robot cell safety (virtual body lease/estop/obstacle)",
                          robot_diag()==0);
    } else if(verbose) kprintf("  [skip] robot cell\n");
    /* disk */
    if(ata_sectors()){
        u8 sector[512];
        int disk_ok=ata_read(0,1,sector)==0 && sector[510]==0x55 && sector[511]==0xAA;
        fails+=diag_check("ATA disk read + boot signature",disk_ok);
    } else if(verbose) kprintf("  [skip] ATA disk\n");
    if(verbose){
        console_set_color(fails?COL_RED:COL_GREEN);
        kprintf("diagnostics: %s (%d failures)\n",fails?"ISSUES FOUND":"all checks passed",
                fails,fails==1?"":"s");
        console_set_color(COL_FG);
    }
    return fails;
}

/* ---------------- demo cells (ring-3 user programs) ---------------- */

/* ---------------- commands ---------------- */
static void cmd_help(void){
    heading("Noema intent console");
    kprintf(
"Intentions: do find files about security | do summarize architecture\n"
"  do create a note called x saying hello | do how healthy is the system\n"
"Commands:\n"
"  ls|cat|write|tag|find|delete <obj>  sync  caps  grant/revoke  audit  approve\n"
"  ps|spawn|kill|sandbox  sysinfo|mem|health|diag|pci|disk|uptime\n"
"  wasm [list|info|load|run|start|stop|diag]  ai [status|models|load|ask|chat|plan|diag]\n"
"  voice [status|listen|speak|stop|confirm|mic grant|mic revoke]\n"
"  robot [ping|forward|scan|stop|estop|approve]  desktop [status|open|demo|ask|diag]\n"
"  browser [open|tab|ai|agent|cookies|history|diag]  net [status|dhcp|dns|ping|tcp|udp|http|https|diag]\n"
"  install  update [status|apply-disk|rollback]  about|clear|echo|reboot|halt\n");
}
static void cmd_about(void){
    console_set_color(COL_ACCENT);
    kprintf("        .-~~~~-.\n"
            "       /  .--.  \\      N O E M A\n"
            "      |  (    )  |     intention-native operating system\n"
            "       \\  '--'  /\n"
            "        '-____-'\n");
    console_set_color(COL_FG);
    kprintf("Intention-native, capability-secured, local-first.\n"
            "Read 'architecture' and 'security-model'.\n");
}
static const char *state_name(int s){
    switch(s){
        case TASK_READY: return "ready";
        case TASK_RUNNING: return "running";
        case TASK_SLEEPING: return "sleeping";
        case TASK_WAITING: return "waiting";
        case TASK_DEAD: return "dead";
        default: return "-";
    }
}
static void rights_str(u32 rights,char*out){
    static const struct { u32 bit; const char*name; } table[]={
        {RIGHT_READ,"READ"},{RIGHT_WRITE,"WRITE"},{RIGHT_EXEC,"EXEC"},
        {RIGHT_NET,"NET"},{RIGHT_SYS,"SYS"},{RIGHT_CLOUD,"CLOUD"},
        {RIGHT_INPUT,"INPUT"},{RIGHT_IPC,"IPC"},{RIGHT_AI,"AI"},
        {RIGHT_GUI,"GUI"},{RIGHT_ROBOT,"ROBOT"}};
    out[0]=0;
    for(int i=0;i<11;i++) if(rights&table[i].bit){
        if(out[0]) strcat(out," ");
        strcat(out,table[i].name);
    }
    if(!out[0]) strcpy(out,"(none)");
}
static int parse_right(const char*s,u32*out){
    static const struct { const char*name; u32 bit; } table[]={
        {"read",RIGHT_READ},{"write",RIGHT_WRITE},{"exec",RIGHT_EXEC},
        {"net",RIGHT_NET},{"sys",RIGHT_SYS},{"cloud",RIGHT_CLOUD},
        {"input",RIGHT_INPUT},{"ipc",RIGHT_IPC},{"ai",RIGHT_AI},
        {"gui",RIGHT_GUI},{"network",RIGHT_NET},{"mic",RIGHT_MIC},
        {"camera",RIGHT_CAMERA},{"screen",RIGHT_SCREEN},
        {"screen-ctrl",RIGHT_SCREEN_CTRL},
        {"voice-clone",RIGHT_VOICE_CLONE},{"robot",RIGHT_ROBOT}};
    for(int i=0;i<17;i++) if(strcasecmp(s,table[i].name)==0){ *out=table[i].bit; return 0; }
    return -1;
}
static int parse_principal(const char*s){
    if(strcasecmp(s,"ai")==0||strcasecmp(s,"ai-agent")==0) return PR_AI;
    if(strcasecmp(s,"app")==0||strcasecmp(s,"sandbox")==0) return PR_APP;
    if(strcasecmp(s,"robot")==0||strcasecmp(s,"robot-cell")==0) return PR_ROBOT;
    return -1;
}

static void shell_exec(char*line){
    char original[256];
    strncpy(original,line,sizeof original-1); original[sizeof original-1]=0;
    char *p=line;
    char *cmd=next_token(&p);
    if(!cmd) return;
    char *rest=skip_spaces(p);

    if(!strcmp(cmd,"help")) cmd_help();
    else if(!strcmp(cmd,"about")) cmd_about();
    else if(!strcmp(cmd,"clear")) console_clear();
    else if(!strcmp(cmd,"echo")) kprintf("%s\n",rest);
    else if(!strcmp(cmd,"do")||!strcmp(cmd,"intent")||!strcmp(cmd,"ask"))
        intent_handle(rest);
    else if(!strcmp(cmd,"approve")) intent_approve_pending();
    else if(!strcmp(cmd,"approval")) approval_ttl_command(rest);
    else if(!strcmp(cmd,"automations")) automations_print();
    else if(!strcmp(cmd,"wasm")) wasm_command(rest);
    else if(!strcmp(cmd,"install")) install_command(rest);
    else if(!strcmp(cmd,"update")) update_command(rest);
    else if(!strcmp(cmd,"ai")) ai_command(rest);
    else if(!strcmp(cmd,"voice")) voice_command(rest);
    else if(!strcmp(cmd,"robot")) robot_command(rest);
    else if(!strcmp(cmd,"desktop")||!strcmp(cmd,"gui")) gui_command(rest);
    else if(!strcmp(cmd,"browser")||!strcmp(cmd,"web")) browser_command(rest);
    else if(!strcmp(cmd,"health")) health_print();
    else if(!strcmp(cmd,"diag")) diag_run(1);
    else if(!strcmp(cmd,"uptime"))
        kprintf("up %u min %u s\n",ticks/6000,(ticks/100)%60);
    else if(!strcmp(cmd,"sysinfo")){
        char brand[64]; cpu_brand(brand);
        u32 total_kb,used_kb; pmm_stats(&total_kb,&used_kb);
        heading("Noema 1.9");
        kprintf("  cpu          %s\n",brand);
        kprintf("  display      %s",console_is_gfx()?"VESA framebuffer":"VGA text");
        if(boot_info_ptr&&boot_info_ptr->lfb)
            kprintf(" %ux%ux%u",boot_info_ptr->width,boot_info_ptr->height,boot_info_ptr->bpp);
        kprintf("\n  memory       %u MiB total, %u MiB in use\n",
                total_kb/1024,used_kb/1024);
        kprintf("  kernel       capability hybrid, per-cell address spaces, ring-3 user cells\n");
        kprintf("  disk         %s (%u MiB)\n",ata_model(),ata_sectors()/2048);
        kprintf("  objects      %d in store, %s\n",obj_count(),
                obj_store_status()==1?"loaded from disk":
                obj_store_status()==2?"seeded + synced to disk":"seeded in RAM");
        net_print_info();
    }
    else if(!strcmp(cmd,"mem")){
        u32 total_kb,used_kb,ht,hu,fb;
        pmm_stats(&total_kb,&used_kb); heap_stats(&ht,&hu,&fb);
        kprintf("frames: %u/%u KiB used | heap: %u/%u KiB used, %u free blocks\n",
                used_kb,total_kb,hu/1024,ht/1024,fb);
    }
    else if(!strcmp(cmd,"ps")||!strcmp(cmd,"cells")){
        heading("cells");
        kprintf("  id  name            state     principal     ring    cpu ticks  quota\n");
        for(int i=0;i<MAX_TASKS;i++){
            struct task*t=&tasks[i];
            if(t->state==TASK_UNUSED) continue;
            kprintf("  %-3d %-15s %-9s %-13s %-7s %-10u %s\n",t->id,t->name,
                    state_name(t->state),principal_name(t->principal),
                    t->is_user?"ring3":"kernel",
                    t->ticks_used,t->quota_ticks?"limited":"-");
        }
    }
    else if(!strcmp(cmd,"spawn")){
        int secs=atoi(rest);
        int id=task_create_user("worker",user_worker_start,
                                (u32)(user_worker_end-user_worker_start),PR_APP);
        if(id<0) kprintf("could not spawn cell (table full?)\n");
        else {
            if(secs>0) tasks[id].quota_ticks=(u32)secs*100;
            kprintf("spawned worker cell %d in ring 3, own address space%s\n",id,
                    secs>0?", with a CPU quota (scheduler will reap it)":"");
            sleep_ticks(10);
        }
    }
    else if(!strcmp(cmd,"kill")){
        int id=atoi(rest);
        kprintf(task_kill(id)==0?"cell %d killed\n":"no such live cell\n",id);
    }
    else if(!strcmp(cmd,"sandbox")){
        int id=task_create_user("sandbox-demo",user_sandbox_start,
                                (u32)(user_sandbox_end-user_sandbox_start),PR_APP);
        if(id<0) kprintf("could not spawn sandbox cell\n");
        else sleep_ticks(90);
    }
    else if(!strcmp(cmd,"ls")||!strcmp(cmd,"objects")){
        heading("object store");
        for(int i=0;i<MAX_OBJECTS;i++) if(objects[i].used){
            console_set_color(COL_ACCENT);
            kprintf("  %-18s",objects[i].name);
            console_set_color(COL_DIM);
            kprintf(" %4u B  tags: %s\n",objects[i].len,objects[i].tags);
        }
        console_set_color(COL_FG);
        kprintf("%d objects%s\n",obj_count(),obj_dirty()?" (unsynced)":"");
    }
    else if(!strcmp(cmd,"cat")||!strcmp(cmd,"read")){
        struct object*o=obj_find(rest);
        if(!o) kprintf("no object named '%s' (try 'ls')\n",rest);
        else {
            console_set_color(COL_ACCENT); kprintf("-- %s ",o->name);
            console_set_color(COL_DIM);
            kprintf("[tags: %s | owner: %s | hash %08x]\n",o->tags,o->owner,o->hash);
            console_set_color(COL_FG);
            console_puts(o->content);
            if(o->len&&o->content[o->len-1]!='\n') kprintf("\n");
        }
    }
    else if(!strcmp(cmd,"write")){
        char *q=rest; char *name=next_token(&q); char *text=skip_spaces(q);
        if(!name||!*text){ kprintf("usage: write <object> <text...>\n"); return; }
        int rc;
        if(obj_find(name)) rc=obj_append(PR_USER,name,text);
        else rc=obj_create(PR_USER,name,"user note",text);
        kprintf(rc==0?"saved '%s' (unsynced - 'sync' persists)\n":"write failed (rc=%d)\n",
                name,rc);
    }
    else if(!strcmp(cmd,"tag")){
        char *q=rest; char *name=next_token(&q); char *tags=skip_spaces(q);
        if(!name||!*tags){ kprintf("usage: tag <object> <tags...>\n"); return; }
        kprintf(obj_set_tags(PR_USER,name,tags)==0?"tagged '%s': %s\n":"no such object\n",
                name,tags);
    }
    else if(!strcmp(cmd,"find")||!strcmp(cmd,"search")){
        int idx[10]; int n=obj_search(rest,idx,10);
        if(!n) kprintf("nothing matches '%s'\n",rest);
        for(int i=0;i<n;i++)
            kprintf("  %-18s tags: %s\n",objects[idx[i]].name,objects[idx[i]].tags);
    }
    else if(!strcmp(cmd,"delete")||!strcmp(cmd,"rm")){
        int rc=obj_delete(PR_USER,rest);
        kprintf(rc==0?"deleted '%s'\n":"no object named '%s'\n",rest);
    }
    else if(!strcmp(cmd,"sync")){
        int rc=obj_sync();
        if(rc==0){ console_set_color(COL_GREEN);
            kprintf("object store synced to disk (%d objects, checksummed)\n",obj_count());
            console_set_color(COL_FG);
        } else kprintf("sync failed (rc=%d) - is a disk attached?\n",rc);
    }
    else if(!strcmp(cmd,"caps")){
        heading("capabilities (who may do what)");
        for(int pr=0;pr<PR_COUNT;pr++){
            char buf[64]; rights_str(cap_rights_of(pr),buf);
            kprintf("  %-12s %s",principal_name(pr),buf);
            if(pr==PR_AI||pr==PR_APP){
                static const u32 bits[10]={RIGHT_READ,RIGHT_WRITE,RIGHT_EXEC,
                                          RIGHT_NET,RIGHT_SYS,RIGHT_CLOUD,
                                          RIGHT_INPUT,RIGHT_IPC,RIGHT_AI,RIGHT_GUI};
                static const char*names[10]={"READ","WRITE","EXEC","NET","SYS",
                                            "CLOUD","INPUT","IPC","AI","GUI"};
                for(int i=0;i<10;i++){
                    u32 exp=cap_expiry_of(pr,bits[i]);
                    if(exp&&(cap_rights_of(pr)&bits[i]))
                        kprintf("  [%s expires in %u s]",names[i],
                                exp>ticks?(exp-ticks)/100:0);
                }
            }
            kprintf("\n");
        }
        kprintf("grant with: grant ai write 60   revoke with: revoke ai write\n");
    }
    else if(!strcmp(cmd,"grant")||!strcmp(cmd,"revoke")){
        int granting=!strcmp(cmd,"grant");
        char *q=rest;
        char *who=next_token(&q), *what=next_token(&q), *secs_s=next_token(&q);
        int pr=who?parse_principal(who):-1;
        u32 right=0;
        if(pr<0||!what||parse_right(what,&right)!=0){
            kprintf("usage: %s <ai|app> <read|write|exec|net|sys|cloud|input|ipc|ai|gui> [seconds]\n",cmd);
            return;
        }
        if(granting){
            int secs=secs_s?atoi(secs_s):0;
            cap_grant(pr,right,(u32)secs);
            console_set_color(COL_AMBER);
            kprintf("granted %s to %s%s",what,principal_name(pr),
                    secs?"":" (until revoked)");
            if(secs) kprintf(" for %d seconds",secs);
            kprintf("\n"); console_set_color(COL_FG);
        } else {
            cap_revoke(pr,right);
            kprintf("revoked %s from %s\n",what,principal_name(pr));
        }
    }
    else if(!strcmp(cmd,"audit")){
        int n=atoi(rest); if(n<=0) n=15;
        heading("audit journal (latest last)");
        audit_print(n);
    }
    else if(!strcmp(cmd,"pci")) pci_print();
    else if(!strcmp(cmd,"disk")){
        kprintf("disk: %s, %u sectors (%u MiB)\n",ata_model(),
                ata_sectors(),ata_sectors()/2048);
        kprintf("object store: %s, %s\n",
                obj_store_status()==1?"loaded from disk at boot":
                obj_store_status()==2?"seeded and synced at boot":"RAM only",
                obj_dirty()?"unsynced changes present":"in sync");
    }
    else if(!strcmp(cmd,"net")) net_command(rest);
    else if(!strcmp(cmd,"reboot")){
        kprintf("rebooting...\n");
        if(obj_dirty()) kprintf("(note: unsynced object changes will be lost)\n");
        sleep_ticks(20);
        acpi_reboot();
    }
    else if(!strcmp(cmd,"halt")||!strcmp(cmd,"poweroff")){
        kprintf("powering off via ACPI. Noema rests.\n");
        sleep_ticks(20);
        acpi_poweroff();
    }
    else if(!strcmp(cmd,"hw")) hw_command(rest);
    else if(strchr(original,' ')){
        /* natural language: hand it to the broker */
        intent_handle(original);
    }
    else {
        console_set_color(COL_AMBER);
        kprintf("unknown command '%s'. type 'help', or just say what you want.\n",cmd);
        console_set_color(COL_FG);
    }
}

void shell_task(void*arg){
    (void)arg;
    console_set_color(COL_GREEN);
    kprintf("Noema is ready. ");
    console_set_color(COL_FG);
    kprintf("Type 'help', or state an intention:  do find files about security\n");
    static char line[256];
    for(;;){
        console_set_color(COL_ACCENT);
        console_puts("noema> ");
        console_set_color(COL_FG);
        int len=0;
        for(;;){
            int c=input_getchar();
            if(c=='\n'){ console_putc('\n'); break; }
            if(c==3){ /* Ctrl-C */
                console_puts("^C\n"); len=0; break;
            }
            if(c=='\b'||c==0x7F){
                if(len>0){ len--; console_backspace(); }
                continue;
            }
            if(c>=32&&c<127&&len<250){
                line[len++]=(char)c;
                console_putc((char)c);
            }
        }
        line[len]=0;
        if(len) shell_exec(line);
    }
}
