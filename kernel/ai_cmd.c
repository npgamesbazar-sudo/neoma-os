/* AI service management + hybrid broker front-end.
 *
 * The model itself runs in user/ai_service.c inside a ring-3 cell with a
 * 1.5 MiB private arena. This kernel code only manages lifecycle and
 * routes IPC: load/unload, request admission (capability + quota + size
 * limits), streaming responses, cancellation, crash recovery via the
 * monitor cell. The LLM never holds kernel privilege; deterministic code
 * here and in intent.c decides what may execute. */
#include "kernel.h"
#include "syscall.h"

extern const u8 user_ai_service_start[], user_ai_service_end[];

#define AI_ARENA_SIZE 0x300000u         /* 3 MiB private arena */

static int desired_model=-1;            /* index into ai_models, -1 = off */
static int service_pid=-1;
static int service_ready;
static int restart_count;
static int consecutive_failures;
static int death_counted;
static u32 last_restart_tick;
static int next_req_id=1;
static int last_req_id;
static int active_req[MAX_TASKS];
static int last_end_tokens,last_end_cancelled,last_end_ticks;

static int service_alive(void){
    if(service_pid<0||service_pid>=MAX_TASKS) return 0;
    struct task*t=&tasks[service_pid];
    return t->state!=TASK_UNUSED&&t->state!=TASK_DEAD&&
           strcmp(t->name,"ai-service")==0;
}
int ai_service_pid(void){ return service_alive()?service_pid:-1; }

static const struct ai_model*find_model(const char*name,int*idx_out){
    for(int i=0;i<ai_model_count;i++)
        if(strcasecmp(ai_models[i].name,name)==0){
            if(idx_out) *idx_out=i;
            return &ai_models[i];
        }
    return NULL;
}

/* Remove and return the first queued message from `sender` in pid's queue.
 * Returns length or -1. Other senders' messages stay queued. */
static int queue_take_from(int pid,int sender,char*buf,u32 max){
    if(pid<0||pid>=MAX_TASKS) return -1;
    struct task*t=&tasks[pid];
    u32 f=irq_save();
    for(int i=0;i<t->ipc_count;i++){
        int idx=(t->ipc_tail+i)%IPC_QUEUE_LEN;
        if(t->ipc_queue[idx].sender!=sender) continue;
        u32 n=t->ipc_queue[idx].len;
        if(n>=max) n=max-1;
        memcpy(buf,t->ipc_queue[idx].data,n);
        buf[n]=0;
        t->ipc_last_sender=sender;
        for(int j=i;j<t->ipc_count-1;j++){
            int dst=(t->ipc_tail+j)%IPC_QUEUE_LEN;
            int src=(t->ipc_tail+j+1)%IPC_QUEUE_LEN;
            t->ipc_queue[dst]=t->ipc_queue[src];
        }
        t->ipc_count--;
        t->ipc_head=(t->ipc_tail+t->ipc_count)%IPC_QUEUE_LEN;
        irq_restore(f);
        return (int)n;
    }
    irq_restore(f);
    return -1;
}
static int raw_recv(int pid,int sender,char*buf,u32 max,u32 timeout){
    u32 deadline=ticks+timeout;
    for(;;){
        int n=queue_take_from(pid,sender,buf,max);
        if(n>=0) return n;
        if((i32)(ticks-deadline)>=0) return -1;
        sleep_ticks(1);
    }
}

static int spawn_service(const struct ai_model*m){
    u32 model_len=m->disk_bytes;
    if(AI_MODEL_OFFSET+model_len>AI_ARENA_SIZE) return -1;
    u8*preload=kmalloc(AI_MODEL_OFFSET+model_len);
    if(!preload) return -1;
    memset(preload,0,AI_MODEL_OFFSET);
    struct ai_launch*cfg=(struct ai_launch*)preload;
    cfg->magic=AI_LAUNCH_MAGIC;
    cfg->model_len=model_len;
    cfg->arena_size=AI_ARENA_SIZE;
    strncpy(cfg->name,m->name,sizeof cfg->name-1);
    /* read weights from the model-store region of the boot disk */
    u32 sectors=(model_len+511)/512;
    for(u32 s=0;s<sectors;s++){
        u8 sector[512];
        if(ata_read(m->disk_lba+s,1,sector)!=0){
            kfree(preload);
            return -1;
        }
        u32 chunk=model_len-s*512;
        if(chunk>512) chunk=512;
        memcpy(preload+AI_MODEL_OFFSET+s*512,sector,chunk);
    }
    int pid=task_create_user_arena("ai-service",user_ai_service_start,
        (u32)(user_ai_service_end-user_ai_service_start),
        preload,AI_MODEL_OFFSET+model_len,AI_ARENA_SIZE,PR_AI);
    kfree(preload);
    return pid;
}
/* Ping a candidate service until it answers or dies. */
static int wait_ready(int pid,int my_pid,u32 timeout){
    u32 deadline=ticks+timeout;
    u32 next_ping=0;
    char buf[128];
    while((i32)(ticks-deadline)<0){
        if(pid<0||tasks[pid].state==TASK_DEAD||
           tasks[pid].state==TASK_UNUSED)
            return 0;
        if(ticks>=next_ping){
            ipc_enqueue(pid,my_pid,"PING",4);
            next_ping=ticks+25;
        }
        int n=queue_take_from(my_pid,pid,buf,sizeof buf);
        if(n>=0&&strcmp(buf,"PONG")==0) return 1;
        sleep_ticks(2);
    }
    return 0;
}

static int ai_load_model(int idx,int quiet){
    const struct ai_model*m=&ai_models[idx];
    int my_pid=current_task?current_task->id:0;
    int candidate=spawn_service(m);
    if(candidate<0){
        if(!quiet) kprintf("ai: could not spawn service cell (model too large?)\n");
        return -1;
    }
    if(!wait_ready(candidate,my_pid,500)){
        int code=tasks[candidate].exit_code;
        if(tasks[candidate].state!=TASK_DEAD&&
           tasks[candidate].state!=TASK_UNUSED)
            task_kill(candidate);
        if(!quiet)
            kprintf("ai: model '%s' failed to load (service exit %d); "
                    "previous service %s\n",m->name,code,
                    service_alive()?"kept running":"not running");
        audit_log(PR_USER,"ai model load failed",0);
        return -1;
    }
    if(service_alive()&&service_pid!=candidate)
        task_kill(service_pid);
    service_pid=candidate;
    service_ready=1;
    death_counted=0;
    desired_model=idx;
    consecutive_failures=0;
    audit_log(PR_USER,"ai model loaded",1);
    if(!quiet)
        kprintf("ai: model '%s' loaded in service cell %d "
                "(%u params int8, ctx %u)\n",
                m->name,candidate,m->params,m->context);
    return 0;
}
static void ai_stop_service(int quiet){
    desired_model=-1;
    if(service_alive()) task_kill(service_pid);
    service_pid=-1;
    service_ready=0;
    for(int i=0;i<MAX_TASKS;i++) active_req[i]=0;
    if(!quiet) kprintf("ai: service stopped, model unloaded\n");
}
void ai_autoload(void){
    int idx=-1;
    if(!find_model("noema-mind",&idx)&&!find_model("noema-tiny",&idx))
        return;
    desired_model=idx;
    service_pid=spawn_service(&ai_models[idx]);
    service_ready=0;
    last_restart_tick=ticks;
}
void ai_service_tick(void){
    if(desired_model<0) return;
    if(service_alive()) return;
    if(service_pid>=0&&!service_ready&&!death_counted){
        consecutive_failures++;
        death_counted=1;
    }
    if(consecutive_failures>=5){
        desired_model=-1;
        kprintf("[ai] service failed repeatedly; giving up "
                "(ai load <model> to retry)\n");
        return;
    }
    if(ticks-last_restart_tick<200) return;
    last_restart_tick=ticks;
    restart_count++;
    service_pid=spawn_service(&ai_models[desired_model]);
    service_ready=0;
    death_counted=0;
    if(service_pid>0)
        kprintf("[ai] service cell died; monitor restarted it as cell %d "
                "(model '%s')\n",service_pid,ai_models[desired_model].name);
}

/* ---------------- request path ---------------- */
static int ask_internal(int src_pid,const char*prompt,u32 len,
                        u32 max_tokens,u32 temp_x100,int use_context){
    if(!service_alive()) return -2;
    if(src_pid<0||src_pid>=MAX_TASKS) return -1;
    if(active_req[src_pid]) return -6;          /* one in flight per app */
    if(len>512) return -7;
    if(max_tokens<1) max_tokens=1;
    if(max_tokens>256) max_tokens=256;
    /* explicit long-term memory objects are prepended by deterministic
     * kernel code; the model only ever sees text, never the store */
    char effective[768];
    u32 eff_len=0;
    if(use_context!=2){
        for(int i=0;i<MAX_OBJECTS&&eff_len<200;i++){
            struct object*o=&objects[i];
            if(!o->used||!strstr(o->tags,"ai-memory")) continue;
            int w=snprintf(effective+eff_len,sizeof effective-eff_len,
                           "Memory: %.120s\n",o->content);
            if(w>0) eff_len+=(u32)w;
        }
    }
    if(eff_len+len>=sizeof effective) len=sizeof effective-eff_len-1;
    memcpy(effective+eff_len,prompt,len);
    eff_len+=len;
    effective[eff_len]=0;
    char msg[896];
    int req=next_req_id++;
    int n=snprintf(msg,sizeof msg,"ASK %d %u %u %d ",req,
                   max_tokens,temp_x100,use_context==1?1:0);
    if(n<0) return -1;
    u32 room=sizeof msg-1-(u32)n;
    if(eff_len>room) eff_len=room;
    memcpy(msg+n,effective,eff_len);
    msg[n+eff_len]=0;
    len=eff_len;
    if(ipc_enqueue(service_pid,src_pid,msg,(u32)n+len)!=0) return -6;
    active_req[src_pid]=req;
    last_req_id=req;
    return req;
}
int ai_kernel_ask(int principal,int src_pid,const char*prompt,u32 len,
                  u32 max_tokens,u32 temp_x100,int use_context){
    if(!cap_check(principal,RIGHT_AI,"ai ask")) return -3;
    return ask_internal(src_pid,prompt,len,max_tokens,temp_x100,use_context);
}
int ai_recv_chunk(int pid,char*buf,u32 max,u32 timeout_ticks,int*done){
    if(done) *done=0;
    if(!service_alive()){
        if(pid>=0&&pid<MAX_TASKS) active_req[pid]=0;
        if(done) *done=1;
        return -2;
    }
    u32 deadline=ticks+timeout_ticks;
    char msg[128];
    for(;;){
        int n=queue_take_from(pid,service_pid,msg,sizeof msg);
        if(n>=0){
            if(strncmp(msg,"TOK ",4)==0){
                const char*chunk=msg+4;
                while(*chunk&&*chunk!=' ') chunk++;
                if(*chunk==' ') chunk++;
                u32 cl=strlen(chunk);
                if(cl>=max) cl=max-1;
                memcpy(buf,chunk,cl);
                buf[cl]=0;
                return (int)cl;
            }
            if(strncmp(msg,"END ",4)==0){
                int req=0,ntok=0,canc=0,tk=0;
                /* parse four ints */
                const char*p=msg+4;
                int vals[4]={0,0,0,0};
                for(int i=0;i<4;i++){
                    while(*p==' ') p++;
                    int sign=1;
                    if(*p=='-'){ sign=-1; p++; }
                    int v=0;
                    while(*p>='0'&&*p<='9'){ v=v*10+(*p-'0'); p++; }
                    vals[i]=sign*v;
                }
                req=vals[0]; ntok=vals[1]; canc=vals[2]; tk=vals[3];
                (void)req;
                last_end_tokens=ntok;
                last_end_cancelled=canc;
                last_end_ticks=tk;
                if(pid>=0&&pid<MAX_TASKS) active_req[pid]=0;
                if(done) *done=1;
                return -1;
            }
            continue;                   /* PONG/STAT/etc: not a chunk */
        }
        if(!service_alive()){
            if(pid>=0&&pid<MAX_TASKS) active_req[pid]=0;
            if(done) *done=1;
            return -2;
        }
        if(timeout_ticks&&(i32)(ticks-deadline)>=0) return 0;
        sleep_ticks(1);
    }
}
static void send_cancel(int req){
    if(!service_alive()) return;
    char msg[32];
    snprintf(msg,sizeof msg,"CANCEL %d",req);
    ipc_enqueue(service_pid,current_task?current_task->id:0,msg,strlen(msg));
}
/* Ask and stream to the console. Returns tokens generated or negative. */
static int ask_and_stream(const char*prompt,u32 max_tokens,u32 temp_x100,
                          int use_context){
    int my_pid=current_task?current_task->id:0;
    int req=ask_internal(my_pid,prompt,strlen(prompt),max_tokens,
                         temp_x100,use_context);
    if(req==-2){
        kprintf("ai: no model loaded (ai models, then ai load noema-tiny)\n");
        return req;
    }
    if(req<0){
        kprintf("ai: request refused (rc=%d)\n",req);
        return req;
    }
    char chunk[128];
    int cancelled_by_user=0;
    for(;;){
        int done=0;
        int n=ai_recv_chunk(my_pid,chunk,sizeof chunk,2000,&done);
        if(n>0){
            console_write(chunk,n);
        } else if(n==-1){
            break;
        } else if(n==-2){
            kprintf("\n[ai] service died mid-request; monitor will restart it\n");
            return -2;
        } else {
            kprintf("\n[ai] response timed out\n");
            send_cancel(req);
            active_req[my_pid]=0;
            return -1;
        }
        if(input_poll_ctrl_c()){        /* Ctrl-C, typeahead preserved */
            send_cancel(req);
            cancelled_by_user=1;
        }
    }
    kprintf("\n");
    console_set_color(COL_DIM);
    kprintf("[ai] %d tokens in %u.%02u s%s - local model '%s', Ctrl-C cancels\n",
            last_end_tokens,last_end_ticks/100,last_end_ticks%100,
            (last_end_cancelled||cancelled_by_user)?", cancelled":"",
            desired_model>=0?ai_models[desired_model].name:"?");
    console_set_color(COL_FG);
    return last_end_tokens;
}
int ai_broker_suggest(const char*sentence){
    if(!service_alive()) return 0;
    char prompt[128];
    snprintf(prompt,sizeof prompt,"User: %.80s\nNoema:",sentence);
    console_set_color(COL_VIOLET);
    kprintf("local model suggestion (advisory only, nothing executed):\n");
    console_set_color(COL_FG);
    return ask_and_stream(prompt,96,70,0)>=0;
}

/* ---------------- shell commands ---------------- */
static char*next_tok(char**p){
    char*s=*p;
    while(*s==' '||*s=='\t') s++;
    if(!*s){ *p=s; return NULL; }
    char*start=s;
    while(*s&&*s!=' '&&*s!='\t') s++;
    if(*s){ *s=0; s++; }
    *p=s;
    return start;
}
static void ai_status(void){
    console_set_color(COL_VIOLET);
    kprintf("Noema local AI service\n");
    console_set_color(COL_FG);
    kprintf("  engine       transformer inference in ring-3 cell %d "
            "(int8 weights, KV cache, SSE float)\n",
            service_alive()?service_pid:-1);
    kprintf("  cpu          SSE %s, no GPU assumed or used\n",
            cpu_has_sse()?"available":"NOT detected");
    if(desired_model>=0){
        const struct ai_model*m=&ai_models[desired_model];
        kprintf("  model        %s v%s - %s\n",m->name,m->version,m->description);
        kprintf("  params       %u int8, context %u tokens, arena %u KiB\n",
                m->params,m->context,AI_ARENA_SIZE/1024);
    } else {
        kprintf("  model        none loaded (ai models)\n");
    }
    kprintf("  service      %s, restarts %d, principal ai-agent "
            "(READ+EXEC+IPC, no write/net/input)\n",
            service_alive()?"running":"stopped",restart_count);
    if(service_alive()){
        struct task*t=&tasks[service_pid];
        kprintf("  cell         state %d, cpu ticks %u, frames %u KiB, "
                "queue %d/%d\n",t->state,t->ticks_used,
                (u32)t->as.frame_count*4,t->ipc_count,IPC_QUEUE_LEN);
        int my_pid=current_task?current_task->id:0;
        ipc_enqueue(service_pid,my_pid,"STATS",5);
        char buf[128];
        if(raw_recv(my_pid,service_pid,buf,sizeof buf,300)>=0){
            service_ready=1;
            kprintf("  served       %s\n",buf+5);
            kprintf("              (requests tokens context_used context_cap "
                    "model params vocab tokenizer)\n");
        }
    }
    kprintf("  app access   WASM apps need the AI capability "
            "(grant app ai 60), one request in flight each\n");
}
static int diag_check_ai(const char*what,int pass){
    console_set_color(pass?COL_GREEN:COL_RED);
    kprintf("  [%s] ",pass?"PASS":"FAIL");
    console_set_color(COL_FG);
    kprintf("%s\n",what);
    return pass?0:1;
}
/* ---------------- structured plan proposals ----------------
 * The model proposes text steps; this deterministic validator decides
 * what may run. Unknown verbs reject the whole plan (nothing executes).
 * Read-only steps execute as ai-agent through capability checks.
 * Sensitive steps are held for explicit user approval. */
#define PLAN_MAX_STEPS 8
struct plan_step {
    char verb[16];
    char arg[128];
    int sensitive;
};
static struct plan_step pending_plan[PLAN_MAX_STEPS];
static int pending_plan_count;

static int plan_verb_info(const char*verb,int*sensitive){
    static const struct { const char*verb; int sensitive; } verbs[]={
        {"search",0},{"read",0},{"summarize",0},{"open",0},
        {"health",0},{"list-objects",0},{"ping",1},
        {"create-note",1},{"delete",1},
    };
    for(unsigned i=0;i<sizeof verbs/sizeof verbs[0];i++)
        if(!strcmp(verb,verbs[i].verb)){
            *sensitive=verbs[i].sensitive;
            return 0;
        }
    return -1;
}
static int plan_parse(const char*text,struct plan_step*steps,int max_steps){
    int count=0;
    const char*p=text;
    while(*p&&count<max_steps){
        /* one line */
        char line[192];
        int li=0;
        while(*p&&*p!='\n'&&li<190) line[li++]=*p++;
        if(*p=='\n') p++;
        line[li]=0;
        char*q=line;
        while(*q==' '||*q=='\t'||*q=='-') q++;
        /* optional numbering "1." / "1)" */
        if(*q>='0'&&*q<='9'){
            while(*q>='0'&&*q<='9') q++;
            if(*q=='.'||*q==')') q++;
            while(*q==' ') q++;
        }
        if(!*q) continue;
        /* stop at prose after the plan */
        if(count>0&&!strchr(q,' ')&&strlen(q)>20) break;
        char verb[16];
        int vi=0;
        while(q[vi]&&q[vi]!=' '&&vi<15){
            char ch=q[vi];
            if(ch>='A'&&ch<='Z') ch=(char)(ch+32);
            verb[vi++]=ch;
        }
        verb[vi]=0;
        int sensitive=0;
        if(plan_verb_info(verb,&sensitive)!=0)
            return count==0?-1:count;   /* first line must be a step */
        const char*arg=q+vi;
        while(*arg==' ') arg++;
        /* strip trailing punctuation from single-token args */
        strncpy(steps[count].verb,verb,sizeof steps[count].verb-1);
        strncpy(steps[count].arg,arg,sizeof steps[count].arg-1);
        steps[count].arg[sizeof steps[count].arg-1]=0;
        int al=(int)strlen(steps[count].arg);
        while(al>0&&(steps[count].arg[al-1]==' '||
                     steps[count].arg[al-1]=='\r'))
            steps[count].arg[--al]=0;
        if(strcmp(verb,"create-note")!=0&&al>0&&
           steps[count].arg[al-1]=='.')
            steps[count].arg[al-1]=0;
        steps[count].sensitive=sensitive;
        count++;
    }
    return count;
}
static void plan_execute_step(struct plan_step*step){
    audit_log(PR_AI,"plan step",1);
    if(!strcmp(step->verb,"search")){
        if(!cap_check(PR_AI,RIGHT_READ,"plan search")) return;
        int idx[8];
        int n=obj_search(step->arg,idx,8);
        kprintf("  search '%s': %d object(s)",step->arg,n);
        for(int i=0;i<n;i++) kprintf(" %s",objects[idx[i]].name);
        kprintf("\n");
    } else if(!strcmp(step->verb,"read")||
              !strcmp(step->verb,"summarize")){
        if(!cap_check(PR_AI,RIGHT_READ,"plan read")) return;
        char name[64];
        strncpy(name,step->arg,sizeof name-1);
        name[sizeof name-1]=0;
        char*sp=strchr(name,' ');
        if(sp) *sp=0;
        struct object*o=obj_find(name);
        if(!o){
            kprintf("  %s '%s': not found\n",step->verb,name);
            return;
        }
        if(!strcmp(step->verb,"read")){
            char excerpt[241];
            strncpy(excerpt,o->content,240); excerpt[240]=0;
            kprintf("  read '%s': %s\n",name,excerpt);
        } else {
            char excerpt[161];
            strncpy(excerpt,o->content,160); excerpt[160]=0;
            kprintf("  summarize '%s': %s...\n",name,excerpt);
        }
    } else if(!strcmp(step->verb,"open")){
        char name[64];
        strncpy(name,step->arg,sizeof name-1);
        name[sizeof name-1]=0;
        char*sp=strchr(name,' ');
        if(sp) *sp=0;
        if(gui_open_app(name)==0)
            kprintf("  open %s: window focused\n",name);
        else
            kprintf("  open %s: no such desktop app\n",name);
    } else if(!strcmp(step->verb,"health")){
        kprintf("  health: %d objects, ai cell %d, net cell %d, "
                "uptime %u s\n",obj_count(),ai_service_pid(),
                net_service_pid(),ticks/100);
    } else if(!strcmp(step->verb,"list-objects")){
        kprintf("  objects:");
        for(int i=0;i<MAX_OBJECTS;i++)
            if(objects[i].used) kprintf(" %s",objects[i].name);
        kprintf("\n");
    } else if(!strcmp(step->verb,"ping")){
        net_ping_as(PR_USER);
    } else if(!strcmp(step->verb,"create-note")){
        char name[64];
        const char*arg=step->arg;
        int ni=0;
        while(arg[ni]&&arg[ni]!=' '&&ni<63){ name[ni]=arg[ni]; ni++; }
        name[ni]=0;
        const char*content=arg+ni;
        while(*content==' ') content++;
        if(!*content) content="(empty note)";
        int rc=obj_replace(PR_USER,name,"note ai-plan",content);
        if(rc==0) obj_sync();
        kprintf("  create-note '%s': %s\n",name,rc==0?"saved":"failed");
    } else if(!strcmp(step->verb,"delete")){
        char name[64];
        strncpy(name,step->arg,sizeof name-1);
        name[sizeof name-1]=0;
        char*sp=strchr(name,' ');
        if(sp) *sp=0;
        int rc=obj_delete(PR_USER,name);
        if(rc==0) obj_sync();
        kprintf("  delete '%s': %s\n",name,rc==0?"deleted":"not found");
    }
}
/* Validate + run read-only steps, hold sensitive ones. Returns steps. */
static int plan_validate_execute(const char*text,const char*source){
    struct plan_step steps[PLAN_MAX_STEPS];
    int count=plan_parse(text,steps,PLAN_MAX_STEPS);
    if(count<=0){
        kprintf("ai plan (%s): rejected - no valid structured steps; "
                "nothing executed\n",source);
        audit_log(PR_AI,"plan rejected",0);
        return -1;
    }
    kprintf("ai plan (%s): %d step(s) validated\n",source,count);
    pending_plan_count=0;
    for(int i=0;i<count;i++){
        kprintf("  %d. %s %s%s\n",i+1,steps[i].verb,steps[i].arg,
                steps[i].sensitive?"  [sensitive: needs approval]":"");
        if(steps[i].sensitive){
            pending_plan[pending_plan_count++]=steps[i];
        } else {
            plan_execute_step(&steps[i]);
        }
    }
    if(pending_plan_count>0)
        kprintf("ai plan: %d sensitive step(s) held - "
                "'ai plan approve' to run, 'ai plan cancel' to discard\n",
                pending_plan_count);
    return count;
}
static void ai_plan_command(char*rest){
    while(*rest==' ') rest++;
    if(!strcmp(rest,"approve")){
        if(pending_plan_count==0){
            kprintf("ai plan: nothing held for approval\n");
            return;
        }
        kprintf("ai plan: approved by user, executing %d step(s)\n",
                pending_plan_count);
        audit_log(PR_USER,"plan approved",1);
        for(int i=0;i<pending_plan_count;i++)
            plan_execute_step(&pending_plan[i]);
        pending_plan_count=0;
        return;
    }
    if(!strcmp(rest,"cancel")){
        kprintf("ai plan: %d held step(s) discarded, nothing executed\n",
                pending_plan_count);
        audit_log(PR_USER,"plan cancelled",1);
        pending_plan_count=0;
        return;
    }
    if(!*rest){
        kprintf("usage: ai plan <intention> | ai plan approve|cancel\n");
        return;
    }
    if(!service_alive()){
        kprintf("ai: no model loaded\n");
        return;
    }
    char prompt[512];
    snprintf(prompt,sizeof prompt,
             "User: open the calculator\nPlan:\n1. open calculator\n"
             "User: find my security notes\nPlan:\n"
             "1. search security\n2. read security-model\n"
             "User: %.160s\nPlan:\n1. ",rest);
    int my_pid=current_task?current_task->id:0;
    int req=ask_internal(my_pid,prompt,strlen(prompt),64,30,2);
    if(req<0){
        kprintf("ai plan: request refused (rc=%d)\n",req);
        return;
    }
    char output[1024];
    int olen=0;
    output[0]=0;
    for(;;){
        char chunk[128];
        int done=0;
        int n=ai_recv_chunk(my_pid,chunk,sizeof chunk,3000,&done);
        if(n>0){
            for(int i=0;i<n&&olen<1000;i++) output[olen++]=chunk[i];
            output[olen]=0;
        } else if(n==-1) break;
        else {
            kprintf("ai plan: model response failed (rc=%d)\n",n);
            return;
        }
    }
    /* the prompt primed "1. ", so prepend it back for the parser */
    char full[1088];
    snprintf(full,sizeof full,"1. %s",output);
    kprintf("model proposed:\n%s\n",full);
    plan_validate_execute(full,"model");
}
static int memory_next_id(void){
    int id=1;
    for(int i=0;i<MAX_OBJECTS;i++){
        if(!objects[i].used) continue;
        if(strncmp(objects[i].name,"ai-memory-",10)==0){
            int v=atoi(objects[i].name+10);
            if(v>=id) id=v+1;
        }
    }
    return id;
}

static void ai_diag(void){
    console_set_color(COL_VIOLET);
    kprintf("AI service diagnostics\n");
    console_set_color(COL_FG);
    int fails=0;
    int my_pid=current_task?current_task->id:0;
    fails+=diag_check_ai("local model discovered in registry",
                         ai_model_count>0);
    int tiny_idx=-1;
    find_model("noema-tiny",&tiny_idx);
    if(!service_alive()&&tiny_idx>=0)
        ai_load_model(tiny_idx,1);
    fails+=diag_check_ai("AI service running in its own cell",
                         service_alive());
    if(!service_alive()){
        kprintf("ai diagnostics: service unavailable (%d failures)\n",fails+1);
        return;
    }
    /* tokenizer roundtrip */
    {
        const char*probe="TOKTEST Hello, Noema! Cells + IPC = 42.";
        ipc_enqueue(service_pid,my_pid,probe,strlen(probe));
        char buf[256];
        int ok=0;
        if(raw_recv(my_pid,service_pid,buf,sizeof buf,300)>=0){
            const char*tail=strstr(buf," Hello, Noema! Cells + IPC = 42.");
            ok=strncmp(buf,"TOKR ",5)==0&&tail&&tail[1]=='H';
        }
        fails+=diag_check_ai("tokenizer encode/decode roundtrip",ok);
    }
    /* generation */
    {
        int req=ask_internal(my_pid,"Noema is",8,32,0,0);
        char chunk[128]; int total=0,done=0,guard=0;
        while(req>0&&!done&&guard++<200){
            int n=ai_recv_chunk(my_pid,chunk,sizeof chunk,1000,&done);
            if(n>0) total+=n;
            else if(n<-1) break;
        }
        fails+=diag_check_ai("local generation produces tokens (greedy)",
                             req>0&&total>0&&last_end_tokens>0);
    }
    /* queued multiple requests: second admitted after first completes,
     * plus a raw second ASK queued inside the service */
    {
        char m1[64],m2[64];
        snprintf(m1,sizeof m1,"ASK 9001 16 0 0 The kernel");
        snprintf(m2,sizeof m2,"ASK 9002 16 0 0 Cells are");
        ipc_enqueue(service_pid,my_pid,m1,strlen(m1));
        ipc_enqueue(service_pid,my_pid,m2,strlen(m2));
        int ends=0,guard=0;
        char buf[128];
        while(ends<2&&guard++<400){
            int n=raw_recv(my_pid,service_pid,buf,sizeof buf,1000);
            if(n<0) break;
            if(strncmp(buf,"END ",4)==0) ends++;
        }
        fails+=diag_check_ai("multiple requests queue and complete",ends==2);
    }
    /* cancellation: cancel shortly after starting a long generation;
     * the service polls between tokens and must stop early */
    {
        int req=ask_internal(my_pid,"Noema",5,56,0,0); /* greedy: no early stop */
        sleep_ticks(5);
        send_cancel(req);
        char chunk[128]; int done=0,got=0,guard=0;
        while(req>0&&!done&&guard++<200){
            int n=ai_recv_chunk(my_pid,chunk,sizeof chunk,1000,&done);
            if(n>0) got=1;
            else if(n<-1) break;
        }
        fails+=diag_check_ai("inference cancellation stops generation",
                             got&&done&&last_end_cancelled&&
                             last_end_tokens<56);
    }
    /* unauthorized app request */
    {
        u32 saved=cap_rights_of(PR_APP);
        cap_revoke(PR_APP,RIGHT_AI);
        int rc=ai_kernel_ask(PR_APP,my_pid,"hello",5,8,70,0);
        if(saved&RIGHT_AI) cap_grant(PR_APP,RIGHT_AI,0);
        fails+=diag_check_ai("unauthorized AI request denied (-3)",rc==-3);
    }
    /* plan validator: valid read-only, invalid rejected, sensitive held */
    {
        int rc=plan_validate_execute("1. search security\n2. health",
                                     "diag");
        fails+=diag_check_ai("plan validator executes read-only steps",
                             rc==2);
        rc=plan_validate_execute("1. launch-missiles now\n2. health",
                                 "diag");
        fails+=diag_check_ai("malformed plan rejected, nothing executed",
                             rc<0);
        rc=plan_validate_execute("1. delete welcome","diag");
        int held=pending_plan_count==1&&obj_find("welcome")!=NULL;
        pending_plan_count=0;
        fails+=diag_check_ai("sensitive plan step held for approval",
                             rc==1&&held);
    }
    /* remember/forget roundtrip */
    {
        char name[32];
        snprintf(name,sizeof name,"ai-memory-%d",memory_next_id());
        int rc=obj_replace(PR_USER,name,"ai-memory","diag fact");
        int ok=rc==0&&obj_find(name)!=NULL;
        if(ok) obj_delete(PR_USER,name);
        fails+=diag_check_ai("explicit memory remember/forget roundtrip",
                             ok&&obj_find(name)==NULL);
    }
    /* corrupt model rejected, service kept */
    {
        int corrupt_idx=-1;
        if(find_model("corrupt",&corrupt_idx)){
            int before=service_pid;
            int rc=ai_load_model(corrupt_idx,1);
            fails+=diag_check_ai("corrupt model rejected, service kept",
                                 rc!=0&&service_alive()&&
                                 service_pid==before);
        }
    }
    /* crash recovery (pid may be reused, so watch the restart counter) */
    {
        int restarts_before=restart_count;
        task_kill(service_pid);
        u32 deadline=ticks+1000;
        int recovered=0;
        while((i32)(ticks-deadline)<0){
            if(restart_count>restarts_before&&service_alive()){
                if(wait_ready(service_pid,my_pid,300)){
                    service_ready=1;
                    recovered=1;
                }
                break;
            }
            sleep_ticks(10);
        }
        fails+=diag_check_ai("crash recovery: monitor restarts service",
                             recovered);
    }
    /* still generates after restart */
    {
        int req=ask_internal(my_pid,"Cells are",9,16,0,0);
        char chunk[128]; int total=0,done=0,guard=0;
        while(req>0&&!done&&guard++<200){
            int n=ai_recv_chunk(my_pid,chunk,sizeof chunk,1000,&done);
            if(n>0) total+=n;
            else if(n<-1) break;
        }
        fails+=diag_check_ai("generation works after restart",
                             req>0&&total>0);
    }
    if(fails==0)
        kprintf("ai diagnostics: all checks passed (0 failures)\n");
    else
        kprintf("ai diagnostics: %d check(s) failed\n",fails);
}

void ai_command(char*rest){
    char*p=rest;
    char*sub=next_tok(&p);
    while(*p==' ') p++;
    if(!sub||!strcmp(sub,"status")){ ai_status(); return; }
    if(!strcmp(sub,"models")){
        console_set_color(COL_VIOLET);
        kprintf("local models\n");
        console_set_color(COL_FG);
        for(int i=0;i<ai_model_count;i++){
            const struct ai_model*m=&ai_models[i];
            kprintf("  %-14s v%s %6u params ctx %3u %4u KiB%s\n  %s\n",
                    m->name,m->version,m->params,m->context,
                    m->disk_bytes/1024,
                    i==desired_model&&service_alive()?" [loaded]":"",
                    m->description);
        }
        kprintf("load with: ai load <model>\n");
        return;
    }
    if(!strcmp(sub,"load")||!strcmp(sub,"start")||!strcmp(sub,"restart")){
        char*name=next_tok(&p);
        if(!name&&desired_model>=0) name=(char*)ai_models[desired_model].name;
        if(!name){ kprintf("usage: ai load <model> (ai models)\n"); return; }
        int idx=-1;
        if(!find_model(name,&idx)){
            kprintf("no model named '%s' (ai models)\n",name);
            return;
        }
        if(!strcmp(sub,"restart")&&service_alive())
            task_kill(service_pid);
        ai_load_model(idx,0);
        return;
    }
    if(!strcmp(sub,"unload")||!strcmp(sub,"stop")){
        ai_stop_service(0);
        return;
    }
    if(!strcmp(sub,"ask")){
        if(!*p){ kprintf("usage: ai ask <prompt...>\n"); return; }
        /* strip optional surrounding quotes */
        char prompt[104];
        strncpy(prompt,p,sizeof prompt-1);
        prompt[sizeof prompt-1]=0;
        int len=strlen(prompt);
        if(len>=2&&prompt[0]=='"'&&prompt[len-1]=='"'){
            memmove(prompt,prompt+1,len-2);
            prompt[len-2]=0;
        }
        ask_and_stream(prompt,128,70,0);
        return;
    }
    if(!strcmp(sub,"chat")){
        if(!service_alive()){
            kprintf("ai: no model loaded (ai load noema-tiny)\n");
            return;
        }
        kprintf("chatting with local model '%s' - 'quit' ends, "
                "context is kept by the service\n",
                ai_models[desired_model].name);
        static char line[96];
        for(;;){
            console_set_color(COL_VIOLET);
            console_puts("ai> ");
            console_set_color(COL_FG);
            int len=0;
            for(;;){
                int c=input_getchar();
                if(c=='\n'){ console_putc('\n'); break; }
                if(c==3){ len=0; console_puts("^C\n"); break; }
                if(c=='\b'||c==0x7F){
                    if(len>0){ len--; console_backspace(); }
                    continue;
                }
                if(c>=32&&c<127&&len<90){
                    line[len++]=(char)c;
                    console_putc((char)c);
                }
            }
            line[len]=0;
            if(!len) continue;
            if(!strcmp(line,"quit")||!strcmp(line,"exit")) break;
            char prompt[128];
            snprintf(prompt,sizeof prompt,"User: %s\nNoema:",line);
            ask_and_stream(prompt,128,70,1);
        }
        kprintf("chat ended (context kept; ai context clear resets it)\n");
        return;
    }
    if(!strcmp(sub,"context")){
        if(!service_alive()){ kprintf("ai: service not running\n"); return; }
        int my_pid=current_task?current_task->id:0;
        if(p&&!strcmp(p,"clear")){
            ipc_enqueue(service_pid,my_pid,"CLEARCTX",8);
            char buf[160];
            raw_recv(my_pid,service_pid,buf,sizeof buf,300);
            kprintf("ai: context cleared\n");
            return;
        }
        ipc_enqueue(service_pid,my_pid,"CTX",3);
        char buf[160];
        if(raw_recv(my_pid,service_pid,buf,sizeof buf,300)>=0)
            kprintf("service context: %s\n",buf[5]?buf+5:"(empty)");
        else
            kprintf("ai: context request timed out\n");
        return;
    }
    if(!strcmp(sub,"memory")){
        if(desired_model<0){ kprintf("ai: no model loaded\n"); return; }
        const struct ai_model*m=&ai_models[desired_model];
        u8 hdr[512];
        ata_read(m->disk_lba,1,hdr);
        const u8*b=hdr;
        u32 d=b[12]|(b[13]<<8),layers=b[16]|(b[17]<<8),
            ctx=b[24]|(b[25]<<8);
        kprintf("ai memory accounting\n");
        kprintf("  weights      %u KiB int8 (disk model store, preloaded to arena)\n",
                m->disk_bytes/1024);
        kprintf("  KV cache     %u KiB (%u layers x 2 x ctx %u x d %u float)\n",
                layers*2*ctx*d*4/1024,layers,ctx,d);
        kprintf("  arena        %u KiB private frames, cell %d\n",
                AI_ARENA_SIZE/1024,service_alive()?service_pid:-1);
        if(service_alive())
            kprintf("  frames held  %u KiB (code+arena+stack+page tables)\n",
                    (u32)tasks[service_pid].as.frame_count*4);
        return;
    }
    if(!strcmp(sub,"cancel")){
        send_cancel(last_req_id);
        kprintf("ai: cancel sent for request %d\n",last_req_id);
        return;
    }
    if(!strcmp(sub,"plan")){ ai_plan_command(p); return; }
    if(!strcmp(sub,"remember")){
        if(!*p){ kprintf("usage: ai remember <text>\n"); return; }
        char name[32];
        snprintf(name,sizeof name,"ai-memory-%d",memory_next_id());
        if(obj_replace(PR_USER,name,"ai-memory",p)==0){
            obj_sync();
            kprintf("ai: remembered as %s (explicit, user-controlled)\n",
                    name);
            audit_log(PR_USER,"ai remember",1);
        } else kprintf("ai: could not save memory\n");
        return;
    }
    if(!strcmp(sub,"forget")){
        char*name=next_tok(&p);
        if(!name){ kprintf("usage: ai forget <ai-memory-id>\n"); return; }
        char full[48];
        if(strncmp(name,"ai-memory-",10)==0)
            snprintf(full,sizeof full,"%s",name);
        else
            snprintf(full,sizeof full,"ai-memory-%s",name);
        if(obj_delete(PR_USER,full)==0){
            obj_sync();
            kprintf("ai: forgot %s\n",full);
            audit_log(PR_USER,"ai forget",1);
        } else kprintf("ai: no memory '%s'\n",full);
        return;
    }
    if(!strcmp(sub,"memories")){
        int found=0;
        for(int i=0;i<MAX_OBJECTS;i++){
            struct object*o=&objects[i];
            if(o->used&&strstr(o->tags,"ai-memory")){
                char excerpt[161];
                strncpy(excerpt,o->content,160); excerpt[160]=0;
                kprintf("  %s: %s\n",o->name,excerpt);
                found++;
            }
        }
        if(!found) kprintf("ai: no explicit memories "
                           "('ai remember <text>')\n");
        return;
    }
    if(!strcmp(sub,"diag")){ ai_diag(); return; }
    kprintf("usage: ai status|models|load <model>|unload|ask <prompt>|"
            "chat|context [clear]|memory|cancel|diag\n");
}
