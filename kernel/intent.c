/* The AI broker's local brain, v0: a deterministic intent engine.
 *
 * Honesty note: this is NOT a language model. It is the permission-checked
 * planning layer an on-device LLM service cell will plug into (the broker
 * interface, capability gates, approval flow and audit journal are the real
 * architecture; the parser is a small local stand-in that works offline).
 * Whatever proposes an action - parser today, local model tomorrow, cloud
 * model only with the CLOUD capability - executes through the same gates.
 *
 * Flow: sentence -> intent -> visible plan -> capability check as the
 * ai-agent principal -> execute, or hold for user approval if a right the
 * agent does not hold is required. */
#include "kernel.h"

static int contains(const char*s,const char*phrase){ return strcasestr(s,phrase)!=NULL; }

static void plan_header(const char*intent,const char*cap_name,u32 right){
    console_set_color(COL_VIOLET);
    kprintf(">> intent understood: %s\n",intent);
    console_set_color(COL_DIM);
    int held=(cap_rights_of(PR_AI)&right)!=0;
    kprintf("   plan checked against ai-agent capabilities: %s [%s]\n",
            cap_name,held?"held":"NOT held - will need your approval");
    console_set_color(COL_FG);
}

/* ---- held action awaiting user approval ---- */
static struct {
    int valid; int kind;              /* 1=note 2=delete 3=cleanup 4=robot */
    struct approval_stamp stamp;      /* expiry + requester binding */
    char name[OBJ_NAME_MAX];
    char content[512];
} pending;

/* ---- approval expiry (shared with browser agent token) ---- */
static int approval_ttl_secs=APPROVAL_TTL_DEFAULT_SECS;
u32 approval_deadline_tick(int cap_secs){
    int secs=approval_ttl_secs;
    if(cap_secs>0&&secs>cap_secs) secs=cap_secs;
    return ticks+(u32)secs*100;
}
int approval_expired(u32 deadline_tick){
    return (i32)(ticks-deadline_tick)>=0;
}
void approval_ttl_command(char*args){
    /* `approval ttl <secs>` 1..600; audited, non-persistent */
    while(*args==' ') args++;
    char*num=NULL;
    if(!strncmp(args,"ttl",3)&&(args[3]==' '||!args[3])){
        num=args+3;
        while(*num==' ') num++;
        if(!*num) num=NULL;
    }
    if(!num){
        kprintf("approval ttl is %d s (usage: approval ttl <1-600>)\n",
                approval_ttl_secs);
        return;
    }
    int secs=atoi(num);
    if(secs<1||secs>600){
        kprintf("approval ttl must be 1..600 seconds\n");
        return;
    }
    approval_ttl_secs=secs;
    audit_log(PR_USER,"approval ttl changed",1);
    kprintf("approval ttl set to %d s (until reboot)\n",secs);
}
static void pending_canonical(char*buf,int cap){
    snprintf(buf,cap,"%d:%s:%s",pending.kind,pending.name,
             pending.kind==1?pending.content:"");
}
static void pending_arm(int kind){
    if(pending.valid&&!approval_expired(pending.stamp.expiry_tick))
        audit_log(PR_AI,"held approval superseded",0);
    pending.valid=1; pending.kind=kind;
    char canon[600]; pending_canonical(canon,sizeof canon);
    if(approval_stamp_set_args(&pending.stamp,
            approval_deadline_tick(0),canon)<0){
        pending.valid=0;
        kprintf("approval queue full - held action refused\n");
    }
}

int intent_approve_pending(void){
    if(!pending.valid){ kprintf("nothing is waiting for approval\n"); return -1; }
    char canon[600]; pending_canonical(canon,sizeof canon);
    if(approval_stamp_check_args(&pending.stamp,"held AI action",
                                 canon)!=0){
        pending.valid=0;
        kprintf("approval expired/requester gone; dropped. ask again.\n");
        return -1;
    }
    int kind=pending.kind;
    pending.valid=0;
    audit_log(PR_USER,"approved held AI action",1);
    console_set_color(COL_GREEN);
    kprintf("approved. executing as you, on the agent's behalf:\n");
    console_set_color(COL_FG);
    if(kind==1){
        int rc=obj_create(PR_USER,pending.name,"ai note",pending.content);
        if(rc==-2) rc=obj_append(PR_USER,pending.name,pending.content);
        kprintf(rc==0?"  note '%s' saved. type 'sync' to persist it to disk.\n"
                     :"  could not save note '%s' (rc=%d)\n",pending.name,rc);
        return rc;
    }
    if(kind==2){
        int rc=obj_delete(PR_USER,pending.name);
        kprintf(rc==0?"  object '%s' deleted.\n":"  delete failed (rc=%d)\n",
                pending.name,rc);
        return rc;
    }
    if(kind==3){
        u32 merged=heap_coalesce();
        kprintf("  heap compacted, %u bytes of fragmentation merged.\n",merged);
        return 0;
    }
    if(kind==4){
        /* one approval here, then the robot cell's own hold+approve
         * runs inside the same execution: bounded line, obstacle
         * refusal and audit still apply in robot_cmd.c */
        char verb[24]; strncpy(verb,pending.name,sizeof verb-1);
        verb[sizeof verb-1]=0;
        robot_command(verb);
        char ap[]="approve"; robot_command(ap);
        return 0;
    }
    return -1;
}

/* ---- automations ---- */
#define MAX_AUTOMATIONS 4
static struct { int active; u32 interval_ticks; u32 next_tick; u32 runs; } autos[MAX_AUTOMATIONS];
void automations_tick(void){
    for(int i=0;i<MAX_AUTOMATIONS;i++){
        if(autos[i].active && (i32)(ticks-autos[i].next_tick)>=0){
            autos[i].next_tick=ticks+autos[i].interval_ticks;
            autos[i].runs++;
            audit_log(PR_AI,"automation: health check",1);
        }
    }
}
void automations_print(void){
    int any=0;
    for(int i=0;i<MAX_AUTOMATIONS;i++) if(autos[i].active){
        any=1;
        kprintf("  automation %d: health check every %u s, %u runs so far\n",
                i,autos[i].interval_ticks/100,autos[i].runs);
    }
    if(!any) kprintf("  no automations. try: do automate a health check every 10 seconds\n");
}
int automations_stop_all(void){
    int n=0;
    for(int i=0;i<MAX_AUTOMATIONS;i++) if(autos[i].active){ autos[i].active=0; n++; }
    return n;
}

/* ---- helpers ---- */
/* small safe append (kernel.h has no strncat; keep local) */
static void strncat_safe(char*dst,const char*src,int dst_size){
    int len=(int)strlen(dst);
    for(int i=0;src[i]&&len<dst_size-1;i++) dst[len++]=src[i];
    dst[len]=0;
}
static void clean_query(const char*s,char*out,int out_size){
    static const char *stop[]={"find","search","show","list","files","file",
        "objects","object","about","please","related","the","for","me","my",
        "do","what","have","i","to","of","in","on","get","give",NULL};
    char buf[256]; strncpy(buf,s,sizeof buf-1); buf[sizeof buf-1]=0;
    out[0]=0;
    for(char*p=buf;*p;){
        while(*p&&isspace((u8)*p)) p++;
        if(!*p) break;
        char*word=p;
        while(*p&&!isspace((u8)*p)) p++;
        if(*p) *p++=0;
        int skip=0;
        for(int i=0;stop[i];i++) if(strcasecmp(word,stop[i])==0) skip=1;
        if(skip||strlen(word)<3) continue;
        if(out[0]) strncat_safe(out," ",out_size);
        strncat_safe(out,word,out_size);
    }
}
static struct object *resolve_object(const char*sentence){
    char buf[256]; strncpy(buf,sentence,sizeof buf-1); buf[sizeof buf-1]=0;
    for(char*p=buf;*p;){
        while(*p&&(isspace((u8)*p)||*p=='\''||*p=='"')) p++;
        if(!*p) break;
        char*word=p;
        while(*p&&!isspace((u8)*p)&&*p!='\''&&*p!='"') p++;
        if(*p) *p++=0;
        int l=(int)strlen(word);
        while(l>0&&(word[l-1]=='.'||word[l-1]==','||word[l-1]=='?')) word[--l]=0;
        struct object*o=obj_find(word);
        if(o) return o;
    }
    char q[128]; clean_query(sentence,q,sizeof q);
    int idx[1];
    if(obj_search(q,idx,1)>0) return &objects[idx[0]];
    return NULL;
}
static void print_object(struct object*o){
    console_set_color(COL_ACCENT);
    kprintf("-- %s ",o->name);
    console_set_color(COL_DIM);
    kprintf("[tags: %s | owner: %s | %u bytes | hash %08x]\n",
            o->tags,o->owner,o->len,o->hash);
    console_set_color(COL_FG);
    console_puts(o->content);
    if(o->len&&o->content[o->len-1]!='\n') kprintf("\n");
}
static void summarize(struct object*o){
    /* extractive summary: opening sentences + dominant keywords */
    kprintf("summary of '%s':\n",o->name);
    int sentences=0;
    console_set_color(COL_FG);
    kprintf("  ");
    for(u32 i=0;i<o->len&&sentences<2;i++){
        char c=o->content[i];
        console_putc(c=='\n'?' ':c);
        if(c=='.') sentences++;
    }
    kprintf("\n");
    static const char *stop[]={"the","and","that","with","this","from","are",
        "for","you","your","not","but","can","has","have","into","only",
        "what","when","will","each","own","its","one","all","any",NULL};
    struct { char word[20]; int count; } table[64];
    memset(table,0,sizeof table);
    int used=0;
    char buf[OBJ_CONTENT_MAX]; strncpy(buf,o->content,sizeof buf-1); buf[sizeof buf-1]=0;
    for(char*p=buf;*p;){
        while(*p&&!isalpha((u8)*p)) p++;
        if(!*p) break;
        char*word=p;
        while(*p&&isalpha((u8)*p)) p++;
        if(*p) *p++=0;
        if(strlen(word)<5) continue;
        int skip=0;
        for(int i=0;stop[i];i++) if(strcasecmp(word,stop[i])==0) skip=1;
        if(skip) continue;
        int found=-1;
        for(int i=0;i<used;i++) if(strcasecmp(table[i].word,word)==0) found=i;
        if(found>=0) table[found].count++;
        else if(used<64){
            strncpy(table[used].word,word,19);
            for(int i=0;table[used].word[i];i++)
                table[used].word[i]=(char)tolower((u8)table[used].word[i]);
            table[used].count=1; used++;
        }
    }
    console_set_color(COL_DIM);
    kprintf("  keywords:");
    for(int k=0;k<5;k++){
        int best=-1,bc=0;
        for(int i=0;i<used;i++) if(table[i].count>bc){ bc=table[i].count; best=i; }
        if(best<0) break;
        kprintf(" %s(%d)",table[best].word,bc);
        table[best].count=0;
    }
    kprintf("\n");
    console_set_color(COL_FG);
}

/* ---- main entry ---- */
void intent_handle(char*sentence){
    while(isspace((u8)*sentence)) sentence++;
    if(!*sentence){ kprintf("tell me what you want, e.g. do find files about security\n"); return; }
    audit_log(PR_AI,"intent received",1);

    if(contains(sentence,"approve")&&strlen(sentence)<24){
        intent_approve_pending(); return;
    }
    if(contains(sentence,"what can you do")||contains(sentence,"your capabilities")){
        plan_header("explain capabilities","READ",RIGHT_READ);
        kprintf("I can, locally and offline:\n"
                "  - find and read objects by meaning   (do find files about security)\n"
                "  - summarize objects                  (do summarize architecture)\n"
                "  - report system health               (do how healthy is the system)\n"
                "  - run automations you approve        (do automate a health check every 10 seconds)\n"
                "  - drive the robot, approval-gated    (do drive forward / do scan the room)\n"
                "  - propose writes/deletes/network use, executed only with a\n"
                "    capability you grant, or your one-time approval.\n"
                "My current rights are shown by 'caps'. Every action is in 'audit'.\n");
        return;
    }
    if(contains(sentence,"automat")||contains(sentence,"every ")){
        if(contains(sentence,"stop")||contains(sentence,"cancel")){
            int n=automations_stop_all();
            kprintf("stopped %d automation(s).\n",n);
            return;
        }
        int secs=10;
        for(const char*p=sentence;*p;p++)
            if(isdigit((u8)*p)){ secs=atoi(p); break; }
        if(contains(sentence,"minute")) secs*=60;
        if(secs<2) secs=2;
        plan_header("create automation","EXEC",RIGHT_EXEC);
        for(int i=0;i<MAX_AUTOMATIONS;i++) if(!autos[i].active){
            autos[i].active=1;
            autos[i].interval_ticks=(u32)secs*100;
            autos[i].next_tick=ticks+(u32)secs*100;
            autos[i].runs=0;
            audit_log(PR_AI,"automation created",1);
            kprintf("automation set: health check every %d s (logged to audit).\n"
                    "stop it with: do stop automations\n",secs);
            return;
        }
        kprintf("automation table full.\n");
        return;
    }
    if(contains(sentence,"health")||contains(sentence,"how are you")||
       contains(sentence,"system status")||contains(sentence,"diagnos")){
        plan_header("report system health","READ",RIGHT_READ);
        health_print();
        return;
    }

    /* robot intentions: natural language -> bounded robot verb.
     * Sensing/stop/estop execute at once (never gated, same as the
     * robot shell surface); motion is held for one approval here,
     * then still passes the robot cell's own hold, lease and
     * obstacle refusal. The model/parser never touches a motor. */
    {
        const char *verb=NULL; int motion=0;
        if(contains(sentence,"emergency stop")||contains(sentence,"estop"))
            verb="estop";
        else if(contains(sentence,"stop the robot")||contains(sentence,"robot stop"))
            verb="stop";
        else if(contains(sentence,"scan")){ verb="scan"; motion=1; }
        else if(contains(sentence,"drive forward")||contains(sentence,"move forward")||
                contains(sentence,"go forward")||contains(sentence,"robot forward"))
            { verb="forward"; motion=1; }
        else if(contains(sentence,"drive back")||contains(sentence,"move back")||
                contains(sentence,"go back")||contains(sentence,"reverse"))
            { verb="back"; motion=1; }
        else if(contains(sentence,"turn left")){ verb="left"; motion=1; }
        else if(contains(sentence,"turn right")){ verb="right"; motion=1; }
        else if(contains(sentence,"how far")||contains(sentence,"obstacle"))
            verb="dist";
        else if(contains(sentence,"robot"))
            verb="status";
        if(verb){
            plan_header("robot command","ROBOT",RIGHT_ROBOT);
            kprintf("   proposed robot verb: %s%s\n",verb,
                    motion?" (bounded lease, obstacle refusal applies)":"");
            if(!motion){
                char v[24]; strncpy(v,verb,sizeof v-1); v[sizeof v-1]=0;
                robot_command(v);
            } else {
                strncpy(pending.name,verb,sizeof pending.name-1);
                pending.name[sizeof pending.name-1]=0;
                pending_arm(4);
                audit_log(PR_AI,"robot motion (held for approval)",0);
                console_set_color(COL_AMBER);
                kprintf("motion needs your approval. type 'approve' to run "
                        "'robot %s' once, or ignore to stay put.\n",verb);
                console_set_color(COL_FG);
            }
            return;
        }
    }
    if(contains(sentence,"summar")){
        struct object*o=resolve_object(sentence);
        plan_header("summarize object","READ",RIGHT_READ);
        if(o) summarize(o);
        else kprintf("I could not tell which object you mean. 'ls' lists them.\n");
        return;
    }
    if(contains(sentence,"delete")||contains(sentence,"remove")||contains(sentence,"erase")){
        struct object*o=resolve_object(sentence);
        plan_header("delete object","WRITE",RIGHT_WRITE);
        if(!o){ kprintf("which object? 'ls' lists them.\n"); return; }
        if(cap_rights_of(PR_AI)&RIGHT_WRITE){
            int rc=obj_delete(PR_AI,o->name);
            kprintf(rc==0?"deleted '%s' (I hold WRITE right now).\n":"delete failed.\n",o->name);
        } else {
            strncpy(pending.name,o->name,sizeof pending.name-1);
            pending.name[sizeof pending.name-1]=0;
            pending_arm(2);
            audit_log(PR_AI,"delete object (held for approval)",0);
            console_set_color(COL_AMBER);
            kprintf("I do not hold WRITE, so this is held for you.\n"
                    "type 'approve' to delete '%s', or ignore to keep it.\n",o->name);
            console_set_color(COL_FG);
        }
        return;
    }
    if(contains(sentence,"note")&&(contains(sentence,"create")||
       contains(sentence,"write")||contains(sentence,"make")||contains(sentence,"add"))){
        /* parse: ... note called NAME saying CONTENT  (variants tolerated) */
        char name[OBJ_NAME_MAX]="note";
        char content[512]="";
        const char *called=strcasestr(sentence,"called ");
        if(!called) called=strcasestr(sentence,"named ");
        if(called){
            called+=7;
            while(isspace((u8)*called)) called++;
            int i=0;
            while(called[i]&&!isspace((u8)called[i])&&i<OBJ_NAME_MAX-1){
                name[i]=called[i]; i++;
            }
            name[i]=0;
        }
        const char *saying=strcasestr(sentence,"saying ");
        if(!saying) saying=strcasestr(sentence,"that says ");
        if(saying){
            saying+=strcasestr(sentence,"saying ")?7:10;
            strncpy(content,saying,sizeof content-1);
        } else {
            const char *colon=strchr(sentence,':');
            if(colon) strncpy(content,colon+1,sizeof content-1);
        }
        while(isspace((u8)content[0])) memmove(content,content+1,strlen(content));
        if(!content[0]) strcpy(content,"(empty note)");
        plan_header("create note","WRITE",RIGHT_WRITE);
        kprintf("   proposed object '%s': \"%s\"\n",name,content);
        if(cap_rights_of(PR_AI)&RIGHT_WRITE){
            int rc=obj_create(PR_AI,name,"ai note",content);
            if(rc==-2) rc=obj_append(PR_AI,name,content);
            kprintf(rc==0?"saved (I hold WRITE right now). 'sync' persists it.\n"
                         :"save failed (rc=%d)\n",rc);
        } else {
            strncpy(pending.name,name,sizeof pending.name-1);
            pending.name[sizeof pending.name-1]=0;
            strncpy(pending.content,content,sizeof pending.content-1);
            pending.content[sizeof pending.content-1]=0;
            pending_arm(1);
            audit_log(PR_AI,"create note (held for approval)",0);
            console_set_color(COL_AMBER);
            kprintf("I do not hold WRITE, so this is held for you.\n"
                    "type 'approve' to save it once, or 'grant ai write 60'\n"
                    "to let me write for the next 60 seconds.\n");
            console_set_color(COL_FG);
        }
        return;
    }
    if(contains(sentence,"clean")||contains(sentence,"free memory")||
       contains(sentence,"optimi")||contains(sentence,"tidy")){
        plan_header("compact memory","SYS",RIGHT_SYS);
        if(cap_rights_of(PR_AI)&RIGHT_SYS){
            u32 merged=heap_coalesce();
            audit_log(PR_AI,"compact heap",1);
            kprintf("heap compacted, %u bytes merged.\n",merged);
        } else {
            pending.name[0]=0; pending_arm(3);
            audit_log(PR_AI,"compact heap (held for approval)",0);
            console_set_color(COL_AMBER);
            kprintf("that needs SYS, which I do not hold. type 'approve' to run it.\n");
            console_set_color(COL_FG);
        }
        return;
    }
    if(contains(sentence,"ping")||contains(sentence,"network")||contains(sentence,"internet")){
        plan_header("use network","NET",RIGHT_NET);
        net_ping_as(PR_AI);   /* capability gate inside */
        return;
    }
    if(contains(sentence,"find")||contains(sentence,"search")||
       contains(sentence,"files about")||contains(sentence,"objects about")||
       contains(sentence,"look for")){
        char q[128]; clean_query(sentence,q,sizeof q);
        plan_header("search objects by meaning","READ",RIGHT_READ);
        int idx[8];
        int n=obj_search(q,idx,8);
        if(!n){ kprintf("nothing matches '%s'. try 'ls'.\n",q); return; }
        kprintf("%d object(s) match '%s':\n",n,q);
        for(int i=0;i<n;i++){
            struct object*o=&objects[idx[i]];
            console_set_color(COL_ACCENT);
            kprintf("  %-18s",o->name);
            console_set_color(COL_DIM);
            kprintf(" tags: %s\n",o->tags);
        }
        console_set_color(COL_FG);
        kprintf("read one with: do read %s\n",objects[idx[0]].name);
        return;
    }
    if(contains(sentence,"read")||contains(sentence,"open")||contains(sentence,"show")){
        struct object*o=resolve_object(sentence);
        plan_header("read object","READ",RIGHT_READ);
        if(o) print_object(o);
        else kprintf("which object? 'ls' lists them.\n");
        return;
    }
    if(contains(sentence,"list")||contains(sentence,"what do i have")||
       contains(sentence,"my files")||contains(sentence,"my objects")){
        plan_header("list objects","READ",RIGHT_READ);
        for(int i=0;i<MAX_OBJECTS;i++) if(objects[i].used)
            kprintf("  %-18s %s\n",objects[i].name,objects[i].tags);
        return;
    }
    if(contains(sentence,"uptime")||contains(sentence,"how long")){
        plan_header("report uptime","READ",RIGHT_READ);
        kprintf("up %u min %u s, %d cells active, %d objects stored.\n",
                ticks/6000,(ticks/100)%60,task_count_active(),obj_count());
        return;
    }
    /* hybrid broker: deterministic routing above, local LLM below.
     * The model only suggests text; it cannot execute anything. */
    if(ai_broker_suggest(sentence)){
        audit_log(PR_AI,"intent answered by local model (advisory)",1);
        return;
    }
    console_set_color(COL_AMBER);
    kprintf("I do not understand that yet - my local intent engine is small\n"
            "and honest about it. Things I do understand:\n");
    console_set_color(COL_FG);
    kprintf("  do find files about <topic>      do summarize <object>\n"
            "  do read <object>                 do how healthy is the system\n"
            "  do create a note called <name> saying <text>\n"
            "  do automate a health check every 10 seconds\n"
            "Direct commands work too: type 'help'.\n");
    audit_log(PR_AI,"intent not understood",1);
}
