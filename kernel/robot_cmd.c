/* Robert robot capability: `robot ...` shell surface.
 *
 * Noema is the brain, the robot cell (user/robot_service.c, ring 3,
 * PR_ROBOT) is the body-side state machine, and the body itself is
 * either virtual (default, labelled in every reply) or a real Uno on
 * COM2 serial running the Robert firmware. The LLM/shell never touches
 * a motor: intentions compile to one bounded protocol line, motion is
 * held for explicit user approval using the shared approval stamp
 * (tranche item 3: expiry + requester binding, single-use, same as
 * intent/browser held actions), and every command, hold, refusal and outcome
 * is audit-logged. STOP/ESTOP and sensing are never gated.
 *
 * Approval cap: a held drive approved late is dropped, not executed
 * stale - the deadline is the approval TTL capped at 30 s. */
#include "kernel.h"
#include "tls.h"            /* sha256 for blob verification */
#if __has_include("robot_hash.h")
# include "robot_hash.h"
#endif
#ifndef ROBOT_BYTES
# define ROBOT_BYTES 0
static const u8 ROBOT_SHA256[32]={0};
#endif
/* Cell blob on disk, hash-verified before spawn like voice/renderer:
 * embedded it cost 3,356 B of the 13,136 B kernel headroom. Extent
 * LBA 8704 is clear of the object store (payload ends < LBA 8306)
 * and the agent extent at 9216; 64 KiB cap, cell is ~3.4 KiB. */
#define ROBOT_LBA 8704u
static u8 *robot_blob;
static int robot_blob_len=-1;
static int robot_load_blob(void){
    if(robot_blob_len>=0) return robot_blob_len;
    robot_blob_len=0;
    if(ROBOT_BYTES<=0||ROBOT_BYTES>65536) return 0;
    if(!robot_blob) robot_blob=kmalloc(ROBOT_BYTES+512);
    if(!robot_blob) return 0;
    u32 sectors=(ROBOT_BYTES+511)/512;
    if(ata_read(ROBOT_LBA,(u8)sectors,robot_blob)!=0) return 0;
    struct sha256_ctx ctx; u8 digest[32];
    noema_sha256_init(&ctx);
    noema_sha256_update(&ctx,robot_blob,ROBOT_BYTES);
    noema_sha256_final(&ctx,digest);
    if(memcmp(digest,ROBOT_SHA256,32)!=0){
        audit_log(PR_ROBOT,"robot cell hash mismatch",0);
        kprintf("[robot] hash mismatch, no spawn\n");
        return 0;
    }
    robot_blob_len=ROBOT_BYTES;
    return robot_blob_len;
}

#define ROBOT_APPROVAL_CAP_SECS 30

static int robot_pid=-1;
static int robot_serial;            /* 0 virtual body, 1 COM2 body */

/* held motion awaiting approval (one slot, like intent/browser) */
static struct {
    int valid;
    struct approval_stamp stamp;  /* item 3: expiry+requester */
    char line[48];                  /* protocol line to send */
    char what[24];                  /* human name for messages/audit */
    int switch_serial;              /* held action is a mode switch */
} pending;

static int my_pid(void){ return current_task?current_task->id:0; }

static int robot_alive(void){
    return robot_pid>0 && robot_pid<MAX_TASKS &&
           tasks[robot_pid].state!=TASK_DEAD &&
           tasks[robot_pid].state!=TASK_UNUSED;
}

static int robot_spawn(void){
    if(robot_alive()) return robot_pid;
    static const u8 pre_virtual[5]={'R','B','T','1',0};
    static const u8 pre_serial[5]={'R','B','T','1',1};
    int len=robot_load_blob();
    if(!len){ kprintf("[robot] blob unavailable\n"); return -1; }
    /* item 2 ceiling: IPC + body link only, even if PR_ROBOT is
     * later granted more; quota/budget 0 = long-lived service. */
    struct cell_spawn o; memset(&o,0,sizeof o);
    o.preload=robot_serial?pre_serial:pre_virtual; o.preload_len=5;
    o.rights_ceiling=RIGHT_IPC|RIGHT_ROBOT;
    robot_pid=task_create_user2("robot",robot_blob,(u32)len,PR_ROBOT,&o);
    if(robot_pid<0){
        audit_log(PR_ROBOT,"robot cell spawn failed",0);
        kprintf("[robot] spawn failed\n");
        return -1;
    }
    audit_log(PR_ROBOT,robot_serial?"robot cell spawned serial"
                                   :"robot cell spawned virtual",1);
    return robot_pid;
}

/* Send one protocol line to the cell, print + return its reply.
 * Returns 0 if a reply arrived, -1 on timeout/death. */
static int robot_exchange(const char *line,char *reply,u32 reply_cap){
    int pid=robot_spawn();
    if(pid<0) return -1;
    if(ipc_enqueue(pid,my_pid(),line,(u32)strlen(line))!=0){
        kprintf("[robot] queue full, dropped\n");
        return -1;
    }
    u32 deadline=ticks+400;         /* serial SCAN can take ~1.5 s */
    for(;;){
        int n=ai_ipc_take(my_pid(),pid,reply,reply_cap);
        if(n>=0){ reply[n< (int)reply_cap?n:(int)reply_cap-1]=0; return 0; }
        if(!robot_alive()||(i32)(ticks-deadline)>=0) return -1;
        sleep_ticks(2);
    }
}

static void robot_send_and_report(const char *line,const char *what){
    char reply[160];
    if(robot_exchange(line,reply,sizeof reply)!=0){
        audit_log(PR_ROBOT,"robot command timeout",0);
        kprintf("[robot] no reply - 'robot estop'\n");
        return;
    }
    int refused=!strncmp(reply,"ERR",3);
    audit_log(PR_ROBOT,what,!refused);
    kprintf("[robot] %s\n",reply);
}

static void robot_hold(const char *line,const char *what,int switch_serial){
    if(pending.valid && !approval_expired(pending.stamp.expiry_tick))
        audit_log(PR_USER,"robot held superseded",0);
    pending.valid=1;
    pending.switch_serial=switch_serial;
    strncpy(pending.line,line,sizeof pending.line-1);
    pending.line[sizeof pending.line-1]=0;
    strncpy(pending.what,what,sizeof pending.what-1);
    pending.what[sizeof pending.what-1]=0;
    { char canon[192];
      snprintf(canon,sizeof canon,"%s|%s|%d",pending.line,
               pending.what,pending.switch_serial);
      if(approval_stamp_set_args(&pending.stamp,
              approval_deadline_tick(ROBOT_APPROVAL_CAP_SECS),
              canon)<0){
          pending.valid=0;
          kprintf("[robot] approval queue full, motion refused\n");
          return;
      } }
    audit_log(PR_USER,"robot motion held",0);
    int secs=(int)(pending.stamp.expiry_tick-ticks)/100;
    kprintf("[robot] '%s' held for approval: 'robot approve' within %d s\n",
            what,secs>0?secs:0);
}

static void robot_approve(void){
    if(!pending.valid){
        kprintf("[robot] nothing held\n");
        return;
    }
    char canon[192];
    snprintf(canon,sizeof canon,"%s|%s|%d",pending.line,
             pending.what,pending.switch_serial);
    if(approval_stamp_check_args(&pending.stamp,"held robot motion",
                                 canon)!=0){
        pending.valid=0;
        audit_log(PR_USER,"robot approval expired",0);
        kprintf("[robot] approval expired, held motion dropped\n");
        return;
    }
    pending.valid=0;
    audit_log(PR_USER,"robot motion approved",1);
    if(pending.switch_serial){
        /* respawn the cell bound to the COM2 body */
        if(robot_alive()) task_kill(robot_pid);
        robot_pid=-1;
        robot_serial=1;
        if(!robot_serial_present()){
            kprintf("[robot] warning: no COM2 UART\n");
        }
        robot_send_and_report("PING","robot serial body ping");
        return;
    }
    robot_send_and_report(pending.line,pending.what);
}

struct robot_verb {
    const char *name;       /* shell word */
    const char *line;       /* protocol line (NULL = special) */
    int gated;              /* 1 = motion, needs approval */
};
static const struct robot_verb verbs[]={
    {"ping",   "PING",            0},
    {"status", "STATUS",          0},
    {"dist",   "DIST",            0},
    {"stop",   "STOP",            0},
    {"estop",  "ESTOP",           0},
    {"scan",   "SCAN",            1},
    {"forward","DRIVE 140 140 1200", 1},
    {"back",   "DRIVE -140 -140 1000", 1},
    {"left",   "DRIVE -120 120 700",   1},
    {"right",  "DRIVE 120 -120 700",   1},
    {"reset",  "RESET",           1},
};

void robot_command(char *rest){
    while(*rest==' ') rest++;
    char *arg=rest;
    while(*arg && *arg!=' ') arg++;
    if(*arg) *arg++=0;
    while(*arg==' ') arg++;
    const char *cmd=rest;

    if(!*cmd || !strcmp(cmd,"help")){
        kprintf("robot ping|status|dist|stop|estop  free; forward|back|left|right|scan|reset  approval\n"
                "robot approve|serial|virtual|simdist <cm>  body: %s\n",
                robot_serial?"serial COM2":"virtual");
        return;
    }
    if(!strcmp(cmd,"approve")){ robot_approve(); return; }
    if(!strcmp(cmd,"virtual")){
        if(robot_alive()) task_kill(robot_pid);
        robot_pid=-1; robot_serial=0; pending.valid=0;
        audit_log(PR_USER,"robot virtual body",1);
        robot_send_and_report("PING","robot virtual body ping");
        return;
    }
    if(!strcmp(cmd,"serial")){
        if(robot_serial){
            kprintf("[robot] already serial\n");
            return;
        }
        robot_hold("","switch to serial body",1);
        return;
    }
    if(!strcmp(cmd,"simdist")){
        int cm=atoi(arg);
        if(!*arg || cm<0 || cm>400){
            audit_log(PR_USER,"robot simdist refused",0);
            kprintf("[robot] usage: robot simdist <0-400>\n");
            return;
        }
        char line[24];
        snprintf(line,sizeof line,"SIMDIST %d",cm);
        robot_send_and_report(line,"robot simdist");
        return;
    }
    for(unsigned i=0;i<sizeof verbs/sizeof verbs[0];i++){
        if(strcmp(cmd,verbs[i].name)) continue;
        if(verbs[i].gated){
            char what[24];
            snprintf(what,sizeof what,"robot %s",verbs[i].name);
            robot_hold(verbs[i].line,what,0);
        } else {
            char what[24];
            snprintf(what,sizeof what,"robot %s",verbs[i].name);
            robot_send_and_report(verbs[i].line,what);
        }
        return;
    }
    audit_log(PR_USER,"robot unknown refused",0);
    kprintf("[robot] unknown '%s' refused, nothing sent\n",cmd);
}

/* Silent safety sequence against the virtual cell, for `diag`.
 * Exercises the cell protocol directly (approval lives above it and
 * is covered by shell-level tests). Returns failure count. Leaves
 * the body virtual, stopped, estop cleared, obstacle far. */
static int diag_expect(const char *line,const char *needle){
    char reply[160];
    if(robot_exchange(line,reply,sizeof reply)!=0) return 1;
    return strstr(reply,needle)?0:1;
}
int robot_diag(void){
    int was_serial=robot_serial;
    if(was_serial){                 /* diag must not move real hardware */
        if(robot_alive()) task_kill(robot_pid);
        robot_pid=-1; robot_serial=0;
    }
    static const char *seq[][2]={
        {"PING","PONG ROBERT"},
        {"SIMDIST 10","OK SIMDIST"},
        {"DRIVE 140 140 1000","ERR OBSTACLE"},
        {"SIMDIST 120","OK SIMDIST"},
        {"DRIVE 140 140 300","OK DRIVE"},
        {NULL,"left=0 right=0"},    /* after lease-expiry sleep */
        {"ESTOP","OK ESTOP"},
        {"DRIVE 140 140 1000","ERR ESTOP"},
        {"RESET","OK RESET"},
        {"DRIVE 255 255 99999","ERR RANGE"},
        {"FLY","ERR UNKNOWN"},
        {"STOP","OK STOP"},
    };
    int fails=0;
    for(unsigned i=0;i<sizeof seq/sizeof seq[0];i++){
        if(!seq[i][0]){ sleep_ticks(60); fails+=diag_expect("STATUS",seq[i][1]); }
        else fails+=diag_expect(seq[i][0],seq[i][1]);
    }
    audit_log(PR_ROBOT,"robot diag (virtual body)",fails==0);
    return fails;
}
