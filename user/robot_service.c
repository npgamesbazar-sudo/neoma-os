/* Robert robot cell (ring 3): the body-side state machine for Noema's
 * robot capability. Kernel (kernel/robot_cmd.c) owns approval + audit;
 * this cell owns the protocol and the safety rules, identical to the
 * Uno firmware in robert-robot/firmware: bounded drive leases
 * (<=3000 ms), forward refused/stopped with an obstacle <18 cm,
 * ESTOP latches until RESET, malformed/out-of-range/unknown refused.
 *
 * Transport is chosen by the kernel preload at the arena base
 * ("RBT1" + mode byte):
 *   mode 0  virtual body (default): state machine runs here, every
 *           reply is labelled "(virtual body)". No hardware is
 *           claimed or touched.
 *   mode 1  serial body: validated command lines are forwarded over
 *           COM2 via RIGHT_ROBOT-gated syscalls to a real Uno running
 *           the Robert firmware, whose own safety rules then apply;
 *           replies are labelled "(serial COM2)".
 * IPC in: one protocol line per message. IPC out: one reply line. */
#include "libnoema.h"

#define MAX_SPEED 220
#define MAX_DRIVE_MS 3000
#define OBSTACLE_STOP_CM 18

/* Writable state lives in the arena: code pages are read-only
 * (user/user.ld). Preload config sits at arena+0, state at +0x100,
 * the same pattern as voice_service. */
struct robot_state {
    int serial_mode;
    int estop;
    int drive_left, drive_right;
    int drive_deadline;         /* tick, 0 = stopped */
    int servo_angle;
    int dist_cm;                /* virtual ultrasonic reading */
    int out_len;
    char out[128];
    char line[128];
    char raw[128];
    char serial_buf[128];
};
#define S ((struct robot_state*)(USER_ARENA+0x100))
#define serial_mode (S->serial_mode)
#define estop (S->estop)
#define drive_left (S->drive_left)
#define drive_right (S->drive_right)
#define drive_deadline (S->drive_deadline)
#define servo_angle (S->servo_angle)
#define dist_cm (S->dist_cm)

/* ---- tiny string helpers (no libc in cells) ---- */
static int eq(const char *a, const char *b){
    while(*a && *b){ if(*a!=*b) return 0; a++; b++; }
    return *a==*b;
}
static int parse_int(const char *s, int *out){
    int sign=1, v=0, any=0;
    if(*s=='-'){ sign=-1; s++; }
    while(*s>='0' && *s<='9'){ v=v*10+(*s-'0'); s++; any=1; }
    if(!any || *s) return 0;
    *out=sign*v;
    return 1;
}
static int split(char *line, char *tok[], int max_tok){
    int n=0; char *p=line;
    while(*p && n<max_tok){
        while(*p==' ') p++;
        if(!*p) break;
        tok[n++]=p;
        while(*p && *p!=' ') p++;
        if(*p) *p++=0;
    }
    return n;
}
/* reply builder */
static void o_reset(void){ S->out_len=0; S->out[0]=0; }
static void o_str(const char *s){
    while(*s && S->out_len<120) S->out[S->out_len++]=*s++;
    S->out[S->out_len]=0;
}
static void o_int(int v){
    char tmp[12]; int i=0;
    if(v<0){ o_str("-"); v=-v; }
    if(!v){ o_str("0"); return; }
    while(v){ tmp[i++]=(char)('0'+v%10); v/=10; }
    while(i && S->out_len<120) S->out[S->out_len++]=tmp[--i];
    S->out[S->out_len]=0;
}
static void o_label(void){ o_str(serial_mode?" (serial COM2)":" (virtual body)"); }

static void stop_motors(void){
    drive_left=drive_right=0;
    drive_deadline=0;
}

/* Validate a command line. Returns 1 if well-formed and in range.
 * Shared by both transports: in serial mode nothing unvalidated is
 * ever forwarded to the physical body. */
static int validate(char *tok[], int n){
    int a,b,c;
    if(n<1) return 0;
    if(eq(tok[0],"PING")||eq(tok[0],"STATUS")||eq(tok[0],"DIST")||
       eq(tok[0],"STOP")||eq(tok[0],"ESTOP")||eq(tok[0],"RESET")||
       eq(tok[0],"SCAN")||eq(tok[0],"HELP"))
        return n==1;
    if(eq(tok[0],"DRIVE"))
        return n==4 && parse_int(tok[1],&a) && parse_int(tok[2],&b) &&
               parse_int(tok[3],&c) && a>=-255 && a<=255 &&
               b>=-255 && b<=255 && c>=1 && c<=MAX_DRIVE_MS;
    if(eq(tok[0],"SERVO"))
        return n==2 && parse_int(tok[1],&a) && a>=0 && a<=180;
    if(eq(tok[0],"BUZZ"))
        return n==2 && parse_int(tok[1],&a) && a>=1 && a<=1000;
    if(eq(tok[0],"LED"))
        return n==2 && (eq(tok[1],"ON")||eq(tok[1],"OFF"));
    if(eq(tok[0],"SIMDIST"))
        return n==2 && parse_int(tok[1],&a) && a>=0 && a<=400;
    return 0;
}
static int known_verb(const char *v){
    return eq(v,"PING")||eq(v,"STATUS")||eq(v,"DIST")||eq(v,"STOP")||
           eq(v,"ESTOP")||eq(v,"RESET")||eq(v,"SCAN")||eq(v,"HELP")||
           eq(v,"DRIVE")||eq(v,"SERVO")||eq(v,"BUZZ")||eq(v,"LED")||
           eq(v,"SIMDIST");
}

/* ---- virtual body ---- */
static void virtual_exec(char *tok[], int n){
    o_reset();
    if(eq(tok[0],"PING")){ o_str("PONG ROBERT 1.0"); }
    else if(eq(tok[0],"STATUS")){
        o_str("STATUS estop="); o_int(estop);
        o_str(" left="); o_int(drive_left);
        o_str(" right="); o_int(drive_right);
        o_str(" servo="); o_int(servo_angle);
        o_str(" dist_cm="); o_int(dist_cm);
    }
    else if(eq(tok[0],"DIST")){ o_str("DIST cm="); o_int(dist_cm); }
    else if(eq(tok[0],"STOP")){ stop_motors(); o_str("OK STOP"); }
    else if(eq(tok[0],"ESTOP")){
        estop=1; stop_motors(); o_str("OK ESTOP latched");
    }
    else if(eq(tok[0],"RESET")){
        estop=0; stop_motors();
        o_str("OK RESET estop cleared, motors stopped");
    }
    else if(eq(tok[0],"SIMDIST")){
        int d; parse_int(tok[1],&d); dist_cm=d;
        if(drive_deadline && drive_left+drive_right>0 && d<OBSTACLE_STOP_CM)
            stop_motors();      /* obstacle appeared mid-drive */
        o_str("OK SIMDIST cm="); o_int(dist_cm);
    }
    else if(eq(tok[0],"HELP")){
        o_str("CMDS PING STATUS DIST DRIVE STOP ESTOP RESET SERVO SCAN LED BUZZ");
    }
    else if(estop && (eq(tok[0],"DRIVE")||eq(tok[0],"SERVO")||
                      eq(tok[0],"SCAN"))){
        o_str("ERR ESTOP latched, send RESET first");
    }
    else if(eq(tok[0],"DRIVE")){
        int l,r,ms; parse_int(tok[1],&l); parse_int(tok[2],&r);
        parse_int(tok[3],&ms);
        if(l+r>0 && dist_cm<OBSTACLE_STOP_CM){
            stop_motors();
            o_str("ERR OBSTACLE dist_cm="); o_int(dist_cm);
        } else {
            if(l>MAX_SPEED) l=MAX_SPEED;
            if(l<-MAX_SPEED) l=-MAX_SPEED;
            if(r>MAX_SPEED) r=MAX_SPEED;
            if(r<-MAX_SPEED) r=-MAX_SPEED;
            drive_left=l; drive_right=r;
            drive_deadline=ticks()+(ms+9)/10;   /* 100 Hz ticks */
            if(!drive_deadline) drive_deadline=1;
            o_str("OK DRIVE left="); o_int(l);
            o_str(" right="); o_int(r);
            o_str(" ms="); o_int(ms);
        }
    }
    else if(eq(tok[0],"SERVO")){
        parse_int(tok[1],&servo_angle);
        o_str("OK SERVO angle="); o_int(servo_angle);
    }
    else if(eq(tok[0],"SCAN")){
        static const int angles[5]={30,60,90,120,150};
        stop_motors();
        o_str("SCAN");
        for(int i=0;i<5;i++){
            o_str(" "); o_int(angles[i]); o_str(":"); o_int(dist_cm);
        }
        servo_angle=90;
        o_str(" OK");
    }
    else if(eq(tok[0],"LED")){ o_str("OK LED "); o_str(tok[1]); }
    else if(eq(tok[0],"BUZZ")){ o_str("OK BUZZ"); }
    else { o_str("ERR UNKNOWN "); o_str(tok[0]); }
    (void)n;
    o_label();
}

/* ---- serial body: forward the validated line, relay the reply ---- */
static void serial_exec(const char *line){
    o_reset();
    int len=u_strlen(line);
    for(int i=0;i<len && i<120;i++) S->serial_buf[i]=line[i];
    S->serial_buf[len<120?len:120]='\n';
    int rc=sys3(SYS_ROBOT_SEND,(int)S->serial_buf,(len<120?len:120)+1,0);
    if(rc==-3){ o_str("ERR DENIED robot serial right not held"); o_label(); return; }
    if(rc<0){ o_str("ERR SERIAL_SEND failed"); o_label(); return; }
    /* SCAN on the Uno sweeps five positions (~1.5 s); allow 3 s. */
    int n=sys3(SYS_ROBOT_RECV,(int)S->serial_buf,110,300);
    if(n<=0){ o_str("ERR SERIAL_TIMEOUT no reply from body"); o_label(); return; }
    S->serial_buf[n]=0;
    /* strip trailing CR/LF from the body's reply line */
    while(n>0 && (S->serial_buf[n-1]=='\n'||S->serial_buf[n-1]=='\r'))
        S->serial_buf[--n]=0;
    o_str(S->serial_buf);
    o_label();
}

__attribute__((section(".text._start")))
void _start(void){
    char *arena=(char*)USER_ARENA;
    serial_mode = (arena[0]=='R'&&arena[1]=='B'&&arena[2]=='T'&&
                   arena[3]=='1'&&arena[4]==1);
    estop=0; drive_left=drive_right=drive_deadline=0;
    servo_angle=90; dist_cm=120; S->out_len=0;
    print(serial_mode?"[robot] cell up, serial body on COM2\n"
                     :"[robot] cell up, virtual body (no hardware)\n");
    for(;;){
        int n=sys3(SYS_IPC_RECV,(int)S->line,120,10);  /* 100 ms poll */
        if(n<=0){
            /* lease expiry + mid-drive obstacle, virtual body */
            if(!serial_mode && drive_deadline &&
               (ticks()-drive_deadline)>=0)
                stop_motors();
            continue;
        }
        S->line[n]=0;
        int sender=sys0(SYS_IPC_SENDER);
        /* keep an intact copy for serial forwarding before split() */
        for(int i=0;i<=n && i<127;i++) S->raw[i]=S->line[i];
        char *tok[5];
        int ntok=split(S->line,tok,5);
        if(ntok<1 || !known_verb(tok[0])){
            o_reset(); o_str("ERR UNKNOWN ");
            o_str(ntok>=1?tok[0]:"(empty)"); o_label();
        } else if(!validate(tok,ntok)){
            o_reset(); o_str("ERR RANGE malformed or out of range: ");
            o_str(tok[0]); o_label();
        } else if(serial_mode && eq(tok[0],"SIMDIST")){
            o_reset();
            o_str("ERR VIRTUAL_ONLY SIMDIST needs the virtual body");
            o_label();
        } else if(serial_mode){
            serial_exec(S->raw);
        } else {
            virtual_exec(tok,ntok);
        }
        if(sender>=0)
            sys3(SYS_IPC_SEND,sender,(int)S->out,S->out_len);
    }
}
