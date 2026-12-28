/* Syscall dispatch: the ring-3 -> ring-0 gate (int 0x80).
 * The calling cell's principal is checked for every sensitive operation and
 * every user pointer is validated against the cell's own page tables.
 * Blocking calls (sleep/yield/exit) return through the scheduler, exactly
 * like a timer preemption - the frame layout is identical by design. */
#include "kernel.h"
#include "syscall.h"

int ipc_enqueue(int dst,int sender,const void*data,u32 len){
    if(dst<0||dst>=MAX_TASKS||len>IPC_MAX_MSG) return -2;
    struct task*d=&tasks[dst];
    u32 f=irq_save();
    if(d->state==TASK_UNUSED||d->state==TASK_DEAD){
        irq_restore(f); return -2;
    }
    if(d->ipc_count>=IPC_QUEUE_LEN){ irq_restore(f); return -6; }
    struct ipc_msg*msg=&d->ipc_queue[d->ipc_head];
    msg->sender=(i16)sender;
    msg->len=(u16)len;
    memcpy(msg->data,data,len);
    d->ipc_head=(d->ipc_head+1)%IPC_QUEUE_LEN;
    d->ipc_count++;
    irq_restore(f);
    return 0;
}

__attribute__((regparm(1)))
u32 syscall_entry(u32 esp){
    u32 *regs=(u32*)esp;
    /* pusha frame: edi esi ebp esp ebx edx ecx eax
     * (pusha pushes eax,ecx,edx,ebx,... so edx sits below ecx) */
    u32 num=regs[7];
    u32 a=regs[4], b=regs[6], c=regs[5];
    struct task *t=current_task;
    int principal=t?t->principal:PR_APP;
    i32 result=-1;

    /* per-cell syscall budget (merge tranche item 2). Exit/yield/sleep
     * are exempt so a cell can always leave or block voluntarily;
     * every other gate crossing counts. Breach kills + audits. */
    if(t&&t->syscall_budget&&num!=SYS_EXIT&&num!=SYS_YIELD&&
       num!=SYS_SLEEP&&++t->syscall_used>t->syscall_budget){
        t->exit_code=-14;             /* syscall budget exceeded */
        audit_log(principal,"syscall budget exceeded",0);
        task_set_dead(t);
        regs[7]=(u32)-14;
        return sched_switch(esp,0);
    }

    switch(num){
        case SYS_EXIT:
            if(t){ t->exit_code=(int)a; task_set_dead(t); }
            regs[7]=0;
            return sched_switch(esp,0);
        case SYS_YIELD:
            regs[7]=0;
            return sched_switch(esp,0);
        case SYS_SLEEP:
            if(t){
                t->wake_tick=ticks+(a?a:1);
                t->state=TASK_SLEEPING;
            }
            regs[7]=0;
            return sched_switch(esp,0);
        case SYS_TICKS:
            result=(i32)ticks;
            break;
        case SYS_GETPID:
            result=t?t->id:-1;
            break;
        case SYS_WRITE: {
            if(b>1024) b=1024;
            char buf[1024];
            if(copy_from_user(t,buf,a,b)!=0){ result=-1; break; }
            console_write(buf,(int)b);
            result=(i32)b;
            break;
        }
        case SYS_OBJ_READ: {
            char name[OBJ_NAME_MAX];
            if(copy_from_user_str(t,name,a,sizeof name)<0){ result=-1; break; }
            if(!cap_check_cell(t,RIGHT_READ,"read object")){ result=-3; break; }
            struct object*o=obj_find(name);
            if(!o){ result=-2; break; }
            u32 n=o->len<c?o->len:c;
            if(copy_to_user(t,b,o->content,n)!=0){ result=-1; break; }
            result=(i32)n;
            break;
        }
        case SYS_OBJ_CREATE: {
            char name[OBJ_NAME_MAX];
            char content[512];
            if(copy_from_user_str(t,name,a,sizeof name)<0 ||
               copy_from_user_str(t,content,b,sizeof content)<0){
                result=-1; break;
            }
            if(!cap_check_cell(t,RIGHT_WRITE,"create object")){
                result=-3; break;
            }
            result=obj_create(principal,name,"app object",content);
            break;
        }
        case SYS_NET_PING:
            if(!cap_check_cell(t,RIGHT_NET,"network ping")){
                result=-3; break;
            }
            result=net_ping_as(principal);
            break;
        case SYS_INPUT_READ: {
            /* line-buffered, kernel-echoed input; app never touches devices */
            if(!cap_check_cell(t,RIGHT_INPUT,"read keyboard input")){
                result=-3; break;
            }
            u32 max=b>256?256:b;
            if(max==0||!user_range_ok(t,a,max,1)){ result=-1; break; }
            char line[256];
            u32 len=0;
            u32 deadline=ticks+c;
            input_set_owner(t?t->id:-1);
            for(;;){
                u32 remain=c?(deadline>ticks?deadline-ticks:0):0;
                if(c&&remain==0) break;
                int ch=input_getchar_timeout(remain);
                if(ch<0) break;                    /* timeout */
                if(ch=='\n'){ console_putc('\n'); break; }
                if(ch==3){ len=0; console_puts("^C\n"); break; }
                if(ch=='\b'||ch==0x7F){
                    if(len>0){ len--; console_backspace(); }
                    continue;
                }
                if(ch>=32&&ch<127&&len<max-1){
                    line[len++]=(char)ch;
                    console_putc((char)ch);
                }
            }
            input_clear_owner(t?t->id:-1);
            if(len&&copy_to_user(t,a,line,len)!=0){ result=-1; break; }
            result=(i32)len;
            break;
        }
        case SYS_IPC_SEND: {
            if(!cap_check_cell(t,RIGHT_IPC,"ipc send")){ result=-3; break; }
            /* app IPC cap 128; kernel-spawned service cells (net,
             * ai/llm/embed) return socket data / embedding vectors
             * in larger internal messages. Apps stay capped. */
            if(c>128&&principal!=PR_NET&&principal!=PR_AI&&principal!=PR_RENDERER&&principal!=PR_AGENT){
                result=-7; break;
            }
            if(c>IPC_MAX_MSG){ result=-7; break; }
            if(a>=(u32)MAX_TASKS){ result=-2; break; }
            struct task*dst=&tasks[a];
            if(dst->state==TASK_UNUSED||dst->state==TASK_DEAD){
                result=-2; break;
            }
            u8 data[IPC_MAX_MSG];
            if(c&&copy_from_user(t,data,b,c)!=0){ result=-1; break; }
            u32 f=irq_save();
            if(dst->state==TASK_UNUSED||dst->state==TASK_DEAD){
                irq_restore(f); result=-2; break;
            }
            if(dst->ipc_count>=IPC_QUEUE_LEN){
                irq_restore(f); result=-6; break;
            }
            struct ipc_msg*msg=&dst->ipc_queue[dst->ipc_head];
            msg->sender=(i16)(t?t->id:-1);
            msg->len=(u16)c;
            memcpy(msg->data,data,c);
            dst->ipc_head=(dst->ipc_head+1)%IPC_QUEUE_LEN;
            dst->ipc_count++;
            irq_restore(f);
            result=0;
            break;
        }
        case SYS_IPC_RECV: {
            if(!cap_check_cell(t,RIGHT_IPC,"ipc receive")){ result=-3; break; }
            if(!t||b==0||!user_range_ok(t,a,b,1)){ result=-1; break; }
            u32 deadline=ticks+c;
            for(;;){
                u32 f=irq_save();
                if(t->ipc_count>0){
                    struct ipc_msg*msg=&t->ipc_queue[t->ipc_tail];
                    u32 n=msg->len<b?msg->len:b;
                    u8 data[IPC_MAX_MSG];
                    memcpy(data,msg->data,n);
                    t->ipc_last_sender=msg->sender;
                    t->ipc_tail=(t->ipc_tail+1)%IPC_QUEUE_LEN;
                    t->ipc_count--;
                    irq_restore(f);
                    if(n&&copy_to_user(t,a,data,n)!=0){ result=-1; break; }
                    result=(i32)n;
                    break;
                }
                irq_restore(f);
                if(c==0||(i32)(ticks-deadline)>=0){ result=0; break; }
                sleep_ticks(1);
            }
            break;
        }
        case SYS_IPC_SENDER:
            result=t?t->ipc_last_sender:-1;
            break;
        case SYS_IPC_FIND: {
            if(!cap_check_cell(t,RIGHT_IPC,"ipc find peer")){ result=-3; break; }
            char name[32];
            if(b>=sizeof name||copy_from_user(t,name,a,b)!=0){
                result=-1; break;
            }
            name[b]=0;
            result=-2;
            for(int i=0;i<MAX_TASKS;i++){
                struct task*peer=&tasks[i];
                if(peer->state==TASK_UNUSED||peer->state==TASK_DEAD) continue;
                if(strcmp(peer->name,name)==0){ result=i; break; }
                if(strncmp(peer->name,"wasm-",5)==0&&
                   strcmp(peer->name+5,name)==0){ result=i; break; }
            }
            break;
        }
        case SYS_AI_ASK: {
            if(b>256){ result=-7; break; }
            char prompt[260];
            if(copy_from_user(t,prompt,a,b)!=0){ result=-1; break; }
            prompt[b]=0;
            if(!cap_check_cell(t,RIGHT_AI,"ai ask")){ result=-3; break; }
            result=ai_kernel_ask(principal,t?t->id:-1,prompt,b,c,70,0);
            break;
        }
        case SYS_AI_RECV: {
            if(!cap_check_cell(t,RIGHT_AI,"ai receive")){ result=-3; break; }
            if(!t||b==0||!user_range_ok(t,a,b,1)){ result=-1; break; }
            char chunk[128];
            int done=0;
            int n=ai_recv_chunk(t->id,chunk,sizeof chunk,c,&done);
            if(n>0){
                u32 out=(u32)n<b?(u32)n:b;
                if(copy_to_user(t,a,chunk,out)!=0){ result=-1; break; }
                result=(i32)out;
            } else result=n;    /* 0 timeout, -1 done, -2 service gone */
            break;
        }
        case SYS_GUI_CREATE: {
            if(!cap_check_cell(t,RIGHT_GUI,"create window")){
                result=-3; break;
            }
            char title[40];
            if(b>=sizeof title||copy_from_user(t,title,a,b)!=0){
                result=-1; break;
            }
            title[b]=0;
            result=gui_sys_create(t?t->id:-1,title,
                                  (int)(c>>16),(int)(c&0xFFFF));
            break;
        }
        case SYS_GUI_DRAW: {
            if(!cap_check_cell(t,RIGHT_GUI,"draw window")){
                result=-3; break;
            }
            struct gui_draw_args args;
            if(copy_from_user(t,&args,a,sizeof args)!=0){
                result=-1; break;
            }
            args.text[sizeof args.text-1]=0;
            result=gui_sys_draw(t?t->id:-1,args.win,args.op,args.x,args.y,
                                args.w,args.h,args.color,args.text,
                                (int)strlen(args.text));
            break;
        }
        case SYS_GUI_IMAGE: {
            if(!cap_check_cell(t,RIGHT_GUI,"draw image")){
                result=-3; break;
            }
            struct gui_image_args args;
            if(copy_from_user(t,&args,a,sizeof args)!=0){
                result=-1; break;
            }
            if(args.w<1||args.w>64||args.h<1||args.h>64||
               args.len<args.w*args.h||args.len>4096){
                result=-7; break;
            }
            u8 pixels[4096];
            if(copy_from_user(t,pixels,args.pixels,args.w*args.h)!=0){
                result=-1; break;
            }
            result=gui_sys_image(t?t->id:-1,args.win,args.x,args.y,
                                 args.w,args.h,pixels,args.len);
            break;
        }
        case SYS_GUI_POLL: {
            if(!cap_check_cell(t,RIGHT_GUI,"poll window events")){
                result=-3; break;
            }
            if(!user_range_ok(t,c,16,1)){ result=-1; break; }
            int out4[4]={0,0,0,0};
            result=gui_sys_poll(t?t->id:-1,(int)a,(int)b,out4);
            if(result>0&&copy_to_user(t,c,out4,16)!=0) result=-1;
            break;
        }
        case SYS_GUI_CLOSE: {
            if(!cap_check_cell(t,RIGHT_GUI,"close window")){
                result=-3; break;
            }
            result=gui_sys_close(t?t->id:-1,(int)a);
            break;
        }
        case SYS_SOCK_CREATE:
            if(!cap_check_cell(t,RIGHT_NET,"socket create")){
                result=-3; break;
            }
            result=net_sock_create(t?t->id:-1,(int)a);
            break;
        case SYS_SOCK_CONNECT:
            if(!cap_check_cell(t,RIGHT_NET,"socket connect")){
                result=-3; break;
            }
            result=net_sock_connect(t?t->id:-1,(int)a,b,(u16)c);
            break;
        case SYS_SOCK_SEND: {
            if(!cap_check_cell(t,RIGHT_NET,"socket send")){
                result=-3; break;
            }
            if(c>1024){ result=-7; break; }
            u8 data[1024];
            if(c&&copy_from_user(t,data,b,c)!=0){ result=-1; break; }
            result=net_sock_send(t?t->id:-1,(int)a,data,(int)c);
            break;
        }
        case SYS_SOCK_RECV: {
            if(!cap_check_cell(t,RIGHT_NET,"socket receive")){
                result=-3; break;
            }
            u32 max=c&0xFFFF;
            u32 timeout=c>>16;
            if(max==0||max>1024||!user_range_ok(t,b,max,1)){
                result=-1; break;
            }
            u8 data[1024];
            int n=net_sock_recv(t?t->id:-1,(int)a,data,(int)max,
                                (int)timeout);
            if(n>0&&copy_to_user(t,b,data,(u32)n)!=0) result=-1;
            else result=n;
            break;
        }
        case SYS_SOCK_CLOSE:
            if(!cap_check_cell(t,RIGHT_NET,"socket close")){
                result=-3; break;
            }
            result=net_sock_close(t?t->id:-1,(int)a);
            break;
        case SYS_SOCK_BIND:
            if(!cap_check_cell(t,RIGHT_NET,"socket bind")){
                result=-3; break;
            }
            result=net_sock_bind(t?t->id:-1,(int)a,(u16)b);
            break;
        case SYS_SOCK_LISTEN:
            if(!cap_check_cell(t,RIGHT_NET,"socket listen")){
                result=-3; break;
            }
            result=net_sock_listen(t?t->id:-1,(int)a);
            break;
        case SYS_SOCK_ACCEPT:
            if(!cap_check_cell(t,RIGHT_NET,"socket accept")){
                result=-3; break;
            }
            result=net_sock_accept(t?t->id:-1,(int)a,(int)b);
            break;
        case SYS_SOCK_SENDTO: {
            if(!cap_check_cell(t,RIGHT_NET,"socket sendto")){
                result=-3; break;
            }
            struct sock_io_args args;
            if(copy_from_user(t,&args,a,sizeof args)!=0){
                result=-1; break;
            }
            if(args.len>1024){ result=-7; break; }
            u8 data[1024];
            if(args.len&&copy_from_user(t,data,args.buf,args.len)!=0){
                result=-1; break;
            }
            result=net_sock_sendto(t?t->id:-1,args.handle,args.ip,
                                   args.port,data,args.len);
            break;
        }
        case SYS_SOCK_RECVFROM: {
            if(!cap_check_cell(t,RIGHT_NET,"socket recvfrom")){
                result=-3; break;
            }
            struct sock_io_args args;
            if(copy_from_user(t,&args,a,sizeof args)!=0){
                result=-1; break;
            }
            if(args.len==0||args.len>1024||
               !user_range_ok(t,args.buf,args.len,1)){
                result=-1; break;
            }
            u8 data[1024];
            u32 from_ip=0; u16 from_port=0;
            int n=net_sock_recvfrom(t?t->id:-1,args.handle,data,
                                    args.len,args.timeout_ticks,
                                    &from_ip,&from_port);
            if(n>0){
                if(copy_to_user(t,args.buf,data,(u32)n)!=0){
                    result=-1; break;
                }
                args.ip=from_ip;
                args.port=from_port;
                copy_to_user(t,a,&args,sizeof args);
            }
            result=n;
            break;
        }
        case SYS_DNS_RESOLVE: {
            if(!cap_check_cell(t,RIGHT_NET,"dns resolve")){
                result=-3; break;
            }
            char name[128];
            if(b>=sizeof name||copy_from_user(t,name,a,b)!=0){
                result=-1; break;
            }
            name[b]=0;
            u32 ip=0;
            int rc=net_dns_resolve(name,0,0,&ip);
            result=rc==0?(i32)ip:rc;
            break;
        }
        case SYS_HTTPS_GET: {
            if(!cap_check_cell(t,RIGHT_NET,"https fetch")){
                result=-3; break;
            }
            struct https_args args;
            if(copy_from_user(t,&args,a,sizeof args)!=0){
                result=-1; break;
            }
            if(args.url_len<8||args.url_len>255||args.buf_max>8192){
                result=-7; break;
            }
            char url[256];
            if(copy_from_user(t,url,args.url,args.url_len)!=0){
                result=-1; break;
            }
            url[args.url_len]=0;
            static u8 response[8192];
            char err[96]={0},fingerprint[65]={0};
            int total=web_fetch(t?t->id:0,url,response,sizeof response,
                                err,sizeof err,fingerprint);
            if(total<0){ result=total; break; }
            int n=total>(int)args.buf_max?(int)args.buf_max:total;
            if(copy_to_user(t,args.buf,response,(u32)n)!=0){
                result=-1; break;
            }
            audit_log(principal,"https fetch",1);
            result=n;
            break;
        }
        case SYS_NET_FRAME_SEND: {
            if(principal!=PR_NET||
               (t&&t->rights_ceiling&&!(t->rights_ceiling&RIGHT_NET))){
                audit_log(principal,"raw frame send",0);
                result=-3; break;
            }
            if(b<14||b>1518){ result=-7; break; }
            u8 frame[1518];
            if(copy_from_user(t,frame,a,b)!=0){ result=-1; break; }
            result=virtio_present()?virtio_frame_send(frame,(int)b)
                                   :e1000_frame_send(frame,(int)b);
            break;
        }
        case SYS_NET_FRAME_RECV: {
            if(principal!=PR_NET||
               (t&&t->rights_ceiling&&!(t->rights_ceiling&RIGHT_NET))){
                audit_log(principal,"raw frame receive",0);
                result=-3; break;
            }
            if(b==0||b>2048||!user_range_ok(t,a,b,1)){
                result=-1; break;
            }
            u8 frame[2048];
            int n=virtio_present()?virtio_frame_recv(frame,(int)b)
                                  :e1000_frame_recv(frame,(int)b);
            if(n>0&&copy_to_user(t,a,frame,(u32)n)!=0) result=-1;
            else result=n;
            break;
        }
        case SYS_NET_LINK: {
            if(principal!=PR_NET){
                audit_log(principal,"net link info",0);
                result=-3; break;
            }
            struct net_link_info info;
            virtio_link_info(&info);
            result=copy_to_user(t,a,&info,sizeof info)==0?0:-1;
            break;
        }
        case SYS_ROBOT_SEND: {
            /* Robot body link: only the robot principal, and only
             * while it holds RIGHT_ROBOT (revocable/expirable via
             * the normal capability path). Allowed use is audited
             * per command in robot_cmd.c, not per syscall, so the
             * 128-entry audit ring is not flooded by line traffic;
             * denials are audited here. */
            if(principal!=PR_ROBOT ||
               !(cap_rights_of(principal)&RIGHT_ROBOT)){
                audit_log(principal,"robot serial send",0);
                result=-3; break;
            }
            if(b==0||b>128){ result=-7; break; }
            u8 line[128];
            if(copy_from_user(t,line,a,b)!=0){ result=-1; break; }
            result=robot_serial_send(line,b);
            break;
        }
        case SYS_ROBOT_RECV: {
            if(principal!=PR_ROBOT ||
               !(cap_rights_of(principal)&RIGHT_ROBOT)){
                audit_log(principal,"robot serial receive",0);
                result=-3; break;
            }
            if(b==0||b>128||!user_range_ok(t,a,b,1)){
                result=-1; break;
            }
            char line[128];
            u32 len=0;
            u32 deadline=ticks+c;
            for(;;){
                int ch=robot_serial_poll();
                if(ch>=0){
                    if(len<b) line[len++]=(char)ch;
                    if(ch=='\n') break;
                    continue;
                }
                if((i32)(ticks-deadline)>=0) break;
                sleep_ticks(1);
            }
            if(len&&copy_to_user(t,a,line,len)!=0) result=-1;
            else result=(i32)len;
            break;
        }
        default:
            result=-1;
            break;
    }
    regs[7]=(u32)result;
    return esp;
}
