/* Kernel network manager: service lifecycle + socket table + shell tools.
 *
 * The protocol stack lives in the ring-3 net service cell. This manager
 * is the only kernel path to it: capability checks happen here (and in
 * the syscall gate), socket ownership is tracked per cell, per-owner
 * limits are enforced, dead owners' sockets are reaped, and the monitor
 * restarts the service if it dies. Raw frames never reach applications. */
#include "kernel.h"
#include "syscall.h"

extern u8 user_net_service_start[], user_net_service_end[];

static int service_pid=-1;
static int service_desired=1;
static int service_ready;
static int restart_count;
static int consecutive_failures;
static int death_counted;
static u32 last_restart_tick;
static u32 next_req_id=1;
static volatile int txn_owner=-1;
static struct net_status status_cache;
static int status_cache_valid;
static u32 status_cache_tick;

#define MAX_KSOCKS 16
struct ksock { int used, owner, service_sock, proto; };
static struct ksock ksocks[MAX_KSOCKS];

static int service_alive(void){
    return service_pid>=0&&service_pid<MAX_TASKS&&
           tasks[service_pid].state!=TASK_DEAD&&
           tasks[service_pid].state!=TASK_UNUSED&&
           strcmp(tasks[service_pid].name,"net-service")==0;
}
int net_service_pid(void){ return service_alive()?service_pid:-1; }

static int spawn_service(void){
    struct cell_spawn opts; memset(&opts,0,sizeof opts);
    opts.rights_ceiling=RIGHT_NET|RIGHT_IPC;
    return task_create_user2("net-service",user_net_service_start,
                             (u32)(user_net_service_end-
                                   user_net_service_start),PR_NET,&opts);
}
void net_autoload(void){
    service_desired=1;
    last_restart_tick=ticks;
    service_pid=spawn_service();
    service_ready=0;
    death_counted=0;
}
void net_service_tick(void){
    net_cleanup_dead_sockets();
    if(!service_desired) return;
    if(service_alive()) return;
    if(service_pid>=0&&!service_ready&&!death_counted){
        consecutive_failures++;
        death_counted=1;
    }
    if(consecutive_failures>=5){
        kprintf("[net] service failed repeatedly; giving up "
                "('net start' to retry)\n");
        service_desired=0;
        return;
    }
    if(ticks-last_restart_tick<200) return;
    last_restart_tick=ticks;
    restart_count++;
    service_pid=spawn_service();
    service_ready=0;
    death_counted=0;
    status_cache_valid=0;
    for(int i=0;i<MAX_KSOCKS;i++) ksocks[i].used=0;
    kprintf("[net] service cell died; monitor restarted it as cell %d\n",
            service_pid);
}

/* ---- IPC transaction with the service (serialized) ---- */
static void txn_lock(void){
    int me=current_task?current_task->id:0;
    for(;;){
        u32 f=irq_save();
        if(txn_owner==-1||txn_owner==me||
           (txn_owner>=0&&txn_owner<MAX_TASKS&&
            (tasks[txn_owner].state==TASK_DEAD||
             tasks[txn_owner].state==TASK_UNUSED))){
            txn_owner=me;
            irq_restore(f);
            return;
        }
        irq_restore(f);
        yield();
    }
}
static void txn_unlock(void){
    int me=current_task?current_task->id:0;
    if(txn_owner==me) txn_owner=-1;
}
static int queue_take_response(int my_pid,u32 req_id,struct net_msg*out){
    struct task*t=&tasks[my_pid];
    u32 f=irq_save();
    for(int i=0;i<t->ipc_count;i++){
        int idx=(t->ipc_tail+i)%IPC_QUEUE_LEN;
        struct ipc_msg*m=&t->ipc_queue[idx];
        if(m->sender!=service_pid) continue;
        if(m->len<sizeof(struct net_msg)-sizeof(((struct net_msg*)0)->data))
            continue;
        struct net_msg*resp=(struct net_msg*)m->data;
        if(resp->req_id!=req_id) continue;
        memcpy(out,m->data,m->len);
        /* remove preserving order */
        for(int j=i;j<t->ipc_count-1;j++){
            int dst=(t->ipc_tail+j)%IPC_QUEUE_LEN;
            int src=(t->ipc_tail+j+1)%IPC_QUEUE_LEN;
            t->ipc_queue[dst]=t->ipc_queue[src];
        }
        t->ipc_head=(t->ipc_tail+t->ipc_count-1)%IPC_QUEUE_LEN;
        t->ipc_count--;
        irq_restore(f);
        return 1;
    }
    irq_restore(f);
    return 0;
}
static int net_request(struct net_msg*req,struct net_msg*resp,
                       int timeout_ticks){
    if(!service_alive()) return -2;
    int my_pid=current_task?current_task->id:0;
    txn_lock();
    req->req_id=next_req_id++;
    if(next_req_id==0) next_req_id=1;
    int send_len=(int)(sizeof *req-sizeof req->data+req->len);
    int rc=ipc_enqueue(service_pid,my_pid,req,(u32)send_len);
    if(rc!=0){ txn_unlock(); return rc; }
    u32 deadline=ticks+(u32)timeout_ticks;
    for(;;){
        if(queue_take_response(my_pid,req->req_id,resp)){
            service_ready=1;
            consecutive_failures=0;
            txn_unlock();
            return 0;
        }
        if(!service_alive()){ txn_unlock(); return -2; }
        if((i32)(ticks-deadline)>=0){ txn_unlock(); return -2; }
        sleep_ticks(1);
    }
}
static int simple_request(int op,int sock,u32 addr,u16 port,u16 aux,
                          const void*data,int len,struct net_msg*resp,
                          int timeout){
    struct net_msg req;
    memset(&req,0,sizeof req);
    req.op=(unsigned char)op;
    req.sock=(signed char)sock;
    req.addr=addr;
    req.port=port;
    req.aux=aux;
    if(data&&len>0){
        if(len>1024) len=1024;
        memcpy(req.data,data,(u32)len);
        req.len=(u16)len;
    }
    if(net_request(&req,resp,timeout)!=0) return -2;
    return resp->status;
}

int net_status_cached(void*out){
    if(status_cache_valid&&ticks-status_cache_tick<200){
        memcpy(out,&status_cache,sizeof status_cache);
        return 0;
    }
    struct net_msg resp;
    if(simple_request(NET_OP_STATUS,-1,0,0,0,NULL,0,&resp,200)!=0)
        return -2;
    memcpy(&status_cache,resp.data,sizeof status_cache);
    status_cache_valid=1;
    status_cache_tick=ticks;
    memcpy(out,&status_cache,sizeof status_cache);
    return 0;
}

/* ---- socket table ---- */
static struct ksock*ksock_get(int owner,int handle){
    if(handle<0||handle>=MAX_KSOCKS) return NULL;
    struct ksock*k=&ksocks[handle];
    if(!k->used||k->owner!=owner) return NULL;
    return k;
}
int net_sock_create(int owner,int proto){
    if(proto!=1&&proto!=2) return -1;
    int owned=0;
    for(int i=0;i<MAX_KSOCKS;i++)
        if(ksocks[i].used&&ksocks[i].owner==owner) owned++;
    if(owned>=4) return -6;
    struct net_msg resp;
    int rc=simple_request(NET_OP_SOCK_CREATE,-1,(u32)owner,0,(u16)proto,
                          NULL,0,&resp,200);
    if(rc!=0) return rc;
    for(int i=0;i<MAX_KSOCKS;i++){
        if(ksocks[i].used) continue;
        ksocks[i].used=1;
        ksocks[i].owner=owner;
        ksocks[i].service_sock=resp.sock;
        ksocks[i].proto=proto;
        audit_log(owner== (current_task?current_task->id:-1)?
                  current_task->principal:PR_APP,"socket create",1);
        return i;
    }
    return -6;
}
int net_sock_connect(int owner,int handle,u32 ip,u16 port){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    struct net_msg resp;
    int rc=simple_request(NET_OP_SOCK_CONNECT,k->service_sock,ip,port,0,
                          NULL,0,&resp,800);
    if(rc==0)
        audit_log(current_task?current_task->principal:PR_APP,
                  "tcp connect",1);
    return rc;
}
int net_sock_send(int owner,int handle,const u8*data,int len){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    if(len>1024) len=1024;
    struct net_msg resp;
    return simple_request(NET_OP_SOCK_SEND,k->service_sock,0,0,0,
                          data,len,&resp,200);
}
int net_sock_recv(int owner,int handle,u8*buf,int max,int timeout_ticks){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    if(max>1024) max=1024;
    u32 deadline=ticks+(u32)timeout_ticks;
    for(;;){
        struct net_msg resp;
        int rc=simple_request(NET_OP_SOCK_RECV,k->service_sock,0,0,
                              (u16)max,NULL,0,&resp,200);
        if(rc>0){
            int n=rc>max?max:rc;
            memcpy(buf,resp.data,(u32)n);
            return n;
        }
        if(rc<0) return rc;
        if(timeout_ticks==0||(i32)(ticks-deadline)>=0) return 0;
        sleep_ticks(2);
    }
}
int net_sock_close(int owner,int handle){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    struct net_msg resp;
    int rc=simple_request(NET_OP_SOCK_CLOSE,k->service_sock,0,0,0,
                          NULL,0,&resp,200);
    k->used=0;
    return rc;
}
int net_sock_bind(int owner,int handle,u16 port){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    struct net_msg resp;
    return simple_request(NET_OP_SOCK_BIND,k->service_sock,0,port,0,
                          NULL,0,&resp,200);
}
int net_sock_listen(int owner,int handle){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    struct net_msg resp;
    return simple_request(NET_OP_SOCK_LISTEN,k->service_sock,0,0,0,
                          NULL,0,&resp,200);
}
int net_sock_accept(int owner,int handle,int timeout_ticks){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    struct net_msg resp;
    int rc=simple_request(NET_OP_SOCK_ACCEPT,k->service_sock,0,0,
                          (u16)(timeout_ticks>60000?60000:timeout_ticks),
                          NULL,0,&resp,timeout_ticks+200);
    if(rc!=0) return rc;
    for(int i=0;i<MAX_KSOCKS;i++){
        if(ksocks[i].used) continue;
        ksocks[i].used=1;
        ksocks[i].owner=owner;
        ksocks[i].service_sock=resp.sock;
        ksocks[i].proto=1;
        return i;
    }
    return -6;
}
int net_sock_sendto(int owner,int handle,u32 ip,u16 port,
                    const u8*data,int len){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    if(len>1024) len=1024;
    struct net_msg resp;
    return simple_request(NET_OP_SOCK_SENDTO,k->service_sock,ip,port,0,
                          data,len,&resp,200);
}
int net_sock_recvfrom(int owner,int handle,u8*buf,int max,
                      int timeout_ticks,u32*from_ip,u16*from_port){
    struct ksock*k=ksock_get(owner,handle);
    if(!k) return -2;
    if(max>1024) max=1024;
    u32 deadline=ticks+(u32)timeout_ticks;
    for(;;){
        struct net_msg resp;
        int rc=simple_request(NET_OP_SOCK_RECVFROM,k->service_sock,0,0,
                              (u16)max,NULL,0,&resp,200);
        if(rc>0){
            int n=rc>max?max:rc;
            memcpy(buf,resp.data,(u32)n);
            if(from_ip) *from_ip=resp.addr;
            if(from_port) *from_port=resp.port;
            return n;
        }
        if(rc<0) return rc;
        if(timeout_ticks==0||(i32)(ticks-deadline)>=0) return 0;
        sleep_ticks(2);
    }
}
void net_cleanup_dead_sockets(void){
    for(int i=0;i<MAX_KSOCKS;i++){
        if(!ksocks[i].used) continue;
        int owner=ksocks[i].owner;
        if(owner<0||owner>=MAX_TASKS||
           tasks[owner].state==TASK_DEAD||
           tasks[owner].state==TASK_UNUSED){
            if(service_alive()){
                struct net_msg req;
                memset(&req,0,sizeof req);
                req.op=NET_OP_SOCK_CLOSE;
                req.sock=(signed char)ksocks[i].service_sock;
                req.req_id=next_req_id++;
                ipc_enqueue(service_pid,0,&req,
                            sizeof req-sizeof req.data);
            }
            ksocks[i].used=0;
        }
    }
}
int net_dns_resolve(const char*name,u32 server_ip,u16 server_port,
                    u32*out_ip){
    struct net_msg resp;
    int rc=simple_request(NET_OP_DNS,-1,server_ip,server_port,0,
                          name,(int)strlen(name),&resp,600);
    if(rc!=0) return rc;
    *out_ip=resp.addr;
    return 0;
}
static int net_ping_host(u32 ip){
    struct net_msg resp;
    return simple_request(NET_OP_PING_HOST,-1,ip,0,0,NULL,0,&resp,600);
}

/* ---- helpers ---- */
static void print_ip(u32 ip){
    kprintf("%u.%u.%u.%u",ip>>24,(ip>>16)&255,(ip>>8)&255,ip&255);
}
static int parse_ip(const char*s,u32*out){
    u32 parts[4]={0,0,0,0};
    int part=0,digits=0;
    for(const char*p=s;;p++){
        if(*p>='0'&&*p<='9'){
            parts[part]=parts[part]*10+(u32)(*p-'0');
            if(parts[part]>255) return -1;
            digits++;
        } else if(*p=='.'&&digits&&part<3){
            part++; digits=0;
        } else if(*p==0&&digits&&part==3){
            *out=(parts[0]<<24)|(parts[1]<<16)|(parts[2]<<8)|parts[3];
            return 0;
        } else return -1;
    }
}
static int resolve_host(const char*host,u32*out){
    if(parse_ip(host,out)==0) return 0;
    return net_dns_resolve(host,0,0,out);
}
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

int net_ping_as(int principal){
    if(!cap_check(principal,RIGHT_NET,"network ping")){
        kprintf("denied: %s does not hold the NET capability\n",
                principal_name(principal));
        return -3;
    }
    struct net_status st;
    if(net_status_cached(&st)!=0||!st.gateway){
        kprintf("network service not ready\n");
        return -1;
    }
    kprintf("ARP + ICMP echo to gateway ");
    print_ip(st.gateway);
    kprintf(" via %s... ",virtio_present()?"virtio-net":"e1000");
    u32 start=ticks;
    int rc=net_ping_host(st.gateway);
    if(rc!=0){
        kprintf("no reply (rc=%d)\n",rc);
        return -1;
    }
    u32 rtt=(ticks-start)*10;
    if(rtt) kprintf("reply in ~%u ms. Network path works.\n",rtt);
    else kprintf("reply in <10 ms. Network path works.\n");
    audit_log(principal,"network ping",1);
    return 0;
}

static void print_status(void){
    struct net_link_info info;
    virtio_link_info(&info);
    struct net_status st;
    int have_status=net_status_cached(&st)==0;
    console_set_color(COL_VIOLET);
    kprintf("Noema network service\n");
    console_set_color(COL_FG);
    kprintf("  service      cell %d (%s), restarts %d, stack in ring 3\n",
            net_service_pid(),service_alive()?"running":"down",
            restart_count);
    kprintf("  interface    %s %s",info.virtio?"virtio0 (virtio-net)":
            info.present?"e1000":"none",
            info.link_up?"link up":"link down");
    if(info.virtio)
        kprintf(", queue %u, irq %u (%u interrupts)",
                info.queue_size,info.irq,info.irq_count);
    kprintf("\n  mac          %02x:%02x:%02x:%02x:%02x:%02x\n",
            info.mac[0],info.mac[1],info.mac[2],
            info.mac[3],info.mac[4],info.mac[5]);
    if(have_status){
        kprintf("  ipv4         ");
        print_ip(st.ip);
        kprintf(" mask ");
        print_ip(st.mask);
        kprintf("\n  gateway      ");
        print_ip(st.gateway);
        kprintf("\n  dns          ");
        print_ip(st.dns);
        kprintf("\n  dhcp         %s",
                st.dhcp_state==2?"bound":st.dhcp_state==3?"static fallback":
                st.dhcp_state==1?"discovering":"init");
        if(st.dhcp_state==2) kprintf(" (lease %u s)",st.lease_secs);
        kprintf("\n  frames       tx %u (%u B) rx %u (%u B) dropped %u\n",
                st.tx_frames,st.tx_bytes,st.rx_frames,st.rx_bytes,
                st.dropped);
        kprintf("  sockets      %u open, %u tcp established, %u arp entries\n",
                st.sockets_open,st.tcp_conns,st.arp_entries);
    } else {
        kprintf("  status       service not answering yet\n");
    }
    kprintf("  permissions  sockets need NET capability "
            "('grant app network 60')\n");
}

static int diag_check_net(const char*name,int pass){
    console_set_color(pass?COL_GREEN:COL_RED);
    kprintf("  [%s] ",pass?"PASS":"FAIL");
    console_set_color(COL_FG);
    kprintf("%s\n",name);
    return pass?0:1;
}
static void net_diag(void){
    console_set_color(COL_VIOLET);
    kprintf("network diagnostics\n");
    console_set_color(COL_FG);
    int fails=0;
    struct net_link_info info;
    virtio_link_info(&info);
    fails+=diag_check_net("virtio-net device detected",info.virtio);
    fails+=diag_check_net("MAC address discovered",
                          info.mac[0]||info.mac[1]||info.mac[2]||
                          info.mac[3]||info.mac[4]||info.mac[5]);
    fails+=diag_check_net("network service cell running",service_alive());
    struct net_status st;
    int have=net_status_cached(&st)==0;
    fails+=diag_check_net("DHCP lease / IPv4 configured",
                          have&&st.ip!=0&&st.dhcp_state>=2);
    int ping_ok=have&&st.gateway&&net_ping_host(st.gateway)==0;
    fails+=diag_check_net("ARP + ICMP ping gateway",ping_ok);
    status_cache_valid=0;
    have=net_status_cached(&st)==0;
    fails+=diag_check_net("packet TX/RX counters advancing",
                          have&&st.tx_frames>0&&st.rx_frames>0);
    fails+=diag_check_net("ARP cache populated",
                          have&&st.arp_entries>0);
    u32 dns_ip=0;
    int dns_ok=net_dns_resolve("example.com",0,0,&dns_ip)==0&&dns_ip!=0;
    if(dns_ok){
        kprintf("       example.com -> ");
        print_ip(dns_ip);
        kprintf("\n");
    }
    fails+=diag_check_net("DNS resolution (example.com)",dns_ok);
    /* UDP + TCP loopback through the service stack */
    int me=current_task?current_task->id:0;
    int udp_ok=0;
    int us=net_sock_create(me,2);
    if(us>=0&&net_sock_bind(me,us,18100)==0&&have){
        if(net_sock_sendto(me,us,st.ip,18100,
                           (const u8*)"udp-diag",8)==8){
            u8 buf[64];
            int n=net_sock_recvfrom(me,us,buf,sizeof buf,200,NULL,NULL);
            udp_ok=n==8&&memcmp(buf,"udp-diag",8)==0;
        }
        net_sock_close(me,us);
    }
    fails+=diag_check_net("UDP datagram loopback",udp_ok);
    int tcp_ok=0;
    int listener=net_sock_create(me,1);
    int client=-1,accepted=-1;
    if(listener>=0&&net_sock_bind(me,listener,18099)==0&&
       net_sock_listen(me,listener)==0){
        client=net_sock_create(me,1);
        if(client>=0&&have&&net_sock_connect(me,client,st.ip,18099)==0){
            accepted=net_sock_accept(me,listener,300);
            if(accepted>=0){
                net_sock_send(me,client,(const u8*)"tcp-diag",8);
                u8 buf[64];
                int n=net_sock_recv(me,accepted,buf,sizeof buf,300);
                if(n==8&&memcmp(buf,"tcp-diag",8)==0){
                    net_sock_send(me,accepted,(const u8*)"pong",4);
                    n=net_sock_recv(me,client,buf,sizeof buf,300);
                    tcp_ok=n==4&&memcmp(buf,"pong",4)==0;
                }
            }
        }
    }
    if(accepted>=0) net_sock_close(me,accepted);
    if(client>=0) net_sock_close(me,client);
    if(listener>=0) net_sock_close(me,listener);
    fails+=diag_check_net("TCP listen/connect/accept/data loopback",tcp_ok);
    if(fails==0)
        kprintf("network diagnostics: all checks passed (0 failures)\n");
    else
        kprintf("network diagnostics: %d check(s) failed\n",fails);
}

/* ---------------- HTTPS / web fetch (TLS 1.3 in kernel/tls.c) -------- */
#include "tls.h"
struct tls_sock_ctx { int owner,handle; };
static int tls_sock_send(void*ctx,const tls_u8*data,int len){
    struct tls_sock_ctx*c=ctx;
    if(len>1024) len=1024;
    int rc=net_sock_send(c->owner,c->handle,data,len);
    return rc>=0?len:-1;
}
static int tls_sock_recv(void*ctx,tls_u8*buf,int max,int timeout_ticks){
    struct tls_sock_ctx*c=ctx;
    int n=net_sock_recv(c->owner,c->handle,buf,max,timeout_ticks);
    return n>0?n:-1;
}
static void tls_seed_from_hardware(void){
    u8 seed[64];
    u32 eax,ebx,ecx,edx;
    __asm__ volatile("cpuid":"=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx)
                     :"a"(1));
    int have_rdrand=(ecx>>30)&1;
    for(int i=0;i<16;i++){
        u32 v=0;
        if(have_rdrand){
            for(int tries=0;tries<10;tries++){
                u8 ok;
                __asm__ volatile("rdrand %0; setc %1":"=r"(v),"=qm"(ok));
                if(ok) break;
            }
        }
        u32 lo,hi;
        __asm__ volatile("rdtsc":"=a"(lo),"=d"(hi));
        v^=lo^(hi<<1)^(ticks*2654435761u)^(u32)i*40503u;
        memcpy(seed+i*4,&v,4);
    }
    tls_seed(seed,sizeof seed);
}
static int bcd2bin(u8 v){ return (v>>4)*10+(v&15); }
static void tls_set_rtc_date(void){
    u8 regs[3];
    const u8 addrs[3]={0x07,0x08,0x09};
    for(int i=0;i<3;i++){
        outb(0x70,addrs[i]);
        regs[i]=inb(0x71);
    }
    tls_set_date(2000+bcd2bin(regs[2]),bcd2bin(regs[1]),bcd2bin(regs[0]));
}
static void tls_pin_name(const char*host,char*out,int max){
    snprintf(out,max,"tls-pin-%s",host);
}
static const char*tls_pin_lookup(const char*host){
    char name[64];
    tls_pin_name(host,name,sizeof name);
    struct object*o=obj_find(name);
    if(o&&strlen(o->content)==64) return o->content;
    return NULL;
}
int tls_trust_store(const char*host,const char*fingerprint){
    char name[64];
    tls_pin_name(host,name,sizeof name);
    int rc=obj_replace(PR_USER,name,"tls-pin",fingerprint);
    if(rc==0){
        obj_sync();
        audit_log(PR_USER,"tls certificate pinned",1);
    }
    return rc;
}
/* Fetch one HTTP/HTTPS URL (no redirect following).
 * Returns raw response bytes or negative TLS/transport code. */
static int web_fetch_once(int owner,int use_tls,const char*host,int port,
                          const char*path,u8*out,int max,
                          char*err,int err_max,char*fingerprint){
    u32 ip;
    if(resolve_host(host,&ip)!=0){
        snprintf(err,err_max,"could not resolve %s",host);
        return -10;
    }
    int sock=net_sock_create(owner,1);
    if(sock<0){
        snprintf(err,err_max,"socket failed (%d)",sock);
        return -10;
    }
    if(net_sock_connect(owner,sock,ip,(u16)port)!=0){
        snprintf(err,err_max,"connect failed");
        net_sock_close(owner,sock);
        return -10;
    }
    char req[640];
    snprintf(req,sizeof req,
             "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: Noema/0.9\r\n"
             "Accept: text/html,text/plain,*/*\r\nConnection: close\r\n\r\n",
             path,host);
    int total=0;
    if(use_tls){
        struct tls_sock_ctx ctx={owner,sock};
        struct tls_transport transport={tls_sock_send,tls_sock_recv,&ctx};
        tls_seed_from_hardware();
        tls_set_rtc_date();
        const char*pin=tls_pin_lookup(host);
        char pin_copy[65]={0};
        if(pin) strncpy(pin_copy,pin,64);
        int rc=tls_connect(&transport,host,pin?pin_copy:NULL,
                           fingerprint,err,err_max);
        if(rc!=0){
            net_sock_close(owner,sock);
            return rc;
        }
        audit_log(PR_USER,"tls connection established",1);
        if(tls_write((const tls_u8*)req,strlen(req))<0){
            snprintf(err,err_max,"TLS write failed");
            tls_close();
            net_sock_close(owner,sock);
            return -10;
        }
        for(;;){
            if(total>=max-1) break;
            int n=tls_read(out+total,max-1-total,500);
            if(n<=0) break;
            total+=n;
        }
        tls_close();
    } else {
        int sent=0,reqlen=strlen(req);
        while(sent<reqlen){
            int chunk=reqlen-sent>1024?1024:reqlen-sent;
            if(net_sock_send(owner,sock,(const u8*)req+sent,chunk)<0)
                break;
            sent+=chunk;
        }
        for(;;){
            if(total>=max-1) break;
            int n=net_sock_recv(owner,sock,out+total,max-1-total,500);
            if(n<=0) break;
            total+=n;
        }
    }
    net_sock_close(owner,sock);
    out[total]=0;
    if(total==0){
        snprintf(err,err_max,"empty response");
        return -10;
    }
    return total;
}
static int parse_url(const char*url,int*use_tls,char*host,int host_max,
                     int*port,char*path,int path_max){
    const char*p=url;
    *use_tls=0;
    *port=80;
    if(!strncmp(p,"https://",8)){ *use_tls=1; *port=443; p+=8; }
    else if(!strncmp(p,"http://",7)){ p+=7; }
    const char*slash=strchr(p,'/');
    int hostlen=slash?(int)(slash-p):(int)strlen(p);
    if(hostlen<1||hostlen>=host_max) return -1;
    memcpy(host,p,hostlen);
    host[hostlen]=0;
    char*colon=strchr(host,':');
    if(colon){
        *colon=0;
        *port=atoi(colon+1);
        if(*port<1||*port>65535) return -1;
    }
    snprintf(path,path_max,"%s",slash?slash:"/");
    return 0;
}
/* Fetch a URL following up to 3 redirects. Raw response in out. */
int web_fetch(int owner,const char*url,u8*out,int max,
              char*err,int err_max,char*fingerprint){
    char current[256];
    strncpy(current,url,sizeof current-1);
    current[sizeof current-1]=0;
    for(int redirect=0;redirect<=3;redirect++){
        int use_tls,port;
        char host[128],path[256];
        if(parse_url(current,&use_tls,host,sizeof host,&port,
                     path,sizeof path)!=0){
            snprintf(err,err_max,"bad URL");
            return -10;
        }
        int total=web_fetch_once(owner,use_tls,host,port,path,out,max,
                                 err,err_max,fingerprint);
        if(total<0) return total;
        int status=0;
        if(!strncmp((const char*)out,"HTTP/",5)){
            const char*sp=strchr((const char*)out,' ');
            if(sp) status=atoi(sp+1);
        }
        if(status!=301&&status!=302&&status!=303&&status!=307&&
           status!=308)
            return total;
        /* find Location header */
        char location[256]={0};
        const char*p=(const char*)out;
        while(*p){
            const char*line_end=strstr(p,"\r\n");
            if(!line_end) break;
            int linelen=(int)(line_end-p);
            if(linelen==0) break;
            if(linelen>9&&!strncasecmp(p,"Location:",9)){
                const char*v=p+9;
                while(*v==' ') v++;
                int vlen=linelen-(int)(v-p);
                if(vlen>=(int)sizeof location) vlen=sizeof location-1;
                memcpy(location,v,vlen);
                location[vlen]=0;
                break;
            }
            p=line_end+2;
        }
        if(!location[0]) return total;
        if(!strncmp(location,"http://",7)||
           !strncmp(location,"https://",8)){
            strncpy(current,location,sizeof current-1);
        } else if(location[0]=='/'){
            snprintf(current,sizeof current,"%s://%s:%d%s",
                     use_tls?"https":"http",host,port,location);
        } else {
            return total;
        }
        current[sizeof current-1]=0;
    }
    snprintf(err,err_max,"too many redirects");
    return -10;
}

/* Streaming fetch for large downloads (model packs): follows up to 3
 * redirects, decodes chunked transfer encoding, delivers body bytes
 * to sink() as they arrive (never buffers the whole body). TLS 1.3
 * with the same cert validation/pinning as web_fetch. Returns 0 on
 * HTTP 200 with the full body delivered, negative on error; sink
 * returning nonzero aborts with -20. */
struct stream_state {
    int (*sink)(void*,const u8*,int);
    void*ctx;
    u32 total;
    int chunked;
    /* chunked decoder */
    int chunk_left;      /* bytes left in current chunk, -1 = size line */
    int chunk_state;     /* 0 size line, 1 data, 2 trailing CRLF, 3 done */
    char line[24]; int line_len;
};
static int stream_feed(struct stream_state*st,const u8*data,int len){
    if(!st->chunked){
        if(st->sink(st->ctx,data,len)!=0) return -20;
        st->total+=(u32)len;
        return 0;
    }
    int i=0;
    while(i<len){
        if(st->chunk_state==0){            /* chunk-size line */
            char c=(char)data[i++];
            if(c=='\n'){
                st->line[st->line_len]=0;
                int v=0;
                for(int j=0;st->line[j];j++){
                    char h=st->line[j];
                    if(h==';') break;
                    v<<=4;
                    if(h>='0'&&h<='9') v|=h-'0';
                    else if(h>='a'&&h<='f') v|=h-'a'+10;
                    else if(h>='A'&&h<='F') v|=h-'A'+10;
                    else return -21;
                }
                st->line_len=0;
                st->chunk_left=v;
                st->chunk_state=v?1:3;
            }else if(c!='\r'){
                if(st->line_len<23) st->line[st->line_len++]=c;
            }
        }else if(st->chunk_state==1){
            int take=st->chunk_left<len-i?st->chunk_left:len-i;
            if(st->sink(st->ctx,data+i,take)!=0) return -20;
            st->total+=(u32)take;
            i+=take; st->chunk_left-=take;
            if(st->chunk_left==0) st->chunk_state=2;
        }else if(st->chunk_state==2){      /* CRLF after chunk data */
            if(data[i++]=='\n') st->chunk_state=0;
        }else break;                       /* terminal chunk: ignore rest */
    }
    return 0;
}
static int web_stream_once(int owner,int use_tls,const char*host,int port,
                           const char*path,struct stream_state*st,
                           char*location,int loc_max,
                           char*err,int err_max){
    location[0]=0;
    u32 ip;
    if(resolve_host(host,&ip)!=0){
        snprintf(err,err_max,"could not resolve %s",host);
        return -10;
    }
    int sock=net_sock_create(owner,1);
    if(sock<0){ snprintf(err,err_max,"socket failed (%d)",sock); return -10; }
    if(net_sock_connect(owner,sock,ip,(u16)port)!=0){
        snprintf(err,err_max,"connect failed");
        net_sock_close(owner,sock);
        return -10;
    }
    char req[640];
    snprintf(req,sizeof req,
             "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: Noema/1.4\r\n"
             "Accept: */*\r\nConnection: close\r\n\r\n",path,host);
    int tls_on=0;
    struct tls_sock_ctx tctx={owner,sock};
    if(use_tls){
        struct tls_transport transport={tls_sock_send,tls_sock_recv,&tctx};
        tls_seed_from_hardware();
        tls_set_rtc_date();
        const char*pin=tls_pin_lookup(host);
        char pin_copy[65]={0};
        char fingerprint[65]={0};
        if(pin) strncpy(pin_copy,pin,64);
        int rc=tls_connect(&transport,host,pin?pin_copy:NULL,
                           fingerprint,err,err_max);
        if(rc!=0){ net_sock_close(owner,sock); return rc; }
        tls_on=1;
        audit_log(PR_USER,"tls connection established (download)",1);
        if(tls_write((const tls_u8*)req,strlen(req))<0){
            snprintf(err,err_max,"TLS write failed");
            tls_close(); net_sock_close(owner,sock);
            return -10;
        }
    }else{
        int sent=0,reqlen=strlen(req);
        while(sent<reqlen){
            int chunk=reqlen-sent>1024?1024:reqlen-sent;
            if(net_sock_send(owner,sock,(const u8*)req+sent,chunk)<0) break;
            sent+=chunk;
        }
    }
    /* accumulate headers (<=8 KiB), then stream the body */
    u8*buf=kmalloc(8192);
    if(!buf){ if(tls_on)tls_close(); net_sock_close(owner,sock); return -10; }
    int have=0,header_end=-1,status=0;
    long content_length=-1;
    st->chunked=0; st->chunk_state=0; st->line_len=0; st->chunk_left=0;
    int result=0;
    for(;;){
        int n;
        if(header_end<0&&have>=8192){ result=-22; break; }
        int room=header_end<0?8192-have:8192;
        u8*dst=header_end<0?buf+have:buf;
        if(tls_on) n=tls_read(dst,room,1000);
        else n=net_sock_recv(owner,sock,dst,room,1000);
        if(n<=0) break;                     /* EOF / timeout */
        if(header_end<0){
            have+=n;
            for(int i=0;i+3<have;i++){
                if(buf[i]=='\r'&&buf[i+1]=='\n'&&buf[i+2]=='\r'&&buf[i+3]=='\n'){
                    header_end=i+4; break;
                }
            }
            if(header_end<0) continue;
            /* parse status + headers (NUL-terminate a copy region) */
            char saved=buf[header_end-1];
            buf[header_end-1]=0;
            const char*sp=strchr((const char*)buf,' ');
            if(sp) status=atoi(sp+1);
            const char*cl=strcasestr((const char*)buf,"\r\nContent-Length:");
            if(cl) content_length=atoi(cl+17);
            if(strcasestr((const char*)buf,"Transfer-Encoding: chunked")||
               strcasestr((const char*)buf,"transfer-encoding: chunked"))
                st->chunked=1;
            const char*loc=strcasestr((const char*)buf,"\r\nLocation:");
            if(loc){
                loc+=11;
                while(*loc==' ') loc++;
                int li=0;
                while(loc[li]&&loc[li]!='\r'&&loc[li]!='\n'&&li<loc_max-1){
                    location[li]=loc[li]; li++;
                }
                location[li]=0;
            }
            buf[header_end-1]=saved;
            if(status>=300&&status<400&&location[0]){
                result=1;                   /* redirect: caller retries */
                break;
            }
            if(status!=200){
                snprintf(err,err_max,"HTTP status %d",status);
                result=-23;
                break;
            }
            if(have>header_end){
                result=stream_feed(st,buf+header_end,have-header_end);
                if(result!=0) break;
            }
            have=0;
        }else{
            result=stream_feed(st,buf,n);
            if(result!=0) break;
            if(content_length>=0&&(long)st->total>=content_length) break;
            if(st->chunked&&st->chunk_state==3) break;
        }
    }
    if(result==0&&header_end<0){
        snprintf(err,err_max,"empty/invalid response");
        result=-10;
    }
    if(result==0&&content_length>=0&&(long)st->total<content_length){
        snprintf(err,err_max,"truncated body (%u of %d bytes)",
                 st->total,(int)content_length);
        result=-24;
    }
    kfree(buf);
    if(tls_on) tls_close();
    net_sock_close(owner,sock);
    return result;
}
int web_stream(int owner,const char*url,
               int (*sink)(void*,const u8*,int),void*ctx,u32*total_out,
               char*err,int err_max){
    char current[512];
    strncpy(current,url,sizeof current-1);
    current[sizeof current-1]=0;
    struct stream_state st;
    memset(&st,0,sizeof st);
    st.sink=sink; st.ctx=ctx;
    for(int redirect=0;redirect<=3;redirect++){
        int use_tls,port;
        char host[128],path[384];
        if(parse_url(current,&use_tls,host,sizeof host,&port,
                     path,sizeof path)!=0){
            snprintf(err,err_max,"bad URL");
            return -10;
        }
        char location[512];
        st.total=0;
        int rc=web_stream_once(owner,use_tls,host,port,path,&st,
                               location,sizeof location,err,err_max);
        if(rc==1){                          /* redirect */
            if(!strncmp(location,"http://",7)||
               !strncmp(location,"https://",8)){
                strncpy(current,location,sizeof current-1);
            }else if(location[0]=='/'){
                snprintf(current,sizeof current,"%s://%s:%d%s",
                         use_tls?"https":"http",host,port,location);
            }else{
                snprintf(err,err_max,"bad redirect");
                return -10;
            }
            current[sizeof current-1]=0;
            continue;
        }
        if(total_out) *total_out=st.total;
        return rc;
    }
    snprintf(err,err_max,"too many redirects");
    return -10;
}

static void http_get(const char*host,int port,const char*path){
    u32 ip;
    if(resolve_host(host,&ip)!=0){
        kprintf("http: could not resolve %s\n",host);
        return;
    }
    int me=current_task?current_task->id:0;
    int sock=net_sock_create(me,1);
    if(sock<0){ kprintf("http: socket failed (%d)\n",sock); return; }
    kprintf("http: connecting to %s (",host);
    print_ip(ip);
    kprintf(":%d)...\n",port);
    if(net_sock_connect(me,sock,ip,(u16)port)!=0){
        kprintf("http: connect failed\n");
        net_sock_close(me,sock);
        return;
    }
    char req[512];
    snprintf(req,sizeof req,
             "GET %s HTTP/1.0\r\nHost: %s\r\n"
             "User-Agent: Noema/0.7\r\nConnection: close\r\n\r\n",
             path,host);
    net_sock_send(me,sock,(const u8*)req,(int)strlen(req));
    int total=0;
    for(;;){
        u8 buf[1024];
        int n=net_sock_recv(me,sock,buf,sizeof buf-1,500);
        if(n<0) break;
        if(n==0) break;
        buf[n]=0;
        console_write((const char*)buf,n);
        total+=n;
        if(total>8192){
            kprintf("\n[http: truncated at %d bytes]\n",total);
            break;
        }
    }
    kprintf("\n[http: %d bytes received]\n",total);
    net_sock_close(me,sock);
}

void net_command(char*rest){
    char*p=rest;
    char*sub=next_tok(&p);
    while(*p==' ') p++;
    if(!sub||!strcmp(sub,"status")){ print_status(); return; }
    if(!strcmp(sub,"interfaces")){
        struct net_link_info info;
        virtio_link_info(&info);
        kprintf("interfaces:\n");
        if(info.virtio)
            kprintf("  virtio0  virtio-net  mac %02x:%02x:%02x:%02x:%02x:%02x"
                    "  queue %u irq %u tx %u rx %u\n",
                    info.mac[0],info.mac[1],info.mac[2],
                    info.mac[3],info.mac[4],info.mac[5],
                    info.queue_size,info.irq,
                    info.tx_packets,info.rx_packets);
        u8 emac[6];
        if(e1000_mac(emac)==0)
            kprintf("  e1000    intel e1000 mac %02x:%02x:%02x:%02x:%02x:%02x"
                    "  (fallback device)\n",
                    emac[0],emac[1],emac[2],emac[3],emac[4],emac[5]);
        if(!info.present) kprintf("  (no network device)\n");
        return;
    }
    if(!strcmp(sub,"ip")){
        struct net_status st;
        if(net_status_cached(&st)!=0){ kprintf("service not ready\n"); return; }
        kprintf("ipv4 ");
        print_ip(st.ip);
        kprintf(" mask ");
        print_ip(st.mask);
        kprintf(" gateway ");
        print_ip(st.gateway);
        kprintf(" dns ");
        print_ip(st.dns);
        kprintf(" dhcp %s\n",st.dhcp_state==2?"bound":
                st.dhcp_state==3?"static":"pending");
        return;
    }
    if(!strcmp(sub,"dhcp")){
        struct net_msg resp;
        int rc=simple_request(NET_OP_DHCP,-1,0,0,0,NULL,0,&resp,200);
        if(rc!=0){ kprintf("dhcp: service not ready\n"); return; }
        kprintf("dhcp: rediscovering lease...\n");
        for(int i=0;i<40;i++){
            sleep_ticks(10);
            status_cache_valid=0;
            struct net_status st;
            if(net_status_cached(&st)==0&&st.dhcp_state>=2){
                kprintf("dhcp: %s ",st.dhcp_state==2?"bound":"static");
                print_ip(st.ip);
                kprintf(" gateway ");
                print_ip(st.gateway);
                kprintf(" dns ");
                print_ip(st.dns);
                if(st.dhcp_state==2)
                    kprintf(" lease %u s",st.lease_secs);
                kprintf("\n");
                return;
            }
        }
        kprintf("dhcp: no lease yet (check 'net status')\n");
        return;
    }
    if(!strcmp(sub,"dns")){
        char*name=next_tok(&p);
        char*server=next_tok(&p);
        if(!name){ kprintf("usage: net dns <name> [server_ip[:port]]\n"); return; }
        u32 server_ip=0;
        u16 server_port=0;
        if(server){
            char*colon=strchr(server,':');
            if(colon){ *colon=0; server_port=(u16)atoi(colon+1); }
            if(parse_ip(server,&server_ip)!=0){
                kprintf("dns: bad server ip\n");
                return;
            }
        }
        u32 ip;
        int rc=net_dns_resolve(name,server_ip,server_port,&ip);
        if(rc!=0){ kprintf("dns: %s failed (rc=%d)\n",name,rc); return; }
        kprintf("dns: %s -> ",name);
        print_ip(ip);
        kprintf("\n");
        return;
    }
    if(!strcmp(sub,"ping")){
        char*host=next_tok(&p);
        if(!host){ net_ping_as(PR_USER); return; }
        u32 ip;
        if(resolve_host(host,&ip)!=0){
            kprintf("ping: could not resolve %s\n",host);
            return;
        }
        kprintf("ping %s (",host);
        print_ip(ip);
        kprintf(")... ");
        u32 start=ticks;
        if(net_ping_host(ip)==0)
            kprintf("reply in ~%u ms\n",(ticks-start)*10);
        else
            kprintf("no reply\n");
        return;
    }
    if(!strcmp(sub,"udp")){
        char*host=next_tok(&p);
        char*port_s=next_tok(&p);
        while(*p==' ') p++;
        if(!host||!port_s||!*p){
            kprintf("usage: net udp <host> <port> <message>\n");
            return;
        }
        u32 ip;
        if(resolve_host(host,&ip)!=0){
            kprintf("udp: could not resolve %s\n",host);
            return;
        }
        int me=current_task?current_task->id:0;
        int sock=net_sock_create(me,2);
        if(sock<0){ kprintf("udp: socket failed\n"); return; }
        net_sock_sendto(me,sock,ip,(u16)atoi(port_s),
                        (const u8*)p,(int)strlen(p));
        u8 buf[1024];
        u32 from=0; u16 from_port=0;
        int n=net_sock_recvfrom(me,sock,buf,sizeof buf-1,400,
                                &from,&from_port);
        if(n>0){
            buf[n]=0;
            kprintf("udp reply from ");
            print_ip(from);
            kprintf(":%u: %s\n",from_port,buf);
        } else kprintf("udp: no reply\n");
        net_sock_close(me,sock);
        return;
    }
    if(!strcmp(sub,"tcp")){
        char*host=next_tok(&p);
        char*port_s=next_tok(&p);
        if(!host||!port_s){
            kprintf("usage: net tcp <host> <port>\n");
            return;
        }
        u32 ip;
        if(resolve_host(host,&ip)!=0){
            kprintf("tcp: could not resolve %s\n",host);
            return;
        }
        int me=current_task?current_task->id:0;
        int sock=net_sock_create(me,1);
        if(sock<0){ kprintf("tcp: socket failed\n"); return; }
        if(net_sock_connect(me,sock,ip,(u16)atoi(port_s))!=0){
            kprintf("tcp: connect to %s:%s failed\n",host,port_s);
            net_sock_close(me,sock);
            return;
        }
        kprintf("tcp: connected to %s:%s\n",host,port_s);
        const char*hello="hello from Noema\n";
        net_sock_send(me,sock,(const u8*)hello,(int)strlen(hello));
        u8 buf[1024];
        int n=net_sock_recv(me,sock,buf,sizeof buf-1,400);
        if(n>0){
            buf[n]=0;
            kprintf("tcp reply: %s\n",buf);
        } else kprintf("tcp: no reply data\n");
        net_sock_close(me,sock);
        return;
    }
    if(!strcmp(sub,"http")){
        char*host=next_tok(&p);
        char*port_s=next_tok(&p);
        char*path=next_tok(&p);
        if(!host){
            kprintf("usage: net http <host> [port] [path]\n");
            return;
        }
        http_get(host,port_s?atoi(port_s):80,path?path:"/");
        return;
    }
    if(!strcmp(sub,"sockets")||!strcmp(sub,"routes")||
       !strcmp(sub,"arp")){
        int op=!strcmp(sub,"sockets")?NET_OP_SOCKETS:
               !strcmp(sub,"routes")?NET_OP_ROUTES:NET_OP_ARP;
        struct net_msg resp;
        int rc=simple_request(op,-1,0,0,0,NULL,0,&resp,200);
        if(rc!=0){ kprintf("service not ready\n"); return; }
        kprintf("%s:\n",sub);
        console_write((const char*)resp.data,resp.len);
        return;
    }
    if(!strcmp(sub,"https")){
        char*host=next_tok(&p);
        char*port_s=next_tok(&p);
        char*path=next_tok(&p);
        if(!host){ kprintf("usage: net https <host> [port] [path]\n"); return; }
        int port=port_s&&port_s[0]>='0'&&port_s[0]<='9'?atoi(port_s):443;
        if(port_s&&!(port_s[0]>='0'&&port_s[0]<='9')) path=port_s;
        static u8 response[16384];
        char err[128]={0},fingerprint[65]={0};
        char url[320];
        snprintf(url,sizeof url,"https://%s:%d%s",host,port,
                 path?path:"/");
        int me=current_task?current_task->id:0;
        kprintf("https: TLS 1.3 to %s:%d...\n",host,port);
        int total=web_fetch(me,url,response,sizeof response,
                            err,sizeof err,fingerprint);
        if(total<0){
            kprintf("https: failed: %s\n",err);
            if(fingerprint[0]){
                kprintf("https: leaf fingerprint %s\n",fingerprint);
                kprintf("https: trust it explicitly with: "
                        "net tls-trust %s %s\n",host,fingerprint);
            }
            return;
        }
        console_write((const char*)response,total);
        kprintf("\n[https: %d bytes over TLS 1.3, fingerprint %s]\n",
                total,fingerprint);
        return;
    }
    if(!strcmp(sub,"tls-trust")){
        char*host=next_tok(&p);
        char*fp=next_tok(&p);
        if(!host||!fp||strlen(fp)!=64){
            kprintf("usage: net tls-trust <host> <sha256-fingerprint>\n");
            return;
        }
        if(tls_trust_store(host,fp)==0)
            kprintf("tls: pinned certificate for %s\n",host);
        else
            kprintf("tls: could not store pin\n");
        return;
    }
    if(!strcmp(sub,"tlsdiag")){
        static char out[1024];
        int fails=tls_crypto_selftest(out,sizeof out);
        console_set_color(COL_VIOLET);
        kprintf("TLS crypto diagnostics\n");
        console_set_color(COL_FG);
        kprintf("%s",out);
        if(fails==0)
            kprintf("tls diagnostics: all checks passed (0 failures)\n");
        else
            kprintf("tls diagnostics: %d check(s) failed\n",fails);
        return;
    }
    if(!strcmp(sub,"diag")){ net_diag(); return; }
    if(!strcmp(sub,"stop")){
        service_desired=0;
        if(service_alive()) task_kill(service_pid);
        status_cache_valid=0;
        kprintf("net: service stopped\n");
        return;
    }
    if(!strcmp(sub,"start")||!strcmp(sub,"restart")){
        if(service_alive()) task_kill(service_pid);
        service_desired=1;
        consecutive_failures=0;
        death_counted=0;
        last_restart_tick=0;
        service_pid=spawn_service();
        service_ready=0;
        status_cache_valid=0;
        for(int i=0;i<MAX_KSOCKS;i++) ksocks[i].used=0;
        kprintf("net: service restarted as cell %d\n",service_pid);
        return;
    }
    kprintf("usage: net status|interfaces|ip|dhcp|dns <name>|ping [host]|"
            "udp|tcp|http|sockets|routes|arp|diag|start|stop|restart\n");
}
