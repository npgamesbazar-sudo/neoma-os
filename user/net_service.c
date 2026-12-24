/* Noema network service cell: the whole protocol stack in ring 3.
 *
 * Ethernet II, ARP, IPv4, ICMP, UDP, TCP (client + server, retransmission),
 * DHCP client and DNS resolver run here, isolated from the kernel. The
 * kernel only owns the virtio-net/e1000 device and hands raw frames to
 * this cell through syscalls restricted to the net-service principal.
 * Applications never see frames: they use capability-gated socket
 * syscalls, which the kernel socket manager forwards here over IPC.
 * If this cell crashes, the monitor restarts it; sockets are rebuilt. */
#include "libnoema.h"

#define MAX_SOCKS 8
#define FRAME_MAX 1518
#define TCP_MSS 1200
#define TCP_RX_SIZE 4096
#define TCP_TX_SIZE 4096
#define UDP_QUEUE 4
#define UDP_MAX 1024

#define ETH_ARP 0x0806
#define ETH_IP  0x0800
#define IP_ICMP 1
#define IP_TCP  6
#define IP_UDP  17

enum tcp_state {
    TS_CLOSED, TS_LISTEN, TS_SYN_SENT, TS_SYN_RCVD, TS_ESTABLISHED,
    TS_FIN_WAIT, TS_CLOSE_WAIT, TS_LAST_ACK, TS_TIME_WAIT
};

struct socket {
    int used;
    int proto;                  /* 1 TCP, 2 UDP */
    int owner;
    u16 local_port;
    u32 remote_ip;
    u16 remote_port;
    int state;
    /* UDP datagram queue */
    u8 udp_data[UDP_QUEUE][UDP_MAX];
    u16 udp_len[UDP_QUEUE];
    u32 udp_from[UDP_QUEUE];
    u16 udp_from_port[UDP_QUEUE];
    int udp_head, udp_tail, udp_count;
    /* TCP stream state */
    u32 snd_una, snd_nxt, rcv_nxt;
    u8 rx_buf[TCP_RX_SIZE];
    int rx_len;
    u8 tx_buf[TCP_TX_SIZE];
    int tx_len;                 /* queued, not yet ACKed from tx_buf[0] */
    int in_flight;              /* bytes of tx_buf sent but unacked */
    u32 last_send_tick;
    int rto;                    /* retransmit timeout ticks */
    int fin_sent, peer_fin;
    int parent;                 /* listen socket index for accepted child */
    int accept_child;           /* pending accepted socket index or -1 */
    u32 close_tick;
};

struct arp_entry { u32 ip; u8 mac[6]; int valid; u32 tick; };

struct pending_req {
    int active;
    int sender;
    u32 req_id;
    u32 deadline;
    int sock;
    u32 addr;
    u16 port;
    int retries;
    u32 next_try;
    int aux;
    char name[96];
};

struct net_state {
    u8 mac[6];
    int link_present, link_virtio;
    u32 ip, mask, gateway, dns;
    int dhcp_state;             /* 0 init 1 discovering 2 bound 3 static */
    u32 dhcp_xid, dhcp_server, lease_secs, lease_start, dhcp_deadline;
    int dhcp_retries;
    u16 ip_id;
    u16 next_ephemeral;
    u32 rng;
    struct arp_entry arp[8];
    struct socket socks[MAX_SOCKS];
    int manager_pid;
    struct pending_req dns_req, ping_req, connect_req, accept_req;
    u8 frame_rx[2048];
    u8 frame_tx[2048];
    u8 loopback[1500];
    int loopback_len;
    struct net_msg msg;
    u32 tx_frames, rx_frames, tx_bytes, rx_bytes, dropped;
};
/* state lives in the arena: code pages are read-only, no writable globals */
#define S ((struct net_state*)USER_ARENA)

static void *smemset(void*d,int v,u32 n){
    u8*p=d; for(u32 i=0;i<n;i++) p[i]=(u8)v; return d;
}
static void *smemcpy(void*d,const void*s,u32 n){
    u8*dp=d; const u8*sp=s; for(u32 i=0;i<n;i++) dp[i]=sp[i]; return d;
}
static int smemcmp(const void*a,const void*b,u32 n){
    const u8*x=a,*y=b;
    for(u32 i=0;i<n;i++) if(x[i]!=y[i]) return x[i]-y[i];
    return 0;
}
static u16 rd16(const u8*p){ return (u16)((p[0]<<8)|p[1]); }
static u32 rd32(const u8*p){
    return ((u32)p[0]<<24)|((u32)p[1]<<16)|((u32)p[2]<<8)|p[3];
}
static void wr16(u8*p,u16 v){ p[0]=(u8)(v>>8); p[1]=(u8)v; }
static void wr32(u8*p,u32 v){
    p[0]=(u8)(v>>24); p[1]=(u8)(v>>16); p[2]=(u8)(v>>8); p[3]=(u8)v;
}
static u16 checksum(const void*data,int len){
    const u8*p=data;
    u32 sum=0;
    while(len>1){ sum+=(u32)((p[0]<<8)|p[1]); p+=2; len-=2; }
    if(len) sum+=(u32)(p[0]<<8);
    while(sum>>16) sum=(sum&0xFFFF)+(sum>>16);
    return (u16)~sum;
}
static u16 pseudo_checksum(u32 src,u32 dst,u8 proto,const u8*seg,int len){
    u8 pseudo[12];
    wr32(pseudo,src); wr32(pseudo+4,dst);
    pseudo[8]=0; pseudo[9]=proto; wr16(pseudo+10,(u16)len);
    u32 sum=0;
    const u8*p=pseudo;
    for(int i=0;i<12;i+=2) sum+=(u32)((p[i]<<8)|p[i+1]);
    p=seg;
    int n=len;
    while(n>1){ sum+=(u32)((p[0]<<8)|p[1]); p+=2; n-=2; }
    if(n) sum+=(u32)(p[0]<<8);
    while(sum>>16) sum=(sum&0xFFFF)+(sum>>16);
    return (u16)~sum;
}
static u32 rand_next(void){
    S->rng^=S->rng<<13; S->rng^=S->rng>>17; S->rng^=S->rng<<5;
    return S->rng;
}
static int frame_send(const u8*frame,int len){
    int rc=sys3(SYS_NET_FRAME_SEND,(int)frame,len,0);
    if(rc==0){ S->tx_frames++; S->tx_bytes+=(u32)len; }
    return rc;
}
static void eth_send(const u8*dst_mac,u16 ethertype,const u8*payload,int len){
    u8*f=S->frame_tx;
    smemcpy(f,dst_mac,6);
    smemcpy(f+6,S->mac,6);
    wr16(f+12,ethertype);
    smemcpy(f+14,payload,(u32)len);
    int total=14+len;
    if(total<60){ smemset(f+total,0,(u32)(60-total)); total=60; }
    frame_send(f,total);
}

/* ---------------- ARP ---------------- */
static struct arp_entry*arp_lookup(u32 ip){
    for(int i=0;i<8;i++)
        if(S->arp[i].valid&&S->arp[i].ip==ip) return &S->arp[i];
    return NULL;
}
static void arp_learn(u32 ip,const u8*mac){
    if(!ip) return;
    struct arp_entry*e=arp_lookup(ip);
    if(!e){
        e=&S->arp[0];
        for(int i=0;i<8;i++)
            if(!S->arp[i].valid){ e=&S->arp[i]; break; }
            else if(S->arp[i].tick<e->tick) e=&S->arp[i];
    }
    e->ip=ip;
    smemcpy(e->mac,mac,6);
    e->valid=1;
    e->tick=(u32)ticks();
}
static void arp_request(u32 ip){
    u8 pkt[28];
    smemset(pkt,0,sizeof pkt);
    wr16(pkt,1); wr16(pkt+2,ETH_IP);
    pkt[4]=6; pkt[5]=4; wr16(pkt+6,1);
    smemcpy(pkt+8,S->mac,6);
    wr32(pkt+14,S->ip);
    wr32(pkt+24,ip);
    static const u8 broadcast[6]={0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
    eth_send(broadcast,ETH_ARP,pkt,28);
}
static void arp_handle(const u8*pkt,int len){
    if(len<28||rd16(pkt)!=1||rd16(pkt+2)!=ETH_IP) { S->dropped++; return; }
    u16 op=rd16(pkt+6);
    u32 sender_ip=rd32(pkt+14);
    u32 target_ip=rd32(pkt+24);
    arp_learn(sender_ip,pkt+8);
    if(op==1&&target_ip==S->ip&&S->ip){
        u8 reply[28];
        smemset(reply,0,sizeof reply);
        wr16(reply,1); wr16(reply+2,ETH_IP);
        reply[4]=6; reply[5]=4; wr16(reply+6,2);
        smemcpy(reply+8,S->mac,6);
        wr32(reply+14,S->ip);
        smemcpy(reply+18,pkt+8,6);
        wr32(reply+24,sender_ip);
        eth_send(pkt+8,ETH_ARP,reply,28);
    }
}

/* ---------------- IPv4 ---------------- */
static u32 route_next_hop(u32 dst){
    if(dst==0xFFFFFFFFu) return dst;
    if(S->ip&&(dst&S->mask)==(S->ip&S->mask)) return dst;
    return S->gateway;
}
/* Returns 0 sent, -2 ARP unresolved (request emitted), -1 error. */
static int ip_send(u32 dst,u8 proto,const u8*payload,int len){
    if(len>1480) return -1;
    u8 pkt[1500];
    int total=20+len;
    smemset(pkt,0,20);
    pkt[0]=0x45;
    wr16(pkt+2,(u16)total);
    wr16(pkt+4,S->ip_id++);
    wr16(pkt+6,0x4000);                 /* DF */
    pkt[8]=64;
    pkt[9]=proto;
    wr32(pkt+12,S->ip);
    wr32(pkt+16,dst);
    wr16(pkt+10,checksum(pkt,20));
    smemcpy(pkt+20,payload,(u32)len);
    if(dst==S->ip&&S->ip){
        /* deferred: recursive delivery would overflow the cell stack */
        if(S->loopback_len) return -2;
        smemcpy(S->loopback,pkt,(u32)total);
        S->loopback_len=total;
        return 0;
    }
    if(dst==0xFFFFFFFFu){
        static const u8 broadcast[6]={0xFF,0xFF,0xFF,0xFF,0xFF,0xFF};
        eth_send(broadcast,ETH_IP,pkt,total);
        return 0;
    }
    u32 hop=route_next_hop(dst);
    struct arp_entry*e=arp_lookup(hop);
    if(!e){
        arp_request(hop);
        return -2;
    }
    eth_send(e->mac,ETH_IP,pkt,total);
    return 0;
}

/* ---------------- UDP ---------------- */
static int udp_send_raw(u32 dst,u16 src_port,u16 dst_port,
                        const u8*data,int len){
    if(len>1472) return -1;
    u8 seg[1480];
    wr16(seg,src_port); wr16(seg+2,dst_port);
    wr16(seg+4,(u16)(8+len)); wr16(seg+6,0);
    smemcpy(seg+8,data,(u32)len);
    u16 c=pseudo_checksum(S->ip,dst,IP_UDP,seg,8+len);
    wr16(seg+6,c?c:0xFFFF);
    return ip_send(dst,IP_UDP,seg,8+len);
}
static struct socket*sock_by_port(int proto,u16 port){
    for(int i=0;i<MAX_SOCKS;i++)
        if(S->socks[i].used&&S->socks[i].proto==proto&&
           S->socks[i].local_port==port)
            return &S->socks[i];
    return NULL;
}
static void dhcp_handle(const u8*data,int len);
static void dns_handle(const u8*data,int len,u32 from_ip);
static void udp_handle(u32 src_ip,const u8*seg,int len){
    if(len<8){ S->dropped++; return; }
    u16 src_port=rd16(seg),dst_port=rd16(seg+2);
    int udp_len=rd16(seg+4);
    if(udp_len<8||udp_len>len){ S->dropped++; return; }
    const u8*data=seg+8;
    int data_len=udp_len-8;
    if(dst_port==68){ dhcp_handle(data,data_len); return; }
    if(S->dns_req.active&&dst_port==S->dns_req.aux){
        dns_handle(data,data_len,src_ip);
        return;
    }
    struct socket*s=sock_by_port(2,dst_port);
    if(!s){ S->dropped++; return; }
    if(s->udp_count>=UDP_QUEUE){ S->dropped++; return; }
    int slot=s->udp_head;
    int n=data_len>UDP_MAX?UDP_MAX:data_len;
    smemcpy(s->udp_data[slot],data,(u32)n);
    s->udp_len[slot]=(u16)n;
    s->udp_from[slot]=src_ip;
    s->udp_from_port[slot]=src_port;
    s->udp_head=(s->udp_head+1)%UDP_QUEUE;
    s->udp_count++;
}

/* ---------------- ICMP ---------------- */
static void icmp_handle(u32 src_ip,const u8*seg,int len){
    if(len<8){ S->dropped++; return; }
    if(checksum(seg,len)!=0){ S->dropped++; return; }
    if(seg[0]==8){                      /* echo request -> reply */
        u8 reply[256];
        int n=len>256?256:len;
        smemcpy(reply,seg,(u32)n);
        reply[0]=0;
        wr16(reply+2,0);
        wr16(reply+2,checksum(reply,n));
        ip_send(src_ip,IP_ICMP,reply,n);
    } else if(seg[0]==0&&S->ping_req.active&&
              rd16(seg+4)==0x4E4F){
        struct pending_req*r=&S->ping_req;
        r->active=0;
        struct net_msg resp;
        smemset(&resp,0,sizeof resp);
        resp.op=NET_OP_PING_HOST|0x80;
        resp.req_id=r->req_id;
        resp.addr=src_ip;
        resp.status=0;
        resp.len=(u16)(len>64?64:len);
        smemcpy(resp.data,seg,resp.len);
        sys3(SYS_IPC_SEND,r->sender,(int)&resp,
             (int)(sizeof resp-sizeof resp.data+resp.len));
    }
}
static int ping_send(u32 dst){
    u8 seg[40];
    smemset(seg,0,sizeof seg);
    seg[0]=8;
    wr16(seg+4,0x4E4F);
    wr16(seg+6,1);
    const char*payload="noema-net-service-ping-0123456";
    smemcpy(seg+8,payload,32);
    wr16(seg+2,checksum(seg,40));
    return ip_send(dst,IP_ICMP,seg,40);
}

/* ---------------- DHCP ---------------- */
static void dhcp_send(int msg_type,u32 requested_ip,u32 server_ip,int broadcast){
    u8 pkt[300];
    smemset(pkt,0,sizeof pkt);
    pkt[0]=1; pkt[1]=1; pkt[2]=6;
    wr32(pkt+4,S->dhcp_xid);
    if(!broadcast) wr32(pkt+12,S->ip);
    if(broadcast) wr16(pkt+10,0x8000);
    smemcpy(pkt+28,S->mac,6);
    wr32(pkt+236,0x63825363u);
    u8*opt=pkt+240;
    int o=0;
    opt[o++]=53; opt[o++]=1; opt[o++]=(u8)msg_type;
    opt[o++]=61; opt[o++]=7; opt[o++]=1;
    smemcpy(opt+o,S->mac,6); o+=6;
    if(requested_ip){
        opt[o++]=50; opt[o++]=4; wr32(opt+o,requested_ip); o+=4;
    }
    if(server_ip){
        opt[o++]=54; opt[o++]=4; wr32(opt+o,server_ip); o+=4;
    }
    opt[o++]=55; opt[o++]=4; opt[o++]=1; opt[o++]=3; opt[o++]=6; opt[o++]=51;
    opt[o++]=255;
    int total=240+o;
    if(broadcast){
        /* raw UDP broadcast before we have an address */
        u8 seg[308];
        wr16(seg,68); wr16(seg+2,67);
        wr16(seg+4,(u16)(8+total)); wr16(seg+6,0);
        smemcpy(seg+8,pkt,(u32)total);
        ip_send(0xFFFFFFFFu,IP_UDP,seg,8+total);
    } else {
        udp_send_raw(server_ip?server_ip:S->gateway,68,67,pkt,total);
    }
}
static void dhcp_start(void){
    S->dhcp_xid=rand_next();
    S->dhcp_state=1;
    S->dhcp_retries=0;
    S->dhcp_deadline=(u32)ticks()+300;
    dhcp_send(1,0,0,1);
}
static void dhcp_static_fallback(void){
    S->ip=(10u<<24)|(2u<<8)|15;
    S->mask=0xFFFFFF00u;
    S->gateway=(10u<<24)|(2u<<8)|2;
    S->dns=(10u<<24)|(2u<<8)|3;
    S->dhcp_state=3;
    print("[net] DHCP timeout, static fallback 10.0.2.15/24\n");
}
static void dhcp_handle(const u8*data,int len){
    if(len<240||data[0]!=2) return;
    if(rd32(data+4)!=S->dhcp_xid) return;
    if(smemcmp(data+28,S->mac,6)!=0) return;
    if(rd32(data+236)!=0x63825363u) return;
    u32 yiaddr=rd32(data+16);
    int msg_type=0;
    u32 mask=0xFFFFFF00u,gateway=0,dns=0,server=0,lease=3600;
    int o=240;
    while(o<len){
        u8 code=data[o++];
        if(code==255) break;
        if(code==0) continue;
        if(o>=len) break;
        int olen=data[o++];
        if(o+olen>len) break;
        const u8*v=data+o;
        if(code==53&&olen>=1) msg_type=v[0];
        else if(code==1&&olen>=4) mask=rd32(v);
        else if(code==3&&olen>=4) gateway=rd32(v);
        else if(code==6&&olen>=4) dns=rd32(v);
        else if(code==54&&olen>=4) server=rd32(v);
        else if(code==51&&olen>=4) lease=rd32(v);
        o+=olen;
    }
    if(msg_type==2){                    /* offer -> request */
        S->dhcp_server=server;
        dhcp_send(3,yiaddr,server,1);
        S->dhcp_deadline=(u32)ticks()+300;
    } else if(msg_type==5){             /* ack -> bound */
        S->ip=yiaddr;
        S->mask=mask;
        S->gateway=gateway?gateway:((yiaddr&mask)|2);
        S->dns=dns?dns:((yiaddr&mask)|3);
        S->dhcp_server=server;
        S->lease_secs=lease;
        S->lease_start=(u32)ticks();
        S->dhcp_state=2;
        print("[net] DHCP bound ");
        print_int((int)(S->ip>>24)); print(".");
        print_int((int)((S->ip>>16)&255)); print(".");
        print_int((int)((S->ip>>8)&255)); print(".");
        print_int((int)(S->ip&255));
        print(" lease ");
        print_int((int)lease);
        print("s\n");
        if(S->gateway) arp_request(S->gateway);
    } else if(msg_type==6){             /* nak -> restart */
        dhcp_start();
    }
}

/* ---------------- DNS ---------------- */
static void dns_send_query(void){
    struct pending_req*r=&S->dns_req;
    u8 pkt[256];
    smemset(pkt,0,sizeof pkt);
    wr16(pkt,(u16)(r->req_id&0xFFFF));
    wr16(pkt+2,0x0100);                 /* RD */
    wr16(pkt+4,1);
    int o=12;
    const char*name=r->name;
    int i=0;
    while(name[i]){
        int label_start=i;
        while(name[i]&&name[i]!='.') i++;
        int label_len=i-label_start;
        if(label_len==0||label_len>63||o+label_len+6>256) return;
        pkt[o++]=(u8)label_len;
        smemcpy(pkt+o,name+label_start,(u32)label_len);
        o+=label_len;
        if(name[i]=='.') i++;
    }
    pkt[o++]=0;
    wr16(pkt+o,1);                      /* A */
    wr16(pkt+o+2,1);                    /* IN */
    o+=4;
    u32 server=r->addr?r->addr:S->dns;
    u16 server_port=r->port?r->port:53;
    /* source port stored in aux via a dedicated field reuse: port holds
     * server port, source port derived from req_id */
    u16 src_port=(u16)(53000+(r->req_id%1000));
    r->aux=src_port;
    udp_send_raw(server,src_port,server_port,pkt,o);
}
static void dns_respond(int status,u32 ip){
    struct pending_req*r=&S->dns_req;
    if(!r->active) return;
    r->active=0;
    struct net_msg resp;
    smemset(&resp,0,sizeof resp);
    resp.op=NET_OP_DNS|0x80;
    resp.req_id=r->req_id;
    resp.addr=ip;
    resp.status=(short)status;
    sys3(SYS_IPC_SEND,r->sender,(int)&resp,
         (int)(sizeof resp-sizeof resp.data));
}
static int dns_skip_name(const u8*pkt,int len,int off){
    int jumps=0;
    while(off<len){
        u8 c=pkt[off];
        if(c==0) return off+1;
        if((c&0xC0)==0xC0) return off+2;
        off+=1+c;
        if(++jumps>32) return -1;
    }
    return -1;
}
static void dns_handle(const u8*data,int len,u32 from_ip){
    (void)from_ip;
    struct pending_req*r=&S->dns_req;
    if(!r->active||len<12) return;
    if(rd16(data)!=(u16)(r->req_id&0xFFFF)) return;
    int qd=rd16(data+4),an=rd16(data+6);
    int off=12;
    for(int i=0;i<qd;i++){
        off=dns_skip_name(data,len,off);
        if(off<0||off+4>len){ dns_respond(-1,0); return; }
        off+=4;
    }
    for(int i=0;i<an;i++){
        off=dns_skip_name(data,len,off);
        if(off<0||off+10>len){ dns_respond(-1,0); return; }
        int type=rd16(data+off);
        int rdlen=rd16(data+off+8);
        off+=10;
        if(off+rdlen>len){ dns_respond(-1,0); return; }
        if(type==1&&rdlen==4){
            dns_respond(0,rd32(data+off));
            return;
        }
        off+=rdlen;
    }
    dns_respond(-2,0);
}

/* ---------------- TCP ---------------- */
#define TCP_FIN 0x01
#define TCP_SYN 0x02
#define TCP_RST 0x04
#define TCP_PSH 0x08
#define TCP_ACK 0x10

static int sock_index(struct socket*s){ return (int)(s-S->socks); }
static struct socket*sock_alloc(void){
    for(int i=0;i<MAX_SOCKS;i++)
        if(!S->socks[i].used){
            smemset(&S->socks[i],0,sizeof(struct socket));
            S->socks[i].used=1;
            S->socks[i].accept_child=-1;
            S->socks[i].parent=-1;
            S->socks[i].rto=50;
            return &S->socks[i];
        }
    return NULL;
}
static void sock_free(struct socket*s){
    int idx=sock_index(s);
    for(int i=0;i<MAX_SOCKS;i++)
        if(S->socks[i].used&&S->socks[i].accept_child==idx)
            S->socks[i].accept_child=-1;
    smemset(s,0,sizeof *s);
    s->accept_child=-1;
    s->parent=-1;
}
static u16 ephemeral_port(void){
    for(int tries=0;tries<100;tries++){
        u16 p=S->next_ephemeral++;
        if(S->next_ephemeral<49152) S->next_ephemeral=49152;
        if(!sock_by_port(1,p)&&!sock_by_port(2,p)) return p;
    }
    return 49152;
}
static int tcp_send_segment(struct socket*s,u8 flags,u32 seq,u32 ack,
                            const u8*data,int len){
    u8 seg[20+TCP_MSS];
    if(len>TCP_MSS) len=TCP_MSS;
    smemset(seg,0,20);
    wr16(seg,s->local_port);
    wr16(seg+2,s->remote_port);
    wr32(seg+4,seq);
    wr32(seg+8,ack);
    seg[12]=0x50;
    seg[13]=flags;
    int window=TCP_RX_SIZE-s->rx_len;
    if(window<0) window=0;
    wr16(seg+14,(u16)window);
    if(len) smemcpy(seg+20,data,(u32)len);
    wr16(seg+16,pseudo_checksum(S->ip,s->remote_ip,IP_TCP,seg,20+len));
    return ip_send(s->remote_ip,IP_TCP,seg,20+len);
}
static void tcp_output(struct socket*s){
    if(s->state!=TS_ESTABLISHED&&s->state!=TS_CLOSE_WAIT) return;
    if(s->in_flight>0) return;          /* one segment in flight (simple) */
    int avail=s->tx_len;
    if(avail>0){
        int n=avail>TCP_MSS?TCP_MSS:avail;
        if(tcp_send_segment(s,TCP_ACK|TCP_PSH,s->snd_nxt,s->rcv_nxt,
                            s->tx_buf,n)==0){
            s->in_flight=n;
            s->snd_nxt+=(u32)n;
            s->last_send_tick=(u32)ticks();
        } else {
            /* ARP unresolved: retry soon via retransmit timer */
            s->in_flight=n;
            s->snd_nxt+=(u32)n;
            s->last_send_tick=(u32)ticks();
        }
        return;
    }
    if(s->fin_sent==1){
        /* FIN queued after data drained */
        if(tcp_send_segment(s,TCP_FIN|TCP_ACK,s->snd_nxt,s->rcv_nxt,
                            NULL,0)==0||1){
            s->snd_nxt+=1;
            s->fin_sent=2;
            s->last_send_tick=(u32)ticks();
            if(s->state==TS_ESTABLISHED) s->state=TS_FIN_WAIT;
            else if(s->state==TS_CLOSE_WAIT) s->state=TS_LAST_ACK;
        }
    }
}
static void tcp_retransmit(struct socket*s){
    if(s->state==TS_SYN_SENT){
        tcp_send_segment(s,TCP_SYN,s->snd_una,0,NULL,0);
        s->last_send_tick=(u32)ticks();
        return;
    }
    if(s->state==TS_SYN_RCVD){
        tcp_send_segment(s,TCP_SYN|TCP_ACK,s->snd_una,s->rcv_nxt,NULL,0);
        s->last_send_tick=(u32)ticks();
        return;
    }
    if(s->in_flight>0){
        tcp_send_segment(s,TCP_ACK|TCP_PSH,s->snd_una,s->rcv_nxt,
                         s->tx_buf,s->in_flight);
        s->last_send_tick=(u32)ticks();
        return;
    }
    if(s->fin_sent==2&&s->snd_una<s->snd_nxt){
        tcp_send_segment(s,TCP_FIN|TCP_ACK,s->snd_nxt-1,s->rcv_nxt,NULL,0);
        s->last_send_tick=(u32)ticks();
    }
}
static void connect_respond(int status){
    struct pending_req*r=&S->connect_req;
    if(!r->active) return;
    r->active=0;
    struct net_msg resp;
    smemset(&resp,0,sizeof resp);
    resp.op=NET_OP_SOCK_CONNECT|0x80;
    resp.req_id=r->req_id;
    resp.sock=(signed char)r->sock;
    resp.status=(short)status;
    sys3(SYS_IPC_SEND,r->sender,(int)&resp,
         (int)(sizeof resp-sizeof resp.data));
}
static void accept_respond(int status,int child){
    struct pending_req*r=&S->accept_req;
    if(!r->active) return;
    r->active=0;
    struct net_msg resp;
    smemset(&resp,0,sizeof resp);
    resp.op=NET_OP_SOCK_ACCEPT|0x80;
    resp.req_id=r->req_id;
    resp.sock=(signed char)child;
    resp.status=(short)status;
    if(child>=0&&child<MAX_SOCKS){
        resp.addr=S->socks[child].remote_ip;
        resp.port=S->socks[child].remote_port;
    }
    sys3(SYS_IPC_SEND,r->sender,(int)&resp,
         (int)(sizeof resp-sizeof resp.data));
}
static struct socket*tcp_find(u16 local_port,u32 remote_ip,u16 remote_port){
    for(int i=0;i<MAX_SOCKS;i++){
        struct socket*s=&S->socks[i];
        if(s->used&&s->proto==1&&s->local_port==local_port&&
           s->state!=TS_LISTEN&&s->remote_ip==remote_ip&&
           s->remote_port==remote_port)
            return s;
    }
    return NULL;
}
static void tcp_handle(u32 src_ip,const u8*seg,int len){
    if(len<20){ S->dropped++; return; }
    if(pseudo_checksum(src_ip,S->ip,IP_TCP,seg,len)!=0){
        S->dropped++;
        return;
    }
    u16 src_port=rd16(seg),dst_port=rd16(seg+2);
    u32 seq=rd32(seg+4),ack=rd32(seg+8);
    int hdr_len=(seg[12]>>4)*4;
    if(hdr_len<20||hdr_len>len){ S->dropped++; return; }
    u8 flags=seg[13];
    const u8*data=seg+hdr_len;
    int data_len=len-hdr_len;

    struct socket*s=tcp_find(dst_port,src_ip,src_port);
    if(!s){
        struct socket*listener=sock_by_port(1,dst_port);
        if(listener&&listener->state==TS_LISTEN&&(flags&TCP_SYN)&&
           !(flags&TCP_ACK)){
            struct socket*child=sock_alloc();
            if(!child){ S->dropped++; return; }
            child->proto=1;
            child->owner=listener->owner;
            child->local_port=dst_port;
            child->remote_ip=src_ip;
            child->remote_port=src_port;
            child->state=TS_SYN_RCVD;
            child->parent=sock_index(listener);
            child->snd_una=rand_next()&0xFFFFFF;
            child->snd_nxt=child->snd_una+1;
            child->rcv_nxt=seq+1;
            child->last_send_tick=(u32)ticks();
            listener->accept_child=sock_index(child);
            tcp_send_segment(child,TCP_SYN|TCP_ACK,child->snd_una,
                             child->rcv_nxt,NULL,0);
            return;
        }
        if(!(flags&TCP_RST)){
            /* RST for unknown connection */
            struct socket tmp;
            smemset(&tmp,0,sizeof tmp);
            tmp.local_port=dst_port;
            tmp.remote_ip=src_ip;
            tmp.remote_port=src_port;
            tcp_send_segment(&tmp,TCP_RST|TCP_ACK,
                             (flags&TCP_ACK)?ack:0,seq+1,NULL,0);
        }
        return;
    }
    if(flags&TCP_RST){
        int idx=sock_index(s);
        if(S->connect_req.active&&S->connect_req.sock==idx)
            connect_respond(-2);
        sock_free(s);
        return;
    }
    if(s->state==TS_SYN_SENT){
        if((flags&(TCP_SYN|TCP_ACK))==(TCP_SYN|TCP_ACK)&&
           ack==s->snd_una+1){
            s->rcv_nxt=seq+1;
            s->snd_una=ack;
            s->state=TS_ESTABLISHED;
            tcp_send_segment(s,TCP_ACK,s->snd_nxt,s->rcv_nxt,NULL,0);
            if(S->connect_req.active&&
               S->connect_req.sock==sock_index(s))
                connect_respond(0);
            tcp_output(s);
        }
        return;
    }
    if(s->state==TS_SYN_RCVD){
        if((flags&TCP_ACK)&&ack==s->snd_una+1){
            s->snd_una=ack;
            s->state=TS_ESTABLISHED;
            struct socket*parent=
                (s->parent>=0)?&S->socks[s->parent]:NULL;
            if(parent&&S->accept_req.active&&
               S->accept_req.sock==s->parent){
                parent->accept_child=-1;
                accept_respond(0,sock_index(s));
            }
        }
        return;
    }
    /* established and closing states */
    if(flags&TCP_ACK){
        if((i32)(ack-s->snd_una)>0&&(i32)(ack-s->snd_nxt)<=0){
            int acked=(int)(ack-s->snd_una);
            s->snd_una=ack;
            if(s->in_flight>0){
                int consume=acked<s->in_flight?acked:s->in_flight;
                /* FIN ack consumes 1 beyond data */
                if(consume>0){
                    int remain=s->tx_len-consume;
                    if(remain>0){
                        for(int i=0;i<remain;i++)
                            s->tx_buf[i]=s->tx_buf[i+consume];
                    }
                    s->tx_len=remain>0?remain:0;
                    s->in_flight-=consume;
                }
            }
            s->rto=50;
            if(s->state==TS_FIN_WAIT&&s->snd_una==s->snd_nxt&&
               s->peer_fin){
                sock_free(s);
                return;
            }
            if(s->state==TS_LAST_ACK&&s->snd_una==s->snd_nxt){
                sock_free(s);
                return;
            }
            tcp_output(s);
        }
    }
    if(data_len>0){
        if(seq==s->rcv_nxt){
            int space=TCP_RX_SIZE-s->rx_len;
            int n=data_len>space?space:data_len;
            if(n>0){
                smemcpy(s->rx_buf+s->rx_len,data,(u32)n);
                s->rx_len+=n;
                s->rcv_nxt+=(u32)n;
            }
            tcp_send_segment(s,TCP_ACK,s->snd_nxt,s->rcv_nxt,NULL,0);
        } else {
            /* out of order: duplicate ACK */
            tcp_send_segment(s,TCP_ACK,s->snd_nxt,s->rcv_nxt,NULL,0);
        }
    }
    if(flags&TCP_FIN){
        if(seq+(u32)data_len==s->rcv_nxt||s->peer_fin){
            if(!s->peer_fin){
                s->peer_fin=1;
                s->rcv_nxt+=1;
            }
            tcp_send_segment(s,TCP_ACK,s->snd_nxt,s->rcv_nxt,NULL,0);
            if(s->state==TS_ESTABLISHED) s->state=TS_CLOSE_WAIT;
            else if(s->state==TS_FIN_WAIT){
                if(s->snd_una==s->snd_nxt) sock_free(s);
                else s->state=TS_TIME_WAIT;
            }
        }
    }
}

/* ---------------- IPv4 receive ---------------- */
void ip_handle(const u8*pkt,int len){
    if(len<20){ S->dropped++; return; }
    if((pkt[0]>>4)!=4){ S->dropped++; return; }
    int ihl=(pkt[0]&0x0F)*4;
    if(ihl<20||ihl>len){ S->dropped++; return; }
    int total=rd16(pkt+2);
    if(total<ihl||total>len){ S->dropped++; return; }
    if(checksum(pkt,ihl)!=0){ S->dropped++; return; }
    if(rd16(pkt+6)&0x3FFF){ S->dropped++; return; }  /* fragments */
    u32 src=rd32(pkt+12),dst=rd32(pkt+16);
    if(S->ip&&dst!=S->ip&&dst!=0xFFFFFFFFu&&
       dst!=(S->ip|~S->mask)){
        S->dropped++;
        return;
    }
    const u8*payload=pkt+ihl;
    int payload_len=total-ihl;
    switch(pkt[9]){
        case IP_ICMP: icmp_handle(src,payload,payload_len); break;
        case IP_UDP: udp_handle(src,payload,payload_len); break;
        case IP_TCP: tcp_handle(src,payload,payload_len); break;
        default: S->dropped++; break;
    }
}
static void frame_handle(const u8*frame,int len){
    if(len<14){ S->dropped++; return; }
    S->rx_frames++;
    S->rx_bytes+=(u32)len;
    u16 type=rd16(frame+12);
    if(type==ETH_ARP) arp_handle(frame+14,len-14);
    else if(type==ETH_IP) ip_handle(frame+14,len-14);
    else S->dropped++;
}

/* ---------------- manager IPC protocol ---------------- */
static void respond(struct net_msg*req,int status,const void*data,int len,
                    u32 addr,u16 port){
    struct net_msg resp;
    smemset(&resp,0,sizeof resp);
    resp.op=(unsigned char)(req->op|0x80);
    resp.sock=req->sock;
    resp.req_id=req->req_id;
    resp.status=(short)status;
    resp.addr=addr;
    resp.port=port;
    if(data&&len>0){
        if(len>1024) len=1024;
        smemcpy(resp.data,data,(u32)len);
        resp.len=(u16)len;
    }
    sys3(SYS_IPC_SEND,S->manager_pid,(int)&resp,
         (int)(sizeof resp-sizeof resp.data+resp.len));
}
static int append_text(char*buf,int cap,int pos,const char*s){
    while(*s&&pos<cap-1) buf[pos++]=*s++;
    buf[pos]=0;
    return pos;
}
static int append_int(char*buf,int cap,int pos,int v){
    char tmp[16];
    int i=0;
    if(v<0){ pos=append_text(buf,cap,pos,"-"); v=-v; }
    if(v==0) return append_text(buf,cap,pos,"0");
    while(v){ tmp[i++]=(char)('0'+v%10); v/=10; }
    while(i>0&&pos<cap-1) buf[pos++]=tmp[--i];
    buf[pos]=0;
    return pos;
}
static int append_ip(char*buf,int cap,int pos,u32 ip){
    pos=append_int(buf,cap,pos,(int)(ip>>24));
    pos=append_text(buf,cap,pos,".");
    pos=append_int(buf,cap,pos,(int)((ip>>16)&255));
    pos=append_text(buf,cap,pos,".");
    pos=append_int(buf,cap,pos,(int)((ip>>8)&255));
    pos=append_text(buf,cap,pos,".");
    pos=append_int(buf,cap,pos,(int)(ip&255));
    return pos;
}
static void handle_msg(struct net_msg*m,int sender){
    S->manager_pid=sender;
    switch(m->op){
        case NET_OP_PING:
            respond(m,0,"pong",4,0,0);
            break;
        case NET_OP_STATUS: {
            struct net_status st;
            smemset(&st,0,sizeof st);
            smemcpy(st.mac,S->mac,6);
            st.dhcp_state=(unsigned char)S->dhcp_state;
            st.link_up=(unsigned char)S->link_present;
            st.ip=S->ip; st.mask=S->mask;
            st.gateway=S->gateway; st.dns=S->dns;
            st.lease_secs=S->lease_secs;
            st.tx_frames=S->tx_frames; st.rx_frames=S->rx_frames;
            st.tx_bytes=S->tx_bytes; st.rx_bytes=S->rx_bytes;
            st.dropped=S->dropped;
            for(int i=0;i<8;i++) if(S->arp[i].valid) st.arp_entries++;
            for(int i=0;i<MAX_SOCKS;i++) if(S->socks[i].used){
                st.sockets_open++;
                if(S->socks[i].proto==1&&
                   S->socks[i].state==TS_ESTABLISHED)
                    st.tcp_conns++;
            }
            respond(m,0,&st,sizeof st,0,0);
            break;
        }
        case NET_OP_DHCP:
            dhcp_start();
            respond(m,0,NULL,0,0,0);
            break;
        case NET_OP_DNS: {
            if(S->dns_req.active){ respond(m,-6,NULL,0,0,0); break; }
            struct pending_req*r=&S->dns_req;
            smemset(r,0,sizeof *r);
            r->active=1;
            r->sender=sender;
            r->req_id=m->req_id;
            r->addr=m->addr;
            r->port=m->port;
            int n=m->len<95?m->len:95;
            smemcpy(r->name,m->data,(u32)n);
            r->name[n]=0;
            r->deadline=(u32)ticks()+400;
            r->next_try=(u32)ticks();
            dns_send_query();
            break;
        }
        case NET_OP_PING_HOST: {
            if(S->ping_req.active){ respond(m,-6,NULL,0,0,0); break; }
            struct pending_req*r=&S->ping_req;
            smemset(r,0,sizeof *r);
            r->active=1;
            r->sender=sender;
            r->req_id=m->req_id;
            r->addr=m->addr;
            r->deadline=(u32)ticks()+400;
            r->next_try=(u32)ticks();
            ping_send(m->addr);
            break;
        }
        case NET_OP_SOCK_CREATE: {
            struct socket*s=sock_alloc();
            if(!s){ respond(m,-6,NULL,0,0,0); break; }
            s->proto=m->aux;
            s->owner=(int)m->addr;      /* owner pid passed in addr */
            s->state=TS_CLOSED;
            m->sock=(signed char)sock_index(s);
            respond(m,0,NULL,0,0,0);
            break;
        }
        case NET_OP_SOCK_BIND: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used){ respond(m,-2,NULL,0,0,0); break; }
            if(sock_by_port(s->proto,m->port)&&
               sock_by_port(s->proto,m->port)!=s){
                respond(m,-6,NULL,0,0,0);
                break;
            }
            s->local_port=m->port;
            respond(m,0,NULL,0,0,0);
            break;
        }
        case NET_OP_SOCK_LISTEN: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used||s->proto!=1||!s->local_port){
                respond(m,-2,NULL,0,0,0);
                break;
            }
            s->state=TS_LISTEN;
            respond(m,0,NULL,0,0,0);
            break;
        }
        case NET_OP_SOCK_ACCEPT: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used||s->state!=TS_LISTEN){
                respond(m,-2,NULL,0,0,0);
                break;
            }
            if(s->accept_child>=0&&
               S->socks[s->accept_child].state==TS_ESTABLISHED){
                int child=s->accept_child;
                s->accept_child=-1;
                m->sock=(signed char)child;
                respond(m,0,NULL,0,S->socks[child].remote_ip,
                        S->socks[child].remote_port);
                break;
            }
            if(S->accept_req.active){ respond(m,-6,NULL,0,0,0); break; }
            struct pending_req*r=&S->accept_req;
            smemset(r,0,sizeof *r);
            r->active=1;
            r->sender=sender;
            r->req_id=m->req_id;
            r->sock=m->sock;
            r->deadline=(u32)ticks()+(m->aux?m->aux:1000);
            break;
        }
        case NET_OP_SOCK_CONNECT: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used||s->proto!=1){ respond(m,-2,NULL,0,0,0); break; }
            if(S->connect_req.active){ respond(m,-6,NULL,0,0,0); break; }
            if(!s->local_port) s->local_port=ephemeral_port();
            s->remote_ip=m->addr;
            s->remote_port=m->port;
            s->snd_una=rand_next()&0xFFFFFF;
            s->snd_nxt=s->snd_una+1;
            s->state=TS_SYN_SENT;
            s->last_send_tick=(u32)ticks();
            struct pending_req*r=&S->connect_req;
            smemset(r,0,sizeof *r);
            r->active=1;
            r->sender=sender;
            r->req_id=m->req_id;
            r->sock=m->sock;
            r->deadline=(u32)ticks()+600;
            tcp_send_segment(s,TCP_SYN,s->snd_una,0,NULL,0);
            break;
        }
        case NET_OP_SOCK_SEND: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used){ respond(m,-2,NULL,0,0,0); break; }
            if(s->proto==2){
                int rc=udp_send_raw(s->remote_ip,
                                    s->local_port?s->local_port:
                                        (s->local_port=ephemeral_port()),
                                    s->remote_port,m->data,m->len);
                respond(m,rc==0?m->len:rc,NULL,0,0,0);
                break;
            }
            if(s->state!=TS_ESTABLISHED&&s->state!=TS_CLOSE_WAIT){
                respond(m,-2,NULL,0,0,0);
                break;
            }
            int space=TCP_TX_SIZE-s->tx_len;
            int n=m->len>space?space:m->len;
            if(n>0){
                smemcpy(s->tx_buf+s->tx_len,m->data,(u32)n);
                s->tx_len+=n;
                tcp_output(s);
            }
            respond(m,n,NULL,0,0,0);
            break;
        }
        case NET_OP_SOCK_SENDTO: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used||s->proto!=2){ respond(m,-2,NULL,0,0,0); break; }
            if(!s->local_port) s->local_port=ephemeral_port();
            int rc=udp_send_raw(m->addr,s->local_port,m->port,
                                m->data,m->len);
            respond(m,rc==0?m->len:rc,NULL,0,0,0);
            break;
        }
        case NET_OP_SOCK_RECV:
        case NET_OP_SOCK_RECVFROM: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used){ respond(m,-2,NULL,0,0,0); break; }
            int max=m->aux?m->aux:1024;
            if(max>1024) max=1024;
            if(s->proto==2){
                if(s->udp_count==0){ respond(m,0,NULL,0,0,0); break; }
                int slot=s->udp_tail;
                int n=s->udp_len[slot]>max?max:s->udp_len[slot];
                u32 from=s->udp_from[slot];
                u16 from_port=s->udp_from_port[slot];
                respond(m,n,s->udp_data[slot],n,from,from_port);
                s->udp_tail=(s->udp_tail+1)%UDP_QUEUE;
                s->udp_count--;
                break;
            }
            if(s->rx_len>0){
                int n=s->rx_len>max?max:s->rx_len;
                respond(m,n,s->rx_buf,n,s->remote_ip,s->remote_port);
                int remain=s->rx_len-n;
                for(int i=0;i<remain;i++) s->rx_buf[i]=s->rx_buf[i+n];
                s->rx_len=remain;
                tcp_send_segment(s,TCP_ACK,s->snd_nxt,s->rcv_nxt,NULL,0);
            } else if(s->peer_fin||s->state==TS_CLOSE_WAIT||
                      s->state==TS_TIME_WAIT){
                respond(m,-1,NULL,0,0,0);       /* EOF */
            } else {
                respond(m,0,NULL,0,0,0);
            }
            break;
        }
        case NET_OP_SOCK_CLOSE: {
            struct socket*s=(m->sock>=0&&m->sock<MAX_SOCKS)?
                            &S->socks[m->sock]:NULL;
            if(!s||!s->used){ respond(m,0,NULL,0,0,0); break; }
            if(s->proto==1&&(s->state==TS_ESTABLISHED||
                             s->state==TS_CLOSE_WAIT)){
                if(!s->fin_sent) s->fin_sent=1;
                s->owner=-1;
                s->close_tick=(u32)ticks();
                tcp_output(s);
                if(s->state==TS_CLOSE_WAIT&&s->fin_sent==2)
                    s->state=TS_LAST_ACK;
            } else {
                sock_free(s);
            }
            respond(m,0,NULL,0,0,0);
            break;
        }
        case NET_OP_SOCKETS: {
            char buf[1024];
            int pos=0;
            buf[0]=0;
            for(int i=0;i<MAX_SOCKS;i++){
                struct socket*s=&S->socks[i];
                if(!s->used) continue;
                pos=append_text(buf,sizeof buf,pos,"  sock ");
                pos=append_int(buf,sizeof buf,pos,i);
                pos=append_text(buf,sizeof buf,pos,
                                s->proto==1?" tcp ":" udp ");
                pos=append_ip(buf,sizeof buf,pos,S->ip);
                pos=append_text(buf,sizeof buf,pos,":");
                pos=append_int(buf,sizeof buf,pos,s->local_port);
                pos=append_text(buf,sizeof buf,pos," -> ");
                pos=append_ip(buf,sizeof buf,pos,s->remote_ip);
                pos=append_text(buf,sizeof buf,pos,":");
                pos=append_int(buf,sizeof buf,pos,s->remote_port);
                pos=append_text(buf,sizeof buf,pos," state ");
                pos=append_int(buf,sizeof buf,pos,s->state);
                pos=append_text(buf,sizeof buf,pos," owner ");
                pos=append_int(buf,sizeof buf,pos,s->owner);
                pos=append_text(buf,sizeof buf,pos,"\n");
            }
            if(pos==0) pos=append_text(buf,sizeof buf,pos,
                                       "  (no open sockets)\n");
            respond(m,0,buf,pos,0,0);
            break;
        }
        case NET_OP_ROUTES: {
            char buf[512];
            int pos=0;
            buf[0]=0;
            pos=append_text(buf,sizeof buf,pos,"  ");
            pos=append_ip(buf,sizeof buf,pos,S->ip&S->mask);
            pos=append_text(buf,sizeof buf,pos,"/");
            int bits=0;
            for(int i=0;i<32;i++) if(S->mask&(1u<<i)) bits++;
            pos=append_int(buf,sizeof buf,pos,bits);
            pos=append_text(buf,sizeof buf,pos," dev ");
            pos=append_text(buf,sizeof buf,pos,
                            S->link_virtio?"virtio0":"e1000");
            pos=append_text(buf,sizeof buf,pos," src ");
            pos=append_ip(buf,sizeof buf,pos,S->ip);
            pos=append_text(buf,sizeof buf,pos,"\n  default via ");
            pos=append_ip(buf,sizeof buf,pos,S->gateway);
            pos=append_text(buf,sizeof buf,pos," dev ");
            pos=append_text(buf,sizeof buf,pos,
                            S->link_virtio?"virtio0":"e1000");
            pos=append_text(buf,sizeof buf,pos,"\n  dns ");
            pos=append_ip(buf,sizeof buf,pos,S->dns);
            pos=append_text(buf,sizeof buf,pos,"\n");
            respond(m,0,buf,pos,0,0);
            break;
        }
        case NET_OP_ARP: {
            char buf[512];
            int pos=0;
            buf[0]=0;
            for(int i=0;i<8;i++){
                if(!S->arp[i].valid) continue;
                pos=append_text(buf,sizeof buf,pos,"  ");
                pos=append_ip(buf,sizeof buf,pos,S->arp[i].ip);
                pos=append_text(buf,sizeof buf,pos," at ");
                for(int j=0;j<6;j++){
                    const char*hex="0123456789abcdef";
                    char tmp[4]={hex[S->arp[i].mac[j]>>4],
                                 hex[S->arp[i].mac[j]&15],
                                 j<5?':':0,0};
                    pos=append_text(buf,sizeof buf,pos,tmp);
                }
                pos=append_text(buf,sizeof buf,pos,"\n");
            }
            if(pos==0) pos=append_text(buf,sizeof buf,pos,
                                       "  (arp cache empty)\n");
            respond(m,0,buf,pos,0,0);
            break;
        }
        default:
            respond(m,-1,NULL,0,0,0);
            break;
    }
}

/* ---------------- timers ---------------- */
static void timers(void){
    u32 now=(u32)ticks();
    if(S->dhcp_state==1&&(i32)(now-S->dhcp_deadline)>=0){
        if(++S->dhcp_retries>=3) dhcp_static_fallback();
        else {
            S->dhcp_deadline=now+300;
            dhcp_send(1,0,0,1);
        }
    }
    if(S->dhcp_state==2&&S->lease_secs>0&&
       now-S->lease_start>S->lease_secs*50){
        /* renew at half lease */
        S->lease_start=now;
        dhcp_send(3,S->ip,S->dhcp_server,0);
    }
    if(S->dns_req.active){
        if((i32)(now-S->dns_req.deadline)>=0) dns_respond(-2,0);
        else if((i32)(now-S->dns_req.next_try)>=100){
            S->dns_req.next_try=now;
            dns_send_query();
        }
    }
    if(S->ping_req.active){
        if((i32)(now-S->ping_req.deadline)>=0){
            struct pending_req*r=&S->ping_req;
            r->active=0;
            struct net_msg resp;
            smemset(&resp,0,sizeof resp);
            resp.op=NET_OP_PING_HOST|0x80;
            resp.req_id=r->req_id;
            resp.status=-2;
            sys3(SYS_IPC_SEND,r->sender,(int)&resp,
                 (int)(sizeof resp-sizeof resp.data));
        } else if((i32)(now-S->ping_req.next_try)>=60){
            S->ping_req.next_try=now;
            ping_send(S->ping_req.addr);
        }
    }
    if(S->connect_req.active&&
       (i32)(now-S->connect_req.deadline)>=0){
        int idx=S->connect_req.sock;
        connect_respond(-2);
        if(idx>=0&&idx<MAX_SOCKS&&S->socks[idx].used)
            sock_free(&S->socks[idx]);
    }
    if(S->accept_req.active&&
       (i32)(now-S->accept_req.deadline)>=0)
        accept_respond(-2,-1);
    for(int i=0;i<MAX_SOCKS;i++){
        struct socket*s=&S->socks[i];
        if(!s->used||s->proto!=1) continue;
        int needs_retransmit=
            s->state==TS_SYN_SENT||s->state==TS_SYN_RCVD||
            s->in_flight>0||(s->fin_sent==2&&s->snd_una<s->snd_nxt);
        if(needs_retransmit&&(i32)(now-s->last_send_tick)>=s->rto){
            tcp_retransmit(s);
            if(s->rto<400) s->rto*=2;
        }
        if((s->state==TS_FIN_WAIT||s->state==TS_LAST_ACK||
            s->state==TS_TIME_WAIT)&&s->close_tick&&
           now-s->close_tick>1000)
            sock_free(s);
        if(s->state==TS_ESTABLISHED||s->state==TS_CLOSE_WAIT)
            tcp_output(s);
    }
}

__attribute__((section(".text._start")))
void _start(void){
    smemset(S,0,sizeof *S);
    S->manager_pid=-1;
    S->next_ephemeral=49152;
    S->rng=0x4E4F454Du^(u32)ticks();
    for(int i=0;i<MAX_SOCKS;i++){
        S->socks[i].accept_child=-1;
        S->socks[i].parent=-1;
    }
    struct net_link_info info;
    if(sys3(SYS_NET_LINK,(int)&info,0,0)!=0||!info.present){
        print("[net] no network device; service idle\n");
        for(;;) sleep_ticks(100);
    }
    smemcpy(S->mac,info.mac,6);
    S->link_present=1;
    S->link_virtio=info.virtio;
    print("[net] service ready: ");
    print(info.virtio?"virtio-net":"e1000");
    print(" mac ");
    for(int i=0;i<6;i++){
        const char*hex="0123456789abcdef";
        char tmp[4]={hex[S->mac[i]>>4],hex[S->mac[i]&15],i<5?':':0,0};
        print(tmp);
    }
    print("\n");
    dhcp_start();
    for(;;){
        int did_work=0;
        if(S->loopback_len){
            int ln=S->loopback_len;
            smemcpy(S->frame_rx,S->loopback,(u32)ln);
            S->loopback_len=0;
            ip_handle(S->frame_rx,ln);
            did_work=1;
        }
        int n;
        while((n=sys3(SYS_NET_FRAME_RECV,(int)S->frame_rx,
                      sizeof S->frame_rx,0))>0){
            frame_handle(S->frame_rx,n);
            did_work=1;
        }
        int mlen=sys3(SYS_IPC_RECV,(int)&S->msg,sizeof S->msg,0);
        if(mlen>0){
            int sender=sys0(SYS_IPC_SENDER);
            handle_msg(&S->msg,sender);
            did_work=1;
        }
        timers();
        if(!did_work) sleep_ticks(1);
    }
}
