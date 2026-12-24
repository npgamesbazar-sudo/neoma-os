/* VirtIO network driver (legacy PCI interface, transitional device).
 *
 * Real virtqueues: descriptor table + available/used rings in identity-
 * mapped kernel memory (physical == virtual), pre-posted RX buffers,
 * synchronous TX with completion polling, IRQ handler that reads the
 * ISR and counts interrupts. The driver exposes raw Ethernet frames
 * only through syscalls restricted to the net-service principal; the
 * protocol stack lives in that isolated ring-3 cell, never here.
 *
 * Feature negotiation accepts MAC + STATUS only. Checksum/GSO/mergeable
 * RX buffers are deliberately not negotiated, so every frame carries a
 * plain 10-byte virtio_net_hdr and the service stack checksums itself. */
#include "kernel.h"
#include "syscall.h"

#define VIRTIO_VENDOR 0x1AF4
#define VIRTIO_NET_LEGACY 0x1000
#define VIRTIO_NET_MODERN 0x1041

#define VREG_FEATURES   0x00
#define VREG_GUEST_FEAT 0x04
#define VREG_QUEUE_ADDR 0x08
#define VREG_QUEUE_SIZE 0x0C
#define VREG_QUEUE_SEL  0x0E
#define VREG_QUEUE_NOTIFY 0x10
#define VREG_STATUS     0x12
#define VREG_ISR        0x13
#define VREG_CONFIG     0x14

#define VSTATUS_ACK     1
#define VSTATUS_DRIVER  2
#define VSTATUS_DRIVER_OK 4
#define VSTATUS_FEATURES_OK 8

#define VNET_F_MAC    (1u<<5)
#define VNET_F_STATUS (1u<<16)
#define VNET_HDR_LEN 10
#define FRAME_MAX 1518
#define RX_BUFS 24
#define TX_BUFS 8
#define QUEUE_MEM 16384

struct vq_desc {
    u32 addr_lo, addr_hi;
    u32 len;
    u16 flags, next;
} __attribute__((packed));
struct vq_used_elem { u32 id, len; } __attribute__((packed));

struct virtqueue {
    u8 *mem;
    int size;
    struct vq_desc *desc;
    volatile u16 *avail_flags, *avail_idx, *avail_ring;
    volatile u16 *used_flags, *used_idx;
    struct vq_used_elem *used_ring;
    u16 avail_shadow;           /* next avail slot to publish */
    u16 used_shadow;            /* next used slot to consume */
};

static int vio_present;
static u16 vio_io;
static u8 vio_bus, vio_dev, vio_func;
static u8 vio_mac[6];
static int vio_irq=-1;
static u32 vio_features;
static struct virtqueue rxq, txq;
static u8 rx_queue_mem[QUEUE_MEM] __attribute__((aligned(4096)));
static u8 tx_queue_mem[QUEUE_MEM] __attribute__((aligned(4096)));
static u8 rx_bufs[RX_BUFS][2048] __attribute__((aligned(16)));
static u8 tx_bufs[TX_BUFS][2048] __attribute__((aligned(16)));
static int tx_next;
static u32 stat_tx_packets, stat_rx_packets, stat_tx_bytes, stat_rx_bytes;
static u32 stat_irqs;
static volatile int rx_pending;

static void barrier(void){ __asm__ volatile("":::"memory"); }

static int queue_setup(struct virtqueue*q,int index,u8*mem){
    outw(vio_io+VREG_QUEUE_SEL,(u16)index);
    int size=inw(vio_io+VREG_QUEUE_SIZE);
    if(size<=0||size>256) return -1;
    memset(mem,0,QUEUE_MEM);
    q->mem=mem;
    q->size=size;
    q->desc=(struct vq_desc*)mem;
    u32 avail_off=16*(u32)size;
    q->avail_flags=(volatile u16*)(mem+avail_off);
    q->avail_idx=(volatile u16*)(mem+avail_off+2);
    q->avail_ring=(volatile u16*)(mem+avail_off+4);
    u32 used_off=(avail_off+6+2*(u32)size+4095)&~4095u;
    if(used_off+6+8*(u32)size>QUEUE_MEM) return -1;
    q->used_flags=(volatile u16*)(mem+used_off);
    q->used_idx=(volatile u16*)(mem+used_off+2);
    q->used_ring=(struct vq_used_elem*)(mem+used_off+4);
    q->avail_shadow=0;
    q->used_shadow=0;
    barrier();
    outl(vio_io+VREG_QUEUE_ADDR,(u32)mem>>12);
    return 0;
}
static void queue_notify(int index){
    barrier();
    outw(vio_io+VREG_QUEUE_NOTIFY,(u16)index);
}
static void rx_post(int desc_id){
    rxq.desc[desc_id].addr_lo=(u32)rx_bufs[desc_id%RX_BUFS];
    rxq.desc[desc_id].addr_hi=0;
    rxq.desc[desc_id].len=2048;
    rxq.desc[desc_id].flags=2;          /* WRITE: device fills it */
    rxq.desc[desc_id].next=0;
    barrier();
    rxq.avail_ring[rxq.avail_shadow%rxq.size]=(u16)desc_id;
    barrier();
    rxq.avail_shadow++;
    *rxq.avail_idx=rxq.avail_shadow;
}

int virtio_net_init(void){
    vio_present=0;
    if(pci_find(VIRTIO_VENDOR,VIRTIO_NET_LEGACY,&vio_bus,&vio_dev,&vio_func)!=0&&
       pci_find(VIRTIO_VENDOR,VIRTIO_NET_MODERN,&vio_bus,&vio_dev,&vio_func)!=0)
        return -1;
    u32 bar0=pci_read32(vio_bus,vio_dev,vio_func,0x10);
    if(!(bar0&1)) return -1;            /* legacy interface needs I/O BAR */
    vio_io=(u16)(bar0&~3u);
    u32 cmd=pci_read32(vio_bus,vio_dev,vio_func,0x04);
    pci_write32(vio_bus,vio_dev,vio_func,0x04,cmd|0x05); /* IO + bus master */
    u32 irq_line=pci_read32(vio_bus,vio_dev,vio_func,0x3C);
    vio_irq=(int)(irq_line&0xFF);
    if(vio_irq>15) vio_irq=-1;

    outb(vio_io+VREG_STATUS,0);         /* reset */
    outb(vio_io+VREG_STATUS,VSTATUS_ACK);
    outb(vio_io+VREG_STATUS,VSTATUS_ACK|VSTATUS_DRIVER);
    u32 device_features=inl(vio_io+VREG_FEATURES);
    vio_features=device_features&(VNET_F_MAC|VNET_F_STATUS);
    outl(vio_io+VREG_GUEST_FEAT,vio_features);
    outb(vio_io+VREG_STATUS,
         VSTATUS_ACK|VSTATUS_DRIVER|VSTATUS_FEATURES_OK);

    if(queue_setup(&rxq,0,rx_queue_mem)!=0) return -1;
    if(queue_setup(&txq,1,tx_queue_mem)!=0) return -1;

    if(vio_features&VNET_F_MAC){
        for(int i=0;i<6;i++) vio_mac[i]=inb(vio_io+VREG_CONFIG+i);
    } else {
        vio_mac[0]=0x52; vio_mac[1]=0x54; vio_mac[2]=0x00;
        vio_mac[3]=0x4E; vio_mac[4]=0x4F; vio_mac[5]=0x01;
    }

    for(int i=0;i<RX_BUFS&&i<rxq.size;i++) rx_post(i);
    outb(vio_io+VREG_STATUS,
         VSTATUS_ACK|VSTATUS_DRIVER|VSTATUS_FEATURES_OK|VSTATUS_DRIVER_OK);
    queue_notify(0);
    if(vio_irq>=0) irq_unmask(vio_irq);
    vio_present=1;
    return 0;
}
int virtio_present(void){ return vio_present; }

void net_irq_handler(int irq){
    if(!vio_present||irq!=vio_irq) return;
    u8 isr=inb(vio_io+VREG_ISR);        /* read clears interrupt */
    (void)isr;
    stat_irqs++;
    rx_pending=1;
}

int virtio_frame_send(const u8*frame,int len){
    if(!vio_present||len<14||len>FRAME_MAX) return -1;
    int id=tx_next;
    tx_next=(tx_next+1)%TX_BUFS;
    memset(tx_bufs[id],0,VNET_HDR_LEN);
    memcpy(tx_bufs[id]+VNET_HDR_LEN,frame,(size_t)len);
    txq.desc[id].addr_lo=(u32)tx_bufs[id];
    txq.desc[id].addr_hi=0;
    txq.desc[id].len=(u32)(VNET_HDR_LEN+len);
    txq.desc[id].flags=0;
    txq.desc[id].next=0;
    barrier();
    txq.avail_ring[txq.avail_shadow%txq.size]=(u16)id;
    barrier();
    txq.avail_shadow++;
    *txq.avail_idx=txq.avail_shadow;
    queue_notify(1);
    /* synchronous completion: wait for this descriptor in the used ring */
    for(int i=0;i<200000;i++){
        barrier();
        if(txq.used_shadow!=*txq.used_idx){
            struct vq_used_elem*e=&txq.used_ring[txq.used_shadow%txq.size];
            txq.used_shadow++;
            if((int)e->id==id){
                stat_tx_packets++;
                stat_tx_bytes+=(u32)len;
                return 0;
            }
        }
    }
    return -1;
}

int virtio_frame_recv(u8*buf,int max){
    if(!vio_present) return 0;
    barrier();
    if(rxq.used_shadow==*rxq.used_idx){
        rx_pending=0;
        return 0;
    }
    struct vq_used_elem*e=&rxq.used_ring[rxq.used_shadow%rxq.size];
    rxq.used_shadow++;
    int id=(int)e->id;
    int total=(int)e->len;
    int len=0;
    if(id>=0&&id<RX_BUFS&&total>VNET_HDR_LEN){
        len=total-VNET_HDR_LEN;
        if(len>max) len=max;
        memcpy(buf,rx_bufs[id]+VNET_HDR_LEN,(size_t)len);
        stat_rx_packets++;
        stat_rx_bytes+=(u32)len;
    }
    if(id>=0&&id<RX_BUFS) rx_post(id);
    queue_notify(0);
    return len;
}

void virtio_link_info(void*out){
    struct net_link_info*info=(struct net_link_info*)out;
    memset(info,0,sizeof *info);
    if(vio_present){
        memcpy(info->mac,vio_mac,6);
        info->present=1;
        info->virtio=1;
        info->tx_packets=stat_tx_packets;
        info->rx_packets=stat_rx_packets;
        info->tx_bytes=stat_tx_bytes;
        info->rx_bytes=stat_rx_bytes;
        info->irq_count=stat_irqs;
        info->queue_size=(u16)rxq.size;
        info->irq=(u8)(vio_irq<0?0:vio_irq);
        info->link_up=1;
        if(vio_features&VNET_F_STATUS){
            u16 status=inw(vio_io+VREG_CONFIG+6);
            info->link_up=(status&1)?1:0;
        }
    } else if(e1000_mac(info->mac)==0){
        info->present=1;
        info->virtio=0;
        info->link_up=1;
    }
}
