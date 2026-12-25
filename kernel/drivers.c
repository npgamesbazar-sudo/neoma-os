/* Drivers: PCI enumeration, ATA PIO disk, Intel e1000 network with ARP+ICMP.
 * Polling-mode v0 drivers - simple, auditable, and honest about it. IRQ-driven
 * virtio drivers are on the roadmap; these prove the hardware paths end to end. */
#include "kernel.h"

/* ---------------- PCI ---------------- */
struct pci_dev { u8 bus,dev,func,cls,sub; u16 vendor,device; u32 bar0; };
static struct pci_dev pci_devs[32];
static int pci_count;
static u32 pci_read(u8 bus,u8 dev,u8 func,u8 off){
    outl(0xCF8,0x80000000u|(bus<<16)|(dev<<11)|(func<<8)|(off&0xFC));
    return inl(0xCFC);
}
u32 pci_read32(u8 bus,u8 dev,u8 func,u8 off){ return pci_read(bus,dev,func,off); }
void pci_write32(u8 bus,u8 dev,u8 func,u8 off,u32 v);
static void pci_write(u8 bus,u8 dev,u8 func,u8 off,u32 v){
    outl(0xCF8,0x80000000u|(bus<<16)|(dev<<11)|(func<<8)|(off&0xFC));
    outl(0xCFC,v);
}
static u32 e1000_bar; static u8 e1000_bus,e1000_dev,e1000_func;
void pci_write32(u8 bus,u8 dev,u8 func,u8 off,u32 v){ pci_write(bus,dev,func,off,v); }
int pci_find(u16 vendor,u16 device,u8*bus,u8*dev,u8*func){
    for(int i=0;i<pci_count;i++)
        if(pci_devs[i].vendor==vendor&&pci_devs[i].device==device){
            *bus=pci_devs[i].bus; *dev=pci_devs[i].dev; *func=pci_devs[i].func;
            return 0;
        }
    return -1;
}
void pci_init(void){
    pci_count=0;
    for(int bus=0;bus<4;bus++) for(int dev=0;dev<32;dev++) for(int func=0;func<8;func++){
        u32 id=pci_read((u8)bus,(u8)dev,(u8)func,0);
        if((id&0xFFFF)==0xFFFF){ if(func==0) break; else continue; }
        u32 cls=pci_read((u8)bus,(u8)dev,(u8)func,0x08);
        if(pci_count<32){
            struct pci_dev*d=&pci_devs[pci_count++];
            d->bus=(u8)bus; d->dev=(u8)dev; d->func=(u8)func;
            d->vendor=(u16)id; d->device=(u16)(id>>16);
            d->cls=(u8)(cls>>24); d->sub=(u8)(cls>>16);
            d->bar0=pci_read((u8)bus,(u8)dev,(u8)func,0x10);
        }
        if((id&0xFFFF)==0x8086 && ((id>>16)==0x100E||(id>>16)==0x100F||(id>>16)==0x10D3)){
            e1000_bar=pci_read((u8)bus,(u8)dev,(u8)func,0x10)&~0xFu;
            e1000_bus=(u8)bus; e1000_dev=(u8)dev; e1000_func=(u8)func;
        }
        if(func==0){
            u32 hdr=pci_read((u8)bus,(u8)dev,0,0x0C);
            if(!((hdr>>16)&0x80)) break;   /* single-function device */
        }
    }
}
static const char *class_name(u8 cls){
    switch(cls){
        case 0x01: return "storage";
        case 0x02: return "network";
        case 0x03: return "display";
        case 0x04: return "multimedia";
        case 0x06: return "bridge";
        case 0x0C: return "serial bus";
        default:   return "device";
    }
}
void pci_print(void){
    kprintf("PCI devices (%d):\n",pci_count);
    for(int i=0;i<pci_count;i++){
        struct pci_dev*d=&pci_devs[i];
        kprintf("  %02x:%02x.%d  %04x:%04x  %-11s bar0=0x%x\n",
                d->bus,d->dev,d->func,d->vendor,d->device,class_name(d->cls),d->bar0);
    }
}

/* ---------------- ATA PIO disk (primary master) ---------------- */
#define ATA_IO 0x1F0
#define ATA_CTL 0x3F6
static char ata_model_str[44];
static u32 ata_sector_count;
/* Waits are bounded by wall time (5s of 100Hz ticks), not just poll
 * count: under emulation on a loaded host a cache flush (host fsync)
 * can outlast millions of port reads, and a spurious timeout here
 * fails diagnostics/installer mid-transfer (seen in CI). The poll
 * cap still bounds the wait if ticks are not advancing yet (early
 * boot, interrupts off). */
#define ATA_WAIT_TICKS 500
#define ATA_WAIT_POLLS 5000000
static int ata_wait_bsy(void){
    u32 deadline=ticks+ATA_WAIT_TICKS;
    for(int i=0;i<ATA_WAIT_POLLS;i++){
        u8 s=inb(ATA_IO+7);
        if(s==0xFF) return -1;              /* floating bus: no drive */
        if(!(s&0x80)) return 0;
        if((i&4095)==4095&&(int)(ticks-deadline)>=0) break;
    }
    return -1;
}
static int ata_wait_drq(void){
    u32 deadline=ticks+ATA_WAIT_TICKS;
    for(int i=0;i<ATA_WAIT_POLLS;i++){
        u8 s=inb(ATA_IO+7);
        if(s==0xFF) return -1;              /* floating bus: no drive */
        if(s&0x80){                         /* BSY: ERR/DRQ not valid yet;
                                               a stale ERR latched by the
                                               previous command (e.g. FLUSH)
                                               must not fail this transfer */
            if((i&4095)==4095&&(int)(ticks-deadline)>=0) break;
            continue;
        }
        if(s&0x01) return -1;               /* ERR */
        if(s&0x08) return 0;                /* DRQ set */
        if((i&4095)==4095&&(int)(ticks-deadline)>=0) break;
    }
    return -1;
}
int ata_init(void){
    ata_sector_count=0; ata_model_str[0]=0;
    outb(ATA_CTL,0x02);                     /* nIEN: polling only, no IRQ14 */
    outb(ATA_IO+6,0xA0);
    for(int i=0;i<4;i++) (void)inb(ATA_CTL);
    if(inb(ATA_IO+7)==0xFF) return storage_init();
    if(ata_wait_bsy()!=0) return storage_init();
    outb(ATA_IO+2,0); outb(ATA_IO+3,0); outb(ATA_IO+4,0); outb(ATA_IO+5,0);
    outb(ATA_IO+7,0xEC);                    /* IDENTIFY */
    for(int i=0;i<4;i++) (void)inb(ATA_CTL);
    if(inb(ATA_IO+7)==0) return storage_init();
    if(ata_wait_drq()!=0) return storage_init();
    u16 id[256];
    for(int i=0;i<256;i++) id[i]=inw(ATA_IO);
    int j=0;
    for(int i=27;i<47;i++){
        ata_model_str[j++]=(char)(id[i]>>8);
        ata_model_str[j++]=(char)(id[i]&0xFF);
    }
    ata_model_str[j]=0;
    while(j>0&&ata_model_str[j-1]==' ') ata_model_str[--j]=0;
    ata_sector_count=((u32)id[61]<<16)|id[60];
    if(ata_sector_count) return 0;
    return storage_init();
}
const char *ata_model(void){
    if(ata_model_str[0]) return ata_model_str;
    return storage_present()?storage_model():"(none)";
}
u32 ata_sectors(void){
    return ata_sector_count?ata_sector_count:storage_sectors(0);
}

/* PIO sector transfer via rep insw/outsw: pack loads move
 * 100k-800k sectors; a C word loop is 256 port ops with loop
 * overhead each (under TCG that dominated load time). */
static void ata_pio_read(u16*dst){
    u32 count=256;
    __asm__ volatile("cld; rep insw"
                     : "+D"(dst), "+c"(count)
                     : "d"((u16)ATA_IO) : "memory");
}
static void ata_pio_write(const u16*src){
    u32 count=256;
    __asm__ volatile("cld; rep outsw"
                     : "+S"(src), "+c"(count)
                     : "d"((u16)ATA_IO) : "memory");
}
static int ata_xfer_drive(int drive,u32 lba,u8 count,void*buf,int write){
    if(drive==0&&!ata_sector_count) return -1;
    u16 *p=(u16*)buf;
    /* Multi-sector READ (v1.6): one command per chunk instead of
     * per sector — pack loads are 100k-800k sectors and per-sector
     * commands dominated load time under TCG. Reads are idempotent,
     * so any failure falls through to the per-sector path below
     * (which re-reads the whole chunk). Writes stay per-sector:
     * sync/installer correctness over speed. Caller holds ata_lock. */
    if(!write&&count>1&&((lba+count)>>28)==(lba>>28)&&
       ata_wait_bsy()==0){
        outb(ATA_IO+6,(u8)((drive?0xF0:0xE0)|((lba>>24)&0x0F)));
        for(int i=0;i<4;i++) (void)inb(ATA_CTL);
        outb(ATA_IO+2,count);
        outb(ATA_IO+3,(u8)lba);
        outb(ATA_IO+4,(u8)(lba>>8));
        outb(ATA_IO+5,(u8)(lba>>16));
        outb(ATA_IO+7,0x20);               /* READ SECTORS */
        for(int i=0;i<4;i++) (void)inb(ATA_CTL);
        int ok=1;
        for(int s2=0;s2<count;s2++){
            if(ata_wait_drq()!=0){ ok=0; break; }
            ata_pio_read(p+s2*256);
        }
        if(ok) return 0;
        /* fall through: per-sector retry of the whole chunk */
    }
    for(int s=0;s<count;s++){
        u32 cur=lba+(u32)s;
        int ok=0;
        /* One retry per sector: transfers are idempotent (same LBA,
         * same data), and a transient ERR/timeout under emulation
         * must not abort a 32768-sector installer clone (seen in CI). */
        for(int attempt=0;attempt<2&&!ok;attempt++){
            if(ata_wait_bsy()!=0) continue;
            outb(ATA_IO+6,(u8)((drive?0xF0:0xE0)|((cur>>24)&0x0F)));
            for(int i=0;i<4;i++) (void)inb(ATA_CTL);
            outb(ATA_IO+2,1);
            outb(ATA_IO+3,(u8)cur);
            outb(ATA_IO+4,(u8)(cur>>8));
            outb(ATA_IO+5,(u8)(cur>>16));
            outb(ATA_IO+7,write?0x30:0x20);
            for(int i=0;i<4;i++) (void)inb(ATA_CTL);  /* 400ns: let BSY
                                                         assert before
                                                         polling status */
            if(ata_wait_drq()!=0) continue;
            if(write) ata_pio_write(p+s*256);
            else ata_pio_read(p+s*256);
            for(int i=0;i<4;i++) (void)inb(ATA_CTL);
            ok=1;
        }
        if(!ok) return -1;
    }
    if(write){
        int ok=0;
        for(int attempt=0;attempt<2&&!ok;attempt++){
            if(ata_wait_bsy()!=0) continue;
            outb(ATA_IO+7,0xE7);            /* FLUSH CACHE */
            for(int i=0;i<4;i++) (void)inb(ATA_CTL);
            ok=ata_wait_bsy()==0;
        }
        if(!ok) return -1;
    }
    return 0;
}
/* Disk lock: ATA PIO is a single register file shared by every task.
 * The background pack loader reads 64-sector chunks for minutes while
 * the shell/GUI may sync the object store; without serialization the
 * two transfers interleave register writes and the sync silently
 * lands nowhere (or on the wrong sectors) while reporting success.
 * Serialize every public transfer. Same owner/dead-steal pattern as
 * the console and net txn locks; reentrant per task; the releaser
 * yields when a waiter exists so a chunk-looping loader cannot
 * starve a sync. Early boot (no current task) is single-threaded. */
static int ata_owner=-1, ata_depth, ata_waiters;
static void ata_lock(void){
    if(!current_task) return;
    int me=current_task->id, queued=0;
    for(;;){
        u32 f=irq_save();
        if(ata_owner==-1||ata_owner==me||
           (ata_owner>=0&&ata_owner<MAX_TASKS&&
            (tasks[ata_owner].state==TASK_DEAD||
             tasks[ata_owner].state==TASK_UNUSED))){
            if(ata_owner!=me){ ata_owner=me; ata_depth=0; }
            ata_depth++;
            if(queued) ata_waiters--;
            irq_restore(f);
            return;
        }
        if(!queued){ queued=1; ata_waiters++; }
        irq_restore(f);
        yield();
    }
}
static void ata_unlock(void){
    if(!current_task||ata_owner!=current_task->id) return;
    if(--ata_depth>0) return;
    ata_owner=-1;
    if(ata_waiters) yield();
}
int ata_read(u32 lba,u8 count,void*buf){
    ata_lock();
    int rc=(!ata_sector_count&&storage_present())
        ? storage_read(0,lba,count,buf)
        : ata_xfer_drive(0,lba,count,buf,0);
    ata_unlock();
    return rc;
}
int ata_write(u32 lba,u8 count,const void*buf){
    ata_lock();
    int rc=(!ata_sector_count&&storage_present())
        ? storage_write(0,lba,count,buf)
        : ata_xfer_drive(0,lba,count,(void*)buf,1);
    ata_unlock();
    return rc;
}
int ata_read_drive(int drive,u32 lba,u8 count,void*buf){
    ata_lock();
    int rc=(!ata_sector_count&&storage_present())
        ? storage_read(drive,lba,count,buf)
        : ata_xfer_drive(drive,lba,count,buf,0);
    ata_unlock();
    return rc;
}
int ata_write_drive(int drive,u32 lba,u8 count,const void*buf){
    ata_lock();
    int rc=(!ata_sector_count&&storage_present())
        ? storage_write(drive,lba,count,buf)
        : ata_xfer_drive(drive,lba,count,(void*)buf,1);
    ata_unlock();
    return rc;
}
/* Probe the primary slave (installer target / update bundle disk).
 * Returns sector count, 0 when no slave disk is attached. */
u32 ata_slave_sectors(void){
    if(!ata_sector_count&&storage_present()) return storage_sectors(1);
    ata_lock();
    u32 sectors=0;
    outb(ATA_IO+6,0xB0);
    for(int i=0;i<4;i++) (void)inb(ATA_CTL);
    if(inb(ATA_IO+7)!=0xFF&&inb(ATA_IO+7)!=0&&ata_wait_bsy()==0){
        outb(ATA_IO+2,0); outb(ATA_IO+3,0); outb(ATA_IO+4,0); outb(ATA_IO+5,0);
        outb(ATA_IO+7,0xEC);
        for(int i=0;i<4;i++) (void)inb(ATA_CTL);
        if(inb(ATA_IO+7)!=0&&ata_wait_drq()==0){
            u16 id[256];
            for(int i=0;i<256;i++) id[i]=inw(ATA_IO);
            sectors=((u32)id[61]<<16)|id[60];
        }
    }
    ata_unlock();
    return sectors;
}

/* ---------------- e1000 network ---------------- */
static volatile u32 *nic;
static u8 mac[6];
static int nic_ready;
#define REG_CTRL 0x0000
#define REG_STATUS 0x0008
#define REG_IMC 0x00D8
#define REG_ICR 0x00C0
#define REG_RCTL 0x0100
#define REG_TCTL 0x0400
#define REG_TIPG 0x0410
#define REG_RDBAL 0x2800
#define REG_RDBAH 0x2804
#define REG_RDLEN 0x2808
#define REG_RDH 0x2810
#define REG_RDT 0x2818
#define REG_TDBAL 0x3800
#define REG_TDBAH 0x3804
#define REG_TDLEN 0x3808
#define REG_TDH 0x3810
#define REG_TDT 0x3818
#define REG_RAL 0x5400
#define REG_RAH 0x5404
#define RX_N 16
#define TX_N 8
struct rx_desc { u32 addr_lo,addr_hi; u16 len,csum; u8 status,errors; u16 special; } __attribute__((packed));
struct tx_desc { u32 addr_lo,addr_hi; u16 len; u8 cso,cmd,status,css; u16 special; } __attribute__((packed));
static struct rx_desc *rx_ring;
static struct tx_desc *tx_ring;
static u8 *rx_bufs[RX_N], *tx_bufs[TX_N];
static int rx_cur, tx_tail;

static u32 nic_read(u32 off){ return nic[off/4]; }
static void nic_write(u32 off,u32 v){ nic[off/4]=v; }

void net_init(void){
    nic_ready=0;
    if(!e1000_bar) return;
    /* enable memory space + bus mastering for DMA */
    u32 cmd=pci_read(e1000_bus,e1000_dev,e1000_func,0x04);
    pci_write(e1000_bus,e1000_dev,e1000_func,0x04,cmd|0x06);
    paging_map_mmio(e1000_bar);
    nic=(volatile u32*)e1000_bar;
    u32 ral=nic_read(REG_RAL), rah=nic_read(REG_RAH);
    mac[0]=(u8)ral; mac[1]=(u8)(ral>>8); mac[2]=(u8)(ral>>16); mac[3]=(u8)(ral>>24);
    mac[4]=(u8)rah; mac[5]=(u8)(rah>>8);
    if(!mac[0]&&!mac[1]&&!mac[2]&&!mac[3]&&!mac[4]&&!mac[5]) return;

    nic_write(REG_IMC,0xFFFFFFFF);          /* interrupts off: we poll */
    (void)nic_read(REG_ICR);
    nic_write(REG_CTRL,nic_read(REG_CTRL)|0x40);   /* SLU: link up */

    rx_ring=kmalloc_aligned(sizeof(struct rx_desc)*RX_N,16);
    tx_ring=kmalloc_aligned(sizeof(struct tx_desc)*TX_N,16);
    if(!rx_ring||!tx_ring) return;
    memset(rx_ring,0,sizeof(struct rx_desc)*RX_N);
    memset(tx_ring,0,sizeof(struct tx_desc)*TX_N);
    for(int i=0;i<RX_N;i++){
        rx_bufs[i]=kmalloc(2048);
        rx_ring[i].addr_lo=(u32)rx_bufs[i];
    }
    for(int i=0;i<TX_N;i++){
        tx_bufs[i]=kmalloc(2048);
        tx_ring[i].addr_lo=(u32)tx_bufs[i];
    }
    nic_write(REG_RDBAL,(u32)rx_ring); nic_write(REG_RDBAH,0);
    nic_write(REG_RDLEN,sizeof(struct rx_desc)*RX_N);
    nic_write(REG_RDH,0); nic_write(REG_RDT,RX_N-1);
    nic_write(REG_RCTL,(1<<1)|(1<<15)|(1<<3)|(1<<4));  /* EN|BAM|UPE|MPE, 2048B bufs */
    nic_write(REG_TDBAL,(u32)tx_ring); nic_write(REG_TDBAH,0);
    nic_write(REG_TDLEN,sizeof(struct tx_desc)*TX_N);
    nic_write(REG_TDH,0); nic_write(REG_TDT,0);
    nic_write(REG_TIPG,0x0060200A);
    nic_write(REG_TCTL,(1<<1)|(1<<3)|(0x10<<4)|(0x40<<12)); /* EN|PSP|CT|COLD */
    rx_cur=0; tx_tail=0;
    nic_ready=1;
}
int net_present(void){ return nic_ready; }
void net_print_info(void){
    if(!nic_ready){ kprintf("network: no supported NIC found (need Intel e1000)\n"); return; }
    kprintf("network: Intel e1000 at 0x%x, MAC %02x:%02x:%02x:%02x:%02x:%02x\n",
            e1000_bar,mac[0],mac[1],mac[2],mac[3],mac[4],mac[5]);
    kprintf("         fallback device; protocol stack runs in net service cell (try 'net status')\n");
    kprintf("         link status reg=0x%x\n",nic_read(REG_STATUS));
}
int e1000_frame_send(const u8*frame,int len){
    struct tx_desc*d=&tx_ring[tx_tail];
    memcpy(tx_bufs[tx_tail],frame,(size_t)len);
    d->len=(u16)len;
    d->cmd=0x0B;                            /* EOP | IFCS | RS */
    d->status=0;
    int sent=tx_tail;
    tx_tail=(tx_tail+1)%TX_N;
    nic_write(REG_TDT,(u32)tx_tail);
    for(int i=0;i<100000;i++)
        if(tx_ring[sent].status&0x01) return 0;   /* DD: done */
    return -1;
}
/* returns frame length or 0 if none waiting; copies into buf */
int e1000_frame_recv(u8*buf,int max){
    struct rx_desc*d=&rx_ring[rx_cur];
    if(!(d->status&0x01)) return 0;
    int len=d->len;
    if(len>max) len=max;
    memcpy(buf,rx_bufs[rx_cur],(size_t)len);
    d->status=0;
    nic_write(REG_RDT,(u32)rx_cur);
    rx_cur=(rx_cur+1)%RX_N;
    return len;
}

int e1000_mac(u8 out[6]){
    if(!nic_ready) return -1;
    memcpy(out,mac,6);
    return 0;
}
