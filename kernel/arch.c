/* Architecture layer: serial, IDT/PIC/PIT, PS/2 keyboard, input queue,
 * physical frame allocator, paging, kernel heap, panic path. */
#include "kernel.h"
#include "syscall.h"

volatile u32 ticks;

/* ---------------- serial (COM1) ---------------- */
#define COM1 0x3F8
void serial_init(void){
    outb(COM1+1,0x00);
    outb(COM1+3,0x80);
    outb(COM1+0,0x01);              /* 115200 baud */
    outb(COM1+1,0x00);
    outb(COM1+3,0x03);              /* 8n1 */
    outb(COM1+2,0xC7);              /* FIFO on, clear */
    outb(COM1+4,0x0B);              /* DTR + RTS + OUT2 (IRQ routing) */
    outb(COM1+1,0x01);              /* interrupt on received data */
}
void serial_putc(char c){
    if(c=='\n') serial_putc('\r');
    for(int i=0;i<100000;i++)
        if(inb(COM1+5)&0x20){ outb(COM1,(u8)c); return; }
}
void serial_puts(const char*s){ while(*s) serial_putc(*s++); }
int serial_poll_char(void);
void serial_irq(void){
    int c;
    while((c=serial_poll_char())>=0) input_push((char)c);
    irq_eoi(4);
}
int serial_poll_char(void){
    if(inb(COM1+5)&0x01){
        int c=inb(COM1);
        if(c=='\r') c='\n';
        if(c==0x7F) c='\b';
        return c;
    }
    return -1;
}

/* ---------------- serial (COM2): robot body link ----------------
 * Polled, no IRQ: the robot cell is the only consumer and it polls
 * with a timeout, so COM2 needs no interrupt routing (IRQ3 stays
 * masked). 115200 8n1, matching the Uno firmware. QEMU exposes this
 * as the second -serial device, which can bridge to a host tty/Uno;
 * on real hardware it is the second UART / a USB-serial adapter
 * presented as a COM port. USB CDC-ACM is NOT implemented (usb.c is
 * HID-only), so a bare Uno on USB cannot be reached this way yet. */
#define COM2 0x2F8
static int com2_state;              /* 0 unknown, 1 present+init, -1 absent */
int robot_serial_present(void){
    if(com2_state) return com2_state>0;
    outb(COM2+7,0x5A);              /* scratch register probe */
    int ok=inb(COM2+7)==0x5A;
    if(ok){ outb(COM2+7,0xA5); ok=inb(COM2+7)==0xA5; }
    if(!ok){ com2_state=-1; return 0; }
    outb(COM2+1,0x00);              /* interrupts off: polled only */
    outb(COM2+3,0x80);
    outb(COM2+0,0x01);              /* 115200 baud */
    outb(COM2+1,0x00);
    outb(COM2+3,0x03);              /* 8n1 */
    outb(COM2+2,0xC7);              /* FIFO on, clear */
    outb(COM2+4,0x03);              /* DTR + RTS, no OUT2 (no IRQ) */
    com2_state=1;
    return 1;
}
int robot_serial_send(const u8*buf,u32 len){
    if(!robot_serial_present()) return -2;
    for(u32 i=0;i<len;i++){
        int sent=0;
        for(int spin=0;spin<100000;spin++)
            if(inb(COM2+5)&0x20){ outb(COM2,buf[i]); sent=1; break; }
        if(!sent) return -2;
    }
    return (int)len;
}
int robot_serial_poll(void){
    if(!robot_serial_present()) return -1;
    if(inb(COM2+5)&0x01) return inb(COM2);
    return -1;
}

/* ---------------- input queue ---------------- */
#define INQ_SIZE 256
static volatile char inq[INQ_SIZE];
static volatile int inq_head, inq_tail;
void input_push(char c){
    int next=(inq_head+1)%INQ_SIZE;
    if(next==inq_tail) return;      /* full: drop, never block an IRQ */
    inq[inq_head]=c;
    inq_head=next;
    sched_wake_input();
}
static int input_owner=-1;
void input_set_owner(int pid){ input_owner=pid; }
void input_clear_owner(int pid){ if(input_owner==pid) input_owner=-1; }
int input_getchar_timeout(u32 timeout_ticks){
    u32 deadline=ticks+timeout_ticks;
    for(;;){
        u32 f=irq_save();
        if(inq_tail!=inq_head){
            char c=inq[inq_tail];
            inq_tail=(inq_tail+1)%INQ_SIZE;
            irq_restore(f);
            return (u8)c;
        }
        irq_restore(f);
        if(timeout_ticks&&(i32)(ticks-deadline)>=0) return -1;
        sleep_ticks(1);
    }
}
int input_poll_ctrl_c(void){
    u32 f=irq_save();
    if(inq_tail!=inq_head&&inq[inq_tail]==3){
        inq_tail=(inq_tail+1)%INQ_SIZE;
        irq_restore(f);
        return 1;
    }
    irq_restore(f);
    return 0;
}
int input_poll_char(void){
    u32 f=irq_save();
    if(inq_tail==inq_head){ irq_restore(f); return -1; }
    char c=inq[inq_tail];
    inq_tail=(inq_tail+1)%INQ_SIZE;
    irq_restore(f);
    return (u8)c;
}
static int sse_present;
int cpu_has_sse(void){ return sse_present; }
void fpu_init(void){
    u32 eax,ebx,ecx,edx;
    __asm__ volatile("cpuid":"=a"(eax),"=b"(ebx),"=c"(ecx),"=d"(edx):"a"(1));
    sse_present=(edx>>25)&1;
    u32 cr0,cr4;
    __asm__ volatile("mov %%cr0,%0":"=r"(cr0));
    cr0=(cr0|0x2)&~0xCu;            /* MP set, EM+TS clear: FPU/SSE usable */
    __asm__ volatile("mov %0,%%cr0"::"r"(cr0));
    __asm__ volatile("mov %%cr4,%0":"=r"(cr4));
    cr4|=0x600;                     /* OSFXSR + OSXMMEXCPT */
    __asm__ volatile("mov %0,%%cr4"::"r"(cr4));
    __asm__ volatile("fninit");
    fpu_template_init();            /* clean per-cell FXSAVE template */
}
int input_getchar(void){
    /* while an app cell owns input (reading a line), the shell waits */
    while(input_owner>=0&&current_task&&input_owner!=current_task->id){
        if(tasks[input_owner].state==TASK_DEAD||
           tasks[input_owner].state==TASK_UNUSED){
            input_owner=-1;
            break;
        }
        sleep_ticks(2);
    }
    for(;;){
        u32 f=irq_save();
        if(inq_tail!=inq_head){
            char c=inq[inq_tail];
            inq_tail=(inq_tail+1)%INQ_SIZE;
            irq_restore(f);
            return (u8)c;
        }
        if(current_task){
            current_task->state=TASK_WAITING;
            irq_restore(f);
            yield();
        } else {
            irq_restore(f);
            int c=serial_poll_char();
            if(c>=0) return c;
            __asm__ volatile("hlt");
        }
    }
}

/* ---------------- IDT / PIC / PIT ---------------- */
struct idt_entry { u16 base_lo, sel; u8 zero, flags; u16 base_hi; } __attribute__((packed));
struct idt_ptr   { u16 limit; u32 base; } __attribute__((packed));
static struct idt_entry idt[256];
extern void isr0(void),isr1(void),isr2(void),isr3(void),isr4(void),isr5(void),
  isr6(void),isr7(void),isr8(void),isr9(void),isr10(void),isr11(void),isr12(void),
  isr13(void),isr14(void),isr15(void),isr16(void),isr17(void),isr18(void),isr19(void),
  isr20(void),isr21(void),isr22(void),isr23(void),isr24(void),isr25(void),isr26(void),
  isr27(void),isr28(void),isr29(void),isr30(void),isr31(void);
extern void irq0_timer(void),irq1_keyboard(void),irq4_serial(void),irq12_mouse(void),yield_stub(void),syscall_stub(void);
extern void irq2(void),irq3(void),irq5(void),irq6(void),irq7(void),
  irq8(void),irq9(void),irq10(void),irq11(void),irq12(void),irq13(void),irq14(void),irq15(void);

static void idt_set_flags(int n,void(*handler)(void),u8 flags){
    u32 base=(u32)handler;
    idt[n].base_lo=(u16)(base&0xFFFF);
    idt[n].base_hi=(u16)(base>>16);
    idt[n].sel=0x08;
    idt[n].zero=0;
    idt[n].flags=flags;
}
static void idt_set(int n,void(*handler)(void)){
    idt_set_flags(n,handler,0x8E);  /* present, ring 0, interrupt gate */
}
void idt_init(void){
    void (*isrs[32])(void)={isr0,isr1,isr2,isr3,isr4,isr5,isr6,isr7,isr8,isr9,
        isr10,isr11,isr12,isr13,isr14,isr15,isr16,isr17,isr18,isr19,isr20,isr21,
        isr22,isr23,isr24,isr25,isr26,isr27,isr28,isr29,isr30,isr31};
    for(int i=0;i<32;i++) idt_set(i,isrs[i]);
    idt_set(0x20,irq0_timer);
    idt_set(0x21,irq1_keyboard);
    void (*irqs[14])(void)={irq2,irq3,irq4_serial,irq5,irq6,irq7,irq8,irq9,
        irq10,irq11,irq12,irq13,irq14,irq15};
    for(int i=0;i<14;i++) idt_set(0x22+i,irqs[i]);
    idt_set(0x2C,irq12_mouse);      /* IRQ12 PS/2 mouse */
    idt_set(0x81,yield_stub);
    idt_set_flags(0x80,syscall_stub,0xEE);  /* DPL 3: ring-3 cells may call */
    struct idt_ptr ptr={ (u16)(sizeof(idt)-1), (u32)idt };
    __asm__ volatile("lidt %0"::"m"(ptr));
}
void pic_init(void){
    outb(0x20,0x11); io_wait(); outb(0xA0,0x11); io_wait();
    outb(0x21,0x20); io_wait(); outb(0xA1,0x28); io_wait();   /* vector offsets */
    outb(0x21,0x04); io_wait(); outb(0xA1,0x02); io_wait();   /* cascade */
    outb(0x21,0x01); io_wait(); outb(0xA1,0x01); io_wait();
    outb(0x21,0xE8);                /* unmask IRQ0 timer, IRQ1 keyboard, IRQ2 cascade, IRQ4 serial */
    outb(0xA1,0xFF);                /* slave: all masked */
}
void irq_eoi(int irq){
    if(irq>=8) outb(0xA0,0x20);
    outb(0x20,0x20);
}
void irq_unmask(int irq){
    if(irq<8) outb(0x21,inb(0x21)&~(1<<irq));
    else {
        outb(0x21,inb(0x21)&~(1<<2));       /* cascade */
        outb(0xA1,inb(0xA1)&~(1<<(irq-8)));
    }
}
void irq_dispatch(int irq){
    net_irq_handler(irq);
    irq_eoi(irq);
}
void pit_init(u32 hz){
    u32 divisor=1193182/hz;
    outb(0x43,0x36);
    outb(0x40,(u8)(divisor&0xFF));
    outb(0x40,(u8)(divisor>>8));
}

/* ---------------- PS/2 keyboard ---------------- */
static const char kbd_lo[] =
    "\0\0331234567890-=\b\tqwertyuiop[]\n\0as" "dfghjkl;'`\0\\zxcvbnm,./\0*\0 ";
static const char kbd_hi[] =
    "\0\033!@#$%^&*()_+\b\tQWERTYUIOP{}\n\0AS" "DFGHJKL:\"~\0|ZXCVBNM<>?\0*\0 ";
static int shift_down, caps_lock, e0_prefix, ctrl_down, alt_down;
void keyboard_init(void){
    while(inb(0x64)&0x01) (void)inb(0x60);   /* drain stale bytes */
}
/* GUI key codes for non-character keys */
#define KEY_ESC 27
#define KEY_TAB 9
#define KEY_UP 0x101
#define KEY_DOWN 0x102
#define KEY_LEFT 0x103
#define KEY_RIGHT 0x104
#define KEY_HOME 0x105
#define KEY_END 0x106
#define KEY_PGUP 0x107
#define KEY_PGDN 0x108
#define KEY_DEL 0x109
#define KEY_F1 0x110
static void key_deliver(int ch,int code){
    int mods=(shift_down?1:0)|(ctrl_down?2:0)|(alt_down?4:0);
    if(input_owner>=0||!gui_is_active()){
        if(ch) input_push((char)ch);
    } else {
        gui_key_push(ch,code,mods);
    }
}
void usb_key_deliver(int ch,int code,int mods){
    shift_down=(mods&1)!=0;
    ctrl_down=(mods&2)!=0;
    alt_down=(mods&4)!=0;
    key_deliver(ch,code);
}
void keyboard_irq(void){
    u8 sc=inb(0x60);
    irq_eoi(1);
    if(sc==0xE0){ e0_prefix=1; return; }
    if(e0_prefix){
        e0_prefix=0;
        int released=sc&0x80;
        sc&=0x7F;
        if(sc==0x1D){ ctrl_down=!released; return; }
        if(sc==0x38){ alt_down=!released; return; }
        if(released) return;
        int code=0;
        switch(sc){
            case 0x48: code=KEY_UP; break;
            case 0x50: code=KEY_DOWN; break;
            case 0x4B: code=KEY_LEFT; break;
            case 0x4D: code=KEY_RIGHT; break;
            case 0x47: code=KEY_HOME; break;
            case 0x4F: code=KEY_END; break;
            case 0x49: code=KEY_PGUP; break;
            case 0x51: code=KEY_PGDN; break;
            case 0x53: code=KEY_DEL; break;
            case 0x5B: case 0x5C: code=0x120; break;  /* super */
            default: break;
        }
        if(code) key_deliver(0,code);
        return;
    }
    if(sc&0x80){
        sc&=0x7F;
        if(sc==0x2A||sc==0x36) shift_down=0;
        if(sc==0x1D) ctrl_down=0;
        if(sc==0x38) alt_down=0;
        return;
    }
    if(sc==0x2A||sc==0x36){ shift_down=1; return; }
    if(sc==0x1D){ ctrl_down=1; return; }
    if(sc==0x38){ alt_down=1; return; }
    if(sc==0x3A){ caps_lock=!caps_lock; return; }
    if(sc>=0x3B&&sc<=0x44){ key_deliver(0,KEY_F1+(sc-0x3B)); return; }
    if(sc==0x57){ key_deliver(0,KEY_F1+10); return; }
    if(sc==0x58){ key_deliver(0,KEY_F1+11); return; }
    if(sc>=sizeof(kbd_lo)) return;
    char c=(shift_down?kbd_hi:kbd_lo)[sc];
    if(caps_lock && c>='a'&&c<='z') c=(char)(c-32);
    else if(caps_lock && c>='A'&&c<='Z') c=(char)(c+32);
    if(ctrl_down&&c>='a'&&c<='z') c=(char)(c-'a'+1);
    else if(ctrl_down&&c>='A'&&c<='Z') c=(char)(c-'A'+1);
    if(c) key_deliver((u8)c,sc);
}

/* ---------------- PS/2 mouse (IRQ12) ---------------- */
static int mouse_ok;
static u8 mouse_packet[3];
static int mouse_cycle;
static void ps2_wait_write(void){
    for(int i=0;i<100000;i++) if(!(inb(0x64)&0x02)) return;
}
static void ps2_wait_read(void){
    for(int i=0;i<100000;i++) if(inb(0x64)&0x01) return;
}
static void ps2_cmd(u8 cmd){ ps2_wait_write(); outb(0x64,cmd); }
static void ps2_mouse_write(u8 data){
    ps2_cmd(0xD4);
    ps2_wait_write(); outb(0x60,data);
}
static int ps2_read_ack(void){
    ps2_wait_read();
    return inb(0x60)==0xFA;
}
int mouse_present(void){ return mouse_ok; }
void mouse_init(void){
    ps2_cmd(0xA8);                          /* enable auxiliary device */
    ps2_cmd(0x20);                          /* get controller config */
    ps2_wait_read();
    u8 cfg=inb(0x60);
    cfg|=0x02;                              /* IRQ12 enable */
    cfg&=~0x20;                             /* aux clock on */
    ps2_cmd(0x60);
    ps2_wait_write(); outb(0x60,cfg);
    ps2_mouse_write(0xF6);                  /* set defaults */
    mouse_ok=ps2_read_ack();
    ps2_mouse_write(0xF4);                  /* enable data reporting */
    mouse_ok=mouse_ok&&ps2_read_ack();
    while(inb(0x64)&0x01) (void)inb(0x60);  /* drain */
    mouse_cycle=0;
    outb(0xA1,inb(0xA1)&~0x10);             /* unmask IRQ12 on slave PIC */
}
void mouse_irq(void){
    u8 data=inb(0x60);
    irq_eoi(12);
    if(mouse_cycle==0&&!(data&0x08)) return;    /* resync on bit3 */
    mouse_packet[mouse_cycle++]=data;
    if(mouse_cycle<3) return;
    mouse_cycle=0;
    u8 b=mouse_packet[0];
    int dx=(int)mouse_packet[1]-((b&0x10)?256:0);
    int dy=(int)mouse_packet[2]-((b&0x20)?256:0);
    if(b&0x40) dx=(b&0x10)?-255:255;            /* overflow: clamp */
    if(b&0x80) dy=(b&0x20)?-255:255;
    gui_mouse_event(dx,-dy,b&0x07);
}


/* ---------------- panic / exceptions ---------------- */
static const char *exc_names[32]={
    "divide error","debug","NMI","breakpoint","overflow","bound range",
    "invalid opcode","device not available","double fault","coprocessor overrun",
    "invalid TSS","segment not present","stack fault","general protection",
    "page fault","reserved","x87 error","alignment check","machine check",
    "SIMD error","virtualization","control protection","reserved","reserved",
    "reserved","reserved","reserved","reserved","hypervisor","VMM comm",
    "security","reserved"
};
void panic(const char*msg,u32 code){
    cli();
    console_panic_mode();
    console_set_color(COL_RED);
    kprintf("\n*** NOEMA PANIC: %s (code 0x%x) ***\n",msg,code);
    console_set_color(COL_DIM);
    kprintf("The system has halted safely. Audit journal and object store were\n"
            "not modified by the faulting cell. Reboot to recover.\n");
    for(;;) __asm__ volatile("hlt");
}
__attribute__((regparm(3)))
u32 exception_entry(u32 esp,u32 int_no,u32 err){
    u32 *frame=(u32*)esp;
    u32 eip=frame[10];
    u32 cs=frame[11];
    /* Fault from ring 3: the MMU caught a user cell reaching outside its
     * address space (or executing a privileged instruction). Kill only
     * that cell; the kernel and every other cell carry on. */
    if((cs&3)==3 && current_task && current_task->is_user){
        /* demand paging: first touch inside the cell's reserved
         * region materializes a zero page (quota-bounded) and the
         * faulting instruction simply resumes */
        if(int_no==14 && cell_demand_fault(current_task,read_cr2(),err))
            return esp;
        struct task *t=current_task;
        task_set_dead(t);
        console_unlock_force();
        console_set_color(COL_RED);
        kprintf("\n[isolation] cell %d (%s) %s",t->id,t->name,
                int_no<32?exc_names[int_no]:"exception");
        if(int_no==14) kprintf(" at 0x%x",read_cr2());
        kprintf(" eip=0x%x - cell killed, kernel and other cells unaffected\n",eip);
        console_set_color(COL_FG);
        audit_log(t->principal,"isolation fault (cell killed)",0);
        return sched_switch(esp,0);
    }
    cli();
    console_panic_mode();
    console_set_color(COL_RED);
    kprintf("\n*** CPU EXCEPTION %u: %s ***\n",int_no,
            int_no<32?exc_names[int_no]:"unknown");
    console_set_color(COL_FG);
    kprintf("error=0x%x eip=0x%x",err,eip);
    if(int_no==14) kprintf(" faulting address=0x%x",read_cr2());
    if(current_task) kprintf(" cell=%s",current_task->name);
    kprintf("\n");
    panic("unrecoverable exception",int_no);
    return esp;
}

/* ---------------- physical memory ---------------- */
#define MAX_FRAMES (1024*1024/4)   /* manage up to 1 GiB (32-bit VA: identity map 0..1GiB, cell window above) */
static u8 frame_bitmap[MAX_FRAMES/8];
static u32 total_frames, used_frames, alloc_hint;
#define HEAP_BASE 0x01400000u       /* 20 MiB: above kernel BSS
                                       (wallpaper cache); linker
                                       asserts kernel_end <= base */
#define HEAP_SIZE 0x00800000u       /* 8 MiB  */
extern u8 kernel_end;

static void frame_mark(u32 phys,int used){
    u32 f=phys>>12;
    if(f>=MAX_FRAMES) return;
    if(used && !(frame_bitmap[f/8]&(1<<(f%8)))) used_frames++;
    if(!used && (frame_bitmap[f/8]&(1<<(f%8)))) used_frames--;
    if(used) frame_bitmap[f/8]|=(u8)(1<<(f%8));
    else     frame_bitmap[f/8]&=(u8)~(1<<(f%8));
}
void pmm_init(struct boot_info*bi){
    memset(frame_bitmap,0xFF,sizeof frame_bitmap);  /* everything used... */
    total_frames=0; used_frames=0;
    struct e820_entry *map=(struct e820_entry*)bi->mem_map_addr;
    for(u32 i=0;i<bi->mem_map_count;i++){
        if(map[i].type!=1 || map[i].base_hi) continue;
        u32 base=map[i].base_lo, len=map[i].len_lo;
        if(base<0x100000){                          /* skip low 1 MiB */
            if(base+len<=0x100000) continue;
            len-=(0x100000-base); base=0x100000;
        }
        u32 frames=len>>12;
        total_frames+=frames;
        for(u32 f=0;f<frames;f++){
            u32 phys=base+(f<<12);
            if(phys>>12<MAX_FRAMES) frame_bitmap[(phys>>12)/8]&=(u8)~(1<<((phys>>12)%8));
        }
    }
    /* reserve kernel image and heap region */
    for(u32 p=0x100000;p<(u32)&kernel_end;p+=0x1000) frame_mark(p,1);
    for(u32 p=HEAP_BASE;p<HEAP_BASE+HEAP_SIZE;p+=0x1000) frame_mark(p,1);
    if(bi->lfb) for(u32 p=bi->lfb&~0xFFFu;p<bi->lfb+bi->pitch*bi->height;p+=0x1000)
        if(p<(1u<<30)) frame_mark(p,1);
    alloc_hint=256;                                  /* start search at 1 MiB */
}
u32 frame_alloc(void){
    for(u32 n=0;n<MAX_FRAMES;n++){
        u32 f=(alloc_hint+n)%MAX_FRAMES;
        if(!(frame_bitmap[f/8]&(1<<(f%8)))){
            frame_bitmap[f/8]|=(u8)(1<<(f%8));
            used_frames++;
            alloc_hint=f+1;
            return f<<12;
        }
    }
    return 0;
}
void frame_free(u32 phys){ if(phys>=0x100000) frame_mark(phys,0); }
void pmm_stats(u32*total_kb,u32*used_kb){
    *total_kb=total_frames*4;
    *used_kb=used_frames*4;
}

/* ---------------- paging (identity, 4 MiB PSE pages) ----------------
 * v0 maps the low 256 MiB + framebuffer + MMIO regions identity. Per-cell
 * address spaces are the designed next step (docs/ROADMAP.md); isolation in
 * v0 is enforced by capabilities at the object/API layer, not yet by MMU. */
static u32 page_dir[1024] __attribute__((aligned(4096)));
void paging_map_mmio(u32 phys){
    u32 idx=phys>>22;
    if(idx>=256&&idx<512) return;   /* user window: never identity-map */
    page_dir[idx]=(phys&0xFFC00000u)|0x83;     /* present, rw, 4MiB page */
    for(int i=0;i<MAX_TASKS;i++)
        if(tasks[i].is_user && tasks[i].as.pd_phys)
            ((u32*)tasks[i].as.pd_phys)[idx]=(phys&0xFFC00000u)|0x83;
    u32 cr3; __asm__ volatile("mov %%cr3,%0":"=r"(cr3));
    __asm__ volatile("mov %0,%%cr3"::"r"(cr3):"memory");   /* flush TLB */
}
void paging_init(struct boot_info*bi){
    /* Identity-map all RAM (ACPI tables live near the top of RAM;
     * mapping only 256 MiB faulted on >256 MiB machines). Cap at
     * 1 GiB; supervisor-only, cell PDs clone this directory. */
    u32 top=256u<<20;
    if(bi&&bi->mem_map_addr){
        struct e820_entry*e=(struct e820_entry*)bi->mem_map_addr;
        for(u32 i=0;i<bi->mem_map_count&&i<64;i++){
            if(e[i].base_hi||e[i].len_hi) continue;
            u32 end=e[i].base_lo+e[i].len_lo;
            if(end>top) top=end;
        }
    }
    if(top>(1u<<30)) top=1u<<30;
    for(u32 i=0;i<(top>>22);i++) page_dir[i]=(i<<22)|0x83;
    if(bi->lfb) page_dir[bi->lfb>>22]=(bi->lfb&0xFFC00000u)|0x83;
    u32 cr4; __asm__ volatile("mov %%cr4,%0":"=r"(cr4));
    cr4|=0x10;                                               /* PSE */
    __asm__ volatile("mov %0,%%cr4"::"r"(cr4));
    __asm__ volatile("mov %0,%%cr3"::"r"((u32)page_dir));
    u32 cr0=read_cr0();
    cr0|=0x80010000u;                                        /* PG + WP */
    __asm__ volatile("mov %0,%%cr0"::"r"(cr0):"memory");
}

/* ---------------- GDT + TSS (ring 3 support) ----------------
 * Selectors: 0x08 kernel code, 0x10 kernel data, 0x18 user code (DPL 3),
 * 0x20 user data (DPL 3), 0x28 TSS. The TSS exists for one reason: when a
 * ring-3 cell interrupts/syscalls into the kernel, the CPU loads esp0 as
 * its kernel stack. The scheduler updates esp0 on every switch. */
struct gdt_entry { u16 limit_lo,base_lo; u8 base_mid,access,gran,base_hi; }
    __attribute__((packed));
static struct gdt_entry gdt[6];
static u32 tss[26];
static void gdt_set(int i,u32 base,u32 limit,u8 access,u8 gran){
    gdt[i].limit_lo=(u16)(limit&0xFFFF);
    gdt[i].base_lo=(u16)(base&0xFFFF);
    gdt[i].base_mid=(u8)(base>>16);
    gdt[i].access=access;
    gdt[i].gran=(u8)(gran|((limit>>16)&0x0F));
    gdt[i].base_hi=(u8)(base>>24);
}
extern u8 stack_top;
void tss_set_kernel_stack(u32 esp0){ tss[1]=esp0; }
void gdt_init(void){
    gdt_set(0,0,0,0,0);
    gdt_set(1,0,0xFFFFF,0x9A,0xCF);          /* kernel code */
    gdt_set(2,0,0xFFFFF,0x92,0xCF);          /* kernel data */
    gdt_set(3,0,0xFFFFF,0xFA,0xCF);          /* user code, DPL 3 */
    gdt_set(4,0,0xFFFFF,0xF2,0xCF);          /* user data, DPL 3 */
    memset(tss,0,sizeof tss);
    tss[1]=(u32)&stack_top;                  /* esp0 */
    tss[2]=0x10;                             /* ss0 */
    ((u16*)tss)[51]=104;                    /* iomap base: none */
    gdt_set(5,(u32)tss,103,0x89,0x00);       /* TSS */
    struct { u16 limit; u32 base; } __attribute__((packed)) ptr=
        { (u16)(sizeof(gdt)-1), (u32)gdt };
    __asm__ volatile(
        "lgdt %0\n"
        "movw $0x10,%%ax\n"
        "movw %%ax,%%ds\n"
        "movw %%ax,%%es\n"
        "movw %%ax,%%fs\n"
        "movw %%ax,%%gs\n"
        "movw %%ax,%%ss\n"
        "movw $0x28,%%ax\n"
        "ltr %%ax\n"
        ::"m"(ptr):"eax","memory");
    /* CS keeps its cached descriptor: entry 1 is identical to stage 2's. */
}

/* ---------------- per-cell address spaces ----------------
 * v1.4: window VA 0x40000000..0x7FFFFFFF (PDEs 256..511), page tables
 * allocated as regions are mapped, owned frames in a dynamic list.
 * Shared weight pages are mapped RO and stay owned by the pack cache.
 * The demand region is reserved VA; cell_demand_fault() supplies
 * zero pages on first touch up to the cell's quota. */
u32 kernel_pd_phys(void){ return (u32)page_dir; }

static int as_add_frame(struct cell_as*as,u32 phys){
    if(as->frame_count>=as->frame_cap){
        int ncap=as->frame_cap?as->frame_cap*2:128;
        u32*nf=kmalloc((u32)ncap*4);
        if(!nf) return -1;
        if(as->frames){
            memcpy(nf,as->frames,(u32)as->frame_count*4);
            kfree(as->frames);
        }
        as->frames=nf; as->frame_cap=ncap;
    }
    as->frames[as->frame_count++]=phys;
    return 0;
}
/* Map one page; allocates the page table on first use in a PDE. */
static int as_map(struct cell_as*as,u32 va,u32 phys,u32 flags,int owned){
    u32 idx=va>>22;
    if(idx<256||idx>=512) return -1;
    if(!as->pts[idx-256]){
        u32 pt=frame_alloc();
        if(!pt) return -1;
        memset((void*)pt,0,4096);
        if(as_add_frame(as,pt)!=0){ frame_free(pt); return -1; }
        as->pts[idx-256]=pt;
        ((u32*)as->pd_phys)[idx]=pt|0x07;    /* present, rw, user */
    }
    if(owned&&as_add_frame(as,phys)!=0) return -1;
    ((u32*)as->pts[idx-256])[(va>>12)&0x3FF]=(phys&~0xFFFu)|flags;
    return 0;
}
static u32 as_va_phys(struct cell_as*as,u32 va){
    u32 idx=va>>22;
    if(idx<256||idx>=512||!as->pts[idx-256]) return 0;
    u32 e=((u32*)as->pts[idx-256])[(va>>12)&0x3FF];
    if(!(e&1)) return 0;
    return (e&~0xFFFu)|(va&0xFFF);
}
int cell_as_create(const u8*blob,u32 blob_len,const u8*preload,
                   u32 preload_len,u32 preload_off,struct cell_as*out){
    (void)preload_off;
    struct cell_spawn o; memset(&o,0,sizeof o);
    o.preload=preload; o.preload_len=preload_len;
    return cell_as_create2(blob,blob_len,&o,out);
}
int cell_as_create_ex(const u8*blob,u32 blob_len,const u8*preload,
                      u32 preload_len,u32 preload_off,u32 arena_size,
                      struct cell_as*out){
    (void)preload_off;
    struct cell_spawn o; memset(&o,0,sizeof o);
    o.preload=preload; o.preload_len=preload_len; o.arena_size=arena_size;
    return cell_as_create2(blob,blob_len,&o,out);
}
int cell_as_create2(const u8*blob,u32 blob_len,
                    const struct cell_spawn*opts,struct cell_as*out){
    memset(out,0,sizeof *out);
    if(blob_len>USER_CODE_MAX) return -1;
    u32 arena_size=opts->arena_size?opts->arena_size:USER_ARENA_SIZE;
    if(arena_size<USER_ARENA_SIZE) arena_size=USER_ARENA_SIZE;
    arena_size=(arena_size+4095)&~4095u;
    if(opts->preload_len>arena_size) return -1;
    u32 stack_size=opts->stack_size?opts->stack_size:0x4000;
    stack_size=(stack_size+4095)&~4095u;
    if(stack_size>4*1024*1024) return -1;
    if(USER_ARENA+arena_size+0x1000+stack_size>USER_SHARED_VA) return -1;
    out->arena_size=arena_size;
    out->stack_top=USER_ARENA+arena_size+0x1000+stack_size;
    out->window_top=out->stack_top;
    out->pts=kcalloc(256*4);
    if(!out->pts) return -1;
    u32 pd=frame_alloc();
    if(!pd){ kfree(out->pts); out->pts=NULL; return -1; }
    out->pd_phys=pd;
    if(as_add_frame(out,pd)!=0){ cell_as_destroy(out); return -1; }
    /* kernel mappings shared, supervisor-only; user window starts empty */
    memcpy((void*)pd,page_dir,4096);
    for(int i=256;i<512;i++) ((u32*)pd)[i]=0;
    /* code pages: read-only (execute is implicit on x86 without NX) */
    u32 code_pages=(blob_len+4095)/4096;
    if(code_pages==0) code_pages=1;
    for(u32 i=0;i<code_pages;i++){
        u32 f=frame_alloc();
        if(!f){ cell_as_destroy(out); return -1; }
        memset((void*)f,0,4096);
        u32 chunk=blob_len-i*4096;
        if(chunk>4096) chunk=4096;
        memcpy((void*)f,blob+i*4096,chunk);
        if(as_map(out,USER_BASE+i*4096,f,0x05,1)!=0){
            frame_free(f); cell_as_destroy(out); return -1;
        }
    }
    /* arena pages (eager), then a guard page, then stack pages */
    for(u32 off=0;off<arena_size;off+=4096){
        u32 f=frame_alloc();
        if(!f){ cell_as_destroy(out); return -1; }
        memset((void*)f,0,4096);
        if(as_map(out,USER_ARENA+off,f,0x07,1)!=0){
            frame_free(f); cell_as_destroy(out); return -1;
        }
    }
    if(opts->preload&&opts->preload_len){
        for(u32 i=0;i<opts->preload_len;i++){
            u32 phys=as_va_phys(out,USER_ARENA+i);
            if(!phys){ cell_as_destroy(out); return -1; }
            *(u8*)phys=opts->preload[i];
        }
    }
    for(u32 i=0;i<stack_size/4096;i++){
        u32 f=frame_alloc();
        if(!f){ cell_as_destroy(out); return -1; }
        memset((void*)f,0,4096);
        if(as_map(out,out->stack_top-stack_size+i*4096,f,0x07,1)!=0){
            frame_free(f); cell_as_destroy(out); return -1;
        }
    }
    /* shared read-only weight pages (owned by the pack cache) */
    if(opts->shared_count){
        u32 va=opts->shared_va?opts->shared_va:USER_SHARED_VA;
        if(va<USER_BASE||va+(u64)opts->shared_count*4096>USER_WINDOW_TOP){
            cell_as_destroy(out); return -1;
        }
        for(u32 i=0;i<opts->shared_count;i++)
            if(as_map(out,va+i*4096,opts->shared_frames[i],0x05,0)!=0){
                cell_as_destroy(out); return -1;
            }
        out->shared_base=va;
        out->shared_size=opts->shared_count*4096;
        if(va+out->shared_size>out->window_top)
            out->window_top=va+out->shared_size;
    }
    /* demand region: reserved VA only, pages supplied on fault */
    if(opts->demand_size){
        u32 va=opts->demand_va?opts->demand_va:USER_DEMAND_VA;
        u32 size=(opts->demand_size+4095)&~4095u;
        if(va<USER_BASE||va+(u64)size>USER_WINDOW_TOP){
            cell_as_destroy(out); return -1;
        }
        /* shared weights must never overlap demand VA (v1.6 bug:
         * >256 MiB packs at the old 0x60000000 demand base made
         * the first demand write fault on an RO weight page) */
        if(out->shared_size&&va<out->shared_base+out->shared_size&&
           out->shared_base<va+size){
            cell_as_destroy(out); return -1;
        }
        out->demand_base=va;
        out->demand_top=va+size;
        out->demand_cap=opts->demand_cap?opts->demand_cap:size;
        if(out->demand_top>out->window_top)
            out->window_top=out->demand_top;
    }
    return 0;
}
int cell_demand_fault(struct task*t,u32 va,u32 err){
    if(!t||!t->is_user) return 0;
    if(err&1) return 0;                    /* protection fault, not absent */
    struct cell_as*as=&t->as;
    if(va<as->demand_base||va>=as->demand_top) return 0;
    if(as->demand_used+4096>as->demand_cap) return 0;   /* quota exhausted */
    u32 page=va&~0xFFFu;
    if(as_va_phys(as,page)) return 0;
    u32 f=frame_alloc();
    if(!f) return 0;
    memset((void*)f,0,4096);
    if(as_map(as,page,f,0x07,1)!=0){ frame_free(f); return 0; }
    as->demand_used+=4096;
    return 1;
}
void cell_as_destroy(struct cell_as*as){
    for(int i=0;i<as->frame_count;i++) frame_free(as->frames[i]);
    if(as->frames) kfree(as->frames);
    if(as->pts) kfree(as->pts);
    memset(as,0,sizeof *as);
}
/* Translate a user VA through the cell's own page tables; 0 if not a
 * present user page (with write permission when required). The kernel
 * dereferences the physical identity address, so this is safe under any CR3
 * and never follows a pointer the cell should not have. */
static u32 user_va_to_phys(struct task*t,u32 va,int write){
    if(!t||!t->is_user) return 0;
    if(va<USER_BASE||va>=t->as.window_top) return 0;
    u32 idx=va>>22;
    if(idx<256||idx>=512||!t->as.pts[idx-256]) return 0;
    u32 entry=((u32*)t->as.pts[idx-256])[(va>>12)&0x3FF];
    if(!(entry&1)||!(entry&4)) return 0;
    if(write&&!(entry&2)) return 0;
    return (entry&~0xFFFu)|(va&0xFFF);
}
int user_range_ok(struct task*t,u32 ptr,u32 len,int write){
    if(len==0) return 1;
    if(ptr+len<ptr) return 0;
    for(u32 va=ptr&~0xFFFu;va<ptr+len;va+=4096)
        if(!user_va_to_phys(t,va,write)) return 0;
    return 1;
}
int copy_from_user(struct task*t,void*dst,u32 uptr,u32 len){
    u8*d=dst;
    for(u32 i=0;i<len;i++){
        u32 phys=user_va_to_phys(t,uptr+i,0);
        if(!phys) return -1;
        d[i]=*(u8*)phys;
    }
    return 0;
}
int copy_from_user_str(struct task*t,char*dst,u32 uptr,u32 max){
    if(max==0) return -1;
    for(u32 i=0;i<max-1;i++){
        u32 phys=user_va_to_phys(t,uptr+i,0);
        if(!phys) return -1;
        dst[i]=*(char*)phys;
        if(dst[i]==0) return (int)i;
    }
    dst[max-1]=0;
    return (int)(max-1);
}
int copy_to_user(struct task*t,u32 uptr,const void*src,u32 len){
    const u8*s=src;
    for(u32 i=0;i<len;i++){
        u32 phys=user_va_to_phys(t,uptr+i,1);
        if(!phys) return -1;
        *(u8*)phys=s[i];
    }
    return 0;
}

/* ---------------- kernel heap: address-ordered free list ---------------- */
struct block { u32 size; struct block*next; u32 used; u32 magic; };
#define BLOCK_MAGIC 0x4E4F454Du   /* 'NOEM' */
static struct block *heap_head;
void heap_init(void){
    heap_head=(struct block*)HEAP_BASE;
    heap_head->size=HEAP_SIZE-sizeof(struct block);
    heap_head->next=NULL;
    heap_head->used=0;
    heap_head->magic=BLOCK_MAGIC;
}
void *kmalloc(size_t n){
    if(!n) n=16;
    n=(n+15)&~(size_t)15;
    u32 f=irq_save();
    for(struct block*b=heap_head;b;b=b->next){
        if(b->used||b->size<n) continue;
        if(b->size>=n+sizeof(struct block)+16){
            struct block*nb=(struct block*)((u8*)b+sizeof(struct block)+n);
            nb->size=b->size-(u32)n-(u32)sizeof(struct block);
            nb->next=b->next; nb->used=0; nb->magic=BLOCK_MAGIC;
            b->next=nb; b->size=(u32)n;
        }
        b->used=1;
        irq_restore(f);
        return (u8*)b+sizeof(struct block);
    }
    irq_restore(f);
    return NULL;
}
void *kcalloc(size_t n){ void*p=kmalloc(n); if(p) memset(p,0,n); return p; }
void *kmalloc_aligned(size_t n,u32 align){
    /* Used only for DMA rings, which live for the OS lifetime (never freed). */
    u32 raw=(u32)kmalloc(n+align);
    if(!raw) return NULL;
    return (void*)((raw+align-1)&~(align-1));
}
static u32 coalesce_locked(void){
    u32 merged=0;
    for(struct block*b=heap_head;b&&b->next;){
        struct block*n=b->next;
        if(!b->used&&!n->used &&
           (u8*)b+sizeof(struct block)+b->size==(u8*)n){
            b->size+=(u32)sizeof(struct block)+n->size;
            b->next=n->next;
            merged+=n->size;
        } else b=b->next;
    }
    return merged;
}
void kfree(void*p){
    if(!p) return;
    struct block*b=(struct block*)((u8*)p-sizeof(struct block));
    if(b->magic!=BLOCK_MAGIC||!b->used) return;    /* double-free / foreign ptr */
    u32 f=irq_save();
    b->used=0;
    coalesce_locked();
    irq_restore(f);
}
u32 heap_coalesce(void){
    u32 f=irq_save(); u32 m=coalesce_locked(); irq_restore(f); return m;
}
void heap_stats(u32*total,u32*used,u32*free_blocks){
    u32 u=0,fb=0;
    for(struct block*b=heap_head;b;b=b->next){
        if(b->used) u+=b->size; else fb++;
    }
    *total=HEAP_SIZE; *used=u; *free_blocks=fb;
}
