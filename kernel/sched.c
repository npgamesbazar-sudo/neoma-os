/* Cell scheduler: preemptive round-robin over isolated "cells".
 * A cell is Noema's unit of execution: own kernel stack, own principal
 * (capability identity), own CPU quota accounting. User cells additionally
 * run in ring 3 with their own page directory (Phase 2): private code,
 * arena and stack pages, kernel mappings supervisor-only, and the syscall
 * gate as the only way in. The scheduler switches CR3 and the TSS kernel
 * stack on every context switch.
 *
 * All switch points (timer IRQ, yield, syscall, exception) share one stack
 * frame layout: [pusha regs][2 words][iret frame]. That uniformity is what
 * lets a cell preempted in a syscall resume through the timer path. */
#include "kernel.h"
#include "syscall.h"

struct task tasks[MAX_TASKS];
struct task *current_task;

/* Clean FPU/SSE state for new cells, captured once at boot by
 * fpu_template_init() (called from fpu_init, before any user cell
 * exists, so capturing it cannot clobber a live cell's registers). */
static u8 fpu_clean_state[512] __attribute__((aligned(16)));
void fpu_template_init(void){
    if(!cpu_has_sse()) return;
    static const u32 mxcsr_default=0x1F80;  /* all exceptions masked */
    __asm__ volatile(
        "fninit\n\t"
        "ldmxcsr %0\n\t"
        "pxor %%xmm0,%%xmm0\n\t" "pxor %%xmm1,%%xmm1\n\t"
        "pxor %%xmm2,%%xmm2\n\t" "pxor %%xmm3,%%xmm3\n\t"
        "pxor %%xmm4,%%xmm4\n\t" "pxor %%xmm5,%%xmm5\n\t"
        "pxor %%xmm6,%%xmm6\n\t" "pxor %%xmm7,%%xmm7\n\t"
        "fxsave %1"
        ::"m"(mxcsr_default),"m"(fpu_clean_state):"memory");
}

#define TASK_STACK_SIZE 16384
extern u8 stack_top;

static void task_trampoline(void){
    struct task *t=current_task;
    t->fn(t->arg);
    task_exit();
}

void sched_init(void){
    memset(tasks,0,sizeof tasks);
    current_task=NULL;
    /* slot 0 is reserved for the idle cell (the kmain context) */
    tasks[0].id=0;
    strcpy(tasks[0].name,"idle");
    tasks[0].state=TASK_RUNNING;
    tasks[0].principal=PR_KERNEL;
    tasks[0].kernel_stack_top=(u32)&stack_top;
}

void task_set_dead(struct task*t){
    if(t->state!=TASK_DEAD){
        t->state=TASK_DEAD;
        t->dead_tick=ticks;
    }
}
static void cleanup_slot(struct task*t){
    if(t->stack_base){ kfree(t->stack_base); t->stack_base=NULL; }
    if(t->is_user) cell_as_destroy(&t->as);
    t->is_user=0;
    memset(t->fpu_state,0,sizeof t->fpu_state);  /* no register residue */
}
static u32 task_generation_counter;
static struct task *alloc_slot(void){
    for(int i=1;i<MAX_TASKS;i++){
        struct task*t=&tasks[i];
        if(t->state!=TASK_UNUSED && t->state!=TASK_DEAD) continue;
        cleanup_slot(t);
        memset(t,0,sizeof *t);
        t->generation=++task_generation_counter;
        memcpy(t->fpu_state,fpu_clean_state,sizeof t->fpu_state);
        t->id=i;
        return t;
    }
    return NULL;
}

int task_create(const char*name,void(*fn)(void*),void*arg,int principal){
    u32 f=irq_save();
    struct task*t=alloc_slot();
    if(!t){ irq_restore(f); return -1; }
    void *stack=kmalloc(TASK_STACK_SIZE);
    if(!stack){ irq_restore(f); return -1; }
    strncpy(t->name,name,sizeof t->name-1);
    t->fn=fn; t->arg=arg; t->principal=principal;
    t->stack_base=stack;
    t->kernel_stack_top=(u32)stack+TASK_STACK_SIZE;
    /* initial frame: [pusha][dummy][dummy][eip][cs][eflags] */
    u32 *sp=(u32*)t->kernel_stack_top;
    *--sp=0x202;                    /* eflags: IF set */
    *--sp=0x08;                     /* kernel cs */
    *--sp=(u32)task_trampoline;     /* eip */
    *--sp=0; *--sp=0;               /* frame dummies */
    *--sp=0; *--sp=0; *--sp=0; *--sp=0;   /* eax ecx edx ebx */
    *--sp=0;                        /* esp (ignored by popa) */
    *--sp=0; *--sp=0; *--sp=0;      /* ebp esi edi */
    t->esp=(u32)sp;
    t->state=TASK_READY;
    int id=t->id;
    irq_restore(f);
    return id;
}

int task_create_user(const char*name,const u8*blob,u32 blob_len,int principal){
    return task_create_user_data(name,blob,blob_len,NULL,0,principal);
}
int task_create_user_data(const char*name,const u8*blob,u32 blob_len,
                          const u8*preload,u32 preload_len,int principal){
    return task_create_user_arena(name,blob,blob_len,preload,preload_len,
                                  USER_ARENA_SIZE,principal);
}
int task_create_user_arena(const char*name,const u8*blob,u32 blob_len,
                           const u8*preload,u32 preload_len,u32 arena_size,
                           int principal){
    struct cell_spawn o; memset(&o,0,sizeof o);
    o.preload=preload; o.preload_len=preload_len; o.arena_size=arena_size;
    return task_create_user2(name,blob,blob_len,principal,&o);
}
int task_create_user2(const char*name,const u8*blob,u32 blob_len,
                       int principal,const struct cell_spawn*opts){
    u32 f=irq_save();
    struct task*t=alloc_slot();
    if(!t){ irq_restore(f); return -1; }
    void *stack=kmalloc(TASK_STACK_SIZE);
    if(!stack){ irq_restore(f); return -1; }
    if(cell_as_create2(blob,blob_len,opts,&t->as)!=0){
        kfree(stack);
        irq_restore(f);
        return -1;
    }
    strncpy(t->name,name,sizeof t->name-1);
    t->principal=principal;
    if(opts){
        t->rights_ceiling=opts->rights_ceiling;
        t->quota_ticks=opts->quota_ticks;
        t->syscall_budget=opts->syscall_budget;
    }
    t->is_user=1;
    t->stack_base=stack;
    t->kernel_stack_top=(u32)stack+TASK_STACK_SIZE;
    /* initial frame: [pusha][dummy][dummy][eip][cs][eflags][user esp][ss]
     * iret drops to ring 3 at USER_BASE with the private stack. */
    u32 *sp=(u32*)t->kernel_stack_top;
    *--sp=0x23;                     /* user ss (0x20 | RPL 3) */
    *--sp=t->as.stack_top;          /* user esp */
    *--sp=0x202;                    /* eflags: IF set, IOPL 0 */
    *--sp=0x1B;                     /* user cs (0x18 | RPL 3) */
    *--sp=USER_BASE;                /* eip */
    *--sp=0; *--sp=0;               /* frame dummies */
    *--sp=0; *--sp=0; *--sp=0; *--sp=0;
    *--sp=0;
    *--sp=0; *--sp=0; *--sp=0;
    t->esp=(u32)sp;
    t->state=TASK_READY;
    int id=t->id;
    audit_log(principal,"user cell spawned (ring 3, own address space)",1);
    irq_restore(f);
    return id;
}

void sched_become_idle(void){
    current_task=&tasks[0];
    sti();
}

__attribute__((regparm(2)))
u32 sched_switch(u32 cur_esp,int is_timer){
    if(is_timer){
        ticks++;
        irq_eoi(0);
        int c;
        while((c=serial_poll_char())>=0) input_push((char)c);
        if(current_task){
            current_task->ticks_used++;
            if(current_task->quota_ticks &&
               current_task->ticks_used>current_task->quota_ticks &&
               current_task->id>0 &&
               current_task->state!=TASK_DEAD){
                /* quota exhausted: cell reaped, and the kill is
                 * audited (merge audit gap: silent quota kills).
                 * State guard keeps this to one entry, not one
                 * per tick until the reaper runs. */
                current_task->exit_code=-13;  /* tick quota exceeded */
                audit_log(current_task->principal,
                          "cell quota exhausted - reaped",0);
                task_set_dead(current_task);
            }
        }
        for(int i=1;i<MAX_TASKS;i++)
            if(tasks[i].state==TASK_SLEEPING &&
               (i32)(ticks-tasks[i].wake_tick)>=0)
                tasks[i].state=TASK_READY;
    }
    if(!current_task) return cur_esp;
    current_task->esp=cur_esp;
    if(current_task->state==TASK_RUNNING)
        current_task->state=TASK_READY;

    /* round-robin among ready cells; idle only when nothing else can run */
    int start=current_task->id;
    struct task *next=NULL;
    for(int n=1;n<MAX_TASKS;n++){
        struct task*t=&tasks[(start+n)%MAX_TASKS];
        if(t->id==0) continue;
        if(t->state==TASK_READY){ next=t; break; }
    }
    if(!next)
        next=(current_task->id!=0 && current_task->state==TASK_READY)
             ? current_task : &tasks[0];
    /* Eager FPU/SSE switch for user cells (ai/llm/embed/voice/renderer
     * are SSE; without this a preempted cell resumes with another
     * cell's XMM/x87/MXCSR). Kernel cells are -mno-sse and never touch
     * FPU/SSE, so kernel<->kernel needs nothing and a stale user image
     * left in the registers while the kernel runs is never read; the
     * next user cell's fxrstor overwrites it wholesale. CR0.TS is never
     * set (arch.c fpu_init clears EM+TS), so no #NM lazy path exists
     * or is needed. Same-cell reschedule: registers already live. */
    if(next!=current_task && cpu_has_sse()){
        if(current_task->is_user)
            __asm__ volatile("fxsave %0"::"m"(current_task->fpu_state)
                             :"memory");
        if(next->is_user)
            __asm__ volatile("fxrstor %0"::"m"(next->fpu_state)
                             :"memory");
    }
    next->state=TASK_RUNNING;
    current_task=next;

    /* address space + ring-transition stack for the incoming cell */
    u32 want_pd=next->is_user?next->as.pd_phys:kernel_pd_phys();
    u32 cur_pd;
    __asm__ volatile("mov %%cr3,%0":"=r"(cur_pd));
    if(cur_pd!=want_pd)
        __asm__ volatile("mov %0,%%cr3"::"r"(want_pd):"memory");
    tss_set_kernel_stack(next->kernel_stack_top);
    return next->esp;
}

void yield(void){
    if(!current_task) return;
    __asm__ volatile("int $0x81");
}
void sleep_ticks(u32 n){
    if(!current_task||n==0){ yield(); return; }
    current_task->wake_tick=ticks+n;
    current_task->state=TASK_SLEEPING;
    yield();
}
void task_exit(void){
    if(current_task) task_set_dead(current_task);
    for(;;) yield();
}
void sched_wake_input(void){
    for(int i=1;i<MAX_TASKS;i++)
        if(tasks[i].state==TASK_WAITING) tasks[i].state=TASK_READY;
}
int task_kill(int id){
    if(id<=0||id>=MAX_TASKS) return -1;
    /* idle/monitor/console are system cells (by name: ids shift as
     * services are added, e.g. ai-service is cell 1) */
    if(!strcmp(tasks[id].name,"idle")||!strcmp(tasks[id].name,"monitor")||
       !strcmp(tasks[id].name,"intent-console")||
       !strcmp(tasks[id].name,"desktop"))
        return -1;
    if(tasks[id].state==TASK_UNUSED||tasks[id].state==TASK_DEAD) return -1;
    task_set_dead(&tasks[id]);
    audit_log(PR_USER,"kill cell",1);
    if(current_task && current_task->id==id) yield();
    return 0;
}
int task_count_active(void){
    int n=0;
    for(int i=0;i<MAX_TASKS;i++)
        if(tasks[i].state==TASK_READY||tasks[i].state==TASK_RUNNING||
           tasks[i].state==TASK_SLEEPING||tasks[i].state==TASK_WAITING) n++;
    return n;
}
/* Immediate cleanup of a dead cell (skips the post-mortem grace
 * period). Used when shared resources (pack weight frames) must be
 * released only after the cell's mappings are gone. */
void task_reap_now(int id){
    if(id<=0||id>=MAX_TASKS) return;
    struct task*t=&tasks[id];
    if(t->state!=TASK_DEAD) return;
    if(current_task&&current_task->id==id) return;
    cleanup_slot(t);
    t->state=TASK_UNUSED;
}
void sched_reap(void){
    for(int i=1;i<MAX_TASKS;i++){
        struct task*t=&tasks[i];
        /* grace period: exit codes stay readable, post-mortem ps works */
        if(t->state==TASK_DEAD && ticks-t->dead_tick>300 &&
           (!current_task || current_task->id!=i)){
            cleanup_slot(t);
            t->state=TASK_UNUSED;
        }
    }
}
