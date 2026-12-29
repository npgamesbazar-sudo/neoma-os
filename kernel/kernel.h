/* Noema OS - kernel-wide contract.
 * Intention-native, capability-secured. See docs/ARCHITECTURE.md. */
#ifndef NOEMA_KERNEL_H
#define NOEMA_KERNEL_H

typedef unsigned char      u8;
typedef short i16;
typedef unsigned short     u16;
typedef unsigned int       u32;
typedef int                i32;
typedef signed char        i8;
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int       size_t;
typedef __builtin_va_list  va_list;
#define va_start __builtin_va_start
#define va_arg   __builtin_va_arg
#define va_end   __builtin_va_end
#define NULL ((void*)0)
#define true 1
#define false 0
typedef int bool;

/* ---------- boot info (filled by boot/stage2.S at physical 0x0500) ---------- */
struct boot_info {
    u32 magic;          /* 'NOEB' */
    u32 mem_map_count;
    u32 mem_map_addr;   /* e820 entries, 24 bytes each */
    u32 lfb;            /* linear framebuffer physical address, 0 = text mode */
    u32 pitch;          /* bytes per scanline */
    u32 width, height, bpp;
    u32 boot_drive;
};
struct e820_entry { u32 base_lo, base_hi, len_lo, len_hi, type, acpi; };

/* ---------- port I/O ---------- */
static inline u8  inb(u16 p){ u8 v; __asm__ volatile("inb %1,%0":"=a"(v):"Nd"(p)); return v; }
static inline u16 inw(u16 p){ u16 v; __asm__ volatile("inw %1,%0":"=a"(v):"Nd"(p)); return v; }
static inline u32 inl(u16 p){ u32 v; __asm__ volatile("inl %1,%0":"=a"(v):"Nd"(p)); return v; }
static inline void outb(u16 p,u8 v){ __asm__ volatile("outb %0,%1"::"a"(v),"Nd"(p)); }
static inline void outw(u16 p,u16 v){ __asm__ volatile("outw %0,%1"::"a"(v),"Nd"(p)); }
static inline void outl(u16 p,u32 v){ __asm__ volatile("outl %0,%1"::"a"(v),"Nd"(p)); }
static inline void io_wait(void){ outb(0x80,0); }
static inline void cli(void){ __asm__ volatile("cli"); }
static inline void sti(void){ __asm__ volatile("sti"); }
static inline u32 read_cr0(void){ u32 v; __asm__ volatile("mov %%cr0,%0":"=r"(v)); return v; }
static inline u32 read_cr2(void){ u32 v; __asm__ volatile("mov %%cr2,%0":"=r"(v)); return v; }
static inline u32 irq_save(void){ u32 f; __asm__ volatile("pushf; pop %0; cli":"=r"(f)::"memory"); return f; }
static inline void irq_restore(u32 f){ __asm__ volatile("push %0; popf"::"r"(f):"memory","cc"); }

/* ---------- lib.c ---------- */
size_t strlen(const char*s);
char *strcpy(char*d,const char*s);
char *strncpy(char*d,const char*s,size_t n);
int strcmp(const char*a,const char*b);
int strncmp(const char*a,const char*b,size_t n);
int strcasecmp(const char*a,const char*b);
int strncasecmp(const char*a,const char*b,size_t n);
char *strcat(char*d,const char*s);
char *strchr(const char*s,int c);
char *strrchr(const char*s,int c);
const char *strcasestr(const char*hay,const char*needle);
const char *strstr(const char*hay,const char*needle);
void *memset(void*d,int v,size_t n);
void *memcpy(void*d,const void*s,size_t n);
void *memmove(void*d,const void*s,size_t n);
int memcmp(const void*a,const void*b,size_t n);
int atoi(const char*s);
int tolower(int c);
int isspace(int c);
int isalpha(int c);
int isdigit(int c);
u32 fnv1a(const void*data,size_t len);
u32 rand32(void);
int vsnprintf(char*buf,size_t size,const char*fmt,va_list ap);
int snprintf(char*buf,size_t size,const char*fmt,...);
int kprintf(const char*fmt,...);

/* ---------- console.c ---------- */
enum { COL_FG=0, COL_DIM, COL_ACCENT, COL_VIOLET, COL_GREEN, COL_AMBER, COL_RED, COL_WHITE };
void console_init(struct boot_info*bi);
void console_clear(void);
void console_putc(char c);
void console_puts(const char*s);
void console_set_color(int col);
int  console_color(void);
void console_backspace(void);
void console_status_right(const char*s);   /* dynamic right side of top bar */
void console_cursor_tick(void);
void console_panic_mode(void);
void console_write(const char*s,int len);
void console_unlock_force(void);   /* fault path: never block on the lock */            /* blink, called by monitor cell */
int  console_is_gfx(void);
int  console_cols(void);
int  console_rows(void);
void console_set_gui_mode(int on);         /* desktop owns the framebuffer */
int  console_gui_mode(void);
int  console_fb_info(volatile u32**lfb,u32*pitch_px,u32*w,u32*h);
char console_grid_char(int x,int y);
int  console_grid_color(int x,int y);
int  console_cursor_x(void);
int  console_cursor_y(void);

/* ---------- arch.c: serial, interrupts, memory ---------- */
void serial_init(void);
void serial_putc(char c);
void serial_puts(const char*s);
int  serial_poll_char(void);               /* -1 if none */
void serial_irq(void);
void idt_init(void);
void pic_init(void);
void pit_init(u32 hz);
void keyboard_init(void);
void mouse_init(void);
int  mouse_present(void);
void irq_eoi(int irq);
void irq_unmask(int irq);
void net_irq_handler(int irq);   /* virtio_net.c */
extern volatile u32 ticks;                 /* 100 Hz */
void pmm_init(struct boot_info*bi);
u32  frame_alloc(void);                    /* physical addr or 0 */
void frame_free(u32 phys);
void pmm_stats(u32*total_kb,u32*used_kb);
void paging_init(struct boot_info*bi);
void paging_map_mmio(u32 phys);            /* identity-map the 4MB region */
void gdt_init(void);                       /* kernel+user segments and TSS */
void tss_set_kernel_stack(u32 esp0);
u32  kernel_pd_phys(void);

/* per-cell address space (Phase 2): own page directory, private code/arena/
 * stack pages at USER_BASE, kernel mappings shared supervisor-only */
struct task;
/* v1.4 memory overhaul: a cell window spans PDEs 256..511
 * (VA 0x40000000..0x7FFFFFFF, 1 GiB) with page tables allocated on
 * demand. Owned frames are tracked in a dynamic list; shared frames
 * (model-pack weight pages) are mapped read-only and NOT freed on
 * reap - the kernel pack cache owns them. A demand region is
 * reserved VA only: pages materialize on first touch, bounded by a
 * per-cell byte cap (quota), zero-filled, RW+user. */
struct cell_as {
    u32 pd_phys;
    u32 *pts;                             /* [256] PT phys by PDE-256, 0=none */
    u32 *frames;                          /* owned frames, freed on reap */
    int frame_count, frame_cap;
    u32 arena_size;
    u32 stack_top;
    u32 window_top;                       /* highest valid user VA + 1 */
    u32 shared_base, shared_size;         /* RO shared weight window */
    u32 demand_base, demand_top;          /* demand-paged region */
    u32 demand_cap, demand_used;          /* quota bytes / materialized */
};
struct cell_spawn {
    const u8 *preload; u32 preload_len;   /* copied into arena base */
    u32 arena_size;                       /* 0 = default */
    const u32 *shared_frames; u32 shared_count; u32 shared_va;
    u32 demand_va, demand_size, demand_cap;
    u32 stack_size;                       /* 0 = 16 KiB default */
    /* per-cell sandbox policy (merge tranche item 2): rights_ceiling
     * 0 = no ceiling beyond the principal's rights; otherwise the
     * cell's effective rights are principal rights AND ceiling, so a
     * later principal grant cannot widen this cell. quota_ticks /
     * syscall_budget 0 = unlimited (long-lived services); a breach
     * kills the cell and is audited. */
    u32 rights_ceiling;
    u32 quota_ticks;
    u32 syscall_budget;
};
int  cell_as_create(const u8*blob,u32 blob_len,const u8*preload,
                    u32 preload_len,u32 preload_off,struct cell_as*out);
int  cell_as_create_ex(const u8*blob,u32 blob_len,const u8*preload,
                       u32 preload_len,u32 preload_off,u32 arena_size,
                       struct cell_as*out);
int  cell_as_create2(const u8*blob,u32 blob_len,
                     const struct cell_spawn*opts,struct cell_as*out);
void cell_as_destroy(struct cell_as*as);
int  cell_demand_fault(struct task*t,u32 va,u32 err); /* 1 = page supplied */
void heap_init(void);
void *kmalloc(size_t n);
void *kcalloc(size_t n);
void *kmalloc_aligned(size_t n,u32 align);
void kfree(void*p);
void heap_stats(u32*total,u32*used,u32*free_blocks);
u32  heap_coalesce(void);                  /* returns bytes reclaimed/merged */

/* input queue (keyboard IRQ + serial), consumed by shell cell */
void input_push(char c);
int  input_getchar(void);                  /* blocks (sleeps) until a char */
int  input_getchar_timeout(u32 timeout_ticks); /* -1 on timeout, 0 = forever */
void input_set_owner(int pid);             /* app cell reading a line */
void input_clear_owner(int pid);
int  input_poll_char(void);                /* -1 if none, never blocks */
int  input_poll_ctrl_c(void);              /* consume only a queued Ctrl-C */
int  cpu_has_sse(void);
void fpu_init(void);
void fpu_template_init(void);   /* sched.c: capture clean FXSAVE template */

/* ---------- sched.c: cells ---------- */
#define MAX_TASKS 16
enum task_state { TASK_UNUSED=0, TASK_READY, TASK_RUNNING, TASK_SLEEPING, TASK_WAITING, TASK_DEAD };
#define IPC_MAX_MSG 1600  /* internal service msgs; app IPC send capped at 128 */
#define IPC_QUEUE_LEN 8
struct ipc_msg { i16 sender; u16 len; u8 data[IPC_MAX_MSG]; };
struct task {
    u32 esp;
    int state;
    int id;
    char name[20];
    int principal;
    void (*fn)(void*);      /* kernel cells only */
    void *arg;
    void *stack_base;       /* kernel stack (all cells have one) */
    u32 kernel_stack_top;
    u32 ticks_used;
    u32 wake_tick;
    u32 quota_ticks;        /* 0 = unlimited; enforced by scheduler accounting */
    u32 rights_ceiling;     /* 0 = principal rights only; else AND mask */
    u32 syscall_budget;     /* 0 = unlimited; counted in syscall_entry */
    u32 syscall_used;
    int is_user;            /* ring-3 cell with its own address space */
    struct cell_as as;      /* valid when is_user */
    int exit_code;
    u32 generation;         /* bumped per slot reuse; approval binding */
    u32 dead_tick;          /* reaping grace period starts here */
    struct ipc_msg ipc_queue[IPC_QUEUE_LEN];
    int ipc_head, ipc_tail, ipc_count;
    int ipc_last_sender;
    u32 wasm_mem_kb;        /* accounting for wasm cells */
    u32 wasm_fuel;
    /* Per-cell x87/SSE state (FXSAVE image, 512 B, 16 B aligned as the
     * instruction requires; aligned member also makes sizeof(struct task)
     * a multiple of 16, so every tasks[] slot stays aligned). User cells
     * only: saved/restored eagerly in sched_switch. Kernel cells are
     * -mno-sse and never touch FPU/SSE, so they need no state. New slots
     * start from the clean template (fninit, MXCSR 0x1F80, XMM zeroed),
     * never from a previous occupant's registers. */
    u8 fpu_state[512] __attribute__((aligned(16)));
};
extern struct task tasks[MAX_TASKS];
extern struct task *current_task;
void sched_init(void);
int  task_create(const char*name,void(*fn)(void*),void*arg,int principal);
int  task_create_user(const char*name,const u8*blob,u32 blob_len,int principal);
int  task_create_user_data(const char*name,const u8*blob,u32 blob_len,
                           const u8*preload,u32 preload_len,int principal);
int  task_create_user_arena(const char*name,const u8*blob,u32 blob_len,
                            const u8*preload,u32 preload_len,u32 arena_size,
                            int principal);
int  task_create_user2(const char*name,const u8*blob,u32 blob_len,
                       int principal,const struct cell_spawn*opts);
int  ipc_enqueue(int dst,int sender,const void*data,u32 len);
void ai_command(char*rest);                /* kernel/ai_cmd.c */
/* ---- model store v2 + pack services (kernel/model_store.c, v1.4) ---- */
#define PACK_STORE_LBA 16384
struct pack_entry {
    char name[32];
    char task[12];              /* chat | embed */
    char licence[16];
    char quant[12];
    u32 bytes;
    u32 lba;                    /* extent start sector */
    u32 params;
    u32 ctx;
    u32 ram_mib;                /* resident estimate at default ctx */
    u8 sha256[32];
    char revision[16];
    u32 state;                  /* 1 installed, 0 free */
    u32 reserved;
};
void pack_store_init(void);                 /* read directory if present */
int  pack_count(void);
const struct pack_entry*pack_at(int i);
const struct pack_entry*pack_find(const char*name);
u32  pack_eff_ram_mib(const struct pack_entry*e); /* catalogue RAM (kv8 profiles) */
u32  pack_store_free_mib(void);
/* spawn llm/embed cell for an installed pack; frames cached RO shared.
 * Returns pid or -1. ctx_cap 0 = choose by RAM. */
int  pack_spawn_service(const char*name,int*is_embed_out);
int  pack_spawn_voice(const char*name,const u8*blob,u32 blob_len,
                      u32 demand_cap); /* v1.7 voice cell */
void voice_command(char*rest);         /* kernel/voice_cmd.c */
void robot_command(char*rest);         /* kernel/robot_cmd.c */
int  robot_diag(void);                 /* virtual-body safety sequence, fails */
int  robot_serial_present(void);       /* arch.c: COM2 UART probe */
int  robot_serial_send(const u8*buf,u32 len);
int  robot_serial_poll(void);          /* -1 if none, else byte */
void voice_gui_listen(void);
void voice_gui_speak(const char*text);
void voice_stop_request(void);
void pack_cache_release(const char*name);   /* drop cached weight frames */
int  pack_cache_frames(const char*name);    /* cached frame count or 0 */
void pack_print_models(void);               /* installed + catalogue */
void pack_info_command(const char*name);
void pack_route_command(const char*task,int ram_budget_mib);
const char*pack_route_pick(const char*task,int ram_budget_mib);
int  pack_pull_command(char*args);          /* approval-gated download */
int  pack_remove_command(const char*name,int confirmed);
int  pack_verify_command(const char*name);
/* embedding service lifecycle + semantic search */
void embed_autoload(void);
void embed_service_tick(void);
int  embed_service_pid(void);
int  embed_ready(void);
int  embed_threshold_milli(void); /* per-model cosine floor x1000 */
const char*embed_model_name(void);
void embed_stop(void);
int  embed_text(const char*text,i16*out,int max_dim); /* dim or -1 */
int  embed_rank_objects(const char*query,int*out_idx,int*out_score_milli,
                        int max_out);       /* count, -1 if unavailable */
void ai_search_command(const char*query);
/* ai_cmd.c hooks used by model_store */
int  ai_ipc_take(int pid,int sender,char*buf,u32 max);
void ai_unload_pack_if(const char*name);
int  ai_current_is_pack(const char*name);
int  ai_service_is_pack(void);
struct ai_model {
    const char *name, *version, *description;
    u32 params, context, memory_kb;
    u32 disk_lba, disk_bytes;   /* model store region on the boot disk */
};
extern const struct ai_model ai_models[];
extern const int ai_model_count;
void ai_service_tick(void);               /* monitor: crash recovery */
void ai_autoload(void);
int  ai_kernel_ask(int principal,int src_pid,const char*prompt,u32 len,
                   u32 max_tokens,u32 temp_x100,int use_context);
int  ai_recv_chunk(int pid,char*buf,u32 max,u32 timeout_ticks,int*done);
int  ai_service_pid(void);
int  ai_broker_suggest(const char*sentence);
int  gui_open_app(const char*name);  /* desktop app by name, 0 ok */
void wasm_command(char*rest);              /* kernel/wasm_cmd.c */
int  wasm_launch_named(const char*name);   /* background launch, pid or -1 */
/* gui.c: native desktop, window manager, WASM graphical ABI */
void gui_init(struct boot_info*bi);
void gui_task(void*arg);
int  gui_is_active(void);
void gui_key_push(int ch,int code,int mods);
void gui_mouse_event(int dx,int dy,int buttons);
void gui_mouse_abs_event(int ax,int ay,int buttons); /* 0..32767 */
int  virtio_tablet_init(void);
int  virtio_tablet_present(void);
void virtio_tablet_poll(void);
int  virtio_tablet_events(void);
void virtio_tablet_last(int*x,int*y);
void virtio_tablet_debug(int*status,int*qsize,int*qenable,int*used,int*avail);
void gui_command(char*rest);
void gui_notify(const char*text);
int  gui_sys_create(int owner_pid,const char*title,int w,int h);
int  gui_sys_draw(int owner_pid,int win_id,int op,int x,int y,int w,int h,
                  u32 color,const char*text,int text_len);
int  gui_sys_image(int owner_pid,int win_id,int x,int y,int w,int h,
                   const u8*pixels,int len);
int  gui_sys_poll(int owner_pid,int win_id,int timeout_ticks,int*out4);
int  gui_sys_close(int owner_pid,int win_id);
/* WASM app registry, generated from sdk app manifests */
struct wasm_app {
    const char *name, *version, *description, *capabilities;
    u32 memory_kb, fuel;
    u32 rights_ceiling;   /* generated from manifest capabilities */
    const u8 *blob, *blob_end;
};
extern const struct wasm_app wasm_apps[];
extern const int wasm_app_count;
void task_set_dead(struct task*t);
void task_reap_now(int id);
int  user_range_ok(struct task*t,u32 ptr,u32 len,int write);
int  copy_from_user_str(struct task*t,char*dst,u32 uptr,u32 max);
int  copy_from_user(struct task*t,void*dst,u32 uptr,u32 len);
int  copy_to_user(struct task*t,u32 uptr,const void*src,u32 len);
__attribute__((regparm(1))) u32 syscall_entry(u32 esp);
__attribute__((regparm(3))) u32 exception_entry(u32 esp,u32 int_no,u32 err);
void sched_become_idle(void);              /* kmain context becomes idle cell */
void yield(void);
void sleep_ticks(u32 n);
void task_exit(void);
void sched_wake_input(void);
int  task_kill(int id);
int  task_count_active(void);
void sched_reap(void);
__attribute__((regparm(2))) u32 sched_switch(u32 cur_esp,int is_timer); /* eax,edx -> eax, see entry.S */

/* ---------- objects.c: capability security + object store ---------- */
enum principal { PR_KERNEL=0, PR_USER, PR_AI, PR_APP, PR_NET, PR_RENDERER, PR_AGENT, PR_ROBOT, PR_COUNT };
#define RIGHT_READ  0x01
#define RIGHT_WRITE 0x02
#define RIGHT_EXEC  0x04
#define RIGHT_NET   0x08
#define RIGHT_SYS   0x10
#define RIGHT_CLOUD 0x20
#define RIGHT_INPUT 0x40
#define RIGHT_IPC   0x80
#define RIGHT_AI    0x100
#define RIGHT_GUI   0x200
#define RIGHT_MIC   0x400   /* sensitive: microphone (ai-services) */
#define RIGHT_CAMERA 0x800  /* sensitive: camera, never identity */
#define RIGHT_SCREEN 0x1000 /* sensitive: screen capture, redacted */
#define RIGHT_SCREEN_CTRL 0x2000 /* sensitive: clicks/keys, per-action approval */
#define RIGHT_VOICE_CLONE 0x4000 /* sensitive: named consent required */
#define RIGHT_ROBOT 0x8000 /* sensitive: robot body serial (COM2), robot cell only */
const char *principal_name(int p);
void caps_init(void);
bool cap_check(int principal,u32 right,const char*action); /* audits denials */
/* per-cell check: principal rights AND the cell's spawn-time ceiling.
 * Ceiling denials audit as "ceiling: <action>" so they are tellable
 * apart from missing principal grants. PR_KERNEL/PR_USER direct user
 * actions keep their existing bypass when no ceiling is set. */
bool cap_check_cell(struct task*t,u32 right,const char*action);
void cap_grant(int principal,u32 rights,u32 seconds);       /* 0 seconds = until revoked */
void cap_revoke(int principal,u32 rights);
u32  cap_rights_of(int principal);
u32  cap_expiry_of(int principal,u32 right);                /* tick or 0 */
/* Sensor sessions (mic/camera/screen): live only while the PR_AI
 * grant lives; revocation/expiry kills the session and indicator. */
int  sensor_start(u32 right,const char*what); /* 0 ok, -1 denied+audited */
void sensor_stop(u32 right);
u32  sensor_active_mask(void);
void audit_log(int principal,const char*action,int allowed);
void audit_print(int last_n);
u32  audit_count(void);
/* newest_index 0 = latest entry; returns 0 ok, -1 out of range */
int  audit_at(int newest_index,u32*tick,int*principal,int*allowed,
              char*action,int cap);

#define MAX_OBJECTS 48
#define OBJ_NAME_MAX 48
#define OBJ_TAGS_MAX 64
#define OBJ_CONTENT_MAX 1024
struct object {
    int used;
    char name[OBJ_NAME_MAX];
    char tags[OBJ_TAGS_MAX];
    char content[OBJ_CONTENT_MAX];
    u32 len;
    u32 hash;
    u32 created_tick;
    char owner[16];
};
extern struct object objects[MAX_OBJECTS];
void objects_init(void);                   /* load from disk if present, else seed */
int  obj_count(void);
struct object *obj_find(const char*name);
int  obj_create(int principal,const char*name,const char*tags,const char*content);
int  obj_append(int principal,const char*name,const char*text);
int  obj_delete(int principal,const char*name);
int  obj_set_tags(int principal,const char*name,const char*tags);
int  obj_replace(int principal,const char*name,const char*tags,const char*content);
int  obj_search(const char*query,int*out_idx,int max_out); /* ranked, returns count */
int  obj_sync(void);                       /* persist to disk; 0 ok, <0 error */
int  obj_dirty(void);
void obj_restore_clean(void); /* diag round-trip must not dirty the store */
int  obj_store_status(void); /* 0 seeded, 1 loaded from disk, 2 seeded+synced */

/* ---------- drivers.c: PCI, ATA disk, e1000 network ---------- */
void pci_init(void);
void pci_print(void);
int  ata_init(void);                       /* 0 if a disk answered IDENTIFY */
const char *ata_model(void);
u32  ata_sectors(void);
int  ata_read(u32 lba,u8 count,void*buf);
int  ata_write(u32 lba,u8 count,const void*buf);
int  ata_read_drive(int drive,u32 lba,u8 count,void*buf);
int  ata_write_drive(int drive,u32 lba,u8 count,const void*buf);
u32  ata_slave_sectors(void);   /* 0 = no primary slave disk */
/* installer + signed updates (kernel/update.c) */
void install_command(char*rest);
/* modern storage backends (kernel/storage.c) */
int  storage_init(void);
int  storage_present(void);
const char *storage_name(void);
const char *storage_model(void);
u32  storage_sectors(int drive);
int  storage_read(int drive,u32 lba,u8 count,void*buf);
int  storage_write(int drive,u32 lba,u8 count,const void*buf);
/* ACPI (kernel/acpi.c) */
int  acpi_init(void);
int  acpi_present(void);
const char *acpi_oem_id(void);
int  acpi_can_poweroff(void);
void acpi_poweroff(void);
void acpi_reboot(void);
/* USB HID (kernel/usb.c) */
int  usb_init(void);
void usb_poll(void);
int  usb_kbd_present(void);
int  usb_mouse_present(void);
void hw_command(char*rest);
void update_command(char*rest);
void net_init(void);
int  net_present(void);
void net_print_info(void);
int  net_ping_as(int principal);           /* via net service; ARP+ICMP */
u32  pci_read32(u8 bus,u8 dev,u8 func,u8 off);
void pci_write32(u8 bus,u8 dev,u8 func,u8 off,u32 v);
int  pci_find(u16 vendor,u16 device,u8*bus,u8*dev,u8*func);
int  e1000_frame_send(const u8*frame,int len);
int  e1000_frame_recv(u8*buf,int max);
int  e1000_mac(u8 mac[6]);
/* virtio_net.c: legacy virtio-net PCI driver, raw frames for net service */
int  virtio_net_init(void);
int  virtio_present(void);
int  virtio_frame_send(const u8*frame,int len);
int  virtio_frame_recv(u8*buf,int max);
void virtio_link_info(void*out);           /* struct net_link_info */
/* net_cmd.c: service lifecycle, socket manager, shell utilities */
void net_autoload(void);
void net_service_tick(void);
int  net_service_pid(void);
int  web_fetch(int owner,const char*url,u8*out,int max,
               char*err,int err_max,char*fingerprint);
int  web_stream(int owner,const char*url,
                int (*sink)(void*,const u8*,int),void*ctx,u32*total_out,
                char*err,int err_max);   /* streaming download, sink!=0 aborts */
int  tls_trust_store(const char*host,const char*fingerprint);
void net_command(char*rest);
int  net_dns_resolve(const char*name,u32 server_ip,u16 server_port,u32*out_ip);
int  net_sock_create(int owner,int proto);
int  net_sock_connect(int owner,int handle,u32 ip,u16 port);
int  net_sock_send(int owner,int handle,const u8*data,int len);
int  net_sock_recv(int owner,int handle,u8*buf,int max,int timeout_ticks);
int  net_sock_close(int owner,int handle);
int  net_sock_bind(int owner,int handle,u16 port);
int  net_sock_listen(int owner,int handle);
int  net_sock_accept(int owner,int handle,int timeout_ticks);
int  net_sock_sendto(int owner,int handle,u32 ip,u16 port,const u8*data,int len);
int  net_sock_recvfrom(int owner,int handle,u8*buf,int max,int timeout_ticks,
                       u32*from_ip,u16*from_port);
int  net_status_cached(void*out);          /* struct net_status, 0 ok */
void net_cleanup_dead_sockets(void);
extern struct boot_info *boot_info_ptr;

/* ---------- intent.c: local intent engine (the AI broker's v0 brain) ---------- */
void intent_handle(char*sentence);
int  intent_approve_pending(void);         /* user approves a held AI action */
/* Approval expiry (merge audit gap): approvals are decisions in
 * context; after the TTL they fail closed as denials. Default
 * 120 s held/GUI, browser agent token capped at 60 s. Shell
 * `approval ttl <secs>` overrides for testing (audited, resets
 * on reboot). Helpers live in kernel/intent.c. */
#define APPROVAL_TTL_DEFAULT_SECS 120
#define AGENT_TOKEN_TTL_CAP_SECS 60
u32  approval_deadline_tick(int cap_secs);
int  approval_expired(u32 deadline_tick);
void approval_ttl_command(char*args);
/* Approval stamp (tranche item 3): expiry (from approval_deadline_tick,
 * so `approval ttl` governs every held action; downloads 300 s) plus
 * requester pid/principal/slot-generation. Check is single-use;
 * expired/requester-gone/missing denied+audited, executes nothing.
 * Approver authority (user shell/GUI) unchanged. */
#define APPROVAL_DOWNLOAD_TTL_TICKS 30000
struct approval_stamp { u32 expiry_tick; int requester_pid;
    int requester_principal; u32 requester_generation;
    u32 arg_hash; };
void approval_stamp_set(struct approval_stamp*st,u32 deadline_tick);
/* Argument-bound (adoption item 1): hash of canonical action string
 * shown to the user. Set returns 0 armed, 1 deduped (same slot,
 * same args, still pending), -1 queue full (max 3 pending, audited,
 * fail-closed). Check_args denies+audits an argument swap and
 * consumes the stamp. */
int  approval_stamp_set_args(struct approval_stamp*st,
                             u32 deadline_tick,const char*canonical);
int  approval_stamp_check(struct approval_stamp*st,const char*what);
int  approval_stamp_check_args(struct approval_stamp*st,
                               const char*what,const char*canonical);
int  diag_audit_seen(const char*action,int allowed,int window);
void automations_tick(void);               /* called by monitor cell */
void automations_print(void);
int  automations_stop_all(void);

/* ---------- shell.c / main.c ---------- */
void shell_task(void*arg);
void monitor_task(void*arg);
void health_print(void);
int  diag_run(int verbose);                /* returns number of failures */
void panic(const char*msg,u32 code);

#endif
