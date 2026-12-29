/* Noema syscall ABI - the ONLY way a ring-3 user cell can reach the kernel.
 * int 0x80, number in eax, args in ebx/ecx/edx, result in eax.
 * Every call is capability-checked against the calling cell's principal and
 * every user pointer is validated against the cell's own page tables before
 * the kernel touches it. Negative results are -errno-style codes:
 *   -1 fault/bad pointer   -2 not found/full   -3 capability denied */
#ifndef NOEMA_SYSCALL_H
#define NOEMA_SYSCALL_H

#define SYS_EXIT        0   /* (exit_code) -> never returns */
#define SYS_WRITE       1   /* (buf, len) -> bytes written */
#define SYS_YIELD       2   /* () -> 0 */
#define SYS_SLEEP       3   /* (ticks) -> 0 */
#define SYS_TICKS       4   /* () -> ticks since boot (100 Hz) */
#define SYS_GETPID      5   /* () -> cell id */
#define SYS_OBJ_READ    6   /* (name, buf, max) -> bytes, needs READ */
#define SYS_OBJ_CREATE  7   /* (name, content) -> 0, needs WRITE */
#define SYS_NET_PING    8   /* () -> 0, needs NET */
#define SYS_INPUT_READ  9   /* (buf, max, timeout_ticks) -> len, 0 timeout, -3 denied; needs INPUT */
#define SYS_IPC_SEND    10  /* (dst_pid, buf, len) -> 0, -2 dead, -3 denied, -6 full, -7 too large; needs IPC */
#define SYS_IPC_RECV    11  /* (buf, max, timeout_ticks) -> len, 0 timeout, -3 denied; needs IPC */
#define SYS_IPC_SENDER  12  /* () -> pid of last received message sender */
#define SYS_IPC_FIND    13  /* (name, name_len) -> pid or -2; needs IPC */
#define SYS_AI_ASK      14  /* (prompt, len, max_tokens) -> request id, -3 denied, -2 no service, -6 quota; needs AI */
#define SYS_AI_RECV     15  /* (buf, max, timeout_ticks) -> chunk len, 0 timeout, -1 done; needs AI */
#define SYS_GUI_CREATE  16  /* (title, len, w<<16|h) -> window id; needs GUI */
#define SYS_GUI_DRAW    17  /* (gui_draw_args*) -> 0; needs GUI */
#define SYS_GUI_IMAGE   18  /* (gui_image_args*) -> 0; needs GUI */
#define SYS_GUI_POLL    19  /* (win, timeout, out4_ptr) -> event type; needs GUI */
#define SYS_GUI_CLOSE   20  /* (win) -> 0; needs GUI */
#define SYS_SOCK_CREATE 21  /* (proto 1=TCP 2=UDP) -> handle; needs NET */
#define SYS_SOCK_CONNECT 22 /* (handle, ip, port) -> 0; needs NET */
#define SYS_SOCK_SEND   23  /* (handle, buf, len<=1024) -> sent; needs NET */
#define SYS_SOCK_RECV   24  /* (handle, buf, len|timeout<<16) -> n/0/-1; NET */
#define SYS_SOCK_CLOSE  25  /* (handle) -> 0; needs NET */
#define SYS_SOCK_BIND   26  /* (handle, port) -> 0; needs NET */
#define SYS_SOCK_LISTEN 27  /* (handle) -> 0; needs NET */
#define SYS_SOCK_ACCEPT 28  /* (handle, timeout) -> new handle; needs NET */
#define SYS_SOCK_SENDTO 29  /* (sock_io_args*) -> sent; needs NET */
#define SYS_SOCK_RECVFROM 30 /* (sock_io_args*) -> n, fills from addr; NET */
#define SYS_DNS_RESOLVE 31  /* (name, len) -> IPv4 u32 or negative; NET */
#define SYS_NET_FRAME_SEND 32 /* (frame, len) -> 0; net-service principal only */
#define SYS_NET_FRAME_RECV 33 /* (buf, max) -> frame len or 0; service only */
#define SYS_NET_LINK    34  /* (net_link_info*) -> 0; service only */
#define SYS_HTTPS_GET   35  /* (https_args*) -> bytes or negative; NET */
#define SYS_ROBOT_SEND  36  /* (buf, len<=128) -> sent; robot principal + RIGHT_ROBOT */
#define SYS_ROBOT_RECV  37  /* (buf, max, timeout_ticks) -> line len/0; robot only */
struct https_args {
    unsigned int url;           /* user pointer */
    unsigned int url_len;
    unsigned int buf;           /* user pointer */
    unsigned int buf_max;
};
struct sock_io_args {
    int handle;
    unsigned int ip;            /* host order a<<24|b<<16|c<<8|d */
    unsigned short port;
    unsigned short len;
    unsigned int buf;           /* user pointer */
    int timeout_ticks;
};
struct net_link_info {
    unsigned char mac[6];
    unsigned char present, virtio;
    unsigned int tx_packets, rx_packets, tx_bytes, rx_bytes, irq_count;
    unsigned short queue_size;
    unsigned char irq, link_up;
};
struct net_status {
    unsigned char mac[6];
    unsigned char dhcp_state;   /* 0 init 1 discovering 2 bound 3 static */
    unsigned char link_up;
    unsigned int ip, mask, gateway, dns, lease_secs;
    unsigned int tx_frames, rx_frames, tx_bytes, rx_bytes, dropped;
    unsigned int arp_entries, sockets_open, tcp_conns;
};
/* kernel socket manager <-> net service cell IPC protocol */
enum net_op {
    NET_OP_PING=1, NET_OP_STATUS, NET_OP_DHCP, NET_OP_DNS, NET_OP_PING_HOST,
    NET_OP_SOCK_CREATE, NET_OP_SOCK_BIND, NET_OP_SOCK_LISTEN,
    NET_OP_SOCK_ACCEPT, NET_OP_SOCK_CONNECT, NET_OP_SOCK_SEND,
    NET_OP_SOCK_RECV, NET_OP_SOCK_CLOSE, NET_OP_SOCK_SENDTO,
    NET_OP_SOCK_RECVFROM, NET_OP_SOCKETS, NET_OP_ROUTES, NET_OP_ARP
};
struct net_msg {
    unsigned char op;
    signed char sock;
    unsigned short len;         /* payload bytes in data[] */
    unsigned int req_id;
    unsigned int addr;          /* IPv4 host order */
    unsigned short port;
    unsigned short aux;         /* proto / timeout / flags */
    unsigned int addr2;
    unsigned short port2;
    short status;               /* response: 0 ok, negative error */
    unsigned char data[1024];
};
struct gui_draw_args {
    int win, op, x, y, w, h;    /* op: 0 clear 1 rect 2 text 3 border */
    unsigned int color;
    char text[40];
};
struct gui_image_args {
    int win, x, y, w, h;        /* RGB332 pixels, max 64x64 */
    unsigned int pixels;        /* user pointer */
    int len;
};

/* AI service cell launch config at arena base; model bytes at AI_MODEL_OFFSET */
#define AI_LAUNCH_MAGIC 0x49414F4Eu   /* 'NOAI' */
#define AI_MODEL_OFFSET 0x4000u
struct ai_launch {
    unsigned int magic;
    unsigned int model_len;
    unsigned int arena_size;
    char name[32];
};
/* Pack service cells (llm_service / embed_service): weights are RO
 * shared pages at USER_SHARED_VA, scratch/KV in the demand region. */
#define PACK_LAUNCH_MAGIC 0x4B434150u   /* 'PACK' */
struct pack_launch {
    unsigned int magic;
    unsigned int pack_len;        /* bytes mapped at USER_SHARED_VA */
    unsigned int ctx_cap;         /* bounded KV context (llm) / seq cap */
    unsigned int demand_cap;      /* quota bytes for demand region */
    char name[32];
    unsigned int kv_mode;         /* llm KV cache: 0=fp16, 1=int8 (kv8) */
};

/* User-cell virtual address layout (v1.4: 1 GiB window, PDEs 256..511):
 *   0x40000000  code + rodata   (read-only, up to 1 MiB; v1.5 renderer
 *                                cell carries QuickJS ~0.6 MiB)
 *   0x40100000  arena           (read/write, eager; default 288 KiB)
 *   ...         guard page, then 16 KiB stack
 *   0x50000000  shared weights  (read-only pack pages, service cells;
 *                                512 MiB VA: largest pack is Qwen3
 *                                406 MiB, ai pull caps at 512 MiB)
 *   0x70000000  demand region   (reserved VA, pages on first touch,
 *                                per-cell quota; KV cache + scratch.
 *                                Was 0x60000000 until v1.6: packs
 *                                >256 MiB (Coder/Qwen3) overlapped
 *                                demand VA and the cell faulted on
 *                                its first KV/hash write)
 * Everything else in the cell's address space is supervisor-only kernel
 * mapping: touching it from ring 3 page-faults and the cell is killed. */
#define USER_BASE       0x40000000u
#define USER_CODE_MAX   0x100000u
#define USER_ARENA      0x40100000u
#define USER_ARENA_SIZE 0x48000u
#define USER_WINDOW_TOP 0x80000000u
#define USER_SHARED_VA  0x50000000u
#define USER_DEMAND_VA  0x70000000u
#define USER_DEMAND_SIZE 0x10000000u    /* 256 MiB reserved VA */
/* Kokoro voice cell: fp32 weights + scratch exceed 256 MiB, so
 * its demand region starts lower (pack is 82 MiB at shared VA,
 * well clear of 0x60000000; cell_as overlap check enforces). */
#define USER_DEMAND_VA_BIG   0x60000000u
#define USER_DEMAND_SIZE_BIG 0x20000000u /* 512 MiB reserved VA */

/* Launch config the kernel preloads at USER_ARENA for the WASM runtime cell.
 * Module bytes follow at USER_ARENA + WASM_MODULE_OFFSET. */
#define WASM_LAUNCH_MAGIC 0x4D534157u   /* 'WASM' */
#define WASM_MODE_RUN      0
#define WASM_MODE_VALIDATE 1
#define WASM_MODULE_OFFSET 0x1000u
#define WASM_MODULE_MAX    0x4000u      /* 16 KiB */
#define WASM_LINEAR_OFFSET 0x8000u      /* linear memory in arena */
#define WASM_LINEAR_MAX    0x40000u     /* 256 KiB = four WASM pages */
struct wasm_launch {
    unsigned int magic;
    unsigned int mode;
    unsigned int module_len;
    unsigned int fuel;           /* instruction budget */
    unsigned int mem_limit;      /* linear memory cap in bytes */
    char name[32];
};

#endif
