/* Noema v1.5 "Real Web" renderer cell: QuickJS + DOM bindings + IPC.
 *
 * Ring-3 freestanding cell (see tools/build_renderer.sh). The kernel
 * browser service preloads at USER_ARENA:
 *   struct { u32 magic='RNDR'; u32 script_len; u32 dom_len;
 *            u32 parent_pid; char origin[128]; char url[256]; }
 *   script bytes (NUL-terminated; script_len includes the NUL),
 *   DOM snapshot lines "id<TAB>tag<TAB>class<TAB>text\n".
 * It spawns the cell with a 32 MiB demand-region quota at
 * USER_DEMAND_VA; the malloc arena + all mutable state live there
 * (code pages are read-only, so this file has no writable globals).
 *
 * IPC (text, max 1500 bytes) with the parent browser service:
 *   -> "LOG <text>"  "OP setText <id> <text>"  "OP setTitle <text>"
 *      "OP append <parent_id> <tag> <text>"  "OP cookie-set <pair...>"
 *      "FETCH <req_id> <url>"  "DONE"  "ERROR <msg>"
 *   <- "COOKIES <string>" (initial, before script)  "CLICK <id>"
 *      "INPUT <id> <value>"  "FETCHRESP <req_id> <status>\n<body>"
 *      "STOP"
 * Long LOG text is split across messages; OP text is truncated to fit
 * one message (the protocol has no continuation).
 *
 * Page JS gets: document (getElementById/querySelector(All)/
 * createElement/body/title/cookie), elements (textContent/innerText/
 * innerHTML-as-text/value/id/className/tagName/appendChild/
 * addEventListener/removeEventListener/click/get+setAttribute),
 * window/location/navigator/console/alert, setTimeout/setInterval/
 * clear*, queueMicrotask, fetch() (GET only; parent enforces origin
 * and permissions). No require/process/Noema/chrome/Buffer, no
 * Atomics/SharedArrayBuffer, no Intl, no std/os modules; ES module
 * imports are rejected by the module loader (v1.5 scope).
 *
 * Limits: JS heap 24 MiB (JS_SetMemoryLimit), JS stack 512 KiB
 * (JS_SetMaxStackSize; the kernel must give the cell a C stack larger
 * than that plus interpreter frames), ~5 s wall fuel per event-loop
 * turn via the interrupt handler. A STOP arriving while JS is running
 * is queued by the kernel and acted on when the turn ends (fuel caps
 * the wait); the interrupt handler also polls the stop flag.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include "quickjs.h"
#include "shim/shim.h"
#ifndef RENDERER_HOST_TEST
#include "syscall.h" /* kernel/syscall.h via -Ikernel */
#endif

#define RNDR_MAGIC 0x52444e52u /* 'RNDR' */
#define MSG_MAX 1500
#define JS_HEAP_LIMIT (24u * 1024u * 1024u)
#define JS_STACK_LIMIT (512u * 1024u)
#define FUEL_TICKS 500 /* ~5 s at 100 Hz per turn */

struct preload {
    uint32_t magic;
    uint32_t script_len;
    uint32_t dom_len;
    uint32_t parent_pid;
    char origin[128];
    char url[256];
};

struct elem {
    char id[40];
    char tag[32];
    char cls[96];
    char *text;
    char *value;
    JSValue obj;
    int has_obj;
    int is_created;  /* from createElement, temp id c1, c2, ... */
    int appended;    /* OP append already sent */
    int parent_idx;
};
struct timer {
    int id;
    unsigned due_tick;
    int interval_ticks; /* 0 = one-shot */
    JSValue fn;
    int active;
};
struct fetch_req {
    int req_id;
    JSValue resolve;
    JSValue reject;
    int active;
};
struct listener {
    int elem_idx; /* -1 = document */
    char type[12];
    JSValue fn;
    int active;
};
struct rstate {
    int parent_pid;
    char origin[128];
    char url[256];
    char title[256];
    char *cookies;
    JSRuntime *rt;
    JSContext *ctx;
    struct elem *elems;
    int elem_count, elem_cap, body_idx, created_counter;
    struct timer *timers;
    int timer_count, timer_cap, next_timer_id;
    struct fetch_req *fetches;
    int fetch_count, fetch_cap, next_req_id;
    struct listener *listeners;
    int listener_count, listener_cap;
    int stop_flag;
    int parent_dead;
    unsigned deadline_tick;
    int fuel_armed;
    char out_buf[MSG_MAX + 64];
    char msg_buf[MSG_MAX + 64];
    char pending[MSG_MAX + 64];
    int pending_len;
    JSValue document_obj;
    JSValue location_obj;
    int has_document;
};
#ifdef RENDERER_HOST_TEST
static struct rstate host_rstate;
static struct rstate *R(void) { return &host_rstate; }
#else
static struct rstate *R(void)
{
    return (struct rstate *)(uintptr_t)(USER_DEMAND_VA + NOEMA_RENDERER_STATE_OFF);
}
#endif

/* ---------------- small utilities ---------------- */
static void copy_str(char *dst, size_t cap, const char *src)
{
    if (!cap) return;
    size_t i = 0;
    if (src)
        for (; i + 1 < cap && src[i]; i++)
            dst[i] = src[i];
    dst[i] = 0;
}
static char *dup_range(const char *s, size_t n)
{
    char *p = malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n);
    p[n] = 0;
    return p;
}
static int starts_with(const char *s, const char *prefix)
{
    return strncmp(s, prefix, strlen(prefix)) == 0;
}
static int str_eq_ci(const char *a, const char *b)
{
    return strcasecmp(a, b) == 0;
}
static void *grow_array(void *arr, int *cap, int need, size_t elem_size)
{
    if (need <= *cap)
        return arr;
    int ncap = *cap ? *cap * 2 : 16;
    while (ncap < need)
        ncap *= 2;
    void *na = realloc(arr, (size_t)ncap * elem_size);
    if (!na)
        return NULL;
    *cap = ncap;
    return na;
}

/* ---------------- IPC out ---------------- */
static int send_raw(const char *buf, int len)
{
    struct rstate *st = R();
    if (len > MSG_MAX)
        len = MSG_MAX;
    for (int attempt = 0; attempt < 100; attempt++) {
        int rc = noema_plat_ipc_send(st->parent_pid, buf, len);
        if (rc == 0)
            return 0;
        if (rc == -6) { /* parent queue full: brief backoff */
            noema_plat_sleep(1);
            continue;
        }
        st->parent_dead = 1;
        return -1;
    }
    st->parent_dead = 1;
    return -1;
}
static int send_msg(const char *msg)
{
    return send_raw(msg, (int)strlen(msg));
}
/* "LOG <text>", splitting long text across messages at 1400 bytes. */
static void send_log(const char *text)
{
    struct rstate *st = R();
    size_t len = strlen(text);
    size_t off = 0;
    if (len == 0) {
        send_msg("LOG ");
        return;
    }
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > 1400)
            chunk = 1400;
        memcpy(st->out_buf, "LOG ", 4);
        memcpy(st->out_buf + 4, text + off, chunk);
        st->out_buf[4 + chunk] = 0;
        if (send_raw(st->out_buf, (int)(4 + chunk)) < 0)
            return;
        off += chunk;
    }
}
/* OP with a trailing text payload, truncated to fit one message. */
static void send_op_text(const char *prefix, const char *text)
{
    struct rstate *st = R();
    size_t plen = strlen(prefix);
    size_t room = MSG_MAX - plen;
    size_t tlen = strlen(text);
    if (tlen > room)
        tlen = room;
    memcpy(st->out_buf, prefix, plen);
    memcpy(st->out_buf + plen, text, tlen);
    st->out_buf[plen + tlen] = 0;
    send_raw(st->out_buf, (int)(plen + tlen));
}
static void send_error(const char *msg)
{
    send_op_text("ERROR ", msg);
}

/* ---------------- QuickJS runtime hooks ---------------- */
static void *mf_malloc(JSMallocState *s, size_t size)
{
    if (size == 0)
        size = 1;
    if (s->malloc_limit && s->malloc_size + size > s->malloc_limit)
        return NULL;
    void *ptr = malloc(size);
    if (!ptr)
        return NULL;
    s->malloc_count++;
    s->malloc_size += malloc_usable_size(ptr) + 8;
    return ptr;
}
static void mf_free(JSMallocState *s, void *ptr)
{
    if (!ptr)
        return;
    s->malloc_count--;
    s->malloc_size -= malloc_usable_size(ptr) + 8;
    free(ptr);
}
static void *mf_realloc(JSMallocState *s, void *ptr, size_t size)
{
    if (!ptr)
        return mf_malloc(s, size);
    if (size == 0) {
        mf_free(s, ptr);
        return NULL;
    }
    size_t old = malloc_usable_size(ptr);
    if (s->malloc_limit && s->malloc_size + size > s->malloc_limit + old)
        return NULL;
    void *np = realloc(ptr, size);
    if (!np)
        return NULL;
    s->malloc_size += malloc_usable_size(np) - old;
    return np;
}
static size_t mf_usable(const void *ptr)
{
    return malloc_usable_size(ptr);
}
static int interrupt_handler(JSRuntime *rt, void *opaque)
{
    (void)rt; (void)opaque;
    struct rstate *st = R();
    if (st->stop_flag)
        return 1;
    if (st->fuel_armed) {
        int diff = (int)((unsigned)noema_plat_ticks() - st->deadline_tick);
        if (diff >= 0)
            return 1;
    }
    return 0;
}
static void arm_fuel(void)
{
    struct rstate *st = R();
    st->deadline_tick = (unsigned)noema_plat_ticks() + FUEL_TICKS;
    st->fuel_armed = 1;
}
static JSModuleDef *module_loader(JSContext *ctx, const char *module_name,
                                  void *opaque)
{
    (void)opaque;
    JS_ThrowTypeError(ctx,
        "ES module imports are not supported in the Noema v1.5 renderer (%s)",
        module_name);
    return NULL;
}
static void report_exception(JSContext *ctx, const char *what)
{
    JSValue exc = JS_GetException(ctx);
    const char *s = JS_ToCString(ctx, exc);
    char buf[512];
    snprintf(buf, sizeof buf, "%s: %s", what, s ? s : "(unknown error)");
    send_error(buf);
    if (s)
        JS_FreeCString(ctx, s);
    /* stack trace to LOG for debugging, best effort */
    if (JS_IsObject(exc)) {
        JSValue stack = JS_GetPropertyStr(ctx, exc, "stack");
        if (!JS_IsException(stack) && !JS_IsUndefined(stack)) {
            const char *ss = JS_ToCString(ctx, stack);
            if (ss) {
                send_log(ss);
                JS_FreeCString(ctx, ss);
            }
        }
        JS_FreeValue(ctx, stack);
    }
    JS_FreeValue(ctx, exc);
}
/* Pump the promise job queue; each job is its own fuel turn. */
static void pump_jobs(void)
{
    struct rstate *st = R();
    for (int i = 0; i < 10000; i++) {
        if (!JS_IsJobPending(st->rt))
            return;
        arm_fuel();
        JSContext *pctx = NULL;
        int rc = JS_ExecutePendingJob(st->rt, &pctx);
        if (rc < 0)
            report_exception(pctx ? pctx : st->ctx, "uncaught (in promise)");
        if (st->stop_flag || st->parent_dead)
            return;
    }
    send_log("renderer: job queue did not drain after 10000 jobs");
}

/* ---------------- DOM storage ---------------- */
static int elem_new(const char *id, const char *tag, const char *cls,
                    const char *text, int is_created)
{
    struct rstate *st = R();
    struct elem *ne = grow_array(st->elems, &st->elem_cap,
                                 st->elem_count + 1, sizeof(struct elem));
    if (!ne)
        return -1;
    st->elems = ne;
    struct elem *e = &st->elems[st->elem_count];
    memset(e, 0, sizeof *e);
    copy_str(e->id, sizeof e->id, id);
    copy_str(e->tag, sizeof e->tag, tag);
    copy_str(e->cls, sizeof e->cls, cls);
    e->text = dup_range(text ? text : "", text ? strlen(text) : 0);
    e->value = NULL;
    e->obj = JS_UNDEFINED;
    e->is_created = is_created;
    e->appended = !is_created;
    e->parent_idx = -1;
    return st->elem_count++;
}
static int elem_find_id(const char *id)
{
    struct rstate *st = R();
    for (int i = 0; i < st->elem_count; i++)
        if (strcmp(st->elems[i].id, id) == 0)
            return i;
    return -1;
}
static void elem_set_text(int idx, const char *text, int notify)
{
    struct rstate *st = R();
    struct elem *e = &st->elems[idx];
    char *nt = dup_range(text, strlen(text));
    if (nt) {
        free(e->text);
        e->text = nt;
    }
    if (notify && e->appended) {
        char prefix[80];
        snprintf(prefix, sizeof prefix, "OP setText %s ", e->id);
        send_op_text(prefix, text);
    }
    if (str_eq_ci(e->tag, "title")) {
        copy_str(st->title, sizeof st->title, text);
        if (notify)
            send_op_text("OP setTitle ", text);
    }
}
static int class_has(const char *cls, const char *want)
{
    size_t wlen = strlen(want);
    const char *p = cls;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        const char *start = p;
        while (*p && *p != ' ' && *p != '\t') p++;
        if ((size_t)(p - start) == wlen && strncmp(start, want, wlen) == 0)
            return 1;
    }
    return 0;
}
/* Selector subset: #id, .class, tag, tag.class, tag#id, * */
static int selector_matches(const struct elem *e, const char *sel)
{
    while (*sel == ' ' || *sel == '\t') sel++;
    char buf[160];
    copy_str(buf, sizeof buf, sel);
    size_t len = strlen(buf);
    while (len && (buf[len - 1] == ' ' || buf[len - 1] == '\t'))
        buf[--len] = 0;
    if (!len)
        return 0;
    if (buf[0] == '#')
        return strcmp(e->id, buf + 1) == 0;
    if (buf[0] == '.')
        return class_has(e->cls, buf + 1);
    if (strcmp(buf, "*") == 0)
        return 1;
    char *dot = strchr(buf, '.');
    char *hash = strchr(buf, '#');
    if (dot) {
        *dot = 0;
        return str_eq_ci(e->tag, buf) && class_has(e->cls, dot + 1);
    }
    if (hash) {
        *hash = 0;
        return str_eq_ci(e->tag, buf) && strcmp(e->id, hash + 1) == 0;
    }
    return str_eq_ci(e->tag, buf);
}

/* ---------------- JS binding helpers ---------------- */
static void define_method(JSContext *ctx, JSValue obj, const char *name,
                          JSCFunction *fn, int length)
{
    JSValue f = JS_NewCFunction(ctx, fn, name, length);
    JS_DefinePropertyValueStr(ctx, obj, name, f,
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
}
typedef JSValue JSGetter(JSContext *ctx, JSValueConst this_val);
typedef JSValue JSSetter(JSContext *ctx, JSValueConst this_val,
                         JSValueConst val);
static void define_getset(JSContext *ctx, JSValue obj, const char *name,
                          JSGetter *getter, JSSetter *setter)
{
    JSAtom atom = JS_NewAtom(ctx, name);
    JSValue g = getter ? JS_NewCFunction2(ctx, (JSCFunction *)(void *)getter,
                                          name, 0, JS_CFUNC_getter, 0)
                       : JS_UNDEFINED;
    JSValue s = setter ? JS_NewCFunction2(ctx, (JSCFunction *)(void *)setter,
                                          name, 1, JS_CFUNC_setter, 0)
                       : JS_UNDEFINED;
    JS_DefinePropertyGetSet(ctx, obj, atom, g, s, JS_PROP_CONFIGURABLE);
    JS_FreeAtom(ctx, atom);
}
static int elem_idx_of(JSContext *ctx, JSValueConst this_val)
{
    JSValue v = JS_GetPropertyStr(ctx, this_val, "__noema_eid");
    int idx = -1;
    if (JS_IsNumber(v))
        JS_ToInt32(ctx, &idx, v);
    JS_FreeValue(ctx, v);
    struct rstate *st = R();
    if (idx < 0 || idx >= st->elem_count)
        return -1;
    return idx;
}

/* listeners (defined here; dispatch below) */
static void add_listener(int elem_idx, const char *type, JSValue fn, int is_prop)
{
    struct rstate *st = R();
    if (is_prop) {
        /* replace previous on<type> handler for this element */
        for (int i = 0; i < st->listener_count; i++) {
            struct listener *l = &st->listeners[i];
            if (l->active && l->elem_idx == elem_idx &&
                l->type[0] && strcmp(l->type + 1, type) == 0 &&
                l->type[0] == '\x01') {
                JS_FreeValue(st->ctx, l->fn);
                l->fn = JS_DupValue(st->ctx, fn);
                return;
            }
        }
    }
    struct listener *nl = grow_array(st->listeners, &st->listener_cap,
                                     st->listener_count + 1,
                                     sizeof(struct listener));
    if (!nl)
        return;
    st->listeners = nl;
    struct listener *l = &st->listeners[st->listener_count++];
    memset(l, 0, sizeof *l);
    l->elem_idx = elem_idx;
    if (is_prop) {
        l->type[0] = '\x01';
        copy_str(l->type + 1, sizeof l->type - 1, type);
    } else {
        copy_str(l->type, sizeof l->type, type);
    }
    l->fn = JS_DupValue(st->ctx, fn);
    l->active = 1;
}
static JSValue get_elem_obj(int idx);

static JSValue el_get_id(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0) return JS_UNDEFINED;
    return JS_NewString(ctx, R()->elems[idx].id);
}
static JSValue el_set_id(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || 0) return JS_UNDEFINED;
    const char *s = JS_ToCString(ctx, val);
    if (s) {
        copy_str(R()->elems[idx].id, sizeof R()->elems[idx].id, s);
        JS_FreeCString(ctx, s);
    }
    return JS_UNDEFINED;
}
static JSValue el_get_class(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0) return JS_UNDEFINED;
    return JS_NewString(ctx, R()->elems[idx].cls);
}
static JSValue el_set_class(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || 0) return JS_UNDEFINED;
    const char *s = JS_ToCString(ctx, val);
    if (s) {
        copy_str(R()->elems[idx].cls, sizeof R()->elems[idx].cls, s);
        JS_FreeCString(ctx, s);
    }
    return JS_UNDEFINED;
}
static JSValue el_get_tag(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0) return JS_UNDEFINED;
    char up[32];
    copy_str(up, sizeof up, R()->elems[idx].tag);
    for (int i = 0; up[i]; i++)
        if (up[i] >= 'a' && up[i] <= 'z') up[i] -= 32;
    return JS_NewString(ctx, up);
}
static JSValue el_get_text(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0) return JS_UNDEFINED;
    const char *t = R()->elems[idx].text;
    return JS_NewString(ctx, t ? t : "");
}
static JSValue el_set_text(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || 0) return JS_UNDEFINED;
    if (JS_IsNull(val) || JS_IsUndefined(val)) {
        elem_set_text(idx, "", 1);
        return JS_UNDEFINED;
    }
    const char *s = JS_ToCString(ctx, val);
    if (s) {
        elem_set_text(idx, s, 1);
        JS_FreeCString(ctx, s);
    }
    return JS_UNDEFINED;
}
/* innerHTML: text-only approximation (tags stripped on set). */
static JSValue el_set_html(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || 0) return JS_UNDEFINED;
    if (JS_IsNull(val) || JS_IsUndefined(val)) {
        elem_set_text(idx, "", 1);
        return JS_UNDEFINED;
    }
    const char *s = JS_ToCString(ctx, val);
    if (!s) return JS_UNDEFINED;
    size_t len = strlen(s);
    char *buf = malloc(len + 1);
    if (buf) {
        size_t o = 0;
        int in_tag = 0;
        for (size_t i = 0; i < len; i++) {
            if (s[i] == '<') { in_tag = 1; continue; }
            if (s[i] == '>') { in_tag = 0; continue; }
            if (in_tag) continue;
            if (s[i] == '&') {
                if (strncmp(s + i, "&amp;", 5) == 0) { buf[o++] = '&'; i += 4; continue; }
                if (strncmp(s + i, "&lt;", 4) == 0) { buf[o++] = '<'; i += 3; continue; }
                if (strncmp(s + i, "&gt;", 4) == 0) { buf[o++] = '>'; i += 3; continue; }
                if (strncmp(s + i, "&quot;", 6) == 0) { buf[o++] = '"'; i += 5; continue; }
                if (strncmp(s + i, "&#39;", 5) == 0) { buf[o++] = '\''; i += 4; continue; }
                if (strncmp(s + i, "&nbsp;", 6) == 0) { buf[o++] = ' '; i += 5; continue; }
            }
            buf[o++] = s[i];
        }
        buf[o] = 0;
        elem_set_text(idx, buf, 1);
        free(buf);
    }
    JS_FreeCString(ctx, s);
    return JS_UNDEFINED;
}
static JSValue el_get_value(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0) return JS_UNDEFINED;
    struct elem *e = &R()->elems[idx];
    if (e->value)
        return JS_NewString(ctx, e->value);
    if (str_eq_ci(e->tag, "input") || str_eq_ci(e->tag, "textarea") ||
        str_eq_ci(e->tag, "select"))
        return JS_NewString(ctx, e->text ? e->text : "");
    return JS_NewString(ctx, "");
}
static JSValue el_set_value(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || 0) return JS_UNDEFINED;
    const char *s = (JS_IsNull(val) || JS_IsUndefined(val))
                        ? NULL : JS_ToCString(ctx, val);
    {
        struct elem *e = &R()->elems[idx];
        const char *val = s ? s : "";
        char *nv = dup_range(val, strlen(val));
        if (nv) { free(e->value); e->value = nv; }
        if (s) JS_FreeCString(ctx, s);
    }
    return JS_UNDEFINED;
}
static JSValue el_append_child(JSContext *ctx, JSValueConst this_val,
                               int argc, JSValueConst *argv)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || argc < 1)
        return JS_ThrowTypeError(ctx, "appendChild: invalid argument");
    int child = elem_idx_of(ctx, argv[0]);
    if (child < 0)
        return JS_ThrowTypeError(ctx, "appendChild: not an element");
    struct rstate *st = R();
    struct elem *c = &st->elems[child];
    struct elem *p = &st->elems[idx];
    c->parent_idx = idx;
    if (c->is_created && !c->appended) {
        /* NOTE: OP append carries no child id; the parent must mirror
           the c1,c2,... counter in append order for later OP setText /
           CLICK correlation. Flagged to the parent integrator. */
        char prefix[128];
        snprintf(prefix, sizeof prefix, "OP append %s %s ", p->id, c->tag);
        send_op_text(prefix, c->text ? c->text : "");
        c->appended = 1;
    }
    return JS_DupValue(ctx, argv[0]);
}
static JSValue el_add_listener(JSContext *ctx, JSValueConst this_val,
                               int argc, JSValueConst *argv)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || argc < 2 || !JS_IsFunction(ctx, argv[1]))
        return JS_UNDEFINED;
    const char *type = JS_ToCString(ctx, argv[0]);
    if (type) {
        add_listener(idx, type, argv[1], 0);
        JS_FreeCString(ctx, type);
    }
    return JS_UNDEFINED;
}
static JSValue el_remove_listener(JSContext *ctx, JSValueConst this_val,
                                  int argc, JSValueConst *argv)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || argc < 2)
        return JS_UNDEFINED;
    const char *type = JS_ToCString(ctx, argv[0]);
    if (!type)
        return JS_UNDEFINED;
    struct rstate *st = R();
    for (int i = 0; i < st->listener_count; i++) {
        struct listener *l = &st->listeners[i];
        if (l->active && l->elem_idx == idx && strcmp(l->type, type) == 0 &&
            JS_VALUE_GET_PTR(l->fn) == JS_VALUE_GET_PTR(argv[1])) {
            JS_FreeValue(ctx, l->fn);
            l->active = 0;
        }
    }
    JS_FreeCString(ctx, type);
    return JS_UNDEFINED;
}
static void dispatch_event(int elem_idx, const char *type);
static JSValue el_click(JSContext *ctx, JSValueConst this_val, int argc,
                        JSValueConst *argv)
{
    (void)argc; (void)argv;
    int idx = elem_idx_of(ctx, this_val);
    if (idx >= 0)
        dispatch_event(idx, "click");
    return JS_UNDEFINED;
}
static JSValue el_get_attr(JSContext *ctx, JSValueConst this_val, int argc,
                           JSValueConst *argv)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || argc < 1) return JS_NULL;
    const char *name = JS_ToCString(ctx, argv[0]);
    JSValue ret = JS_NULL;
    if (name) {
        struct elem *e = &R()->elems[idx];
        if (strcmp(name, "id") == 0) ret = JS_NewString(ctx, e->id);
        else if (strcmp(name, "class") == 0) ret = JS_NewString(ctx, e->cls);
        else if (strcmp(name, "value") == 0)
            ret = JS_NewString(ctx, e->value ? e->value : (e->text ? e->text : ""));
        JS_FreeCString(ctx, name);
    }
    return ret;
}
static JSValue el_set_attr(JSContext *ctx, JSValueConst this_val, int argc,
                           JSValueConst *argv)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || argc < 2) return JS_UNDEFINED;
    const char *name = JS_ToCString(ctx, argv[0]);
    const char *val = JS_ToCString(ctx, argv[1]);
    if (name && val) {
        struct elem *e = &R()->elems[idx];
        if (strcmp(name, "id") == 0) copy_str(e->id, sizeof e->id, val);
        else if (strcmp(name, "class") == 0) copy_str(e->cls, sizeof e->cls, val);
        else if (strcmp(name, "value") == 0) {
            char *nv = dup_range(val, strlen(val));
            if (nv) { free(e->value); e->value = nv; }
        }
        /* other attributes are accepted and dropped (no OP for them) */
    }
    if (name) JS_FreeCString(ctx, name);
    if (val) JS_FreeCString(ctx, val);
    return JS_UNDEFINED;
}
static JSValue el_query(JSContext *ctx, JSValueConst this_val, int argc,
                        JSValueConst *argv);
static JSValue el_query_all(JSContext *ctx, JSValueConst this_val, int argc,
                            JSValueConst *argv);
static JSValue el_get_parent(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx < 0 || R()->elems[idx].parent_idx < 0)
        return JS_NULL;
    return get_elem_obj(R()->elems[idx].parent_idx);
}
static JSValue el_get_onclick(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    struct rstate *st = R();
    for (int i = 0; i < st->listener_count; i++) {
        struct listener *l = &st->listeners[i];
        if (l->active && l->elem_idx == idx && l->type[0] == '\x01' &&
            strcmp(l->type + 1, "click") == 0)
            return JS_DupValue(ctx, l->fn);
    }
    return JS_NULL;
}
static JSValue el_set_onclick(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx >= 0 && JS_IsFunction(ctx, val))
        add_listener(idx, "click", val, 1);
    return JS_UNDEFINED;
}
static JSValue el_get_oninput(JSContext *ctx, JSValueConst this_val)
{
    int idx = elem_idx_of(ctx, this_val);
    struct rstate *st = R();
    for (int i = 0; i < st->listener_count; i++) {
        struct listener *l = &st->listeners[i];
        if (l->active && l->elem_idx == idx && l->type[0] == '\x01' &&
            strcmp(l->type + 1, "input") == 0)
            return JS_DupValue(ctx, l->fn);
    }
    return JS_NULL;
}
static JSValue el_set_oninput(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    int idx = elem_idx_of(ctx, this_val);
    if (idx >= 0 && JS_IsFunction(ctx, val))
        add_listener(idx, "input", val, 1);
    return JS_UNDEFINED;
}

static JSValue get_elem_obj(int idx)
{
    struct rstate *st = R();
    JSContext *ctx = st->ctx;
    struct elem *e = &st->elems[idx];
    if (e->has_obj)
        return JS_DupValue(ctx, e->obj);
    JSValue obj = JS_NewObject(ctx);
    JS_DefinePropertyValueStr(ctx, obj, "__noema_eid", JS_NewInt32(ctx, idx), 0);
    define_getset(ctx, obj, "id", el_get_id, el_set_id);
    define_getset(ctx, obj, "className", el_get_class, el_set_class);
    define_getset(ctx, obj, "tagName", el_get_tag, NULL);
    define_getset(ctx, obj, "textContent", el_get_text, el_set_text);
    define_getset(ctx, obj, "innerText", el_get_text, el_set_text);
    define_getset(ctx, obj, "innerHTML", el_get_text, el_set_html);
    define_getset(ctx, obj, "value", el_get_value, el_set_value);
    define_getset(ctx, obj, "parentNode", el_get_parent, NULL);
    define_getset(ctx, obj, "onclick", el_get_onclick, el_set_onclick);
    define_getset(ctx, obj, "oninput", el_get_oninput, el_set_oninput);
    define_method(ctx, obj, "appendChild", el_append_child, 1);
    define_method(ctx, obj, "addEventListener", el_add_listener, 2);
    define_method(ctx, obj, "removeEventListener", el_remove_listener, 2);
    define_method(ctx, obj, "click", el_click, 0);
    define_method(ctx, obj, "getAttribute", el_get_attr, 1);
    define_method(ctx, obj, "setAttribute", el_set_attr, 2);
    define_method(ctx, obj, "querySelector", el_query, 1);
    define_method(ctx, obj, "querySelectorAll", el_query_all, 1);
    e = &st->elems[idx]; /* array may have moved? no allocs of elems here */
    e->obj = JS_DupValue(ctx, obj);
    e->has_obj = 1;
    return obj;
}

static void dispatch_event(int elem_idx, const char *type)
{
    struct rstate *st = R();
    JSContext *ctx = st->ctx;
    /* snapshot matching listeners first: handlers may add/remove */
    int count = st->listener_count;
    JSValue *fns = malloc(sizeof(JSValue) * (count ? count : 1));
    if (!fns)
        return;
    int n = 0;
    for (int i = 0; i < count; i++) {
        struct listener *l = &st->listeners[i];
        if (!l->active)
            continue;
        const char *lt = l->type[0] == '\x01' ? l->type + 1 : l->type;
        if (strcmp(lt, type) != 0)
            continue;
        if (l->elem_idx != elem_idx && l->elem_idx != -1)
            continue;
        /* document listeners only for click (bubbling approximation) */
        if (l->elem_idx == -1 && strcmp(type, "click") != 0)
            continue;
        fns[n++] = JS_DupValue(ctx, l->fn);
    }
    if (n == 0) {
        free(fns);
        return;
    }
    JSValue event = JS_NewObject(ctx);
    JS_DefinePropertyValueStr(ctx, event, "type", JS_NewString(ctx, type),
                              JS_PROP_ENUMERABLE);
    JSValue target = elem_idx >= 0 ? get_elem_obj(elem_idx)
                                   : JS_DupValue(ctx, st->document_obj);
    JS_DefinePropertyValueStr(ctx, event, "target", JS_DupValue(ctx, target),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, event, "currentTarget",
                              JS_DupValue(ctx, target), JS_PROP_ENUMERABLE);
    JSValue this_obj = target;
    for (int i = 0; i < n; i++) {
        arm_fuel();
        JS_UpdateStackTop(st->rt);
        JSValue ret = JS_Call(ctx, fns[i], this_obj, 1, &event);
        if (JS_IsException(ret))
            report_exception(ctx, "uncaught (in event handler)");
        JS_FreeValue(ctx, ret);
        JS_FreeValue(ctx, fns[i]);
        pump_jobs();
        if (st->stop_flag || st->parent_dead)
            break;
    }
    JS_FreeValue(ctx, event);
    JS_FreeValue(ctx, target);
    free(fns);
}

/* ---------------- document ---------------- */
static JSValue do_query(JSContext *ctx, const char *sel, int all)
{
    struct rstate *st = R();
    JSValue arr = all ? JS_NewArray(ctx) : JS_NULL;
    uint32_t n = 0;
    for (int i = 0; i < st->elem_count; i++) {
        if (!selector_matches(&st->elems[i], sel))
            continue;
        if (!all)
            return get_elem_obj(i);
        JS_DefinePropertyValueUint32(ctx, arr, n++, get_elem_obj(i),
                                     JS_PROP_ENUMERABLE);
    }
    return arr;
}
static JSValue el_query(JSContext *ctx, JSValueConst this_val, int argc,
                        JSValueConst *argv)
{
    (void)this_val;
    if (argc < 1) return JS_NULL;
    const char *sel = JS_ToCString(ctx, argv[0]);
    if (!sel) return JS_NULL;
    JSValue ret = do_query(ctx, sel, 0);
    JS_FreeCString(ctx, sel);
    return ret;
}
static JSValue el_query_all(JSContext *ctx, JSValueConst this_val, int argc,
                            JSValueConst *argv)
{
    (void)this_val;
    if (argc < 1) return JS_NewArray(ctx);
    const char *sel = JS_ToCString(ctx, argv[0]);
    if (!sel) return JS_NewArray(ctx);
    JSValue ret = do_query(ctx, sel, 1);
    JS_FreeCString(ctx, sel);
    return ret;
}
static JSValue doc_get_by_id(JSContext *ctx, JSValueConst this_val, int argc,
                             JSValueConst *argv)
{
    (void)this_val;
    if (argc < 1) return JS_NULL;
    const char *id = JS_ToCString(ctx, argv[0]);
    if (!id) return JS_NULL;
    int idx = elem_find_id(id);
    JS_FreeCString(ctx, id);
    return idx >= 0 ? get_elem_obj(idx) : JS_NULL;
}
static JSValue doc_create_element(JSContext *ctx, JSValueConst this_val,
                                  int argc, JSValueConst *argv)
{
    (void)this_val;
    if (argc < 1)
        return JS_ThrowTypeError(ctx, "createElement requires a tag name");
    const char *tag = JS_ToCString(ctx, argv[0]);
    if (!tag)
        return JS_EXCEPTION;
    char tagbuf[32];
    copy_str(tagbuf, sizeof tagbuf, tag);
    JS_FreeCString(ctx, tag);
    for (int i = 0; tagbuf[i]; i++) {
        char c = tagbuf[i];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                 (c >= '0' && c <= '9') || c == '-';
        if (!ok)
            return JS_ThrowTypeError(ctx, "invalid tag name");
    }
    if (!tagbuf[0])
        return JS_ThrowTypeError(ctx, "invalid tag name");
    struct rstate *st = R();
    char id[40];
    snprintf(id, sizeof id, "c%d", ++st->created_counter);
    int idx = elem_new(id, tagbuf, "", "", 1);
    if (idx < 0)
        return JS_ThrowInternalError(ctx, "out of memory");
    return get_elem_obj(idx);
}
static JSValue doc_get_body(JSContext *ctx, JSValueConst this_val)
{
    (void)ctx; (void)this_val;
    struct rstate *st = R();
    if (st->body_idx < 0)
        return JS_NULL;
    return get_elem_obj(st->body_idx);
}
static JSValue doc_get_title(JSContext *ctx, JSValueConst this_val)
{
    (void)this_val;
    return JS_NewString(ctx, R()->title);
}
static JSValue doc_set_title(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    (void)this_val;
    if (0) return JS_UNDEFINED;
    const char *s = JS_ToCString(ctx, val);
    if (s) {
        copy_str(R()->title, sizeof R()->title, s);
        send_op_text("OP setTitle ", s);
        JS_FreeCString(ctx, s);
    }
    return JS_UNDEFINED;
}
static JSValue doc_get_cookie(JSContext *ctx, JSValueConst this_val)
{
    (void)this_val;
    const char *c = R()->cookies;
    return JS_NewString(ctx, c ? c : "");
}
/* Update the local cookie string with one name=value pair. */
static void cookie_apply_local(const char *pair)
{
    struct rstate *st = R();
    const char *eq = strchr(pair, '=');
    if (!eq)
        return;
    size_t name_len = (size_t)(eq - pair);
    const char *semi = strchr(pair, ';');
    size_t pair_len = semi ? (size_t)(semi - pair) : strlen(pair);
    /* rebuild: existing pairs except same name, then the new pair */
    size_t cap = (st->cookies ? strlen(st->cookies) : 0) + pair_len + 4;
    char *out = malloc(cap);
    if (!out)
        return;
    size_t o = 0;
    if (st->cookies) {
        const char *p = st->cookies;
        while (*p) {
            const char *end = strstr(p, "; ");
            size_t plen = end ? (size_t)(end - p) : strlen(p);
            const char *peq = memchr(p, '=', plen);
            size_t pn = peq ? (size_t)(peq - p) : plen;
            if (!(pn == name_len && strncmp(p, pair, name_len) == 0)) {
                if (o) { memcpy(out + o, "; ", 2); o += 2; }
                memcpy(out + o, p, plen);
                o += plen;
            }
            if (!end) break;
            p = end + 2;
        }
    }
    if (o) { memcpy(out + o, "; ", 2); o += 2; }
    memcpy(out + o, pair, pair_len);
    o += pair_len;
    out[o] = 0;
    free(st->cookies);
    st->cookies = out;
}
static JSValue doc_set_cookie(JSContext *ctx, JSValueConst this_val,
                       JSValueConst val)
{
    (void)this_val;
    if (0) return JS_UNDEFINED;
    const char *s = JS_ToCString(ctx, val);
    if (s) {
        cookie_apply_local(s);
        send_op_text("OP cookie-set ", s);
        JS_FreeCString(ctx, s);
    }
    return JS_UNDEFINED;
}
static JSValue doc_add_listener(JSContext *ctx, JSValueConst this_val,
                                int argc, JSValueConst *argv)
{
    (void)this_val;
    if (argc < 2 || !JS_IsFunction(ctx, argv[1]))
        return JS_UNDEFINED;
    const char *type = JS_ToCString(ctx, argv[0]);
    if (type) {
        add_listener(-1, type, argv[1], 0);
        JS_FreeCString(ctx, type);
    }
    return JS_UNDEFINED;
}
static JSValue doc_get_url(JSContext *ctx, JSValueConst this_val)
{
    (void)this_val;
    return JS_NewString(ctx, R()->url);
}
static JSValue doc_get_location(JSContext *ctx, JSValueConst this_val)
{
    (void)this_val;
    return JS_DupValue(ctx, R()->location_obj);
}

/* ---------------- console / alert ---------------- */
static void console_send(JSContext *ctx, int argc, JSValueConst *argv,
                         const char *prefix)
{
    size_t cap = 8192, len = 0;
    char *buf = malloc(cap);
    if (!buf)
        return;
    buf[0] = 0;
    if (prefix) {
        copy_str(buf, cap, prefix);
        len = strlen(buf);
    }
    for (int i = 0; i < argc; i++) {
        const char *s = JS_ToCString(ctx, argv[i]);
        if (!s)
            continue;
        size_t slen = strlen(s);
        if (i && len + 1 < cap)
            buf[len++] = ' ';
        if (len + slen >= cap)
            slen = cap - len - 1;
        memcpy(buf + len, s, slen);
        len += slen;
        buf[len] = 0;
        JS_FreeCString(ctx, s);
        if (len >= cap - 1)
            break;
    }
    send_log(buf);
    free(buf);
}
static JSValue console_log(JSContext *ctx, JSValueConst this_val, int argc,
                           JSValueConst *argv)
{
    (void)this_val;
    console_send(ctx, argc, argv, NULL);
    return JS_UNDEFINED;
}
static JSValue console_warn(JSContext *ctx, JSValueConst this_val, int argc,
                            JSValueConst *argv)
{
    (void)this_val;
    console_send(ctx, argc, argv, "warn: ");
    return JS_UNDEFINED;
}
static JSValue console_error(JSContext *ctx, JSValueConst this_val, int argc,
                             JSValueConst *argv)
{
    (void)this_val;
    console_send(ctx, argc, argv, "error: ");
    return JS_UNDEFINED;
}
static JSValue js_alert(JSContext *ctx, JSValueConst this_val, int argc,
                        JSValueConst *argv)
{
    (void)this_val;
    console_send(ctx, argc, argv, "alert: ");
    return JS_UNDEFINED;
}

/* ---------------- timers ---------------- */
static JSValue set_timer(JSContext *ctx, int argc, JSValueConst *argv,
                         int is_interval)
{
    if (argc < 1 || (!JS_IsFunction(ctx, argv[0]) && !JS_IsString(argv[0])))
        return JS_ThrowTypeError(ctx, "setTimeout requires a function");
    double ms = 0;
    if (argc >= 2)
        JS_ToFloat64(ctx, &ms, argv[1]);
    if (!(ms > 0))
        ms = 0;
    if (ms > 2147483647.0)
        ms = 2147483647.0;
    int ticks = (int)((ms + 9.0) / 10.0);
    if (is_interval && ticks < 1)
        ticks = 1;
    struct rstate *st = R();
    struct timer *nt = grow_array(st->timers, &st->timer_cap,
                                  st->timer_count + 1, sizeof(struct timer));
    if (!nt)
        return JS_ThrowInternalError(ctx, "out of memory");
    st->timers = nt;
    struct timer *t = &st->timers[st->timer_count++];
    memset(t, 0, sizeof *t);
    t->id = ++st->next_timer_id;
    t->due_tick = (unsigned)noema_plat_ticks() + (unsigned)ticks;
    t->interval_ticks = is_interval ? ticks : 0;
    t->fn = JS_DupValue(ctx, argv[0]);
    t->active = 1;
    return JS_NewInt32(ctx, t->id);
}
static JSValue js_set_timeout(JSContext *ctx, JSValueConst this_val, int argc,
                              JSValueConst *argv)
{
    (void)this_val;
    return set_timer(ctx, argc, argv, 0);
}
static JSValue js_set_interval(JSContext *ctx, JSValueConst this_val, int argc,
                               JSValueConst *argv)
{
    (void)this_val;
    return set_timer(ctx, argc, argv, 1);
}
static JSValue js_clear_timer(JSContext *ctx, JSValueConst this_val, int argc,
                              JSValueConst *argv)
{
    (void)this_val;
    if (argc < 1)
        return JS_UNDEFINED;
    int id = 0;
    JS_ToInt32(ctx, &id, argv[0]);
    struct rstate *st = R();
    for (int i = 0; i < st->timer_count; i++) {
        if (st->timers[i].active && st->timers[i].id == id) {
            JS_FreeValue(ctx, st->timers[i].fn);
            st->timers[i].active = 0;
        }
    }
    return JS_UNDEFINED;
}
static int next_timer_timeout(void)
{
    struct rstate *st = R();
    unsigned now = (unsigned)noema_plat_ticks();
    int best = -1;
    for (int i = 0; i < st->timer_count; i++) {
        if (!st->timers[i].active)
            continue;
        int diff = (int)(st->timers[i].due_tick - now);
        if (diff < 0)
            diff = 0;
        if (best < 0 || diff < best)
            best = diff;
    }
    return best;
}
static void fire_due_timers(void)
{
    struct rstate *st = R();
    JSContext *ctx = st->ctx;
    for (;;) {
        unsigned now = (unsigned)noema_plat_ticks();
        int found = -1;
        for (int i = 0; i < st->timer_count; i++) {
            if (st->timers[i].active &&
                (int)(st->timers[i].due_tick - now) <= 0) {
                found = i;
                break;
            }
        }
        if (found < 0 || st->stop_flag || st->parent_dead)
            return;
        struct timer *t = &st->timers[found];
        JSValue fn = JS_DupValue(ctx, t->fn);
        if (t->interval_ticks > 0) {
            t->due_tick = now + (unsigned)t->interval_ticks;
        } else {
            JS_FreeValue(ctx, t->fn);
            t->active = 0;
        }
        arm_fuel();
        JS_UpdateStackTop(st->rt);
        JSValue ret;
        if (JS_IsString(fn)) {
            const char *code = JS_ToCString(ctx, fn);
            ret = code ? JS_Eval(ctx, code, strlen(code), "<timer>",
                                 JS_EVAL_TYPE_GLOBAL)
                       : JS_EXCEPTION;
            if (code)
                JS_FreeCString(ctx, code);
        } else {
            JSValue global = JS_GetGlobalObject(ctx);
            ret = JS_Call(ctx, fn, global, 0, NULL);
            JS_FreeValue(ctx, global);
        }
        if (JS_IsException(ret))
            report_exception(ctx, "uncaught (in timer)");
        JS_FreeValue(ctx, ret);
        JS_FreeValue(ctx, fn);
        pump_jobs();
    }
}

/* ---------------- fetch ---------------- */
static JSValue make_error(JSContext *ctx, const char *msg)
{
    JSValue e = JS_NewError(ctx);
    JS_DefinePropertyValueStr(ctx, e, "message", JS_NewString(ctx, msg),
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    return e;
}
static void promise_settle(JSValue fn, JSValue arg)
{
    struct rstate *st = R();
    JSValue ret = JS_Call(st->ctx, fn, JS_UNDEFINED, 1, &arg);
    if (JS_IsException(ret))
        report_exception(st->ctx, "uncaught (in promise settle)");
    JS_FreeValue(st->ctx, ret);
    JS_FreeValue(st->ctx, arg);
}
/* Resolve a possibly-relative URL against origin/url. Writes into buf. */
static void resolve_url(const char *url, char *buf, size_t cap)
{
    struct rstate *st = R();
    if (starts_with(url, "http://") || starts_with(url, "https://")) {
        copy_str(buf, cap, url);
        return;
    }
    if (starts_with(url, "//")) {
        const char *colon = strchr(st->origin, ':');
        size_t plen = colon ? (size_t)(colon - st->origin) : 5;
        snprintf(buf, cap, "%.*s:%s", (int)plen, st->origin, url);
        return;
    }
    if (url[0] == '/') {
        snprintf(buf, cap, "%s%s", st->origin, url);
        return;
    }
    /* relative to the directory of the page URL */
    char dir[256];
    copy_str(dir, sizeof dir, st->url);
    char *q = strchr(dir, '?');
    if (q) *q = 0;
    q = strchr(dir, '#');
    if (q) *q = 0;
    char *scheme_end = strstr(dir, "://");
    char *path = scheme_end ? strchr(scheme_end + 3, '/') : NULL;
    if (!path) {
        snprintf(buf, cap, "%s/%s", st->origin, url);
        return;
    }
    char *last_slash = strrchr(path, '/');
    if (last_slash)
        last_slash[1] = 0;
    const char *rel = url;
    while (starts_with(rel, "./"))
        rel += 2;
    while (starts_with(rel, "../")) {
        rel += 3;
        size_t dlen = strlen(dir);
        if (dlen > 1 && dir[dlen - 1] == '/')
            dir[dlen - 1] = 0;
        char *ls = strrchr(dir, '/');
        char *se = strstr(dir, "://");
        if (ls && (!se || ls > se + 2))
            ls[1] = 0;
        else
            break;
    }
    snprintf(buf, cap, "%s%s", dir, rel);
}
static JSValue fetch_text(JSContext *ctx, JSValueConst this_val, int argc,
                          JSValueConst *argv)
{
    (void)argc; (void)argv;
    JSValue body = JS_GetPropertyStr(ctx, this_val, "__noema_body");
    JSValue resolving[2];
    JSValue promise = JS_NewPromiseCapability(ctx, resolving);
    promise_settle(resolving[0], body);
    JS_FreeValue(ctx, resolving[0]);
    JS_FreeValue(ctx, resolving[1]);
    return promise;
}
static JSValue fetch_json(JSContext *ctx, JSValueConst this_val, int argc,
                          JSValueConst *argv)
{
    (void)argc; (void)argv;
    JSValue body = JS_GetPropertyStr(ctx, this_val, "__noema_body");
    const char *s = JS_ToCString(ctx, body);
    JSValue resolving[2];
    JSValue promise = JS_NewPromiseCapability(ctx, resolving);
    JSValue parsed = s ? JS_ParseJSON(ctx, s, strlen(s), "<fetch json>")
                       : JS_EXCEPTION;
    if (JS_IsException(parsed)) {
        JSValue exc = JS_GetException(ctx);
        promise_settle(resolving[1], exc);
    } else {
        promise_settle(resolving[0], parsed);
    }
    if (s)
        JS_FreeCString(ctx, s);
    JS_FreeValue(ctx, body);
    JS_FreeValue(ctx, resolving[0]);
    JS_FreeValue(ctx, resolving[1]);
    return promise;
}
static JSValue headers_get(JSContext *ctx, JSValueConst this_val, int argc,
                           JSValueConst *argv)
{
    (void)argc; (void)argv;
    (void)ctx; (void)this_val;
    return JS_NULL; /* response headers are not in the v1.5 protocol */
}
static JSValue make_response(JSContext *ctx, int status, const char *body)
{
    JSValue obj = JS_NewObject(ctx);
    JS_DefinePropertyValueStr(ctx, obj, "status", JS_NewInt32(ctx, status),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, obj, "ok",
                              JS_NewBool(ctx, status >= 200 && status < 300),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, obj, "statusText", JS_NewString(ctx, ""),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, obj, "__noema_body",
                              JS_NewString(ctx, body), 0);
    JSValue headers = JS_NewObject(ctx);
    define_method(ctx, headers, "get", headers_get, 1);
    JS_DefinePropertyValueStr(ctx, obj, "headers", headers, JS_PROP_ENUMERABLE);
    define_method(ctx, obj, "text", fetch_text, 0);
    define_method(ctx, obj, "json", fetch_json, 0);
    return obj;
}
static JSValue js_fetch(JSContext *ctx, JSValueConst this_val, int argc,
                        JSValueConst *argv)
{
    (void)this_val;
    JSValue resolving[2];
    JSValue promise = JS_NewPromiseCapability(ctx, resolving);
    if (argc < 1) {
        promise_settle(resolving[1], make_error(ctx, "fetch requires a URL"));
        JS_FreeValue(ctx, resolving[0]);
        JS_FreeValue(ctx, resolving[1]);
        return promise;
    }
    /* method check: protocol is GET-only */
    if (argc >= 2 && JS_IsObject(argv[1])) {
        JSValue method = JS_GetPropertyStr(ctx, argv[1], "method");
        if (!JS_IsException(method) && !JS_IsUndefined(method)) {
            const char *m = JS_ToCString(ctx, method);
            if (m && !str_eq_ci(m, "GET")) {
                JS_FreeCString(ctx, m);
                JS_FreeValue(ctx, method);
                promise_settle(resolving[1],
                               make_error(ctx, "fetch: only GET is supported in Noema v1.5"));
                JS_FreeValue(ctx, resolving[0]);
                JS_FreeValue(ctx, resolving[1]);
                return promise;
            }
            if (m)
                JS_FreeCString(ctx, m);
        }
        JS_FreeValue(ctx, method);
    }
    const char *url = JS_ToCString(ctx, argv[0]);
    if (!url) {
        promise_settle(resolving[1], make_error(ctx, "fetch: invalid URL"));
        JS_FreeValue(ctx, resolving[0]);
        JS_FreeValue(ctx, resolving[1]);
        return promise;
    }
    char resolved[1024];
    resolve_url(url, resolved, sizeof resolved);
    JS_FreeCString(ctx, url);
    struct rstate *st = R();
    struct fetch_req *nf = grow_array(st->fetches, &st->fetch_cap,
                                      st->fetch_count + 1,
                                      sizeof(struct fetch_req));
    if (!nf) {
        promise_settle(resolving[1], make_error(ctx, "fetch: out of memory"));
        JS_FreeValue(ctx, resolving[0]);
        JS_FreeValue(ctx, resolving[1]);
        return promise;
    }
    st->fetches = nf;
    struct fetch_req *fr = &st->fetches[st->fetch_count++];
    memset(fr, 0, sizeof *fr);
    fr->req_id = ++st->next_req_id;
    fr->resolve = resolving[0]; /* ownership transferred */
    fr->reject = resolving[1];
    fr->active = 1;
    char prefix[40];
    snprintf(prefix, sizeof prefix, "FETCH %d ", fr->req_id);
    size_t plen = strlen(prefix);
    size_t ulen = strlen(resolved);
    if (plen + ulen > MSG_MAX) {
        fr->active = 0;
        promise_settle(fr->reject, make_error(ctx, "fetch: URL too long"));
        JS_FreeValue(ctx, fr->resolve);
        JS_FreeValue(ctx, fr->reject);
        return promise;
    }
    memcpy(st->out_buf, prefix, plen);
    memcpy(st->out_buf + plen, resolved, ulen + 1);
    if (send_raw(st->out_buf, (int)(plen + ulen)) < 0) {
        fr->active = 0;
        promise_settle(fr->reject, make_error(ctx, "fetch: parent unavailable"));
        JS_FreeValue(ctx, fr->resolve);
        JS_FreeValue(ctx, fr->reject);
    }
    return promise;
}
static void handle_fetchresp(const char *msg)
{
    /* "FETCHRESP <req_id> <status>\n<body>" (body may be empty) */
    struct rstate *st = R();
    const char *p = msg + strlen("FETCHRESP ");
    int req_id = 0, status = 0;
    while (*p >= '0' && *p <= '9') req_id = req_id * 10 + (*p++ - '0');
    while (*p == ' ') p++;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    while (*p >= '0' && *p <= '9') status = status * 10 + (*p++ - '0');
    if (neg) status = -status;
    const char *body = "";
    if (*p == '\n')
        body = p + 1;
    for (int i = 0; i < st->fetch_count; i++) {
        struct fetch_req *fr = &st->fetches[i];
        if (!fr->active || fr->req_id != req_id)
            continue;
        fr->active = 0;
        if (status == 0) {
            promise_settle(fr->reject,
                           make_error(st->ctx, "fetch failed (network or permission)"));
        } else {
            promise_settle(fr->resolve, make_response(st->ctx, status, body));
        }
        JS_FreeValue(st->ctx, fr->resolve);
        JS_FreeValue(st->ctx, fr->reject);
        return;
    }
    send_log("renderer: FETCHRESP for unknown request id");
}

/* ---------------- globals installation ---------------- */
static JSValue loc_to_string(JSContext *ctx, JSValueConst this_val, int argc,
                             JSValueConst *argv)
{
    (void)argc; (void)argv;
    (void)this_val;
    return JS_NewString(ctx, R()->url);
}
static JSValue loc_no_nav(JSContext *ctx, JSValueConst this_val, int argc,
                          JSValueConst *argv)
{
    (void)argc; (void)argv;
    (void)ctx; (void)this_val;
    send_log("renderer: navigation/reload is not supported in v1.5");
    return JS_UNDEFINED;
}
static JSValue perf_now(JSContext *ctx, JSValueConst this_val, int argc,
                        JSValueConst *argv)
{
    (void)argc; (void)argv;
    (void)this_val;
    return JS_NewFloat64(ctx, (double)(unsigned)noema_plat_ticks() * 10.0);
}
static JSValue doc_get_null(JSContext *ctx, JSValueConst this_val)
{
    (void)ctx; (void)this_val;
    return JS_NULL;
}
static void delete_global(JSContext *ctx, JSValue global, const char *name)
{
    JSAtom atom = JS_NewAtom(ctx, name);
    JS_DeleteProperty(ctx, global, atom, 0);
    JS_FreeAtom(ctx, atom);
}
static void install_globals(JSContext *ctx)
{
    struct rstate *st = R();
    JSValue global = JS_GetGlobalObject(ctx);

    /* No ambient authority for page JS. Atomics is compiled out and
       SharedArrayBuffer is registered by the typed-array intrinsic, so
       delete it explicitly; the rest never exist but are deleted anyway
       as belt-and-braces. */
    delete_global(ctx, global, "SharedArrayBuffer");
    delete_global(ctx, global, "Atomics");
    delete_global(ctx, global, "require");
    delete_global(ctx, global, "process");
    delete_global(ctx, global, "Buffer");
    delete_global(ctx, global, "chrome");
    delete_global(ctx, global, "Noema");

    /* location */
    JSValue loc = JS_NewObject(ctx);
    char protocol[16] = "", host[160] = "", pathname[256] = "/",
         search[128] = "", hash[128] = "";
    const char *url = st->url;
    const char *colon = strchr(url, ':');
    if (colon && (size_t)(colon - url) < sizeof protocol) {
        memcpy(protocol, url, (size_t)(colon - url));
        protocol[colon - url] = 0;
    }
    const char *authority = strstr(url, "://");
    const char *path = NULL;
    if (authority) {
        authority += 3;
        path = strchr(authority, '/');
        size_t hlen = path ? (size_t)(path - authority) : strlen(authority);
        if (hlen >= sizeof host) hlen = sizeof host - 1;
        memcpy(host, authority, hlen);
        host[hlen] = 0;
    }
    if (path) {
        copy_str(pathname, sizeof pathname, path);
        char *h = strchr(pathname, '#');
        if (h) { copy_str(hash, sizeof hash, h); *h = 0; }
        char *q = strchr(pathname, '?');
        if (q) { copy_str(search, sizeof search, q); *q = 0; }
        if (!pathname[0]) copy_str(pathname, sizeof pathname, "/");
    }
    char hostname[160];
    copy_str(hostname, sizeof hostname, host);
    char *port_colon = strchr(hostname, ':');
    if (port_colon) *port_colon = 0;
    JS_DefinePropertyValueStr(ctx, loc, "href", JS_NewString(ctx, st->url),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, loc, "origin", JS_NewString(ctx, st->origin),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, loc, "protocol",
                              JS_NewString(ctx, protocol[0] ? protocol : "https"),
                              JS_PROP_ENUMERABLE);
    /* protocol with trailing colon, as in browsers */
    {
        char pbuf[20];
        snprintf(pbuf, sizeof pbuf, "%s:", protocol[0] ? protocol : "https");
        JS_DefinePropertyValueStr(ctx, loc, "protocol", JS_NewString(ctx, pbuf),
                                  JS_PROP_ENUMERABLE);
    }
    JS_DefinePropertyValueStr(ctx, loc, "host", JS_NewString(ctx, host),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, loc, "hostname", JS_NewString(ctx, hostname),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, loc, "pathname", JS_NewString(ctx, pathname),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, loc, "search", JS_NewString(ctx, search),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, loc, "hash", JS_NewString(ctx, hash),
                              JS_PROP_ENUMERABLE);
    define_method(ctx, loc, "toString", loc_to_string, 0);
    define_method(ctx, loc, "assign", loc_no_nav, 1);
    define_method(ctx, loc, "replace", loc_no_nav, 1);
    define_method(ctx, loc, "reload", loc_no_nav, 0);
    st->location_obj = JS_DupValue(ctx, loc);

    /* document */
    JSValue doc = JS_NewObject(ctx);
    define_method(ctx, doc, "getElementById", doc_get_by_id, 1);
    define_method(ctx, doc, "querySelector", el_query, 1);
    define_method(ctx, doc, "querySelectorAll", el_query_all, 1);
    define_method(ctx, doc, "createElement", doc_create_element, 1);
    define_method(ctx, doc, "addEventListener", doc_add_listener, 2);
    define_getset(ctx, doc, "body", doc_get_body, NULL);
    define_getset(ctx, doc, "documentElement", doc_get_body, NULL);
    define_getset(ctx, doc, "head", doc_get_null, NULL);
    define_getset(ctx, doc, "title", doc_get_title, doc_set_title);
    define_getset(ctx, doc, "cookie", doc_get_cookie, doc_set_cookie);
    define_getset(ctx, doc, "URL", doc_get_url, NULL);
    define_getset(ctx, doc, "location", doc_get_location, NULL);
    JS_DefinePropertyValueStr(ctx, doc, "readyState",
                              JS_NewString(ctx, "complete"), JS_PROP_ENUMERABLE);
    st->document_obj = JS_DupValue(ctx, doc);
    st->has_document = 1;

    /* console */
    JSValue console = JS_NewObject(ctx);
    define_method(ctx, console, "log", console_log, 0);
    define_method(ctx, console, "info", console_log, 0);
    define_method(ctx, console, "debug", console_log, 0);
    define_method(ctx, console, "warn", console_warn, 0);
    define_method(ctx, console, "error", console_error, 0);

    /* navigator / performance */
    JSValue nav = JS_NewObject(ctx);
    JS_DefinePropertyValueStr(ctx, nav, "userAgent",
        JS_NewString(ctx, "Mozilla/5.0 (Noema; QuickJS) Noema/1.5"),
        JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, nav, "language", JS_NewString(ctx, "en"),
                              JS_PROP_ENUMERABLE);
    JS_DefinePropertyValueStr(ctx, nav, "platform", JS_NewString(ctx, "Noema"),
                              JS_PROP_ENUMERABLE);
    JSValue perf = JS_NewObject(ctx);
    define_method(ctx, perf, "now", perf_now, 0);

    JS_DefinePropertyValueStr(ctx, global, "window", JS_DupValue(ctx, global),
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    JS_DefinePropertyValueStr(ctx, global, "self", JS_DupValue(ctx, global),
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    JS_DefinePropertyValueStr(ctx, global, "document", doc,
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    JS_DefinePropertyValueStr(ctx, global, "location", loc,
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    JS_DefinePropertyValueStr(ctx, global, "console", console,
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    JS_DefinePropertyValueStr(ctx, global, "navigator", nav,
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    JS_DefinePropertyValueStr(ctx, global, "performance", perf,
                              JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE);
    define_method(ctx, global, "alert", js_alert, 1);
    define_method(ctx, global, "setTimeout", js_set_timeout, 2);
    define_method(ctx, global, "setInterval", js_set_interval, 2);
    define_method(ctx, global, "clearTimeout", js_clear_timer, 1);
    define_method(ctx, global, "clearInterval", js_clear_timer, 1);
    define_method(ctx, global, "fetch", js_fetch, 1);
    define_method(ctx, global, "addEventListener", doc_add_listener, 2);
    JS_FreeValue(ctx, global);

    const char *qm =
        "globalThis.queueMicrotask=function(f){Promise.resolve().then(f);};";
    JSValue r = JS_Eval(ctx, qm, strlen(qm), "<renderer>",
                        JS_EVAL_TYPE_GLOBAL);
    JS_FreeValue(ctx, r);
}

/* ---------------- DOM snapshot ---------------- */
static void parse_dom(const char *dom, size_t len)
{
    struct rstate *st = R();
    size_t i = 0;
    while (i < len) {
        size_t line_start = i;
        while (i < len && dom[i] != '\n')
            i++;
        size_t line_len = i - line_start;
        if (i < len)
            i++; /* skip \n */
        if (line_len && dom[line_start + line_len - 1] == '\r')
            line_len--;
        if (!line_len)
            continue;
        /* id \t tag \t class \t text (text may contain tabs / be empty) */
        const char *line = dom + line_start;
        const char *t1 = memchr(line, '\t', line_len);
        if (!t1)
            continue;
        const char *t2 = memchr(t1 + 1, '\t', line_len - (size_t)(t1 + 1 - line));
        if (!t2)
            continue;
        const char *t3 = memchr(t2 + 1, '\t', line_len - (size_t)(t2 + 1 - line));
        char id[40], tag[32], cls[96];
        size_t id_len = (size_t)(t1 - line);
        size_t tag_len = (size_t)(t2 - (t1 + 1));
        size_t cls_len = t3 ? (size_t)(t3 - (t2 + 1))
                            : line_len - (size_t)(t2 + 1 - line);
        if (id_len >= sizeof id) id_len = sizeof id - 1;
        if (tag_len >= sizeof tag) tag_len = sizeof tag - 1;
        if (cls_len >= sizeof cls) cls_len = sizeof cls - 1;
        memcpy(id, line, id_len); id[id_len] = 0;
        memcpy(tag, t1 + 1, tag_len); tag[tag_len] = 0;
        memcpy(cls, t2 + 1, cls_len); cls[cls_len] = 0;
        char *text = NULL;
        if (t3) {
            size_t text_len = line_len - (size_t)(t3 + 1 - line);
            text = dup_range(t3 + 1, text_len);
        }
        int idx = elem_new(id, tag, cls, text ? text : "", 0);
        free(text);
        if (idx < 0)
            return;
        if (str_eq_ci(tag, "body") && st->body_idx < 0)
            st->body_idx = idx;
        if (str_eq_ci(tag, "title") && text)
            copy_str(st->title, sizeof st->title, st->elems[idx].text);
    }
    if (st->body_idx < 0) {
        int idx = elem_new("body", "body", "", "", 0);
        st->body_idx = idx;
    }
}

/* ---------------- IPC in / event loop ---------------- */
static void handle_message(char *msg, int len)
{
    struct rstate *st = R();
    if (len < 0)
        len = 0;
    if (len > MSG_MAX)
        len = MSG_MAX;
    msg[len] = 0;
    if (strcmp(msg, "STOP") == 0) {
        st->stop_flag = 1;
    } else if (starts_with(msg, "COOKIES ")) {
        free(st->cookies);
        st->cookies = dup_range(msg + 8, strlen(msg + 8));
    } else if (starts_with(msg, "CLICK ")) {
        const char *id = msg + 6;
        while (*id == ' ') id++;
        char idbuf[40];
        copy_str(idbuf, sizeof idbuf, id);
        size_t n = strlen(idbuf);
        while (n && (idbuf[n - 1] == ' ' || idbuf[n - 1] == '\r'))
            idbuf[--n] = 0;
        int idx = elem_find_id(idbuf);
        if (idx >= 0)
            dispatch_event(idx, "click");
        else
            send_log("renderer: CLICK for unknown element id");
    } else if (starts_with(msg, "INPUT ")) {
        const char *p = msg + 6;
        while (*p == ' ') p++;
        const char *sp = strchr(p, ' ');
        char idbuf[40];
        size_t id_len = sp ? (size_t)(sp - p) : strlen(p);
        if (id_len >= sizeof idbuf) id_len = sizeof idbuf - 1;
        memcpy(idbuf, p, id_len);
        idbuf[id_len] = 0;
        const char *value = sp ? sp + 1 : "";
        int idx = elem_find_id(idbuf);
        if (idx >= 0) {
            struct elem *e = &st->elems[idx];
            char *nv = dup_range(value, strlen(value));
            if (nv) { free(e->value); e->value = nv; }
            dispatch_event(idx, "input");
        } else {
            send_log("renderer: INPUT for unknown element id");
        }
    } else if (starts_with(msg, "FETCHRESP ")) {
        handle_fetchresp(msg);
    } else if (len > 0) {
        send_log("renderer: unknown IPC message from parent");
    }
}
static void event_loop(void)
{
    struct rstate *st = R();
    while (!st->stop_flag && !st->parent_dead) {
        fire_due_timers();
        pump_jobs();
        if (st->stop_flag || st->parent_dead)
            break;
        if (st->pending_len > 0) {
            int n = st->pending_len;
            st->pending_len = 0;
            memcpy(st->msg_buf, st->pending, (size_t)n);
            handle_message(st->msg_buf, n);
            continue;
        }
        int timeout = next_timer_timeout();
        if (timeout < 0 || timeout > 100)
            timeout = 100; /* wake at least 1/s; recv blocks, no spin */
        int n = noema_plat_ipc_recv(st->msg_buf, MSG_MAX, timeout);
        if (n < 0) {
            st->parent_dead = 1;
            break;
        }
        if (n == 0)
            continue;
        handle_message(st->msg_buf, n);
    }
}

/* ---------------- main ---------------- */
static int renderer_main(const struct preload *pre)
{
    struct rstate *st = R();
    memset(st, 0, sizeof *st);
    st->body_idx = -1;
    st->document_obj = JS_UNDEFINED;
    st->location_obj = JS_UNDEFINED;
    if (!pre || pre->magic != RNDR_MAGIC) {
        noema_plat_write("[renderer] bad preload magic\n", 29);
        return 1;
    }
    if (pre->script_len > 16u * 1024u * 1024u ||
        pre->dom_len > 16u * 1024u * 1024u) {
        noema_plat_write("[renderer] preload too large\n", 29);
        return 1;
    }
    st->parent_pid = (int)pre->parent_pid;
    copy_str(st->origin, sizeof st->origin, pre->origin);
    copy_str(st->url, sizeof st->url, pre->url);
    const char *script = (const char *)(pre + 1);
    size_t script_len = pre->script_len;
    const char *dom = script + script_len;
    /* script_len includes the NUL terminator; tolerate either way */
    if (script_len && script[script_len - 1] == 0) {
        script_len -= 1;
    } else if (script_len && dom[0] == 0) {
        dom += 1;
    }
    parse_dom(dom, pre->dom_len);

    static const JSMallocFunctions mf = {
        mf_malloc, mf_free, mf_realloc, mf_usable
    };
    st->rt = JS_NewRuntime2(&mf, NULL);
    if (!st->rt) {
        send_error("renderer: failed to create JS runtime (out of memory)");
        return 1;
    }
    JS_SetMemoryLimit(st->rt, JS_HEAP_LIMIT);
    JS_SetMaxStackSize(st->rt, JS_STACK_LIMIT);
    JS_SetInterruptHandler(st->rt, interrupt_handler, NULL);
    JS_SetModuleLoaderFunc(st->rt, NULL, module_loader, NULL);
    JS_SetCanBlock(st->rt, 0);
    st->ctx = JS_NewContext(st->rt);
    if (!st->ctx) {
        send_error("renderer: failed to create JS context (out of memory)");
        return 1;
    }
    install_globals(st->ctx);

    /* Initial COOKIES message from the parent, before the script runs.
       Wait briefly; queue anything else for the event loop. */
    {
        int n = noema_plat_ipc_recv(st->msg_buf, MSG_MAX, 50);
        if (n > 0) {
            if (starts_with(st->msg_buf, "COOKIES ")) {
                st->msg_buf[n] = 0;
                handle_message(st->msg_buf, n);
            } else {
                memcpy(st->pending, st->msg_buf, (size_t)n);
                st->pending_len = n;
            }
        } else if (n < 0) {
            st->parent_dead = 1;
        }
    }

    if (!st->parent_dead && script_len > 0) {
        arm_fuel();
        JS_UpdateStackTop(st->rt);
        JSValue ret = JS_Eval(st->ctx, script, script_len,
                              st->url[0] ? st->url : "<page>",
                              JS_EVAL_TYPE_GLOBAL);
        if (JS_IsException(ret))
            report_exception(st->ctx, "uncaught");
        JS_FreeValue(st->ctx, ret);
        pump_jobs();
    }
    if (!st->parent_dead)
        send_msg("DONE");
    event_loop();
    return 0;
}

#ifdef RENDERER_HOST_TEST
/* Host smoke harness: renderer_host <script.js> <dom.txt> [url]
 * IPC out is printed as "IPC> ..." lines; IPC in is read as lines from
 * stdin (COOKIES/CLICK/INPUT/FETCHRESP/STOP; literal \n = newline). */
long write(int fd, const void *buf, unsigned long n);
long read(int fd, void *buf, unsigned long n);
int open(const char *path, int flags, ...);
int close(int fd);
static char *host_read_file(const char *path, size_t *len_out)
{
    int fd = open(path, 0);
    if (fd < 0)
        return NULL;
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (len + 8192 + 1 > cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb;
        }
        long n = read(fd, buf + len, 8192);
        if (n < 0) { free(buf); close(fd); return NULL; }
        if (n == 0) break;
        len += (size_t)n;
    }
    close(fd);
    buf[len] = 0;
    *len_out = len;
    return buf;
}
int main(int argc, char **argv)
{
    __noema_shim_init(NULL, 0);
    if (argc < 3) {
        const char *usage = "usage: renderer_host <script.js> <dom.txt> [url]\n";
        write(2, usage, strlen(usage));
        return 2;
    }
    size_t script_len = 0, dom_len = 0;
    char *script = host_read_file(argv[1], &script_len);
    char *dom = host_read_file(argv[2], &dom_len);
    if (!script || !dom) {
        const char *err = "renderer_host: cannot read input files\n";
        write(2, err, strlen(err));
        return 2;
    }
    const char *url = argc >= 4 ? argv[3] : "https://example.test/page.html";
    struct preload *pre = malloc(sizeof *pre + script_len + 1 + dom_len);
    if (!pre)
        return 2;
    memset(pre, 0, sizeof *pre);
    pre->magic = RNDR_MAGIC;
    pre->script_len = (uint32_t)(script_len + 1);
    pre->dom_len = (uint32_t)dom_len;
    pre->parent_pid = 1;
    copy_str(pre->url, sizeof pre->url, url);
    /* origin = scheme://authority */
    const char *auth = strstr(url, "://");
    if (auth) {
        const char *path = strchr(auth + 3, '/');
        size_t olen = path ? (size_t)(path - url) : strlen(url);
        if (olen >= sizeof pre->origin) olen = sizeof pre->origin - 1;
        memcpy(pre->origin, url, olen);
        pre->origin[olen] = 0;
    } else {
        copy_str(pre->origin, sizeof pre->origin, "https://example.test");
    }
    char *dst = (char *)(pre + 1);
    memcpy(dst, script, script_len);
    dst[script_len] = 0;
    memcpy(dst + script_len + 1, dom, dom_len);
    int rc = renderer_main(pre);
    return rc;
}
#else
/* Kernel enters with esp 16-aligned and NO return address, but
 * compiled C assumes entry esp%16==12 (post-call). Entering C
 * directly shifts every frame by 4 and aligned SSE spills
 * (movaps in QuickJS JSValue passing) #GP. Naked trampoline:
 * the call itself restores the ABI alignment. */
static void cell_main(void);
__attribute__((used)) static void cell_exit_trampoline(void){
    noema_plat_exit(0);
    for(;;){}
}
__attribute__((naked,section(".text._start")))
void _start(void){
    __asm__ volatile("call cell_main\n\t"
                     "call cell_exit_trampoline\n\t"
                     "ud2\n\t");
}
__attribute__((used)) static void cell_main(void)
{
    __noema_shim_init((void *)(uintptr_t)(USER_DEMAND_VA + NOEMA_DEMAND_RESERVE),
                      NOEMA_DEMAND_QUOTA - NOEMA_DEMAND_RESERVE);
    int rc = renderer_main((const struct preload *)(uintptr_t)USER_ARENA);
    noema_plat_exit(rc);
}
#endif
