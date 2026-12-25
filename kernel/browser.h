/* Noema v1.5 "Real Web" — AI-powered browser core (kernel/browser.c).
 * Engine: HTML/CSS-subset layout, PNG/JPEG/GIF, forms, partitioned
 * cookies, tabs, approved downloads, gzip/cache/keep-alive, TLS 1.2+1.3
 * via kernel/tls.c, QuickJS in a per-tab ring-3 renderer cell loaded
 * from a hash-verified disk region. AI layer: cited ask/summarize over
 * extracted sections (local model when loaded, extractive otherwise),
 * semantic history, deterministic agent validator. Page content is
 * untrusted data; nothing here grants ambient authority. */
#ifndef NOEMA_BROWSER_H
#define NOEMA_BROWSER_H
#include "kernel.h"

#define BR_MAX_TABS 4
/* display-list item kinds handed to the GUI compositor */
enum { BR_DI_RECT=1, BR_DI_TEXT, BR_DI_IMAGE, BR_DI_FIELD, BR_DI_BUTTON };
struct br_ditem {
    u8 kind,bold,heading,checked;
    i16 x,y,w,h;               /* page coords, layout viewport width */
    u32 color,bg;
    i16 node;                   /* DOM node index or -1 */
    i16 img;                    /* image slot or -1 */
    char text[96];
};

void browser_init(void);
void browser_command(char*rest);          /* shell: browser ... */
/* navigation / tabs (return 0 ok, negative on error; status text set) */
int  browser_navigate(const char*url);    /* active tab, intention bar */
int  browser_back(void);
int  browser_reload(void);
int  browser_tab_new(int private_tab);
int  browser_tab_close(int idx);
int  browser_tab_switch(int idx);
int  browser_tab_count(void);
int  browser_tab_active(void);
const char*browser_tab_title(int idx);
const char*browser_tab_url(int idx);
int  browser_tab_private(int idx);
const char*browser_status(void);
const char*browser_current_url(void);
const char*browser_page_title(void);
int  browser_loading(void);
int  browser_trust_pending(char*host,int host_max,char*fp,int fp_max);
int  browser_trust_accept(void);
/* layout / display list for the GUI */
void browser_set_viewport(int w);         /* relayout if changed */
const struct br_ditem*browser_items(int*count,int*page_h);
const u8*browser_image_pixels(int slot,int*w,int*h); /* RGB888 thumb */
int  browser_click_page(int x,int y);     /* page coords; 1 if handled */
int  browser_focused_field(void);         /* node idx or -1 */
void browser_field_type(int ch,int code); /* edit focused form field */
void browser_scroll_by(int rows);
int  browser_scroll(void);
void browser_set_scroll(int y);
int  browser_zoom_pct(void);
void browser_zoom(int delta_pct);
int  browser_reader_mode(void);
void browser_toggle_reader(void);
int  browser_find(const char*query);      /* matches; scrolls to first */
/* AI sidebar */
int  browser_sidebar_open(void);
void browser_sidebar_toggle(void);
const char*browser_sidebar_text(void);
void browser_ai_summarize(void);
void browser_ai_ask(const char*question);
void browser_ai_extract(void);
void browser_ai_keypoints(void);
/* agent */
const char*browser_agent_status(void);
int  browser_agent_pending(void);         /* approval waiting */
int  browser_download_pending(void);
void browser_agent_approve(void);
void browser_agent_deny(void);
void browser_agent_stop(void);
/* periodic pump: renderer IPC (JS ops/fetch/timers), called by gui/shell */
void browser_pump(void);
int  browser_diag(void);                  /* selftests, returns failures */
#endif
