/* Noema native graphical desktop - premium design tokens v3.
 *
 * The website language inside the OS: deep blue-tinted glass,
 * layered depth, floating pill chrome, soft multi-layer shadows,
 * bento cards, one accent running into a teal glow. Glass is
 * pre-blended colour + a cheap top sheen (no per-pixel blur);
 * the wallpaper gradient + glows render once into a cache.
 * Restrained: no glitter, no orbit rings, no decoration that
 * does not carry hierarchy.
 * A proportional anti-aliased UI font (Liberation Sans atlases in
 * ui_font.h; monospace only in Terminal/Editor/code), harmonised
 * drawn icons, one floating bottom dock, a slim top bar, and a
 * clean empty desktop at boot. Content first, chrome recedes:
 * accent is reserved for the primary action, selection and focus.
 *
 * A kernel compositor + window manager on the VESA framebuffer:
 * double-buffered rendering, draggable/resizable/minimizable/
 * maximizable windows with z-order and focus, a launcher (native +
 * WASM apps), notifications for meaningful events only, RTC clock,
 * and nine native applications.
 *
 * WASM apps get windows only through the capability-gated graphical
 * ABI (RIGHT_GUI): the kernel owns every window, clips every draw
 * command to the window content, caps command counts, queues
 * validated input events, and removes windows when the owning cell
 * dies. One app crashing cannot take down the desktop or kernel.
 *
 * The terminal window is a view of the existing intent-console grid
 * and forwards keystrokes to the shell cell, so serial and GUI share
 * one session and all previous behaviour is preserved. */
#include "kernel.h"
#include "syscall.h"
#include "font.h"
#include "ui_font.h"
#include "devanagari.h"
#include "ime.h"
#include "icon_atlas.h"
#include "browser.h"

/* Kernel-slot budget (576 KiB): the Makefile compiles gui.c -O2
 * for the compositor, but cold app-panel/click/key code and the
 * v1.7 text/IME engine are size-optimized - at -O2 their inlining
 * alone pushed the kernel ~15 KiB over budget once the Devanagari
 * atlases landed. Per-pixel loops (blend/fill/icon/glyph blits
 * and draw_desktop_gui) stay -O2. */
#define GUI_COLD __attribute__((optimize("Os")))
#define GUI_COLD_NOINLINE __attribute__((noinline,optimize("Os")))

/* design tokens v3 (premium): 4px grid, spacing 4/8/12/16/24/32;
 * radius input 10, card 12, button/chip pill 14-16, window 16,
 * launcher 18, dock/topbar 20, ask pill 24. Content margin 16.
 * Depth: soft_shadow (3 alpha layers, fringe-clipped),
 * glass_panel (pre-blend + sheen + top highlight), inset_panel. */
#define MAX_WINDOWS 12
#define TITLE_H 40
#define TOP_H 48
#define DOCK_H 56
#define DOCK_ICON 40
#define DOCK_GAP 6
#define WORK_BOT ((int)scr_h-76)    /* dock top (scr_h-68) minus 8 */
#define MAX_DRAW_CMDS 64
#define GUI_MAX_W 1280
#define GUI_MAX_H 1024

enum app_type { APP_TERMINAL, APP_FILES, APP_MONITOR, APP_SETTINGS,
                APP_EDITOR, APP_CALC, APP_AI, APP_NETWORK, APP_BROWSER, APP_WASM, APP_COUNT };
static const char *app_names[APP_COUNT]={
    "terminal","files","monitor","settings","editor","calculator","ai","network","browser","wasm"
};
static const char *app_titles[APP_COUNT]={
    "Terminal","Files","System Monitor","Settings","Text Editor",
    "Calculator","AI Assistant","Network","Browser","WASM App"
};
/* Nepali UI labels (v1.7 language setting): desktop icons, AI tabs
 * and Settings sidebar switch; window titles stay as created. */
static const char *app_titles_ne[APP_COUNT]={
    "टर्मिनल","फाइलहरू","निगरानी","सेटिङहरू","सम्पादक",
    "क्याल्कुलेटर","AI सहायक","नेटवर्क","ब्राउजर","WASM एप"
};
/* premium glass app tiles: one jewel hue per app, consistent
 * sheen/shade/border/glyph treatment at every size (tokens v3) */
static const u32 app_colors[APP_COUNT]={
    0x3E5C76,0xC08A3E,0x3F7D5C,0x5B6B7F,0x4A6FA5,
    0xB4653A,0x2E7FA8,0x2F7D74,0x3A6BC2,0x5D646D
};

struct draw_cmd {
    int op;                     /* 0 clear 1 rect 2 text 3 border */
    int x,y,w,h;
    u32 color;
    char text[40];
};
struct win_event { int type,x,y,button,key; };
struct window {
    int used,id,type,x,y,w,h,z;
    int minimized,maximized;
    u32 anim_tick;              /* open/restore motion start */
    int restore_x,restore_y,restore_w,restore_h;
    int owner_pid;              /* WASM windows only, else -1 */
    char title[40];
    /* app state */
    int selected,scroll,field_focus;
    char input[128]; int input_len;
    char editor[900]; int editor_len,editor_cursor;
    char editor_name[48];
    char calc_expr[64]; char calc_result[64];
    char ai_text[1400]; int ai_busy;
    int ai_pending_action;      /* 1 grant, 2 delete object */
    int ai_tab;                 /* 0 Assistant 1 Permissions 2 Models 3 Audit */
    u32 ai_pending_right; int ai_pending_principal; /* action 3: sensor grant */
    char ai_pending_arg[64];
    int settings_page;
    int editor_dirty;
    /* WASM surface */
    struct draw_cmd cmds[MAX_DRAW_CMDS];
    int cmd_count;
    u8 image[4096]; int image_used,image_x,image_y,image_w,image_h;
    struct win_event events[16];
    int ev_head,ev_tail,ev_count,event_total;
};
static struct window windows[MAX_WINDOWS];
static int next_win_id=1;
static int focus_id=-1;
static int z_counter=1;

static int gui_active;
static int lang_ne;             /* UI language: 0 English, 1 Nepali */
static int ime_on;              /* Romanized Nepali input method */
static char ime_compose[48];    /* composing roman word (live preview) */
static int ime_compose_len,ime_compose_owner; /* owner: window id*4+field */
static int topbar_clock_x;
static void draw_desktop_gui(void);
static volatile u32 *fb;
static u32 fb_pitch,scr_w,scr_h;
static u32 backbuffer[GUI_MAX_W*GUI_MAX_H];
static int gui_pid=-1;
static int dirty=1;
static int mouse_x,mouse_y,mouse_buttons,mouse_prev_buttons;
static int mouse_rem_x,mouse_rem_y;
static int drag_id=-1,drag_mode;        /* 1 move, 2 resize */
static int drag_off_x,drag_off_y;
static int launcher_open;
static int launcher_sel;
static char launcher_query[48]; static int launcher_query_len;
static int hover_dock=-1;
static u32 launcher_anim_tick;
static struct { int x,y,w,h,type; u32 start; char title[40]; } ghost;
static int selected_desktop_icon=-1;
static u32 last_click_tick; static int last_click_id=-1;
static int frames_drawn;
static u32 fps_window_start; static int fps_count,fps_value;
static u32 last_second_tick;

/* ---------------- theme engine (v1.3 "Aurora") ----------------
 * One struct re-skins the whole GUI: wallpaper gradient, panels, sunken
 * surfaces, edges, text, accents and status colours. Every draw path
 * reads through TH / the COL_* aliases below; no app hardcodes a surface
 * colour any more. Persisted as theme=<name> in desktop-settings, with
 * the pre-1.2 accent=/wallpaper= keys still honoured (accent 0..3 is a
 * user override on top of the theme; accent=4 means "theme accent"). */
struct theme {
    const char *name;           /* persisted id, lowercase */
    const char *label;          /* display name */
    u32 bg_top,bg_bot;          /* wallpaper gradient */
    u32 panel,panel2,sunken;    /* window / raised / inset surfaces */
    u32 edge;                   /* borders and dividers */
    u32 text,dim;               /* primary / secondary text */
    u32 accent,on_accent;  /* one accent, running into glow */
    u32 glow;                   /* teal end of the accent run */
    u32 success,warn,danger;
    u32 shadow;
    int light;
    u32 tile_tint;              /* app-tile family shift per theme */
    int tile_amt;               /* 0..100 blend toward tile_tint */
};
static const struct theme themes[]={
    /* Aurora (default): the website - near-black blue, glass
     * panels, blue accent into teal. Subtle vertical gradient. */
    {"aurora","Aurora",0x0D1626,0x05080F,0x111A2A,0x182338,0x0A101D,
     0x2A3A55,0xF2F5FA,0xA7B8CC,0x5B9BFF,0x0A1424,0x3ED6B5,
     0x57B98A,0xE0B45C,0xE5736B,0x000000,0,0x5B9BFF,0},
    /* Daylight: pale blue glass, white panels, ink text. */
    {"daylight","Daylight",0xEDF2F8,0xDCE6F2,0xFFFFFF,0xF2F6FB,0xE8EEF6,
     0xC4D2E2,0x16202E,0x4C5D70,0x1D5FD6,0xFFFFFF,0x0B7A66,
     0x1A6E3E,0xB45309,0xC62828,0x7E97B0,1,0xFFFFFF,8},
    /* Ember/Forest/Graphite/Numix: same depth, own hue family. */
    {"ember","Ember",0x201914,0x0E0B09,0x241E19,0x2E2620,0x171310,
     0x42372D,0xF5EFE8,0xB8A894,0xE08A4C,0x241105,0xE0B45C,
     0x8FB573,0xE0B45C,0xE5736B,0x000000,0,0xE08A4C,10},
    {"forest","Forest",0x0E1D17,0x060F0B,0x12211B,0x1A2E24,0x0B1712,
     0x2C4638,0xEDF5EF,0xA4BCA9,0x4CAF7D,0x0A1F14,0x3ED6B5,
     0x57B98A,0xD9B45C,0xE5736B,0x000000,0,0x4CAF7D,10},
    {"graphite","Graphite",0x1C1C1E,0x0A0A0B,0x222224,0x2B2B2E,0x151516,
     0x3D3D42,0xF5F5F5,0xB4B4B8,0xD6D6D6,0x141414,0x9FB8CC,
     0xA8C3A0,0xD8C08A,0xE08A8A,0x000000,0,0x9A9A9A,18},
    /* Papirus-inspired: neutral light glass, blue accent. */
    {"papirus","Papirus",0xE8EEF5,0xD3DEEB,0xF9FBFD,0xEEF3F8,0xE2EAF2,
     0xBCCCDC,0x1B2836,0x46586B,0x1F5FA8,0xFFFFFF,0x0E7568,
     0x1A6E3E,0xB45309,0xC62828,0x7E97B0,1,0x5B8DEF,18},
    {"numix","Numix",0x211713,0x100B09,0x261E1B,0x312723,0x191210,
     0x463832,0xF7EFE9,0xBCA99E,0xE86A3B,0x2A1206,0xE8C05C,
     0x8FB573,0xE8C05C,0xE5736B,0x000000,0,0xE4572E,12},
};
#define THEME_COUNT ((int)(sizeof themes/sizeof themes[0]))
static int theme_idx;                   /* Aurora by default */
#define TH (&themes[theme_idx])

/* settings (persisted to the desktop-settings object on change) */
static u32 accent_color=0x5B9BFF;
static int accent_idx=4;                /* 0..3 override, 4 = theme accent */
static int wallpaper_style;             /* 0 plain, 1 grid, 2 plain (legacy orbit value) */
static int mouse_speed=2;               /* 1..4 -> 0.5x..2x */
static int icons_visible=1;
static int seconds_visible=1;
static const u32 accent_choices[4]={0x5B9BFF,0x2EC4A6,0xE0A458,0x57B98A};
static const char *accent_names[4]={"blue","teal","amber","green"};

#define COL_BG_TOP (TH->bg_top)
#define COL_BG_BOT (TH->bg_bot)
#define COL_PANEL  (TH->panel)
#define COL_PANEL2 (TH->panel2)
#define COL_SUNKEN (TH->sunken)
#define COL_EDGE   (TH->edge)
#define COL_TEXT   (TH->text)
#define COL_DIM    (TH->dim)
#define COL_WHITE  (TH->text)   /* strong text; literal white is ICON_FG */
#define COL_RED    (TH->danger)
#define COL_AMBER  (TH->warn)
#define COL_GREEN  (TH->success)
#define ICON_FG    0xFFFFFFu    /* glyphs sit on saturated icon tiles */

/* WCAG contrast, integer-only: sRGB linearisation table (x10000, step 8) */
static int srgb_lin(int v){
    static const short tab[32]={0,24,52,91,144,212,296,395,513,648,802,
        976,1170,1384,1620,1878,2159,2462,2789,3140,3515,3916,4342,4793,
        5271,5776,6308,6867,7454,8070,8714,9387};
    if(v>=248) return 9387+(10000-9387)*(v-248)/7;
    int i=v/8;
    return tab[i]+(tab[i+1]-tab[i])*(v%8)/8;
}
static int luminance_x10000(u32 c){
    return (2126*srgb_lin((c>>16)&255)+7152*srgb_lin((c>>8)&255)+
            722*srgb_lin(c&255))/10000;
}
/* contrast ratio x100; 450 == 4.5:1 (WCAG AA for normal text) */
static int contrast_x100(u32 a,u32 b){
    int la=luminance_x10000(a),lb=luminance_x10000(b);
    int hi=la>lb?la:lb,lo=la>lb?lb:la;
    return (hi+500)*100/(lo+500);
}
/* derived semantic surfaces: components use tokens, never raw hex */
static u32 blend_color(u32 fg,u32 bg,int alpha);
static u32 surf_hover(void){
    return blend_color(TH->text,TH->panel,TH->light?10:16);
}
static u32 surf_selected(void){
    return blend_color(accent_color,TH->panel,36); /* accent 14% tint */
}
static u32 edge_hi(void){
    return blend_color(TH->text,COL_EDGE,TH->light?30:42);
}
static u32 glass_surf(void){
    /* translucent-look panel: panel pre-blended over the deep bg */
    return blend_color(COL_PANEL,COL_BG_BOT,TH->light?250:238);
}
static u32 accent_on(void){
    return luminance_x10000(accent_color)>1800?0x10151Du:0xFFFFFFu;
}
static int theme_from_name(const char*name){
    if(!name) return -1;
    int len=0;
    while(name[len]&&len<24) len++;
    if(len>=24) return -1;              /* bounded: reject overlong */
    for(int i=0;i<THEME_COUNT;i++)
        if(!strcasecmp(name,themes[i].name)) return i;
    return -1;
}
static void apply_theme(int idx){
    if(idx<0||idx>=THEME_COUNT) return;
    theme_idx=idx;
    accent_idx=4;
    accent_color=TH->accent;
    dirty=1;
}

/* ---------------- input event queue (IRQ producers) ---------------- */
struct in_event { int type,dx,dy,buttons,ch,code,mods; };
static volatile struct in_event inq_gui[128];
static volatile int inq_gui_head,inq_gui_tail;
static void inq_push(struct in_event e){
    int next=(inq_gui_head+1)%128;
    if(next==inq_gui_tail) return;
    inq_gui[inq_gui_head]=e;
    inq_gui_head=next;
}
int gui_is_active(void){ return gui_active; }
void gui_key_push(int ch,int code,int mods){
    struct in_event e; e.type=2; e.dx=e.dy=e.buttons=0;
    e.ch=ch; e.code=code; e.mods=mods;
    inq_push(e);
}
void gui_mouse_event(int dx,int dy,int buttons){
    struct in_event e; e.type=1; e.dx=dx; e.dy=dy; e.buttons=buttons;
    e.ch=e.code=e.mods=0;
    inq_push(e);
}
void gui_mouse_abs_event(int ax,int ay,int buttons){
    struct in_event e; e.type=3; e.dx=ax; e.dy=ay; e.buttons=buttons;
    e.ch=e.code=e.mods=0;
    inq_push(e);
}
static int inq_pop(struct in_event*out){
    u32 f=irq_save();
    if(inq_gui_tail==inq_gui_head){ irq_restore(f); return 0; }
    *out=(struct in_event)inq_gui[inq_gui_tail];
    inq_gui_tail=(inq_gui_tail+1)%128;
    irq_restore(f);
    return 1;
}

/* ---------------- notifications ---------------- */
struct toast { char text[80]; u32 expiry; };
static struct toast toasts[2];
void gui_notify(const char*text){
    toasts[1]=toasts[0];
    strncpy(toasts[0].text,text,sizeof toasts[0].text-1);
    toasts[0].text[sizeof toasts[0].text-1]=0;
    toasts[0].expiry=ticks+500;
    dirty=1;
}

/* ---------------- rendering primitives (clipped) ---------------- */
static int clip_x0,clip_y0,clip_x1,clip_y1;
static void clip_reset(void){ clip_x0=0; clip_y0=0; clip_x1=(int)scr_w; clip_y1=(int)scr_h; }
static void clip_set(int x,int y,int w,int h){
    clip_x0=x<0?0:x; clip_y0=y<0?0:y;
    clip_x1=x+w>(int)scr_w?(int)scr_w:x+w;
    clip_y1=y+h>(int)scr_h?(int)scr_h:y+h;
}
static void px(int x,int y,u32 c){
    if(x>=clip_x0&&y>=clip_y0&&x<clip_x1&&y<clip_y1)
        backbuffer[y*(int)scr_w+x]=c;
}
static void fill_rect(int x,int y,int w,int h,u32 c){
    int x0=x<clip_x0?clip_x0:x, y0=y<clip_y0?clip_y0:y;
    int x1=x+w>clip_x1?clip_x1:x+w, y1=y+h>clip_y1?clip_y1:y+h;
    for(int j=y0;j<y1;j++){
        u32*row=&backbuffer[j*(int)scr_w];
        for(int i=x0;i<x1;i++) row[i]=c;
    }
}
static void border_rect(int x,int y,int w,int h,u32 c){
    fill_rect(x,y,w,1,c); fill_rect(x,y+h-1,w,1,c);
    fill_rect(x,y,1,h,c); fill_rect(x+w-1,y,1,h,c);
}
static void fill_rounded(int x,int y,int w,int h,int r,u32 c){
    if(w<=0||h<=0) return;
    if(r>h/2) r=h/2;
    if(r>w/2) r=w/2;
    for(int j=0;j<h;j++){
        int inset=0;
        int dy=j<r?r-1-j:(j>=h-r?j-(h-r):-1);
        if(dy>=0){
            int v=r*r-dy*dy,s=0;
            while((s+1)*(s+1)<=v) s++;
            inset=r-s;
        }
        fill_rect(x+inset,y+j,w-2*inset,1,c);
    }
}
static void draw_circle(int cx,int cy,int r,u32 c,int filled){
    for(int j=-r;j<=r;j++) for(int i=-r;i<=r;i++){
        int d=i*i+j*j;
        if(filled?(d<=r*r):(d>=r*r-2*r&&d<=r*r)) px(cx+i,cy+j,c);
    }
}

/* alpha blend: alpha 255 = fg, 0 = bg */
static u32 blend_color(u32 fg,u32 bg,int alpha){
    if(alpha<=0) return bg;
    if(alpha>=255) return fg;
    int ia=255-alpha;
    int r=(((fg>>16)&255)*alpha+((bg>>16)&255)*ia)>>8;
    int g=(((fg>>8)&255)*alpha+((bg>>8)&255)*ia)>>8;
    int b=((fg&255)*alpha+(bg&255)*ia)>>8;
    return (u32)((r<<16)|(g<<8)|b);
}
static u32 lighten(u32 c,int amt){ return blend_color(0xFFFFFF,c,amt); }
static u32 darken(u32 c,int amt){ return blend_color(0x000000,c,amt); }
static void fill_rect_alpha(int x,int y,int w,int h,u32 c,int alpha){
    int x0=x<clip_x0?clip_x0:x, y0=y<clip_y0?clip_y0:y;
    int x1=x+w>clip_x1?clip_x1:x+w, y1=y+h>clip_y1?clip_y1:y+h;
    for(int j=y0;j<y1;j++){
        u32*row=&backbuffer[j*(int)scr_w];
        for(int i=x0;i<x1;i++) row[i]=blend_color(c,row[i],alpha);
    }
}
static int rounded_inset(int j,int h,int r){
    int dy=j<r?r-1-j:(j>=h-r?j-(h-r):-1);
    if(dy<0) return 0;
    int v=r*r-dy*dy,root=0;
    while((root+1)*(root+1)<=v) root++;
    return r-root;
}
static void fill_rounded_alpha(int x,int y,int w,int h,int r,u32 c,int alpha){
    if(w<=0||h<=0) return;
    if(r>h/2) r=h/2;
    if(r>w/2) r=w/2;
    for(int j=0;j<h;j++){
        int inset=rounded_inset(j,h,r);
        fill_rect_alpha(x+inset,y+j,w-2*inset,1,c,alpha);
    }
}
static void border_rounded(int x,int y,int w,int h,int r,u32 c){
    /* outline by overpainting: edge shape minus inset shape is costly;
       draw 1px arcs/edges directly */
    fill_rect(x+r,y,w-2*r,1,c);
    fill_rect(x+r,y+h-1,w-2*r,1,c);
    fill_rect(x,y+r,1,h-2*r,c);
    fill_rect(x+w-1,y+r,1,h-2*r,c);
    for(int j=0;j<r;j++){
        int inset=rounded_inset(j,h,r);
        px(x+inset,y+j,c); px(x+w-1-inset,y+j,c);
        int inset_b=rounded_inset(h-1-j,h,r);
        px(x+inset_b,y+h-1-j,c); px(x+w-1-inset_b,y+h-1-j,c);
    }
}
/* ---- premium depth (tokens v3) ----
 * Soft shadow: three alpha layers, clipped to the fringe so the
 * compositor never alpha-fills the whole rect. Glass: pre-blended
 * base + top sheen bands + 1px top highlight. No blur anywhere. */
static void GUI_COLD_NOINLINE soft_shadow(int x,int y,int w,int h,
                                         int r,int strong){
    int a=TH->light?30:52;
    if(!strong) a=a*2/3;
    clip_set(x-18,y+h-16,w+36,40);
    fill_rounded_alpha(x-7,y+12,w+14,h,r+7,TH->shadow,a/3);
    fill_rounded_alpha(x-4,y+7,w+8,h,r+4,TH->shadow,a/2);
    fill_rounded_alpha(x,y+3,w,h,r,TH->shadow,a);
    clip_reset();
    clip_set(x-14,y+10,14,h-6);
    fill_rounded_alpha(x-5,y+6,w+10,h,r+5,TH->shadow,a/3);
    clip_reset();
    clip_set(x+w,y+10,14,h-6);
    fill_rounded_alpha(x-5,y+6,w+10,h,r+5,TH->shadow,a/3);
    clip_reset();
}
static void GUI_COLD_NOINLINE glass_fill(int x,int y,int w,int h,
                                         int r,u32 base){
    fill_rounded(x,y,w,h,r,base);
    int bands=h<28?h/2:16;
    u32 sheen=TH->light?accent_color:0xFFFFFFu;
    for(int j=1;j<=bands;j++){
        int inset=rounded_inset(j,h,r);
        int alpha=(TH->light?20:30)*(bands-j+1)/(bands+1);
        if(alpha) fill_rect_alpha(x+inset+1,y+j,w-2*inset-2,1,
                                  sheen,alpha);
    }
    fill_rect(x+r,y,w-2*r,1,
              blend_color(0xFFFFFF,base,TH->light?140:64));
}
static void glass_panel(int x,int y,int w,int h,int r,u32 base){
    glass_fill(x,y,w,h,r,base);
    border_rounded(x,y,w,h,r,COL_EDGE);
}
static void card_panel(int x,int y,int w,int h){
    glass_panel(x,y,w,h,12,COL_PANEL2);
}
static void GUI_COLD_NOINLINE inset_panel(int x,int y,int w,int h,
                                          int r){
    fill_rounded(x,y,w,h,r,COL_SUNKEN);
    for(int j=1;j<=5;j++){
        int inset=rounded_inset(j,h,r);
        fill_rect_alpha(x+inset+1,y+j,w-2*inset-2,1,TH->shadow,
                        (TH->light?26:44)*(6-j)/6);
    }
    border_rounded(x,y,w,h,r,COL_EDGE);
}
static void draw_circle_thick(int cx,int cy,int r,u32 c,int thick){
    if(r<1) r=1;
    for(int t=0;t<thick;t++) draw_circle(cx,cy,r-t,c,0);
}

static void draw_glyph(int x,int y,char ch,u32 fg){
    /* monospace 8x16: Terminal, Editor content, code only */
    if(ch<32||ch>126) ch='?';
    const unsigned char*g=font8x16[ch-32];
    for(int j=0;j<16;j++){
        unsigned char bits=g[j];
        for(int i=0;i<8;i++) if(bits&(0x80>>i)) px(x+i,y+j,fg);
    }
}

/* ---- proportional anti-aliased UI text (Liberation Sans atlases) ----
 * y is the top of the ascent box; line heights are in the atlas.
 * Caption 11 / body 13 / body-bold 13 / title 16 / large 20 /
 * display 34. No faux-bold, no scaled pixel text anywhere in chrome. */
/* Font/icon atlases ship packbits-RLE compressed and decode to BSS
 * on first use; this keeps the kernel under the 450 KiB
 * signed-update slot without dropping glyph quality. */
static u8 font_buf_caption[UI_FONT_CAPTION_RAW_LEN];
static u8 font_buf_body[UI_FONT_BODY_RAW_LEN];
static u8 font_buf_bold[UI_FONT_BODY_BOLD_RAW_LEN];
static u8 font_buf_title[UI_FONT_TITLE_RAW_LEN];
static u8 font_buf_display[UI_FONT_DISPLAY_RAW_LEN];
static struct ui_font ui_faces[5]={
    {11,15,0,ui_font_caption_glyphs,font_buf_caption},
    {13,18,0,ui_font_body_glyphs,font_buf_body},
    {13,18,0,ui_font_body_bold_glyphs,font_buf_bold},
    {16,21,0,ui_font_title_glyphs,font_buf_title},
    {34,42,0,ui_font_display_glyphs,font_buf_display},
};
static u8 icon_raw32[ICON_ATLAS32_RAW];
static u8 icon_raw20[ICON_ATLAS20_RAW];
/* Devanagari atlases (devanagari.h): 2-bit alpha, LZ77 stream,
 * decoded to BSS on first use like the Latin faces. Face 0 = body
 * 13px (also caption/bold contexts), face 1 = title 16px (also
 * display); no scaling anywhere. */
static u8 dev_raw_body[DEV_BODY_RAW],dev_raw_title[DEV_TITLE_RAW];
static u16 dev_off_body[DEV_BODY_GLYPHS],dev_off_title[DEV_TITLE_GLYPHS];
struct dev_face { const u8*meta,*clusters,*lz; u8*raw; u16*off;
                  int glyphs,nclusters,ascent,raw_len,lz_len; };
static struct dev_face dev_faces[2]={
    {dev_body_meta,dev_body_clusters,dev_body_lz,dev_raw_body,
     dev_off_body,DEV_BODY_GLYPHS,DEV_BODY_CLUSTERS,DEV_BODY_ASCENT,
     DEV_BODY_RAW,sizeof dev_body_lz},
    {dev_title_meta,dev_title_clusters,dev_title_lz,dev_raw_title,
     dev_off_title,DEV_TITLE_GLYPHS,DEV_TITLE_CLUSTERS,DEV_TITLE_ASCENT,
     DEV_TITLE_RAW,sizeof dev_title_lz},
};
static void GUI_COLD_NOINLINE dev_lz_decode(u8*dst,int cap,const u8*src,int src_len){
    int o=0,i=0;
    while(i<src_len&&o<cap){
        int tag=src[i++];
        if(tag<128){                    /* literal run */
            int n=tag+1;
            if(n>cap-o) n=cap-o;
            if(n>src_len-i) n=src_len-i;
            memcpy(dst+o,src+i,n); o+=n; i+=tag+1;
        } else {                        /* match, window 2048 */
            if(i>=src_len) break;
            int len=((tag>>3)&15)+3;
            int off=((tag&7)<<8|src[i++])+1;
            if(off>o) break;            /* corrupt stream: stop */
            for(int k=0;k<len&&o<cap;k++,o++) dst[o]=dst[o-off];
        }
    }
}
static int assets_ready;
static void rle_decode(u8*dst,int cap,const u8*src,int src_len){
    int o=0,i=0;
    while(i<src_len&&o<cap){
        int n=src[i++];
        if(n<128){
            int count=n+1;
            if(count>cap-o) count=cap-o;
            if(count>src_len-i) count=src_len-i;
            memcpy(dst+o,src+i,count);
            o+=count; i+=n+1;
        } else {
            int count=257-n;
            if(i>=src_len) break;
            u8 v=src[i++];
            if(count>cap-o) count=cap-o;
            memset(dst+o,v,count);
            o+=count;
        }
    }
}
static void ensure_assets(void){
    if(assets_ready) return;
    assets_ready=1;
    ui_faces[0].ascent=ui_font_caption.ascent;
    ui_faces[1].ascent=ui_font_body.ascent;
    ui_faces[2].ascent=ui_font_body_bold.ascent;
    ui_faces[3].ascent=ui_font_title.ascent;
    ui_faces[4].ascent=ui_font_display.ascent;
    rle_decode(font_buf_caption,sizeof font_buf_caption,
               ui_font_caption_data_rle,sizeof ui_font_caption_data_rle);
    rle_decode(font_buf_body,sizeof font_buf_body,
               ui_font_body_data_rle,sizeof ui_font_body_data_rle);
    rle_decode(font_buf_bold,sizeof font_buf_bold,
               ui_font_body_bold_data_rle,sizeof ui_font_body_bold_data_rle);
    rle_decode(font_buf_title,sizeof font_buf_title,
               ui_font_title_data_rle,sizeof ui_font_title_data_rle);
    rle_decode(font_buf_display,sizeof font_buf_display,
               ui_font_display_data_rle,sizeof ui_font_display_data_rle);
    for(int fi=0;fi<2;fi++){
        struct dev_face*df=&dev_faces[fi];
        dev_lz_decode(df->raw,df->raw_len,df->lz,df->lz_len);
        int off=0;
        for(int gi=0;gi<df->glyphs;gi++){
            const u8*m=df->meta+gi*3;
            int v=m[0]|(m[1]<<8)|(m[2]<<16);
            df->off[gi]=(u16)off;
            off+=(((v&31)*((v>>5)&31))+3)/4;
        }
    }
    rle_decode(icon_raw32,sizeof icon_raw32,
               icon_atlas32_rle,sizeof icon_atlas32_rle);
    rle_decode(icon_raw20,sizeof icon_raw20,
               icon_atlas20_rle,sizeof icon_atlas20_rle);
}
#define F_CAP   (&ui_faces[0])
#define F_BODY  (&ui_faces[1])
#define F_BOLD  (&ui_faces[2])
#define F_TITLE (&ui_faces[3])
#define F_DISP  (&ui_faces[4])
static void draw_ui_glyph(int x,int y,const struct ui_font*f,char ch,u32 fg){
    unsigned char c=(unsigned char)ch;
    if(c<32||c>126) c='?';
    const struct ui_glyph*g=&f->glyphs[c-32];
    const u8*data=f->data+g->off;
    for(int j=0;j<g->h;j++){
        int yy=y+g->top+j;
        if(yy<clip_y0||yy>=clip_y1) continue;
        u32*row=&backbuffer[yy*(int)scr_w];
        for(int i=0;i<g->w;i++){
            int xx=x+g->left+i;
            if(xx<clip_x0||xx>=clip_x1) continue;
            int idx=j*g->w+i;
            int a=(idx&1)?(data[idx/2]&15):(data[idx/2]>>4);
            if(a) row[xx]=blend_color(fg,row[xx],a*17);
        }
    }
}
/* ---- UTF-8 text engine with Devanagari shaping (v1.7) ----
 * Strings are UTF-8 end to end. Latin uses the Liberation faces;
 * Devanagari clusters segment as base (halant base)* signs*, look
 * up a pre-shaped conjunct-core glyph in the atlas, then overlay
 * matra/anusvara/chandrabindu/nukta glyphs compositionally (their
 * bearings are combining-style). I-matra is drawn left of the core
 * with a headline bar joining it. Unknown conjuncts fall back to
 * halant-visible sequential glyphs - honest, never dropped.
 * Caption/bold contexts use the body Devanagari atlas, display
 * the title atlas; a title-atlas miss falls back to the body
 * glyph. No scaling. ASCII metrics are byte-for-byte the old ones. */
static int GUI_COLD_NOINLINE utf8_decode(const char*s,int*cp){
    u8 c=(u8)s[0];
    if(c<0x80){ *cp=c; return 1; }
    int n=c>=0xF0?4:c>=0xE0?3:c>=0xC2?2:0;
    if(!n){ *cp='?'; return 1; }
    for(int i=1;i<n;i++)
        if(((u8)s[i]&0xC0)!=0x80){ *cp='?'; return 1; }
    int v=c&(0x7F>>n);
    for(int i=1;i<n;i++) v=(v<<6)|((u8)s[i]&0x3F);
    if(v<(n==2?0x80:n==3?0x800:0x10000)||v>0x10FFFF||
       (v>=0xD800&&v<0xE000)){ *cp='?'; return 1; }
    *cp=v; return n;
}
static int GUI_COLD_NOINLINE dev_is_sign(int cp){
    return (cp>=0x900&&cp<=0x903)||(cp>=0x93A&&cp<=0x94C)||
           (cp>=0x951&&cp<=0x957)||(cp>=0x962&&cp<=0x963);
}
/* one Devanagari cluster: fills cps[], returns bytes consumed.
 * Rules adapted from the prep shaping cport (deva.c, differential-
 * tested vs cluster.py); rendering keeps invalid UTF-8 as '?'
 * instead of failing, and halant only joins a following consonant. */
static int GUI_COLD_NOINLINE dev_cluster_scan(const char*s,int*cps,int*ncps){
    int cp,n=utf8_decode(s,&cp),i=n,count=0;
    cps[count++]=cp;
    while(s[i]&&count<12){
        int c2,n2=utf8_decode(s+i,&c2);
        if(c2==0x94D){                  /* halant */
            int c3,n3=s[i+n2]?utf8_decode(s+i+n2,&c3):0;
            if(c3>=0x915&&c3<=0x939){
                cps[count++]=c2; cps[count++]=c3; i+=n2+n3; continue;
            }
            if(c3==0x200D){            /* half-form: join next base */
                int c4,n4=s[i+n2+n3]?utf8_decode(s+i+n2+n3,&c4):0;
                cps[count++]=c2; cps[count++]=c3; i+=n2+n3;
                if(c4>=0x915&&c4<=0x939&&count<12){
                    cps[count++]=c4; i+=n4;
                }
                continue;
            }
            cps[count++]=c2; i+=n2; break;  /* final visible halant */
        }
        if(dev_is_sign(c2)||c2==0x200C||c2==0x200D){
            cps[count++]=c2; i+=n2; continue;
        }
        break;
    }
    *ncps=count;
    return i;
}
static void GUI_COLD_NOINLINE dev_meta(const struct dev_face*df,int idx,
                     int*w,int*h,int*left,int*top,int*adv){
    const u8*m=df->meta+idx*3;
    int v=m[0]|(m[1]<<8)|(m[2]<<16);
    *w=v&31; *h=(v>>5)&31; *left=((v>>10)&15)-8;
    *top=((v>>14)&31)-8; *adv=(v>>19)&31;
}
static int GUI_COLD_NOINLINE dev_cp_glyph(const struct dev_face*df,int cp){
    if(cp<0x900||cp>0x96F) return -1;
    int idx=dev_cp_index[cp-0x900];
    if(idx>=df->glyphs) return -1;
    int w,h,l,t,a; dev_meta(df,idx,&w,&h,&l,&t,&a);
    return w?idx:-1;                    /* empty slot: fallback */
}
static int GUI_COLD_NOINLINE dev_conj_glyph(const struct dev_face*df,const int*cps,int n){
    const u8*p=df->clusters;
    for(int ci=0;ci<df->nclusters;ci++){
        int len=*p++;
        if(len==n){
            int ok=1;
            for(int k=0;k<n;k++)
                if(p[k]!=cps[k]-0x900){ ok=0; break; }
            if(ok) return DEV_CP_GLYPHS+ci;
        }
        p+=len;
    }
    return -1;
}
static void __attribute__((noinline)) dev_draw_glyph(const struct dev_face*df,int idx,
                           int x,int y,u32 fg){
    int w,h,left,top,adv;
    dev_meta(df,idx,&w,&h,&left,&top,&adv);
    const u8*data=df->raw+df->off[idx];
    for(int j=0;j<h;j++){
        int yy=y+top+j;
        if(yy<clip_y0||yy>=clip_y1) continue;
        u32*row=&backbuffer[yy*(int)scr_w];
        for(int i=0;i<w;i++){
            int xx=x+left+i;
            if(xx<clip_x0||xx>=clip_x1) continue;
            int px=j*w+i;
            int a=((data[px/4]>>(6-2*(px&3)))&3)*85;
            if(a) row[xx]=blend_color(fg,row[xx],a);
        }
    }
}
/* draw/measure one glyph that may fall back title -> body atlas;
 * returns advance, or -1 if no glyph anywhere. y = Latin ascent
 * top; Devanagari baseline-aligns to the Latin face. */
static int GUI_COLD_NOINLINE dev_glyph_adv(const struct ui_font*f,struct dev_face*df,
                         int idx,int x,int y,u32 fg,int draw,
                         int*top_out,int*right_out){
    if(idx<0&&df==&dev_faces[1]){       /* caller retries on body */
        return -1;
    }
    if(idx<0) return -1;
    int w,h,left,top,adv;
    dev_meta(df,idx,&w,&h,&left,&top,&adv);
    int dy=y+f->ascent-df->ascent;
    if(draw) dev_draw_glyph(df,idx,x,dy,fg);
    if(top_out) *top_out=dy+top;
    if(right_out) *right_out=x+left+w;
    return adv;
}
static int GUI_COLD_NOINLINE dev_cp_adv(const struct ui_font*f,struct dev_face*df,int cp,
                      int x,int y,u32 fg,int draw,int*top,int*right){
    int adv=dev_glyph_adv(f,df,dev_cp_glyph(df,cp),x,y,fg,draw,top,right);
    if(adv<0&&df==&dev_faces[1])
        adv=dev_glyph_adv(f,&dev_faces[0],
                          dev_cp_glyph(&dev_faces[0],cp),
                          x,y,fg,draw,top,right);
    return adv;
}
static int GUI_COLD_NOINLINE dev_cluster_adv(const struct ui_font*f,const int*cps,int n,
                           int x,int y,u32 fg,int draw){
    struct dev_face*df=(f==F_TITLE||f==F_DISP)?&dev_faces[1]
                                               :&dev_faces[0];
    int core=n;
    while(core>1&&dev_is_sign(cps[core-1])) core--;
    int pen=x,core_top=y,core_right=x,imatra=0;
    for(int i=core;i<n;i++) if(cps[i]==0x93F) imatra=1;
    int ima_right=x;
    if(imatra){                         /* i-matra left of core */
        int adv=dev_cp_adv(f,df,0x93F,pen,y,fg,draw,NULL,&ima_right);
        pen+=adv>0?adv:0;
    }
    int core_x=pen,core_adv=-1;
    if(core==1){
        core_adv=dev_cp_adv(f,df,cps[0],pen,y,fg,draw,
                            &core_top,&core_right);
    } else {
        core_adv=dev_glyph_adv(f,df,dev_conj_glyph(df,cps,core),
                               pen,y,fg,draw,&core_top,&core_right);
        if(core_adv<0&&df==&dev_faces[1])
            core_adv=dev_glyph_adv(f,&dev_faces[0],
                        dev_conj_glyph(&dev_faces[0],cps,core),
                        pen,y,fg,draw,&core_top,&core_right);
    }
    if(core_adv<0){                     /* halant-visible fallback */
        core_adv=0;
        for(int i=0;i<core;i++){
            int cp=cps[i];
            if(cp==0x200C||cp==0x200D) continue;
            int adv=dev_cp_adv(f,df,cp,pen+core_adv,y,fg,draw,
                               i==0?&core_top:NULL,
                               i==0?&core_right:NULL);
            if(adv<0){
                if(draw) draw_ui_glyph(pen+core_adv,y,f,'?',fg);
                adv=f->glyphs['?'-32].adv;
            }
            if(cp==0x94D) adv=df==&dev_faces[1]?4:3;
            core_adv+=adv;
            core_right=pen+core_adv;
        }
    }
    pen+=core_adv;
    if(imatra&&draw&&core_right>ima_right-2)
        fill_rect(ima_right-2,core_top,core_right-ima_right+2,
                  df==&dev_faces[1]?2:1,fg);
    (void)core_x;
    for(int i=core;i<n;i++){            /* matras/signs overlay */
        int cp=cps[i];
        if(cp==0x93F||cp==0x200C||cp==0x200D) continue;
        int adv=dev_cp_adv(f,df,cp,pen,y,fg,draw,NULL,NULL);
        if(adv>0) pen+=adv;
    }
    return pen-x;
}
/* one cluster (any script): returns advance, sets *bytes */
static int GUI_COLD_NOINLINE text_cluster(const struct ui_font*f,const char*s,int x,int y,
                        u32 fg,int draw,int*bytes){
    int cp,n=utf8_decode(s,&cp);
    if(cp>=0x900&&cp<=0x97F){
        int cps[12],ncps;
        *bytes=dev_cluster_scan(s,cps,&ncps);
        return dev_cluster_adv(f,cps,ncps,x,y,fg,draw);
    }
    *bytes=n;
    int ch=cp;
    if(cp<32||cp==127) ch='?';
    else if(cp>126){
        ch=(cp==0x2013||cp==0x2014)?'-':
           (cp==0x2018||cp==0x2019)?'\'':
           (cp==0x201C||cp==0x201D)?'"':
           cp==0x2022?'*':cp==0x2026?'.':cp==0xA0?' ':'?';
    }
    if(draw) draw_ui_glyph(x,y,f,(char)ch,fg);
    return f->glyphs[ch-32].adv;
}
static int GUI_COLD_NOINLINE ui_text_width(const struct ui_font*f,const char*s){
    int w=0;
    while(*s){
        int bytes;
        w+=text_cluster(f,s,0,0,0,0,&bytes);
        s+=bytes;
    }
    return w;
}
static void GUI_COLD_NOINLINE draw_ui_text(int x,int y,const struct ui_font*f,
                         const char*s,u32 fg){
    ensure_assets();
    while(*s){
        int bytes;
        x+=text_cluster(f,s,x,y,fg,1,&bytes);
        s+=bytes;
    }
}
static void GUI_COLD_NOINLINE draw_ui_text_clip(int x,int y,const struct ui_font*f,
                              const char*s,u32 fg,int max_px){
    if(ui_text_width(f,s)<=max_px){ draw_ui_text(x,y,f,s,fg); return; }
    ensure_assets();
    int ell=ui_text_width(f,"..."),pen=x;
    while(*s){
        int bytes,adv=text_cluster(f,s,0,0,0,0,&bytes);
        if(pen-x+adv+ell>max_px) break;
        text_cluster(f,s,pen,y,fg,1,&bytes);
        pen+=adv; s+=bytes;
    }
    draw_ui_text(pen,y,f,"...",fg);
}
/* word-wrap shared by measure + draw; words are byte runs between
 * spaces/newlines (UTF-8 continuation bytes never match those),
 * long words break at cluster boundaries. */
static int GUI_COLD_NOINLINE ui_wrap(const struct ui_font*f,const char*s,int w,
                   int x,int y,u32 fg,int max_lines,int draw){
    if(w<8) w=8;
    int lines=0,pen=0;
    const char*p=s;
    while(*p&&lines<max_lines){
        if(*p=='\n'){ lines++; pen=0; p++; continue; }
        if(*p==' '){
            if(pen>0) pen+=f->glyphs[0].adv;
            p++; continue;
        }
        const char*word=p;
        while(*p&&*p!=' '&&*p!='\n') p++;
        char buf[160];
        int n=(int)(p-word);
        if(n>159){ n=159; while(n>0&&(word[n]&0xC0)==0x80) n--; }
        memcpy(buf,word,n); buf[n]=0;
        int ww=ui_text_width(f,buf);
        if(pen>0&&pen+ww>w){ lines++; pen=0; if(lines>=max_lines) break; }
        if(ww>w){
            const char*q=buf;
            while(*q&&lines<max_lines){
                int bytes,adv=text_cluster(f,q,0,0,0,0,&bytes);
                if(pen+adv>w){ lines++; pen=0;
                               if(lines>=max_lines) break; }
                if(draw) text_cluster(f,q,x+pen,y+lines*f->line_h,
                                      fg,1,&bytes);
                pen+=adv; q+=bytes;
            }
        } else {
            if(draw) draw_ui_text(x+pen,y+lines*f->line_h,f,buf,fg);
            pen+=ww;
        }
    }
    return lines;
}
static int GUI_COLD_NOINLINE ui_wrap_lines(const struct ui_font*f,const char*s,int w){
    return ui_wrap(f,s,w,0,0,0,1000000,0)+1;
}
/* word-wrapped proportional text; returns y after the last line */
static int GUI_COLD_NOINLINE draw_ui_wrap(int x,int y,int w,const struct ui_font*f,
                        const char*s,u32 fg,int max_lines){
    ensure_assets();
    int lines=ui_wrap(f,s,w,x,y,fg,max_lines,1);
    return y+(lines+1)*f->line_h;
}
/* monospace contexts (Editor/Terminal): ASCII keeps its 8px cell;
 * a Devanagari cluster draws proportionally (body atlas) and
 * occupies round(advance/8) cells, so cursor math stays exact. */
static int GUI_COLD_NOINLINE mono_cluster(const char*s,int x,int y,u32 fg,int draw,
                        int*bytes){
    if((u8)s[0]<0x80){
        *bytes=1;
        if(draw&&s[0]>=32&&s[0]<127) draw_glyph(x,y,s[0],fg);
        return 1;
    }
    int adv=text_cluster(F_BODY,s,x,y+1,fg,draw,bytes);
    int cells=(adv+4)/8;   /* rounded: headline may touch next cell */
    return cells<1?1:cells;
}
/* legacy name now means proportional body text */
static void draw_text(int x,int y,const char*s,u32 fg){
    draw_ui_text(x,y,F_BODY,s,fg);
}
static void draw_image_rgb332(int x,int y,int w,int h,const u8*pixels){
    for(int j=0;j<h;j++) for(int i=0;i<w;i++){
        u8 v=pixels[j*w+i];
        u32 r=((v>>5)&7)*255/7,g=((v>>2)&7)*255/7,b=(v&3)*255/3;
        px(x+i,y+j,(r<<16)|(g<<8)|b);
    }
}
static void draw_logo(int cx,int cy,int r){
    /* Noema mark: one orbit ring, nucleus, electron. Calm, no glow. */
    draw_circle_thick(cx,cy,r,accent_color,r>=12?2:2);
    draw_circle(cx,cy,r/3>2?r/3:2,accent_color,1);
    draw_circle(cx+r-1,cy-r*3/5,2,COL_TEXT,1);
}
/* ---------------- icon system (Lucide pack) ----------------
 * Glyphs are Lucide (ISC; Feather-derived MIT) alpha masks from
 * icon_atlas.h: 32px master + 20px symbolic, tintable, bilinear
 * sampled. App tiles are flat muted colour, radius 8 at 40px,
 * white glyph at 55% (tokens v2). AI glyph is message-square.
 * Symbolic UI icons use the same pack tinted text/dim/accent. */
static int icon_alpha(const u8*data,int src,int sx,int sy){
    if(sx<0) sx=0;
    if(sy<0) sy=0;
    if(sx>=src) sx=src-1;
    if(sy>=src) sy=src-1;
    int idx=sy*src+sx;
    int a=(idx&1)?(data[idx/2]&15):(data[idx/2]>>4);
    return a*17;
}
static void draw_icon(int id,int x,int y,int size,u32 color){
    if(id<0||id>=ICON_COUNT||size<=0) return;
    ensure_assets();
    int src=size>20?32:20;
    const u8*data=(src==32?icon_raw32:icon_raw20)+
                   id*(src*src/2);
    for(int j=0;j<size;j++){
        int yy=y+j;
        if(yy<clip_y0||yy>=clip_y1) continue;
        /* bilinear sample in 8.8 fixed point */
        int fy=((j*2+1)*src*128)/size-128;
        int y0=fy>>8, ty=fy&255;
        u32*row=&backbuffer[yy*(int)scr_w];
        for(int i=0;i<size;i++){
            int xx=x+i;
            if(xx<clip_x0||xx>=clip_x1) continue;
            int fx=((i*2+1)*src*128)/size-128;
            int x0=fx>>8, tx=fx&255;
            int a00=icon_alpha(data,src,x0,y0);
            int a10=icon_alpha(data,src,x0+1,y0);
            int a01=icon_alpha(data,src,x0,y0+1);
            int a11=icon_alpha(data,src,x0+1,y0+1);
            int a=((a00*(256-tx)+a10*tx)*(256-ty)+
                   (a01*(256-tx)+a11*tx)*ty)>>16;
            if(a) row[xx]=blend_color(color,row[xx],a);
        }
    }
}
static const int app_icon_ids[APP_COUNT]={
    ICON_TERMINAL,ICON_FILES,ICON_MONITOR,ICON_SETTINGS,ICON_EDITOR,
    ICON_CALC,ICON_AI,ICON_NETWORK,ICON_BROWSER,ICON_WASM
};
static void draw_app_icon(int type,int x,int y,int size){
    if(type<0||type>=APP_COUNT) type=APP_WASM;
    u32 base=app_colors[type];
    if(type==APP_FILES&&!strcmp(TH->name,"papirus"))
        base=0x5B84AD;                  /* muted blue folder family */
    if(TH->tile_amt)
        base=blend_color(TH->tile_tint,base,TH->tile_amt);
    int r=size>=36?12:size/3; if(r<3) r=3;
    fill_rounded(x,y,size,size,r,base);
    for(int j=1;j<=size/3;j++){         /* glass sheen + foot shade */
        int inset=rounded_inset(j,size,r);
        fill_rect_alpha(x+inset+1,y+j,size-2*inset-2,1,0xFFFFFF,
                        34*(size/3-j+1)/(size/3+1));
        int inset_b=rounded_inset(size-1-j,size,r);
        fill_rect_alpha(x+inset_b+1,y+size-1-j,size-2*inset_b-2,1,
                        0x000000,26*(size/3-j+1)/(size/3+1));
    }
    border_rounded(x,y,size,size,r,blend_color(0xFFFFFF,base,64));
    if(size>=36)
        border_rounded(x+1,y+1,size-2,size-2,r-2,
                       blend_color(0xFFFFFF,base,26));
    int g=size*58/100;
    if(g<14) g=14;
    int gx=x+(size-g)/2,gy=y+(size-g)/2;
    draw_icon(app_icon_ids[type],gx,gy+1,g,
              blend_color(0x000000,base,120));
    draw_icon(app_icon_ids[type],gx,gy,g,ICON_FG);
}
static int point_in(int x,int y,int rx,int ry,int rw,int rh){
    return x>=rx&&y>=ry&&x<rx+rw&&y<ry+rh;
}
/* style: 0 secondary glass, 1 primary accent pill (one per view),
 * 2 danger. 32px standard height, pill radius, hover + pressed. */
static void draw_button_style(int x,int y,int w,int h,const char*label,
                              int style){
    int hover=point_in(mouse_x,mouse_y,x,y,w,h);
    int pressed=hover&&(mouse_buttons&1);
    u32 bg,fg,border;
    if(style==1){
        bg=pressed?darken(accent_color,36):
           hover?lighten(accent_color,22):accent_color;
        fg=accent_on(); border=bg;
    } else if(style==2){
        bg=hover?blend_color(COL_RED,COL_PANEL,TH->light?14:22):COL_PANEL2;
        fg=COL_RED; border=COL_EDGE;
    } else {
        bg=pressed?surf_selected():hover?surf_hover():COL_PANEL2;
        fg=COL_TEXT; border=COL_EDGE;
    }
    if(style==1) glass_fill(x,y,w,h,16,bg);
    else if(style==0) glass_fill(x,y,w,h,16,bg);
    else fill_rounded(x,y,w,h,16,bg);
    border_rounded(x,y,w,h,16,
                   hover&&style==0?edge_hi():border);
    int tw=ui_text_width(F_BODY,label);
    draw_ui_text_clip(x+(w-tw)/2,y+(h-13)/2-1,F_BODY,label,fg,w-12);
}
static void draw_button(int x,int y,int w,int h,const char*label,int primary){
    draw_button_style(x,y,w,h,label,primary?1:0);
}
static void draw_button_icon(int x,int y,int w,int h,const char*label,
                             int style,int icon){
    draw_button_style(x,y,w,h,"",style);
    int tw=ui_text_width(F_BODY,label);
    int total=tw+24;
    int ix=x+(w-total)/2;
    draw_icon(icon,ix,y+(h-16)/2,16,
              style==1?accent_on():style==2?COL_RED:COL_DIM);
    draw_ui_text(ix+24,y+(h-13)/2-1,F_BODY,label,
                 style==1?accent_on():style==2?COL_RED:COL_TEXT);
}
static void draw_scrollbar(int x,int y,int h,int total,int visible,
                           int start){
    if(total<=visible||h<24) return;
    fill_rounded_alpha(x,y,4,h,2,COL_EDGE,90);
    int th=h*visible/total;
    if(th<24) th=24;
    int ty=y+(h-th)*start/(total-visible>0?total-visible:1);
    fill_rounded(x,ty,4,th,2,COL_DIM);
}
/* real switch toggle, 44x24 */
static void draw_switch(int x,int y,int on){
    fill_rounded(x,y,44,24,12,on?accent_color:
                 blend_color(COL_DIM,COL_PANEL,TH->light?45:55));
    int kx=on?x+32:x+12;
    draw_circle(kx,y+12,9,0xFFFFFF,1);
    draw_circle_thick(kx,y+12,9,blend_color(0x000000,COL_EDGE,60),1);
}
/* ---------------- RTC clock ---------------- */
static u8 cmos_read(u8 reg){
    outb(0x70,reg);
    return inb(0x71);
}
static int bcd(u8 v){ return (v>>4)*10+(v&15); }
static void rtc_now(int*hh,int*mm,int*ss,int*dd,int*mo,int*yy){
    for(int i=0;i<1000;i++) if(!(cmos_read(0x0A)&0x80)) break;
    *ss=bcd(cmos_read(0x00)); *mm=bcd(cmos_read(0x02)); *hh=bcd(cmos_read(0x04));
    *dd=bcd(cmos_read(0x07)); *mo=bcd(cmos_read(0x08)); *yy=2000+bcd(cmos_read(0x09));
}

/* ---------------- window management ---------------- */
static struct window*win_by_id(int id){
    for(int i=0;i<MAX_WINDOWS;i++)
        if(windows[i].used&&windows[i].id==id) return &windows[i];
    return NULL;
}
static struct window*win_by_type(int type){
    for(int i=0;i<MAX_WINDOWS;i++)
        if(windows[i].used&&windows[i].type==type) return &windows[i];
    return NULL;
}
static int window_count(void){
    int n=0;
    for(int i=0;i<MAX_WINDOWS;i++) if(windows[i].used) n++;
    return n;
}
static void focus_window(int id){
    struct window*w=win_by_id(id);
    if(!w) return;
    if(w->minimized) w->anim_tick=ticks;
    w->minimized=0;
    w->z=++z_counter;
    focus_id=id;
    dirty=1;
}
static void close_window(int id){
    struct window*w=win_by_id(id);
    if(!w) return;
    int was_focus=(focus_id==id);
    ghost.x=w->x; ghost.y=w->y; ghost.w=w->w; ghost.h=w->h;
    ghost.type=w->type; ghost.start=ticks;
    strncpy(ghost.title,w->title,sizeof ghost.title-1);
    ghost.title[sizeof ghost.title-1]=0;
    memset(w,0,sizeof *w);
    if(drag_id==id) drag_id=-1;
    if(was_focus){
        focus_id=-1;
        int best_z=-1;
        for(int i=0;i<MAX_WINDOWS;i++)
            if(windows[i].used&&!windows[i].minimized&&windows[i].z>best_z){
                best_z=windows[i].z; focus_id=windows[i].id;
            }
    }
    dirty=1;
}
static struct window*create_window(int type,const char*title,int x,int y,
                                  int w,int h,int owner_pid){
    for(int i=0;i<MAX_WINDOWS;i++){
        if(windows[i].used) continue;
        struct window*win=&windows[i];
        memset(win,0,sizeof *win);
        win->used=1;
        win->id=next_win_id++;
        win->type=type;
        if(w<280) w=280;
        if(h<200) h=200;
        if(w>(int)scr_w-16) w=(int)scr_w-16;
        if(h>WORK_BOT-TOP_H-16) h=WORK_BOT-TOP_H-16;
        if(x<8) x=8;
        if(y<TOP_H+8) y=TOP_H+8;
        if(x+w>(int)scr_w-8) x=(int)scr_w-8-w;
        if(y+h>WORK_BOT-8) y=WORK_BOT-8-h;
        win->x=x; win->y=y; win->w=w; win->h=h;
        win->owner_pid=owner_pid;
        strncpy(win->title,title,sizeof win->title-1);
        if(type==APP_EDITOR){
            strcpy(win->editor_name,"editor-note");
            struct object*o=obj_find("editor-note");
            if(o){
                strncpy(win->editor,o->content,sizeof win->editor-1);
                win->editor_len=strlen(win->editor);
                win->editor_cursor=win->editor_len;
            }
        }
        if(type==APP_AI){
            strcpy(win->ai_text,
                "Noema: Ask anything or state an intention. "
                "Sensitive actions always ask first.\n");
        }
        win->anim_tick=ticks;
        focus_window(win->id);
        return win;
    }
    gui_notify("Window limit reached");
    return NULL;
}
static struct window*launch_app(int type){
    if(type<0||type>=APP_WASM) return NULL;
    struct window*existing=win_by_type(type);
    if(existing){ focus_window(existing->id); return existing; }
    int w=600,h=460;
    switch(type){
        case APP_TERMINAL: w=640; h=460; break;
        case APP_AI:       w=720; h=560; break;
        case APP_CALC:     w=320; h=480; break;
        case APP_SETTINGS: w=760; h=560; break;
        case APP_FILES:    w=720; h=500; break;
        case APP_MONITOR:  w=620; h=480; break;
        case APP_EDITOR:   w=640; h=500; break;
        case APP_NETWORK:  w=620; h=480; break;
        case APP_BROWSER:  w=780; h=560; break;
        default: break;
    }
    /* centred in the work area with a small cascade */
    int cascade=(window_count()%4)*24;
    int x=((int)scr_w-w)/2+cascade-36;
    int y=TOP_H+((WORK_BOT-TOP_H-h)/2)+cascade-24;
    return create_window(type,app_titles[type],x,y,w,h,-1);
}
int gui_open_app(const char*name){
    if(!gui_active) return -1;
    for(int i=0;i<APP_WASM;i++)
        if(!strcasecmp(name,app_names[i])||
           !strcasecmp(name,app_titles[i]))
            return launch_app(i)?0:-1;
    return -1;
}
static void toggle_maximize(struct window*w){
    if(w->maximized){
        w->x=w->restore_x; w->y=w->restore_y;
        w->w=w->restore_w; w->h=w->restore_h;
        w->maximized=0;
    } else {
        w->restore_x=w->x; w->restore_y=w->y;
        w->restore_w=w->w; w->restore_h=w->h;
        w->x=8; w->y=TOP_H+8;
        w->w=(int)scr_w-16;
        w->h=WORK_BOT-TOP_H-16;
        w->maximized=1;
    }
    dirty=1;
}
static void content_rect(struct window*w,int*x,int*y,int*cw,int*ch){
    if(w->type==APP_WASM){          /* ABI surface: exact window box */
        *x=w->x; *y=w->y+TITLE_H;
        *cw=w->w; *ch=w->h-TITLE_H;
        return;
    }
    *x=w->x+16; *y=w->y+TITLE_H+12;     /* 16px content margin */
    *cw=w->w-32; *ch=w->h-TITLE_H-28;
}
static struct window*top_window_at(int x,int y){
    struct window*best=NULL;
    for(int i=0;i<MAX_WINDOWS;i++){
        struct window*w=&windows[i];
        if(!w->used||w->minimized) continue;
        if(point_in(x,y,w->x,w->y,w->w,w->h)&&(!best||w->z>best->z))
            best=w;
    }
    return best;
}
static void wasm_event_push(struct window*w,int type,int x,int y,int button,int key){
    if(w->ev_count>=16) return;
    struct win_event*e=&w->events[w->ev_head];
    e->type=type; e->x=x; e->y=y; e->button=button; e->key=key;
    w->ev_head=(w->ev_head+1)%16;
    w->ev_count++;
    w->event_total++;
}

/* ---------------- native applications ---------------- */
static u32 console_palette_color(int i){
    /* index order matches console.c COL_*; values follow the theme so
       terminal text stays readable on the light theme too */
    switch(i&7){
        case 0: return COL_TEXT;
        case 1: return COL_DIM;
        case 2: return accent_color;
        case 3: return COL_DIM;
        case 4: return COL_GREEN;
        case 5: return COL_AMBER;
        case 6: return COL_RED;
        default: return COL_TEXT;
    }
}
static void input_box_icon(int x,int y,int w,const char*text,
                           const char*placeholder,int focused,int icon){
    int h=32;
    inset_panel(x,y,w,h,10);
    if(focused){
        border_rounded(x,y,w,h,10,accent_color);
        border_rounded(x-1,y-1,w+2,h+2,10,
                       blend_color(accent_color,COL_PANEL,120));
    }
    int tx=x+16;
    if(icon>=0){
        draw_icon(icon,x+12,y+8,16,COL_DIM);
        tx=x+36;
    }
    if(text[0])
        draw_ui_text_clip(tx,y+8,F_BODY,text,COL_TEXT,x+w-tx-14);
    else
        draw_ui_text_clip(tx,y+8,F_BODY,placeholder,COL_DIM,x+w-tx-14);
    if(focused&&(ticks/50)%2==0){
        int cx=tx+ui_text_width(F_BODY,text);
        if(cx<x+w-12) fill_rect(cx,y+8,1,16,accent_color);
    }
}
static void input_box(int x,int y,int w,const char*text,
                      const char*placeholder,int focused){
    input_box_icon(x,y,w,text,placeholder,focused,-1);
}
/* Romanized IME (v1.7): one global composing word. Typed roman
 * letters accumulate, render as a live Devanagari preview in the
 * AI/Editor/Terminal inputs, and convert into the field on a word
 * boundary (space/punctuation/enter). Switching fields mid-word
 * discards the composition. owner = window id*4+field, -1 = no IME. */
static int GUI_COLD_NOINLINE ime_compose_char(int ch){
    return (ch>='a'&&ch<='z')||(ch>='A'&&ch<='Z')||ch=='~'||ch=='\'';
}
static void GUI_COLD_NOINLINE ime_flush_field(char*buf,int*len,int max,int owner){
    if(!ime_compose_len||owner!=ime_compose_owner) return;
    char dev[160];
    int n=ime_convert(ime_compose,dev,sizeof dev);
    ime_compose_len=0; ime_compose[0]=0;
    if(n<=0) return;
    if(*len+n>=max) n=max-1-*len;
    if(n<=0) return;
    memcpy(buf+*len,dev,n); *len+=n; buf[*len]=0;
}
/* 1 if the key was consumed by composition */
static int GUI_COLD_NOINLINE ime_field_key(char*buf,int*len,int max,int ch,int code,
                         int owner){
    if(!ime_on||owner<0) return 0;
    if(ime_compose_len&&owner!=ime_compose_owner){
        ime_compose_len=0; ime_compose[0]=0;    /* focus moved: drop */
    }
    if(ch=='\b'||ch==0x7F||code==0x109){
        if(ime_compose_len){
            ime_compose[--ime_compose_len]=0; dirty=1; return 1;
        }
        return 0;
    }
    if(ime_compose_char(ch)){
        if(ime_compose_len<(int)sizeof ime_compose-1){
            ime_compose[ime_compose_len++]=(char)ch;
            ime_compose[ime_compose_len]=0;
            ime_compose_owner=owner;
        }
        dirty=1; return 1;
    }
    if(ime_compose_len) ime_flush_field(buf,len,max,owner);
    return 0;                   /* delimiter itself is caller's */
}
static int GUI_COLD_NOINLINE ime_preview(int owner,char*out,int cap){
    if(!ime_on||!ime_compose_len||owner!=ime_compose_owner) return 0;
    int n=ime_convert(ime_compose,out,cap);
    return n>0?n:0;
}
/* byte offset of the last cluster in buf[0..len) */
static int GUI_COLD_NOINLINE last_cluster_start(const char*buf,int len){
    int i=0,prev=0;
    while(i<len){
        prev=i;
        if((u8)buf[i]<0x80) i++;
        else {
            int cps[12],ncps,cp;
            int n=utf8_decode(buf+i,&cp);
            int adv=(cp>=0x900&&cp<=0x97F)
                    ?dev_cluster_scan(buf+i,cps,&ncps):n;
            i+=i+adv>len?len-i:adv;
        }
    }
    return prev;
}
static void GUI_COLD_NOINLINE text_input_key(char*buf,int*len,int max,int ch,int code,
                           int owner){
    if(ime_field_key(buf,len,max,ch,code,owner)) return;
    if(ch=='\b'||ch==0x7F||code==0x109){
        if(*len>0){ *len=last_cluster_start(buf,*len); buf[*len]=0; }
    } else if(ch>=32&&ch<127&&*len<max-1){
        buf[*len]=(char)ch;
        buf[++(*len)]=0;
    }
    dirty=1;
}

static void GUI_COLD draw_terminal(struct window*w,int cx,int cy,int cw,int ch){
    int surf_h=ch;
    inset_panel(cx,cy,cw,surf_h,12);
    int pad=12;
    int cols=(cw-2*pad-10)/8,rows=(surf_h-2*pad)/16;
    int total_cols=console_cols(),total_rows=console_rows();
    int start_col=console_cursor_x()>=cols?
                  console_cursor_x()-cols+1:0;
    if(start_col+cols>total_cols) start_col=total_cols-cols;
    if(start_col<0) start_col=0;
    int cursor_row=console_cursor_y();
    int start_row=cursor_row-rows+1;
    if(start_row<0) start_row=0;
    if(start_row+rows>total_rows) start_row=total_rows-rows;
    if(start_row<0) start_row=0;
    /* The console grid stores UTF-8 bytes one per cell; rendering
     * re-segments each row into clusters and compacts the pen, so
     * Devanagari occupies its real width, not one cell per byte.
     * Pure-ASCII rows land on exactly the old cell positions. */
    ensure_assets();
    int cur_y=console_cursor_y()-start_row;
    int cursor_pen=-1;
    clip_set(cx+pad,cy+pad,cols*8,rows*16);
    for(int r=0;r<rows;r++){
        int gy=start_row+r;
        if(gy>=total_rows) break;
        char rowbuf[144];
        int rn=0;
        for(int gx=start_col;gx<total_cols&&rn<143;gx++)
            rowbuf[rn++]=console_grid_char(gx,gy);
        rowbuf[rn]=0;
        int pen=cx+pad,i=0;
        while(i<rn){
            if(gy==cursor_row&&start_col+i>=console_cursor_x()&&
               cursor_pen<0) cursor_pen=pen;
            int bytes,cells;
            u32 col=console_palette_color(
                        console_grid_color(start_col+i,gy));
            if(rowbuf[i]==' '){ bytes=1; cells=1; }
            else cells=mono_cluster(rowbuf+i,pen,cy+pad+r*16,col,1,
                                    &bytes);
            pen+=cells*8; i+=bytes;
            if(pen>cx+pad+cols*8) break;
        }
        if(gy==cursor_row&&cursor_pen<0) cursor_pen=pen;
    }
    clip_reset();
    if(cur_y>=0&&cur_y<rows&&cursor_pen>=0){
        char prev[160];
        int pn=ime_preview(w->id*4+3,prev,sizeof prev);
        if(pn>0){               /* live IME composition preview */
            int pen=cursor_pen;
            const char*q=prev;
            while(*q){
                int bytes,cells=mono_cluster(q,pen,cy+pad+cur_y*16,
                                             accent_color,1,&bytes);
                pen+=cells*8; q+=bytes;
            }
            fill_rect(cursor_pen,cy+pad+cur_y*16+15,
                      pen-cursor_pen,1,accent_color);
            cursor_pen=pen;
        }
        if((ticks/50)%2==0)
            fill_rect(cursor_pen,cy+pad+cur_y*16+14,8,2,accent_color);
    }
    draw_scrollbar(cx+cw-10,cy+8,surf_h-16,total_rows,rows,start_row);
}

/* Files layout (content-local, shared by draw + click) */
#define FILES_SIDE_W 148
#define FILES_MAIN_X 168
#define FILES_LIST_Y 68
static int files_list_w(int cw){ return (cw-FILES_MAIN_X-12)*54/100; }
static int file_list_indices(struct window*w,int*idx,int max){
    if(w->input_len>0) return obj_search(w->input,idx,max);
    int cat=w->settings_page;           /* 0 all, 1 notes, 2 system */
    int n=0;
    for(int i=0;i<MAX_OBJECTS&&n<max;i++){
        if(!objects[i].used) continue;
        if(cat==1&&!strcasestr(objects[i].tags,"note")) continue;
        if(cat==2&&!strcmp(objects[i].owner,"user")) continue;
        idx[n++]=i;
    }
    return n;
}
static void GUI_COLD draw_files(struct window*w,int cx,int cy,int cw,int ch){
    input_box(cx,cy,cw,w->input,"Search objects",
              w->field_focus==0);
    int idx0[MAX_OBJECTS];
    int total_n=file_list_indices(w,idx0,MAX_OBJECTS);
    static const char*cat_names[3]={"All objects","Notes","System"};
    draw_ui_text(cx,cy+44,F_BOLD,"Objects",COL_TEXT);
    draw_icon(ICON_CHEVRON_RIGHT,
              cx+ui_text_width(F_BOLD,"Objects")+4,cy+44,14,COL_DIM);
    draw_ui_text(cx+ui_text_width(F_BOLD,"Objects")+22,cy+44,F_BODY,
                 w->input_len?"Search results":cat_names[w->settings_page],
                 COL_DIM);
    char countbuf[48];
    snprintf(countbuf,sizeof countbuf,"%d objects",total_n);
    draw_ui_text(cx+cw-ui_text_width(F_CAP,countbuf),cy+46,F_CAP,
                 countbuf,COL_DIM);
    int body_y=cy+FILES_LIST_Y;
    int body_h=ch-FILES_LIST_Y-48;
    card_panel(cx,body_y,FILES_SIDE_W,body_h);
    static const char*cats[3]={"All objects","Notes","System"};
    for(int i=0;i<3;i++){
        int iy=body_y+12+i*44;
        int sel=(w->settings_page==i&&w->input_len==0);
        int hover=point_in(mouse_x,mouse_y,cx+8,iy,FILES_SIDE_W-16,36);
        if(sel) glass_panel(cx+8,iy,FILES_SIDE_W-16,36,10,surf_selected());
        else if(hover) fill_rounded(cx+8,iy,FILES_SIDE_W-16,36,10,surf_hover());
        draw_ui_text(cx+24,iy+10,F_BODY,cats[i],sel?COL_TEXT:COL_DIM);
    }
    /* list */
    int lx=cx+FILES_MAIN_X,list_w=files_list_w(cw);
    int idx[MAX_OBJECTS];
    int n=file_list_indices(w,idx,MAX_OBJECTS);
    int rows=body_h/44;
    for(int r=0;r<rows;r++){
        int i=w->scroll+r;
        if(i>=n) break;
        struct object*o=&objects[idx[i]];
        int ry=body_y+r*44;
        int sel=(idx[i]==w->selected);
        int hover=point_in(mouse_x,mouse_y,lx,ry,list_w,40);
        if(sel){
            glass_panel(lx,ry,list_w,40,10,surf_selected());
            fill_rect(lx,ry+10,3,20,accent_color);
        } else if(hover) fill_rounded(lx,ry,list_w,40,10,surf_hover());
        draw_icon(ICON_FILE,lx+12,ry+10,20,
                  sel?COL_TEXT:COL_DIM);
        draw_ui_text_clip(lx+46,ry+4,F_BODY,o->name,COL_TEXT,list_w-56);
        char meta[80];
        snprintf(meta,sizeof meta,"%u bytes  -  %s",o->len,o->owner);
        draw_ui_text_clip(lx+46,ry+22,F_CAP,meta,COL_DIM,list_w-56);
    }
    if(n==0){
        draw_icon(ICON_FOLDER_OPEN,lx+16,body_y+16,28,COL_DIM);
        draw_ui_text(lx+16,body_y+56,F_BODY,"No objects match",COL_DIM);
        draw_ui_wrap(lx+16,body_y+78,list_w-32,F_CAP,
                     "Try another search.",
                     COL_DIM,3);
    }
    draw_scrollbar(lx+list_w-8,body_y+4,body_h-8,n,rows,w->scroll);
    /* preview */
    int px=lx+list_w+12,pw=cx+cw-px;
    card_panel(px,body_y,pw,body_h);
    struct object*sel=(w->selected>=0&&w->selected<MAX_OBJECTS&&
                       objects[w->selected].used)?&objects[w->selected]:NULL;
    if(sel){
        draw_ui_text_clip(px+16,body_y+14,F_TITLE,sel->name,COL_TEXT,pw-32);
        char meta[96];
        snprintf(meta,sizeof meta,"%u bytes  -  owner %s",sel->len,sel->owner);
        draw_ui_text_clip(px+16,body_y+40,F_CAP,meta,COL_DIM,pw-32);
        draw_ui_text_clip(px+16,body_y+56,F_CAP,sel->tags,COL_DIM,pw-32);
        fill_rect(px+16,body_y+76,pw-32,1,COL_EDGE);
        draw_ui_wrap(px+16,body_y+88,pw-32,F_BODY,sel->content,COL_TEXT,
                     (body_h-104)/18);
    } else {
        draw_ui_text(px+16,body_y+16,F_BODY,"Select an object",COL_DIM);
        draw_ui_wrap(px+16,body_y+40,pw-32,F_CAP,
                     "Named, tagged, owned, searchable.",
                     COL_DIM,4);
    }
    char footbuf[64];
    snprintf(footbuf,sizeof footbuf,"%d of %d shown",n,obj_count());
    draw_ui_text(cx,cy+ch-22,F_CAP,footbuf,COL_DIM);
    int by=cy+ch-36;
    draw_button(cx+FILES_MAIN_X,by,148,32,"Open in Editor",1);
    draw_button_icon(cx+FILES_MAIN_X+156,by,104,32,"New Note",0,ICON_PLUS);
    draw_button_icon(cx+FILES_MAIN_X+268,by,88,32,"Delete",2,ICON_TRASH);
    draw_button(cx+FILES_MAIN_X+364,by,80,32,"Sync",0);
}
static void GUI_COLD files_click(struct window*w,int lx,int ly,int cw,int ch){
    if(ly<36){ w->field_focus=0; dirty=1; return; }
    int body_y=FILES_LIST_Y,body_h=ch-FILES_LIST_Y-48;
    if(point_in(lx,ly,0,body_y,FILES_SIDE_W,body_h)){
        for(int i=0;i<3;i++)
            if(point_in(lx,ly,8,body_y+12+i*44,FILES_SIDE_W-16,36)){
                w->settings_page=i;
                w->input[0]=0; w->input_len=0; w->scroll=0;
                dirty=1; return;
            }
        return;
    }
    int list_w=files_list_w(cw);
    if(point_in(lx,ly,FILES_MAIN_X,body_y,list_w,body_h)){
        int idx[MAX_OBJECTS];
        int n=file_list_indices(w,idx,MAX_OBJECTS);
        int i=w->scroll+(ly-body_y)/44;
        if(i>=0&&i<n){ w->selected=idx[i]; dirty=1; }
        return;
    }
    int by=ch-36;
    struct object*sel=(w->selected>=0&&w->selected<MAX_OBJECTS&&
                       objects[w->selected].used)?&objects[w->selected]:NULL;
    if(point_in(lx,ly,FILES_MAIN_X,by,148,32)&&sel){
        struct window*ed=launch_app(APP_EDITOR);
        if(ed){
            strncpy(ed->editor_name,sel->name,sizeof ed->editor_name-1);
            strncpy(ed->editor,sel->content,sizeof ed->editor-1);
            ed->editor_len=strlen(ed->editor);
            ed->editor_cursor=ed->editor_len;
        }
    } else if(point_in(lx,ly,FILES_MAIN_X+364,by,80,32)){
        gui_notify(obj_sync()==0?"Object store synced":"Sync failed");
    } else if(point_in(lx,ly,FILES_MAIN_X+156,by,104,32)){
        for(int i=1;i<100;i++){
            char name[32];
            snprintf(name,sizeof name,"note-%d",i);
            if(!obj_find(name)){
                obj_create(PR_USER,name,"user note","new note\n");
                w->selected=(int)(obj_find(name)-objects);
                gui_notify("New note created");
                break;
            }
        }
    } else if(point_in(lx,ly,FILES_MAIN_X+268,by,88,32)&&sel){
        char msg[80];
        snprintf(msg,sizeof msg,"Deleted object %s",sel->name);
        obj_delete(PR_USER,sel->name);
        w->selected=-1;
        gui_notify(msg);
    }
    dirty=1;
}

static void draw_bar(int x,int y,int w,int pct,const char*label,
                     const char*value){
    draw_ui_text(x,y,F_BODY,label,COL_DIM);
    draw_ui_text(x+w-ui_text_width(F_BODY,value),y,F_BODY,value,
                 accent_color);
    fill_rounded(x,y+22,w,8,4,COL_SUNKEN);
    if(pct<0) pct=0;
    if(pct>100) pct=100;
    if(pct){
        int fw=w*pct/100;
        fill_rounded(x,y+22,fw,8,4,accent_color);
        if(fw>24) fill_rounded(x+fw-24,y+22,24,8,4,TH->glow);
    }
}
static void stat_card(int x,int y,int w,const char*label,
                      const char*value,const char*sub,int icon){
    card_panel(x,y,w,88);
    fill_rounded(x+14,y+12,28,28,8,surf_selected());
    draw_icon(icon,x+20,y+18,16,accent_color);
    draw_ui_text(x+52,y+18,F_CAP,label,COL_DIM);
    draw_ui_text_clip(x+14,y+46,F_TITLE,value,COL_TEXT,w-28);
    draw_ui_text_clip(x+14,y+70,F_CAP,sub,COL_DIM,w-28);
}
static void GUI_COLD draw_monitor(struct window*w,int cx,int cy,int cw,int ch){
    (void)w;
    u32 total_kb,used_kb,ht,hu,fb;
    pmm_stats(&total_kb,&used_kb);
    heap_stats(&ht,&hu,&fb);
    char v1[48],v2[48],v3[48],s1[64],buf[128];
    int card_w=(cw-16)/3;
    snprintf(v1,sizeof v1,"%u MiB",used_kb/1024);
    snprintf(s1,sizeof s1,"of %u MiB physical",total_kb/1024);
    stat_card(cx,cy,card_w,"Memory",v1,s1,ICON_CPU);
    snprintf(v2,sizeof v2,"%u KiB",hu/1024);
    snprintf(s1,sizeof s1,"of %u KiB kernel heap",ht/1024);
    stat_card(cx+card_w+8,cy,card_w,"Kernel heap",v2,s1,ICON_FILE);
    snprintf(v3,sizeof v3,"%d cells",task_count_active());
    snprintf(s1,sizeof s1,"up %u min - %d objects - %u audit",
             ticks/6000,obj_count(),audit_count());
    stat_card(cx+2*(card_w+8),cy,card_w,"System",v3,s1,ICON_CLOCK);
    int y=cy+100;
    card_panel(cx,y,cw,96);
    snprintf(buf,sizeof buf,"%d%%",total_kb?used_kb*100/total_kb:0);
    draw_bar(cx+16,y+14,cw-32,total_kb?used_kb*100/total_kb:0,
             "Physical memory",buf);
    snprintf(buf,sizeof buf,"%d%%",ht?hu*100/ht:0);
    draw_bar(cx+16,y+54,cw-32,ht?hu*100/ht:0,"Kernel heap",buf);
    y+=108;
    snprintf(buf,sizeof buf,"Uptime %u:%02u:%02u    Desktop %ux%u",
             ticks/360000,(ticks/6000)%60,(ticks/100)%60,scr_w,scr_h);
    draw_ui_text_clip(cx,y,F_CAP,buf,COL_DIM,cw);
    y+=24;
    draw_ui_text(cx,y,F_BOLD,"Cells",COL_TEXT);
    y+=24;
    card_panel(cx,y,cw,cy+ch-y);
    int ly=y+10;
    draw_ui_text(cx+16,ly,F_CAP,"#",COL_DIM);
    draw_ui_text(cx+52,ly,F_CAP,"Name",COL_DIM);
    draw_ui_text(cx+256,ly,F_CAP,"State",COL_DIM);
    draw_ui_text(cx+356,ly,F_CAP,"Type",COL_DIM);
    draw_ui_text(cx+cw-16-ui_text_width(F_CAP,"Ticks"),ly,F_CAP,
                 "Ticks",COL_DIM);
    ly+=22;
    fill_rect(cx+16,ly,cw-32,1,COL_EDGE);
    ly+=8;
    for(int i=0;i<MAX_TASKS&&ly<cy+ch-20;i++){
        struct task*t=&tasks[i];
        if(t->state==TASK_UNUSED) continue;
        const char*state=t->state==TASK_DEAD?"Dead":
            t->state==TASK_SLEEPING?"Sleeping":
            t->state==TASK_WAITING?"Waiting":"Ready";
        u32 dot=t->state==TASK_DEAD?COL_RED:
                t->state==TASK_SLEEPING||t->state==TASK_WAITING?
                COL_AMBER:COL_GREEN;
        snprintf(buf,sizeof buf,"%d",t->id);
        draw_ui_text(cx+16,ly,F_BODY,buf,COL_DIM);
        draw_ui_text_clip(cx+52,ly,F_BODY,t->name,COL_TEXT,196);
        draw_circle(cx+262,ly+7,4,dot,1);
        draw_ui_text(cx+274,ly,F_BODY,state,COL_TEXT);
        draw_ui_text(cx+356,ly,F_BODY,t->is_user?"Ring 3":"Kernel",
                     COL_DIM);
        snprintf(buf,sizeof buf,"%u",t->ticks_used);
        draw_ui_text(cx+cw-16-ui_text_width(F_BODY,buf),ly,F_BODY,buf,
                     COL_DIM);
        ly+=24;
    }
}

static void settings_save(void){
    char buf[224];
    snprintf(buf,sizeof buf,
             "theme=%s\naccent=%d\nwallpaper=%d\nmouse_speed=%d\n"
             "icons=%d\nseconds=%d\nlang=%s\nime=%d\n",
             TH->name,accent_idx,wallpaper_style,mouse_speed,
             icons_visible,seconds_visible,lang_ne?"ne":"en",ime_on);
    obj_replace(PR_USER,"desktop-settings","desktop settings",buf);
    obj_sync();
}
/* Bounded, validating parser. Unknown theme names are ignored (current
 * theme kept); every numeric value is clamped to its legal range.
 * Pre-1.2 files (accent=/wallpaper= only) load as Aurora + accent
 * override, exactly as they looked before themes existed. */
static void settings_parse(const char*content){
    const char*p;
    if((p=strcasestr(content,"theme="))){
        char name[24]; int n=0;
        p+=6;
        while(p[n]&&p[n]!='\n'&&p[n]!='\r'&&p[n]!=' '&&n<23){
            name[n]=p[n]; n++;
        }
        name[n]=0;
        int idx=theme_from_name(name);
        if(idx>=0) apply_theme(idx);
    }
    if((p=strcasestr(content,"accent="))){
        int v=atoi(p+7);
        if(v>=0&&v<4){ accent_idx=v; accent_color=accent_choices[v]; }
        else { accent_idx=4; accent_color=TH->accent; }
    }
    if((p=strcasestr(content,"wallpaper="))){
        int v=atoi(p+10);
        wallpaper_style=(v>=0&&v<3)?v:0;
    }
    if((p=strcasestr(content,"mouse_speed="))){
        mouse_speed=atoi(p+12);
        if(mouse_speed<1)mouse_speed=1;
        if(mouse_speed>4)mouse_speed=4;
    }
    if((p=strcasestr(content,"icons="))) icons_visible=atoi(p+6)!=0;
    if((p=strcasestr(content,"seconds="))) seconds_visible=atoi(p+8)!=0;
    if((p=strcasestr(content,"lang="))) lang_ne=(p[5]=='n'&&p[6]=='e');
    if((p=strcasestr(content,"ime="))) ime_on=atoi(p+4)!=0;
}
static void settings_load(void){
    struct object*o=obj_find("desktop-settings");
    if(o) settings_parse(o->content);
}
/* Settings layout (content-local coords, shared by draw + click).
 * Sidebar navigation: Appearance / Desktop / System / Permissions.
 * Appearance cards are miniature windows in each theme's own colours;
 * accent appears only on the selected card and the switches. */
#define SET_SIDE_W 168
#define SET_MAIN_X 192
#define SET_CARD_Y 64
#define SET_CARD_H 104
#define SET_ACCENT_Y (SET_CARD_Y+2*(SET_CARD_H+8)+16)
#define SET_WP_Y (SET_ACCENT_Y+52)
static int settings_card_w(int cw){
    return (cw-SET_MAIN_X-24)/4;
}
static void settings_card_rect(int i,int cw,int*x,int*y){
    int w=settings_card_w(cw);
    *x=SET_MAIN_X+(i%4)*(w+8);
    *y=SET_CARD_Y+(i/4)*(SET_CARD_H+8);
}
static void GUI_COLD draw_theme_card(int i,int x,int y,int w,int h){
    const struct theme*t=&themes[i];
    int selected=(i==theme_idx);
    int ph=h-32;                        /* preview height */
    /* miniature premium desktop: gradient, nav pill, glass
     * window, dock dots - in the theme's own colours */
    for(int j=0;j<ph;j++){
        int inset=rounded_inset(j,ph,12);
        fill_rect(x+inset,y+j,w-2*inset,1,
                  blend_color(t->bg_bot,t->bg_top,j*255/ph));
    }
    fill_rounded(x+8,y+6,w-16,10,4,t->panel);
    border_rounded(x+8,y+6,w-16,10,4,t->edge);
    draw_circle(x+15,y+11,2,t->accent,1);
    fill_rounded(x+14,y+22,w-28,ph-44,6,t->panel);
    border_rounded(x+14,y+22,w-28,ph-44,6,t->edge);
    fill_rect(x+22,y+30,w*2/5,4,t->text);
    fill_rect(x+22,y+39,w/3,3,t->dim);
    fill_rounded(x+22,y+ph-34,30,7,3,t->accent);
    fill_rounded(x+w/2-26,y+ph-16,52,10,4,t->panel);
    border_rounded(x+w/2-26,y+ph-16,52,10,4,t->edge);
    for(int d=0;d<4;d++)
        draw_circle(x+w/2-18+d*12,y+ph-11,3,
                    d==1?t->glow:t->accent,1);
    border_rounded(x,y,w,ph,12,selected?accent_color:COL_EDGE);
    if(selected){
        border_rounded(x+1,y+1,w-2,ph-2,10,accent_color);
        draw_circle(x+w-14,y+14,9,accent_color,1);
        draw_icon(ICON_CHECK,x+w-20,y+8,12,accent_on());
    }
    draw_ui_text(x+2,y+ph+8,F_BOLD,t->label,COL_TEXT);
    const char*kind=t->light?"Light":"Dark";
    draw_ui_text(x+w-ui_text_width(F_CAP,kind)-2,y+ph+10,F_CAP,kind,COL_DIM);
}
static void settings_heading(int cx,int cy,const char*title,
                             const char*desc){
    draw_ui_text(cx,cy,F_TITLE,title,COL_TEXT);
    draw_ui_text(cx,cy+28,F_CAP,desc,COL_DIM);
}
static void setting_row(int x,int y,int w,const char*label,
                        const char*desc,int on){
    card_panel(x,y-8,w,56);
    draw_ui_text(x+16,y,F_BODY,label,COL_TEXT);
    draw_ui_text_clip(x+16,y+20,F_CAP,desc,COL_DIM,w-90);
    draw_switch(x+w-60,y+4,on);
}
static const char*set_pages[4]={"Appearance","Desktop","System","Permissions"};
static const char*set_pages_ne[4]={"उपस्थिति","डेस्कटप","प्रणाली","अनुमतिहरू"};
static const int set_page_icons[4]={ICON_PALETTE,ICON_MONITOR_UI,
                                    ICON_CPU,ICON_SHIELD};
static void GUI_COLD draw_settings(struct window*w,int cx,int cy,int cw,int ch){
    char buf[160];
    int main_x=cx+SET_MAIN_X,main_w=cw-SET_MAIN_X;
    /* sidebar */
    card_panel(cx,cy,SET_SIDE_W,ch);
    for(int i=0;i<4;i++){
        int iy=cy+12+i*48;
        int sel=(w->settings_page==i);
        int hover=point_in(mouse_x,mouse_y,cx+8,iy,SET_SIDE_W-16,40);
        if(sel) glass_panel(cx+8,iy,SET_SIDE_W-16,40,10,surf_selected());
        else if(hover) fill_rounded(cx+8,iy,SET_SIDE_W-16,40,10,surf_hover());
        draw_icon(set_page_icons[i],cx+20,iy+10,20,
                  sel?COL_TEXT:COL_DIM);
        draw_ui_text(cx+50,iy+12,F_BODY,
                     lang_ne?set_pages_ne[i]:set_pages[i],
                     sel?COL_TEXT:COL_DIM);
    }
    draw_ui_text(cx+20,cy+ch-44,F_BOLD,"Noema 1.9",COL_DIM);
    draw_ui_text(cx+20,cy+ch-26,F_CAP,"Intention-native",COL_DIM);
    if(w->settings_page==0){
        settings_heading(main_x,cy,"Appearance",
                         "Themes apply instantly");
        for(int i=0;i<THEME_COUNT;i++){
            int x,y;
            settings_card_rect(i,cw,&x,&y);
            draw_theme_card(i,cx+x,cy+y,settings_card_w(cw),SET_CARD_H);
        }
        int y=cy+SET_ACCENT_Y;
        draw_ui_text(main_x,y+8,F_BOLD,"Accent",COL_TEXT);
        for(int i=0;i<4;i++){
            int ccx=main_x+104+i*44;
            draw_circle(ccx,y+14,12,accent_choices[i],1);
            if(i==accent_idx){
                draw_circle_thick(ccx,y+14,15,accent_color,2);
                draw_icon(ICON_CHECK,ccx-6,y+8,12,accent_on());
            } else
                draw_circle_thick(ccx,y+14,12,COL_EDGE,1);
            draw_ui_text(ccx-ui_text_width(F_CAP,accent_names[i])/2,
                         y+32,F_CAP,accent_names[i],
                         i==accent_idx?COL_TEXT:COL_DIM);
        }
        if(accent_idx<4)
            draw_button(main_x+292,y,148,32,"Use theme accent",0);
        else
            draw_ui_text(main_x+292,y+8,F_CAP,"Using theme accent",COL_DIM);
        y=cy+SET_WP_Y;
        draw_ui_text(main_x,y+16,F_BOLD,"Wallpaper",COL_TEXT);
        static const char*wp[2]={"Plain","Grid"};
        for(int i=0;i<2;i++){
            int tx=main_x+104+i*116;
            for(int j=0;j<52;j++){
                int inset=rounded_inset(j,52,10);
                fill_rect(tx+inset,y+j,104-2*inset,1,
                          blend_color(COL_BG_BOT,COL_BG_TOP,j*255/52));
            }
            draw_circle(tx+86,y+12,9,blend_color(accent_color,
                        COL_BG_TOP,44),1);
            if(i==1){
                for(int gx=tx+13;gx<tx+104;gx+=13)
                    fill_rect(gx,y+4,1,44,blend_color(COL_EDGE,COL_BG_BOT,110));
                for(int gy=y+13;gy<y+52;gy+=13)
                    fill_rect(tx+4,gy,96,1,blend_color(COL_EDGE,COL_BG_BOT,110));
            }
            int wp_on=i==1?wallpaper_style==1:wallpaper_style!=1;
            border_rounded(tx,y,104,52,10,wp_on?accent_color:COL_EDGE);
            if(wp_on)
                border_rounded(tx+1,y+1,102,50,8,accent_color);
            draw_ui_text(tx+2,y+56,F_CAP,wp[i],
                         wp_on?COL_TEXT:COL_DIM);
        }
        return;
    }
    if(w->settings_page==1){
        settings_heading(main_x,cy,"Desktop","Shell behaviour and input");
        int y=cy+72;
        setting_row(main_x,y,main_w,"Desktop icons",
                    "Show desktop icons",
                    icons_visible);
        y+=64;
        setting_row(main_x,y,main_w,"Clock seconds",
                    "Show seconds in the top bar clock",seconds_visible);
        y+=72;
        draw_ui_text(main_x,y,F_BODY,"Mouse speed",COL_TEXT);
        draw_ui_text(main_x,y+20,F_CAP,"Pointer acceleration step",COL_DIM);
        int sx=main_x+main_w-176;
        fill_rounded(sx,y+2,176,32,6,COL_PANEL2);
        border_rounded(sx,y+2,176,32,6,COL_EDGE);
        for(int i=0;i<4;i++){
            int bx=sx+4+i*43;
            if(mouse_speed==i+1){
                fill_rounded(bx,y+6,40,24,6,surf_selected());
                border_rounded(bx,y+6,40,24,6,accent_color);
            }
            snprintf(buf,sizeof buf,"%d",i+1);
            draw_ui_text(bx+(40-ui_text_width(F_BODY,buf))/2,y+10,
                         F_BODY,buf,mouse_speed==i+1?COL_TEXT:COL_DIM);
        }
        y+=64;
        setting_row(main_x,y,main_w,"Language - भाषा (Nepali)",
                    "Nepali UI labels",
                    lang_ne);
        y+=64;
        setting_row(main_x,y,main_w,"Romanized Nepali input",
                    "Type namaste, get नमस्ते in AI, Editor, Terminal",
                    ime_on);
        return;
    }
    if(w->settings_page==2){
        settings_heading(main_x,cy,"System","Display, network and about");
        int y=cy+72;
        struct { const char*label; char value[96]; } rows[7];
        rows[0].label="Display";
        snprintf(rows[0].value,sizeof rows[0].value,
                 "%u x %u, double-buffered",scr_w,scr_h);
        rows[1].label="Input";
        snprintf(rows[1].value,sizeof rows[1].value,
                 "PS/2 mouse %s, keyboard IRQ1, USB HID, virtio-tablet",
                 mouse_present()?"present":"not detected");
        rows[2].label="Network";
        struct net_status nst;
        if(net_status_cached(&nst)==0)
            snprintf(rows[2].value,sizeof rows[2].value,
                     "%s %u.%u.%u.%u via %u.%u.%u.%u, DHCP %s",
                     virtio_present()?"virtio-net":"e1000",
                     nst.ip>>24,(nst.ip>>16)&255,(nst.ip>>8)&255,nst.ip&255,
                     nst.gateway>>24,(nst.gateway>>16)&255,
                     (nst.gateway>>8)&255,nst.gateway&255,
                     nst.dhcp_state==2?"bound":"pending");
        else
            snprintf(rows[2].value,sizeof rows[2].value,
                     "Network service not answering");
        rows[3].label="Storage";
        snprintf(rows[3].value,sizeof rows[3].value,
                 "%d objects in the capability-gated object store",
                 obj_count());
        rows[4].label="Memory";
        {
            u32 tk,uk;
            pmm_stats(&tk,&uk);
            snprintf(rows[4].value,sizeof rows[4].value,
                     "%u of %u MiB physical in use",uk/1024,tk/1024);
        }
        rows[5].label="Uptime";
        snprintf(rows[5].value,sizeof rows[5].value,"%u:%02u:%02u",
                 ticks/360000,(ticks/6000)%60,(ticks/100)%60);
        rows[6].label="About";
        snprintf(rows[6].value,sizeof rows[6].value,
                 "Noema 1.9 - theme %s, AI cell %d, %u audit entries",
                 TH->label,ai_service_pid(),audit_count());
        card_panel(main_x,y-12,main_w,7*34+16);
        for(int i=0;i<7;i++){
            draw_ui_text(main_x+16,y,F_CAP,rows[i].label,COL_DIM);
            draw_ui_text_clip(main_x+120,y-2,F_BODY,rows[i].value,
                              COL_TEXT,main_w-136);
            y+=34;
            if(i<6) fill_rect(main_x+16,y-11,main_w-32,1,COL_EDGE);
        }
        y+=12;
        draw_button(main_x,y+8,140,32,"Ping gateway",0);
        return;
    }
    /* Permissions */
    settings_heading(main_x,cy,"Permissions",
                     "Sandboxed app rights, audited");
    struct { const char*name; const char*desc; u32 right; } perms[4]={
        {"Graphical windows","Capability-gated windows",RIGHT_GUI},
        {"AI requests","Ask the local model",RIGHT_AI},
        {"Input events","Keyboard and mouse input",RIGHT_INPUT},
        {"Inter-process messages","IPC messages",RIGHT_IPC},
    };
    int y=cy+72;
    for(int i=0;i<4;i++){
        int on=(cap_rights_of(PR_APP)&perms[i].right)!=0;
        setting_row(main_x,y,main_w,perms[i].name,perms[i].desc,on);
        y+=64;
    }
    draw_ui_wrap(main_x,y+8,main_w,F_CAP,
                 "AI never changes these silently; grants "
                 "wait for confirmation.",
                 COL_DIM,3);
}
static void GUI_COLD settings_click(struct window*w,int lx,int ly,int cw,int ch){
    (void)ch;
    if(point_in(lx,ly,0,0,SET_SIDE_W,ch)){
        for(int i=0;i<4;i++)
            if(point_in(lx,ly,8,12+i*48,SET_SIDE_W-16,40)){
                w->settings_page=i; dirty=1; return;
            }
        return;
    }
    int main_w=cw-SET_MAIN_X;
    if(w->settings_page==0){
        for(int i=0;i<THEME_COUNT;i++){
            int x,y;
            settings_card_rect(i,cw,&x,&y);
            if(point_in(lx,ly,x,y,settings_card_w(cw),SET_CARD_H)){
                apply_theme(i);
                settings_save();
                dirty=1; return;
            }
        }
        int y=SET_ACCENT_Y;
        for(int i=0;i<4;i++){
            int ccx=SET_MAIN_X+104+i*44;
            if(point_in(lx,ly,ccx-16,y,32,32)){
                accent_idx=i; accent_color=accent_choices[i];
                settings_save(); dirty=1; return;
            }
        }
        if(accent_idx<4&&point_in(lx,ly,SET_MAIN_X+292,y,148,32)){
            accent_idx=4; accent_color=TH->accent;
            settings_save(); dirty=1; return;
        }
        y=SET_WP_Y;
        for(int i=0;i<2;i++)
            if(point_in(lx,ly,SET_MAIN_X+104+i*116,y,104,52)){
                wallpaper_style=i; settings_save(); dirty=1; return;
            }
        return;
    }
    if(w->settings_page==1){
        int y=72;
        if(point_in(lx,ly,SET_MAIN_X+main_w-64,y-8,56,56)){
            icons_visible=!icons_visible; settings_save(); dirty=1; return;
        }
        y+=64;
        if(point_in(lx,ly,SET_MAIN_X+main_w-64,y-8,56,56)){
            seconds_visible=!seconds_visible; settings_save(); dirty=1;
            return;
        }
        y+=72;
        int sx=SET_MAIN_X+main_w-176;
        for(int i=0;i<4;i++)
            if(point_in(lx,ly,sx+4+i*43,y+2,40,32)){
                mouse_speed=i+1; settings_save(); dirty=1; return;
            }
        y+=64;
        if(point_in(lx,ly,SET_MAIN_X+main_w-64,y-8,56,56)){
            lang_ne=!lang_ne; settings_save(); dirty=1; return;
        }
        y+=64;
        if(point_in(lx,ly,SET_MAIN_X+main_w-64,y-8,56,56)){
            ime_on=!ime_on;
            if(!ime_on){ ime_compose_len=0; ime_compose[0]=0; }
            settings_save(); dirty=1; return;
        }
        return;
    }
    if(w->settings_page==2){
        int y=72+7*34+8;
        if(point_in(lx,ly,SET_MAIN_X,y,140,32)){
            gui_notify(net_ping_as(PR_USER)==0?
                       "Gateway ping succeeded":"Gateway ping failed");
            dirty=1;
        }
        return;
    }
    struct { const char*name; u32 right; } perms[4]={
        {"GUI",RIGHT_GUI},{"AI",RIGHT_AI},
        {"INPUT",RIGHT_INPUT},{"IPC",RIGHT_IPC},
    };
    int y=72;
    for(int i=0;i<4;i++){
        if(point_in(lx,ly,SET_MAIN_X+main_w-64,y-8,56,56)){
            int on=(cap_rights_of(PR_APP)&perms[i].right)!=0;
            if(on) cap_revoke(PR_APP,perms[i].right);
            else cap_grant(PR_APP,perms[i].right,0);
            char msg[72];
            snprintf(msg,sizeof msg,"App %s permission %s",
                     perms[i].name,on?"revoked":"granted");
            gui_notify(msg);
            audit_log(PR_USER,"desktop permission toggle",1);
            dirty=1; return;
        }
        y+=64;
    }
}

static void fmt_ip(char*buf,int cap,u32 ip){
    snprintf(buf,cap,"%u.%u.%u.%u",ip>>24,(ip>>16)&255,(ip>>8)&255,ip&255);
}
/* ---------------- Browser v1.5 "Real Web" (kernel/browser.c) ----- */
static int br_address_focus=1;
static void browser_sync_input(struct window*w){
    const char*url=browser_current_url();
    if(url[0]&&strcmp(w->input,url)!=0){
        strncpy(w->input,url,sizeof w->input-1);
        w->input[sizeof w->input-1]=0;
        w->input_len=strlen(w->input);
    }
}
#define BR_TAB_H 28
#define BR_TOOL_Y 32
#define BR_PAGE_Y 88
static int br_sidebar_w(int cw){
    return (browser_sidebar_open()&&cw>640)?264:0;
}
static int br_pending_bar(void){
    char host[128],fp[65];
    return browser_agent_pending()||browser_download_pending()||
           browser_trust_pending(host,sizeof host,fp,sizeof fp);
}
static void GUI_COLD draw_browser(struct window*w,int cx,int cy,int cw,int ch){
    browser_init();
    browser_pump();
    browser_sync_input(w);
    int sidebar_w=br_sidebar_w(cw);
    int page_w=cw-sidebar_w-(sidebar_w?12:0);
    browser_set_viewport(page_w-16);
    /* tab strip */
    int tx=cx;
    for(int i=0;i<BR_MAX_TABS;i++){
        const char*title=browser_tab_title(i);
        if(!title[0]&&browser_tab_count()<=i) continue;
        if(!browser_tab_url(i)[0]&&i>=browser_tab_count()&&
           i!=browser_tab_active()) continue;
        int tw=148;
        if(tx+tw>cx+cw-76) break;
        int active=i==browser_tab_active();
        if(active) glass_panel(tx,cy,tw,BR_TAB_H,10,surf_selected());
        else fill_rounded(tx,cy,tw,BR_TAB_H,10,COL_SUNKEN);
        if(active) border_rounded(tx,cy,tw,BR_TAB_H,10,accent_color);
        char label[64];
        snprintf(label,sizeof label,"%s%s",browser_tab_private(i)?
                 "Private: ":"",title[0]?title:"New tab");
        draw_ui_text_clip(tx+10,cy+7,F_CAP,label,
                          active?COL_TEXT:COL_DIM,tw-20);
        tx+=tw+6;
    }
    draw_button(cx+cw-70,cy,32,BR_TAB_H,"+",0);
    draw_button(cx+cw-34,cy,34,BR_TAB_H,"Priv",0);
    /* toolbar: back / reload / intention bar / Go / AI */
    int ty=cy+BR_TOOL_Y;
    draw_button_style(cx,ty,36,32,"",0);
    draw_icon(ICON_ARROW_LEFT,cx+10,ty+8,16,COL_TEXT);
    draw_button_style(cx+40,ty,36,32,"",0);
    draw_icon(ICON_ROTATE_CW,cx+50,ty+8,16,COL_TEXT);
    input_box_icon(cx+84,ty,cw-84-132,w->input,
                   "URL, search, question or task",br_address_focus,
                   !strncmp(w->input,"https://",8)?ICON_LOCK:ICON_AI);
    draw_button(cx+cw-124,ty,56,32,"Go",1);
    draw_button_icon(cx+cw-64,ty,64,32,"AI",
                     browser_sidebar_open()?1:0,ICON_AI);
    if(browser_loading()){
        int seg=140;
        int sx=cx+((ticks*6)%(cw+seg))-seg;
        clip_set(cx,ty+34,cw,3);
        fill_rounded(sx,ty+34,seg,3,1,accent_color);
        clip_reset();
    }
    draw_ui_text_clip(cx,cy+70,F_CAP,browser_status(),COL_DIM,cw);
    /* page viewport */
    int page_y=cy+BR_PAGE_Y;
    int pending=br_pending_bar();
    int page_h=ch-BR_PAGE_Y-(pending?44:0);
    soft_shadow(cx,page_y,page_w,page_h,12,0);
    fill_rounded(cx,page_y,page_w,page_h,12,0xFFFFFF);
    border_rounded(cx,page_y,page_w,page_h,12,COL_EDGE);
    int count=0,total_h=0;
    const struct br_ditem*items=browser_items(&count,&total_h);
    int scroll=browser_scroll();
    clip_set(cx+2,page_y+2,page_w-4,page_h-4);
    for(int i=0;i<count;i++){
        const struct br_ditem*d=&items[i];
        int x=cx+8+d->x,y=page_y+8+d->y-scroll;
        if(y+d->h<page_y||y>page_y+page_h) continue;
        if(d->kind==BR_DI_RECT){
            fill_rounded(x,y,d->w,d->h,6,d->bg);
            if(d->checked) border_rounded(x,y,d->w,d->h,6,d->color);
        } else if(d->kind==BR_DI_TEXT){
            const struct ui_font*f=d->heading==0?F_CAP:
                d->heading>=2?F_TITLE:(d->bold?F_BOLD:F_BODY);
            draw_ui_text_clip(x,y,f,d->text,d->color,page_w-16-d->x);
        } else if(d->kind==BR_DI_IMAGE){
            int iw=0,ih=0;
            const u8*pixels=browser_image_pixels(d->img,&iw,&ih);
            if(pixels&&iw>0&&ih>0){
                for(int yy=0;yy<d->h;yy++){
                    int sy=yy*ih/d->h;
                    for(int xx=0;xx<d->w;xx++){
                        int sx=xx*iw/d->w;
                        const u8*p=pixels+(sy*iw+sx)*3;
                        px(x+xx,y+yy,((u32)p[0]<<16)|((u32)p[1]<<8)|p[2]);
                    }
                }
            }
        } else if(d->kind==BR_DI_FIELD){
            if(d->w<=24&&d->h<=24){
                fill_rounded(x,y,18,18,4,0xFFFFFF);
                border_rounded(x,y,18,18,4,0x94A3B8);
                if(d->checked)
                    fill_rounded(x+4,y+4,10,10,2,accent_color);
            } else {
                int focused=d->node==browser_focused_field()&&
                            !br_address_focus;
                fill_rounded(x,y,d->w,d->h,6,0xFFFFFF);
                border_rounded(x,y,d->w,d->h,6,
                               focused?accent_color:0xCBD5E1);
                draw_ui_text_clip(x+10,y+(d->h-13)/2,F_BODY,d->text,
                                  d->color==0x94A3B8?0x94A3B8:0x17202E,
                                  d->w-20);
            }
        } else if(d->kind==BR_DI_BUTTON){
            fill_rounded(x,y,d->w,d->h,6,d->bg);
            int tw=ui_text_width(F_BOLD,d->text);
            draw_ui_text_clip(x+(d->w-tw)/2,y+(d->h-13)/2,F_BOLD,
                              d->text,d->color,d->w-12);
        }
    }
    clip_reset();
    if(count==0){
        draw_icon(ICON_BROWSER,cx+24,page_y+24,28,COL_DIM);
        draw_ui_wrap(cx+68,page_y+24,page_w-96,F_BODY,
                     "CSS, images, forms, tabs, JS, AI. "
                     "Type URL, "
                     "search, question or task.",0x475569,4);
    }
    draw_scrollbar(cx+page_w-10,page_y+8,page_h-16,total_h,page_h,
                   scroll);
    /* AI sidebar */
    if(sidebar_w){
        int sx=cx+page_w+12;
        card_panel(sx,page_y,sidebar_w,page_h);
        draw_icon(ICON_AI,sx+12,page_y+10,16,accent_color);
        draw_ui_text(sx+34,page_y+10,F_BOLD,"AI sidebar",COL_TEXT);
        draw_ui_text(sx+34,page_y+28,F_CAP,"local model - cited",
                     COL_DIM);
        const char*btns[4]={"Summary","Extract","Key points","Compare"};
        for(int i=0;i<4;i++)
            draw_button(sx+10+(i%2)*124,page_y+48+(i/2)*34,118,28,btns[i],0);
        clip_set(sx+12,page_y+124,sidebar_w-24,page_h-136);
        draw_ui_wrap(sx+12,page_y+124,sidebar_w-24,F_CAP,
                     browser_sidebar_text(),COL_TEXT,60);
        clip_reset();
    }
    /* approval bar: agent / download / certificate trust */
    if(pending){
        int by=cy+ch-38;
        char host[128],fp[65];
        const char*label;
        if(browser_agent_pending()) label=browser_agent_status();
        else if(browser_download_pending())
            label="Download ready - approve to store (hash shown "
                  "in status)";
        else {
            browser_trust_pending(host,sizeof host,fp,sizeof fp);
            label="Untrusted certificate - trust explicitly to pin it";
        }
        soft_shadow(cx,by,cw,36,12,1);
        glass_panel(cx,by,cw,36,12,COL_PANEL2);
        border_rounded(cx,by,cw,36,12,COL_AMBER);
        draw_icon(ICON_SHIELD,cx+10,by+10,16,COL_AMBER);
        draw_ui_text_clip(cx+34,by+11,F_CAP,label,COL_TEXT,cw-220);
        draw_button(cx+cw-176,by+3,84,30,"Approve",1);
        draw_button(cx+cw-86,by+3,80,30,"Deny",2);
    }
}
static void GUI_COLD browser_click(struct window*w,int lx,int ly,int cw,int ch){
    int sidebar_w=br_sidebar_w(cw);
    int page_w=cw-sidebar_w-(sidebar_w?12:0);
    /* tab strip */
    if(ly<BR_TAB_H){
        if(point_in(lx,ly,cw-70,0,32,BR_TAB_H)){
            browser_tab_new(0); br_address_focus=1;
            w->input[0]=0; w->input_len=0; dirty=1; return;
        }
        if(point_in(lx,ly,cw-34,0,34,BR_TAB_H)){
            browser_tab_new(1); br_address_focus=1;
            w->input[0]=0; w->input_len=0; dirty=1; return;
        }
        int tx=0;
        for(int i=0;i<BR_MAX_TABS;i++){
            if(!browser_tab_title(i)[0]&&i>=browser_tab_count()&&
               i!=browser_tab_active()) continue;
            if(point_in(lx,ly,tx,0,148,BR_TAB_H)){
                browser_tab_switch(i);
                browser_sync_input(w);
                dirty=1; return;
            }
            tx+=154;
            if(tx>cw-76) break;
        }
        return;
    }
    /* toolbar */
    if(ly>=BR_TOOL_Y&&ly<BR_TOOL_Y+32){
        if(point_in(lx,ly,0,BR_TOOL_Y,36,32)){
            browser_back(); browser_sync_input(w);
        } else if(point_in(lx,ly,40,BR_TOOL_Y,36,32)){
            browser_reload(); browser_sync_input(w);
        } else if(point_in(lx,ly,cw-124,BR_TOOL_Y,56,32)){
            if(w->input[0]) browser_navigate(w->input);
            browser_sync_input(w);
        } else if(point_in(lx,ly,cw-64,BR_TOOL_Y,64,32)){
            browser_sidebar_toggle();
        } else {
            br_address_focus=1;
        }
        dirty=1;
        return;
    }
    /* approval bar */
    if(br_pending_bar()&&ly>=ch-38){
        char host[128],fp[65];
        int trust=browser_trust_pending(host,sizeof host,fp,sizeof fp);
        if(point_in(lx,ly,cw-176,ch-38,84,36)){
            if(browser_agent_pending()) browser_agent_approve();
            else if(browser_download_pending()){
                char cmd[]="download approve";
                browser_command(cmd);
            } else if(trust) browser_trust_accept();
            browser_sync_input(w);
        } else if(point_in(lx,ly,cw-86,ch-38,80,36)){
            if(browser_agent_pending()) browser_agent_deny();
            else if(browser_download_pending()){
                char cmd[]="download deny";
                browser_command(cmd);
            }
        }
        dirty=1;
        return;
    }
    /* sidebar buttons */
    if(sidebar_w&&lx>page_w){
        int sx=page_w+12;
        int by=BR_PAGE_Y+48;
        if(ly>=by&&ly<by+62){
            int idx=((ly-by)/34)*2+((lx-sx-10)/124);
            if(idx<0||idx>3) idx=-1;
            if(idx==0) browser_ai_summarize();
            else if(idx==1) browser_ai_extract();
            else if(idx==2) browser_ai_keypoints();
            else if(idx==3){
                char cmd[]="ai compare";
                browser_command(cmd);
            }
        }
        dirty=1;
        return;
    }
    /* page */
    if(ly>=BR_PAGE_Y&&lx<page_w){
        br_address_focus=0;
        browser_click_page(lx-8,ly-BR_PAGE_Y-8+browser_scroll());
        if(browser_focused_field()<0) br_address_focus=1;
        browser_sync_input(w);
        dirty=1;
    }
}
static void GUI_COLD browser_key(struct window*w,int ch,int code){
    if(code==0x101){ browser_scroll_by(-3); dirty=1; return; }
    if(code==0x102){ browser_scroll_by(3); dirty=1; return; }
    if(code==0x107){ browser_scroll_by(-18); dirty=1; return; }
    if(code==0x108){ browser_scroll_by(18); dirty=1; return; }
    if(!br_address_focus&&browser_focused_field()>=0){
        browser_field_type(ch,code);
        browser_sync_input(w);
        dirty=1;
        return;
    }
    if(ch=='\n'){
        if(w->input[0]){
            /* intention bar: question/task routing */
            if(strcasestr(w->input,"summarize")||
               strcasestr(w->input,"summary")){
                browser_ai_summarize();
            } else if(!strchr(w->input,'.')&&strchr(w->input,' ')&&
                      (strcasestr(w->input,"cheap")||
                       strcasestr(w->input,"buy")||
                       strcasestr(w->input,"extract")||
                       strcasestr(w->input,"compare"))){
                char cmd[160];
                snprintf(cmd,sizeof cmd,"agent %.140s",w->input);
                browser_command(cmd);
            } else {
                browser_navigate(w->input);
            }
            browser_sync_input(w);
        }
        dirty=1;
    } else {
        text_input_key(w->input,&w->input_len,sizeof w->input,ch,code,-1);
    }
}

#define NET_BTN_Y 332
static void GUI_COLD draw_network(struct window*w,int cx,int cy,int cw,int ch){
    (void)ch;
    struct net_link_info info;
    virtio_link_info(&info);
    struct net_status st;
    int have=net_status_cached(&st)==0;
    char buf[160],ipb[24];
    draw_ui_text(cx,cy,F_TITLE,"Connection",COL_TEXT);
    int up=have&&st.dhcp_state>=2;
    draw_circle(cx+cw-118,cy+12,5,up?COL_GREEN:COL_AMBER,1);
    draw_ui_text(cx+cw-106,cy+5,F_BODY,up?"Connected":"Connecting",COL_DIM);
    int y=cy+44;
    card_panel(cx,y,cw,64);
    draw_app_icon(APP_NETWORK,cx+16,y+12,40);
    draw_ui_text(cx+72,y+12,F_BOLD,
                 info.virtio?"virtio-net":
                 info.present?"e1000 (fallback)":"No network device",
                 COL_TEXT);
    snprintf(buf,sizeof buf,"MAC %02x:%02x:%02x:%02x:%02x:%02x  -  link %s"
             "  -  queue %u  -  IRQ %u (%u)",
             info.mac[0],info.mac[1],info.mac[2],info.mac[3],info.mac[4],
             info.mac[5],info.link_up?"up":"down",info.queue_size,
             info.irq,info.irq_count);
    draw_ui_text_clip(cx+72,y+34,F_CAP,buf,COL_DIM,cw-88);
    y+=84;
    if(have){
        struct { const char*label; char value[96]; } rows[7];
        rows[0].label="IPv4 address";
        fmt_ip(ipb,sizeof ipb,st.ip);
        snprintf(rows[0].value,sizeof rows[0].value,"%s",ipb);
        rows[1].label="Subnet mask";
        fmt_ip(ipb,sizeof ipb,st.mask);
        snprintf(rows[1].value,sizeof rows[1].value,"%s",ipb);
        rows[2].label="Gateway";
        fmt_ip(ipb,sizeof ipb,st.gateway);
        snprintf(rows[2].value,sizeof rows[2].value,"%s",ipb);
        rows[3].label="DNS server";
        fmt_ip(ipb,sizeof ipb,st.dns);
        snprintf(rows[3].value,sizeof rows[3].value,"%s",ipb);
        rows[4].label="DHCP";
        snprintf(rows[4].value,sizeof rows[4].value,"%s",
                 st.dhcp_state==2?"Bound, lease active":
                 st.dhcp_state==3?"Static fallback":
                 st.dhcp_state==1?"Discovering":"Initialising");
        rows[5].label="Service";
        snprintf(rows[5].value,sizeof rows[5].value,
                 "Cell %d, full stack in ring 3",net_service_pid());
        rows[6].label="Traffic";
        snprintf(rows[6].value,sizeof rows[6].value,
                 "TX %u frames  -  RX %u  -  %u dropped  -  %u sockets",
                 st.tx_frames,st.rx_frames,st.dropped,st.sockets_open);
        card_panel(cx,y-10,cw,7*26+14);
        for(int i=0;i<7;i++){
            draw_ui_text(cx+16,y,F_CAP,rows[i].label,COL_DIM);
            draw_ui_text_clip(cx+160,y-2,F_BODY,rows[i].value,
                              COL_TEXT,cw-176);
            y+=26;
            if(i<6) fill_rect(cx+16,y-8,cw-32,1,COL_EDGE);
        }
    } else {
        draw_ui_text(cx,y,F_BODY,"Network service is not answering yet.",
                     COL_AMBER);
    }
    int by=cy+NET_BTN_Y;
    draw_button(cx,by,132,32,"Renew DHCP",0);
    draw_button(cx+140,by,132,32,"Ping gateway",0);
    draw_button(cx+280,by,110,32,"DNS test",0);
    draw_button_icon(cx+398,by,150,32,"Diagnostics",0,ICON_MONITOR);
    if(w->input[0])
        draw_ui_text_clip(cx,by+42,F_CAP,w->input,COL_DIM,cw);
    else
        draw_ui_text_clip(cx,by+42,F_CAP,
                          "Apps need the NET capability: grant app network 60",
                          COL_DIM,cw);
}
static void GUI_COLD network_click(struct window*w,int lx,int ly,int cw,int ch){
    (void)cw;(void)ch;
    int y=NET_BTN_Y;
    if(point_in(lx,ly,0,y,132,32)){
        char cmd[]="dhcp";
        net_command(cmd);
        snprintf(w->input,sizeof w->input,"DHCP renewal requested");
    } else if(point_in(lx,ly,398,y,150,32)){
        char cmd[]="diag";
        net_command(cmd);
        snprintf(w->input,sizeof w->input,
                 "Diagnostics written to the Terminal");
    } else if(point_in(lx,ly,140,y,132,32)){
        int ok=net_ping_as(PR_USER)==0;
        snprintf(w->input,sizeof w->input,"Gateway ping %s",
                 ok?"succeeded - network path works":"failed");
    } else if(point_in(lx,ly,280,y,110,32)){
        u32 ip=0;
        if(net_dns_resolve("example.com",0,0,&ip)==0)
            snprintf(w->input,sizeof w->input,"example.com resolves to "
                     "%u.%u.%u.%u",ip>>24,(ip>>16)&255,(ip>>8)&255,ip&255);
        else
            snprintf(w->input,sizeof w->input,
                     "DNS test failed - resolver unreachable");
    }
    dirty=1;
}

static void GUI_COLD draw_editor(struct window*w,int cx,int cy,int cw,int ch){
    input_box(cx,cy,cw-356,w->editor_name,"Object name",
              w->field_focus==1);
    draw_button_icon(cx+cw-344,cy,80,32,"New",0,ICON_FILE);
    draw_button(cx+cw-256,cy,80,32,"Load",0);
    draw_button_icon(cx+cw-168,cy,80,32,"Save",1,ICON_SAVE);
    draw_button(cx+cw-80,cy,80,32,"Clear",0);
    int ey=cy+48,eh=ch-48-28;
    inset_panel(cx,ey,cw,eh,12);
    if(w->field_focus==0) border_rounded(cx,ey,cw,eh,12,accent_color);
    int pad=14,gutter=44;
    int cols=(cw-gutter-pad-12)/8,rows=(eh-2*pad)/16;
    int line=0,col=0,cur_line=0,cur_col=0;
    for(int i=0;i<w->editor_cursor&&i<w->editor_len;){
        if(w->editor[i]=='\n'){ cur_line++; cur_col=0; i++; continue; }
        int bytes,cells=mono_cluster(w->editor+i,0,0,0,0,&bytes);
        if(cur_col>0&&cur_col+cells>cols){ cur_line++; cur_col=0; }
        cur_col+=cells; i+=bytes;
        if(cur_col>=cols){ cur_line++; cur_col=0; }
    }
    int start_line=cur_line-rows+1;
    if(start_line<0) start_line=0;
    /* current-line highlight + gutter */
    if(cur_line>=start_line&&cur_line<start_line+rows)
        fill_rect_alpha(cx+gutter+2,ey+pad+(cur_line-start_line)*16-2,
                        cw-gutter-14,18,COL_PANEL2,130);
    fill_rect(cx+gutter,ey+8,1,eh-16,COL_EDGE);
    int total_lines=1;
    { int l=0,c=0;
      for(int i=0;i<w->editor_len;){
          if(w->editor[i]=='\n'){ l++; c=0; i++; continue; }
          int bytes,cells=mono_cluster(w->editor+i,0,0,0,0,&bytes);
          if(c>0&&c+cells>cols){ l++; c=0; }
          c+=cells; i+=bytes;
          if(c>=cols){ l++; c=0; }
      }
      total_lines=l+1; }
    for(int r=0;r<rows&&start_line+r<total_lines;r++){
        char nb[12];
        snprintf(nb,sizeof nb,"%d",start_line+r+1);
        draw_ui_text(cx+gutter-8-ui_text_width(F_CAP,nb),
                     ey+pad+r*16+1,F_CAP,nb,
                     start_line+r==cur_line?COL_TEXT:COL_DIM);
    }
    clip_set(cx+gutter+pad,ey+pad,cols*8,rows*16);
    ensure_assets();
    line=0; col=0;
    for(int i=0;i<w->editor_len;){
        if(w->editor[i]=='\n'){ line++; col=0; i++; continue; }
        int bytes,cells=mono_cluster(w->editor+i,0,0,0,0,&bytes);
        if(col>0&&col+cells>cols){ line++; col=0; }
        if(line>=start_line&&line<start_line+rows)
            mono_cluster(w->editor+i,cx+gutter+pad+col*8,
                         ey+pad+(line-start_line)*16,COL_TEXT,1,&bytes);
        col+=cells; i+=bytes;
        if(col>=cols){ line++; col=0; }
    }
    int prev_cells=0;
    if(w->field_focus==0&&cur_line>=start_line&&
       cur_line<start_line+rows){
        char prev[160];
        if(ime_preview(w->id*4+1,prev,sizeof prev)>0){
            int pen=cx+gutter+pad+cur_col*8;
            const char*q=prev;
            while(*q){
                int bytes,cells=mono_cluster(q,pen,
                    ey+pad+(cur_line-start_line)*16,accent_color,1,
                    &bytes);
                pen+=cells*8; prev_cells+=cells; q+=bytes;
            }
            fill_rect(cx+gutter+pad+cur_col*8,
                      ey+pad+(cur_line-start_line)*16+15,
                      prev_cells*8,1,accent_color);
        }
    }
    clip_reset();
    if(w->field_focus==0&&(ticks/50)%2==0&&cur_line>=start_line)
        fill_rect(cx+gutter+pad+(cur_col+prev_cells)*8,
                  ey+pad+(cur_line-start_line)*16+14,8,2,accent_color);
    draw_scrollbar(cx+cw-10,ey+8,eh-16,
                   cur_line+8>rows?cur_line+8:rows,rows,start_line);
    char buf[96];
    snprintf(buf,sizeof buf,"%s%s",w->editor_name[0]?w->editor_name:"Untitled",
             w->editor_dirty?" - unsaved changes":" - saved");
    draw_ui_text_clip(cx,cy+ch-18,F_CAP,buf,
                      w->editor_dirty?COL_AMBER:COL_DIM,cw/2);
    snprintf(buf,sizeof buf,"Ln %d, Col %d  -  %d characters  -  Ctrl+S",
             cur_line+1,cur_col+1,w->editor_len);
    draw_ui_text(cx+cw-ui_text_width(F_CAP,buf),cy+ch-18,F_CAP,buf,COL_DIM);
}
static void GUI_COLD_NOINLINE editor_insert(struct window*w,const char*str,int n){
    if(n<=0||w->editor_len+n>=(int)sizeof w->editor) return;
    memmove(w->editor+w->editor_cursor+n,w->editor+w->editor_cursor,
            w->editor_len-w->editor_cursor+1);
    memcpy(w->editor+w->editor_cursor,str,n);
    w->editor_cursor+=n; w->editor_len+=n; w->editor_dirty=1;
}
static void editor_load(struct window*w){
    struct object*o=obj_find(w->editor_name);
    if(!o){ gui_notify("Object not found"); return; }
    strncpy(w->editor,o->content,sizeof w->editor-1);
    w->editor[sizeof w->editor-1]=0;
    w->editor_len=strlen(w->editor);
    w->editor_cursor=w->editor_len;
    w->editor_dirty=0;
    gui_notify("Object loaded");
    dirty=1;
}
static void editor_save(struct window*w){
    if(ime_compose_len&&ime_compose_owner==w->id*4+1){
        char dev[160];
        int n=ime_convert(ime_compose,dev,sizeof dev);
        ime_compose_len=0; ime_compose[0]=0;
        if(n>0) editor_insert(w,dev,n);
    }
    if(!w->editor_name[0]){ gui_notify("Name the object first"); return; }
    int rc=obj_replace(PR_USER,w->editor_name,"editor note",w->editor);
    if(rc==0) obj_sync();
    if(rc==0) w->editor_dirty=0;
    gui_notify(rc==0?"Saved and synced":"Save failed");
    dirty=1;
}
static void GUI_COLD editor_click(struct window*w,int lx,int ly,int cw,int ch){
    (void)ch;
    if(point_in(lx,ly,0,0,cw-356,32)){ w->field_focus=1; dirty=1; return; }
    if(point_in(lx,ly,cw-344,0,80,32)){
        w->editor_name[0]=0;
        w->editor_len=0; w->editor_cursor=0; w->editor[0]=0;
        w->editor_dirty=0; w->field_focus=1; dirty=1;
    }
    else if(point_in(lx,ly,cw-256,0,80,32)) editor_load(w);
    else if(point_in(lx,ly,cw-168,0,80,32)) editor_save(w);
    else if(point_in(lx,ly,cw-80,0,80,32)){
        w->editor_len=0; w->editor_cursor=0; w->editor[0]=0;
        w->editor_dirty=1; dirty=1;
    } else if(ly>=48){
        w->field_focus=0; dirty=1;
    }
}
static void GUI_COLD editor_key(struct window*w,int ch,int code,int mods){
    if(w->field_focus==1){
        int len=strlen(w->editor_name);
        if(ch=='\n')
            ime_flush_field(w->editor_name,&len,
                            sizeof w->editor_name,w->id*4+2);
        else
            text_input_key(w->editor_name,&len,sizeof w->editor_name,
                           ch,code,w->id*4+2);
        if(ch=='\n') editor_load(w);
        return;
    }
    if((mods&2)&&ch=='s'){ editor_save(w); return; }
    if(ime_on&&ime_compose_char(ch)){
        char dummy[2]={0,0}; int dl=0;
        ime_field_key(dummy,&dl,sizeof dummy,ch,code,w->id*4+1);
        return;
    }
    if(ime_on&&ime_compose_len&&ime_compose_owner==w->id*4+1){
        if(ch=='\b'||ch==0x7F){
            ime_compose[--ime_compose_len]=0; dirty=1; return;
        }
        char dev[160];
        int n=ime_convert(ime_compose,dev,sizeof dev);
        ime_compose_len=0; ime_compose[0]=0;
        if(n>0) editor_insert(w,dev,n);
        /* delimiter key itself falls through and inserts */
    }
    if(ch=='\b'||ch==0x7F){
        if(w->editor_cursor>0){
            int start=last_cluster_start(w->editor,w->editor_cursor);
            memmove(w->editor+start,w->editor+w->editor_cursor,
                    w->editor_len-w->editor_cursor+1);
            w->editor_len-=w->editor_cursor-start;
            w->editor_cursor=start;
            w->editor_dirty=1;
        }
    } else if(code==0x109){             /* delete next cluster */
        if(w->editor_cursor<w->editor_len){
            int bytes;
            mono_cluster(w->editor+w->editor_cursor,0,0,0,0,&bytes);
            if(w->editor[w->editor_cursor]=='\n') bytes=1;
            memmove(w->editor+w->editor_cursor,
                    w->editor+w->editor_cursor+bytes,
                    w->editor_len-w->editor_cursor-bytes+1);
            w->editor_len-=bytes;
            w->editor_dirty=1;
        }
    } else if(code==0x103){
        if(w->editor_cursor>0)
            w->editor_cursor=last_cluster_start(w->editor,
                                                w->editor_cursor);
    } else if(code==0x104){
        if(w->editor_cursor<w->editor_len){
            int bytes;
            mono_cluster(w->editor+w->editor_cursor,0,0,0,0,&bytes);
            w->editor_cursor+=bytes;
        }
    }
    else if(code==0x105) w->editor_cursor=0;
    else if(code==0x106) w->editor_cursor=w->editor_len;
    else if(ch=='\n'||ch=='\t'||(ch>=32&&ch<127)){
        char c=(char)(ch=='\t'?' ':ch);
        editor_insert(w,&c,1);
    }
    dirty=1;
}

/* calculator: integer expression parser */
static const char*calc_p;
static int calc_expr(void);
static int calc_factor(void){
    while(*calc_p==' ') calc_p++;
    if(*calc_p=='('){
        calc_p++;
        int v=calc_expr();
        if(*calc_p==')') calc_p++;
        return v;
    }
    if(*calc_p=='-'){ calc_p++; return -calc_factor(); }
    if(*calc_p=='+'){ calc_p++; return calc_factor(); }
    int v=0,any=0;
    while(*calc_p>='0'&&*calc_p<='9'){ v=v*10+(*calc_p-'0'); calc_p++; any=1; }
    return any?v:0;
}
static int calc_term(void){
    int v=calc_factor();
    for(;;){
        while(*calc_p==' ') calc_p++;
        if(*calc_p=='*'){ calc_p++; v*=calc_factor(); }
        else if(*calc_p=='/'){ calc_p++; int d=calc_factor(); v=d?v/d:0; }
        else if(*calc_p=='%'){ calc_p++; int d=calc_factor(); v=d?v%d:0; }
        else return v;
    }
}
static int calc_expr(void){
    int v=calc_term();
    for(;;){
        while(*calc_p==' ') calc_p++;
        if(*calc_p=='+'){ calc_p++; v+=calc_term(); }
        else if(*calc_p=='-'){ calc_p++; v-=calc_term(); }
        else return v;
    }
}
static void calc_evaluate(struct window*w){
    calc_p=w->calc_expr;
    int v=calc_expr();
    snprintf(w->calc_result,sizeof w->calc_result,"= %d",v);
    dirty=1;
}
static const char*calc_keys[20]={
    "C","/","*","<","7","8","9","-","4","5","6","+",
    "1","2","3","=","0","%","(",")"
};
static void GUI_COLD draw_calc(struct window*w,int cx,int cy,int cw,int ch){
    inset_panel(cx,cy,cw,96,12);
    fill_rect(cx+cw-76,cy+1,52,1,blend_color(TH->glow,COL_SUNKEN,170));
    if(w->calc_expr[0])
        draw_ui_text_clip(cx+cw-20-ui_text_width(F_BODY,w->calc_expr),
                          cy+16,F_BODY,w->calc_expr,COL_DIM,cw-40);
    const char*res=w->calc_result;
    if(res[0]=='='&&res[1]==' ') res+=2;
    if(!res[0]) res="0";
    draw_ui_text_clip(cx+cw-20-ui_text_width(F_TITLE,res),cy+48,
                      F_TITLE,res,COL_TEXT,cw-40);
    int bw=(cw-24)/4,bh=(ch-112-32)/5;
    for(int i=0;i<20;i++){
        int x=cx+(i%4)*(bw+8),y=cy+112+(i/4)*(bh+8);
        char k=calc_keys[i][0];
        int hover=point_in(mouse_x,mouse_y,x,y,bw,bh);
        if(k=='='){
            draw_button_style(x,y,bw,bh,calc_keys[i],1);
            continue;
        }
        u32 bg,fg=COL_TEXT;
        if(k=='C'){ bg=COL_PANEL2; fg=COL_RED; }
        else if(k=='/'||k=='*'||k=='-'||k=='+'||k=='%'||k=='('||k==')'||k=='<'){
            bg=hover?surf_hover():COL_SUNKEN; fg=accent_color;
        }
        else bg=hover?(mouse_buttons&1)?surf_selected():surf_hover()
                      :COL_PANEL2;
        glass_fill(x,y,bw,bh,12,bg);
        border_rounded(x,y,bw,bh,12,hover?edge_hi():COL_EDGE);
        int tw=ui_text_width(F_TITLE,calc_keys[i]);
        draw_ui_text(x+(bw-tw)/2,y+(bh-16)/2,F_TITLE,calc_keys[i],fg);
    }
}
static void calc_press(struct window*w,const char*key){
    int len=strlen(w->calc_expr);
    if(key[0]=='C'){ w->calc_expr[0]=0; w->calc_result[0]=0; }
    else if(key[0]=='<'){ if(len) w->calc_expr[len-1]=0; }
    else if(key[0]=='=') calc_evaluate(w);
    else if(len<(int)sizeof w->calc_expr-2){
        w->calc_expr[len]=key[0];
        w->calc_expr[len+1]=0;
    }
    dirty=1;
}
static void GUI_COLD calc_click(struct window*w,int lx,int ly,int cw,int ch){
    int bw=(cw-24)/4,bh=(ch-112-32)/5;
    for(int i=0;i<20;i++){
        int x=(i%4)*(bw+8),y=112+(i/4)*(bh+8);
        if(point_in(lx,ly,x,y,bw,bh)){ calc_press(w,calc_keys[i]); return; }
    }
}

/* AI assistant */
static void ai_append(struct window*w,const char*text){
    int cur=strlen(w->ai_text),add=strlen(text);
    if(cur+add>=(int)sizeof w->ai_text-1){
        int drop=cur+add-(int)sizeof w->ai_text+200;
        if(drop>cur) drop=cur;
        memmove(w->ai_text,w->ai_text+drop,cur-drop+1);
        cur-=drop;
    }
    memcpy(w->ai_text+cur,text,add+1);
    dirty=1;
}
static int contains_ci(const char*s,const char*needle){
    return strcasestr(s,needle)!=NULL;
}
static void GUI_COLD ai_handle_prompt(struct window*w,const char*prompt){
    char line[192];
    snprintf(line,sizeof line,"\nYou: %s\n",prompt);
    ai_append(w,line);
    /* deterministic desktop actions first; model is advisory */
    struct { const char*word; int type; } apps[]={
        {"calculator",APP_CALC},{"terminal",APP_TERMINAL},
        {"files",APP_FILES},{"file manager",APP_FILES},
        {"settings",APP_SETTINGS},{"editor",APP_EDITOR},
        {"monitor",APP_MONITOR},{"system monitor",APP_MONITOR},
        {"network",APP_NETWORK},{"browser",APP_BROWSER},{"web",APP_BROWSER},
    };
    if(contains_ci(prompt,"open")||contains_ci(prompt,"launch")||
       contains_ci(prompt,"start")){
        for(int i=0;i<11;i++) if(contains_ci(prompt,apps[i].word)){
            launch_app(apps[i].type);
            snprintf(line,sizeof line,"Noema: opened %s.\n",
                     app_titles[apps[i].type]);
            ai_append(w,line);
            return;
        }
    }
    if(contains_ci(prompt,"search")||contains_ci(prompt,"find")){
        const char*q=strcasestr(prompt,"search");
        if(!q) q=strcasestr(prompt,"find");
        q+=6;
        while(*q==' ') q++;
        struct window*files=launch_app(APP_FILES);
        if(files){
            strncpy(files->input,q,sizeof files->input-1);
            files->input_len=strlen(files->input);
            files->selected=-1;
        }
        ai_append(w,"Noema: searching objects in Files.\n");
        return;
    }
    if(contains_ci(prompt,"system info")||contains_ci(prompt,"memory")||
       contains_ci(prompt,"uptime")||contains_ci(prompt,"how many cells")){
        u32 total_kb,used_kb;
        pmm_stats(&total_kb,&used_kb);
        snprintf(line,sizeof line,
                 "Noema: up %u min, %u/%u MiB memory, %d cells, %d objects, "
                 "AI service cell %d.\n",
                 ticks/6000,used_kb/1024,total_kb/1024,task_count_active(),
                 obj_count(),ai_service_pid());
        ai_append(w,line);
        return;
    }
    if(contains_ci(prompt,"grant app")){
        const char*rights[4]={"gui","ai","input","ipc"};
        for(int i=0;i<4;i++) if(contains_ci(prompt,rights[i])){
            w->ai_pending_action=1;
            strncpy(w->ai_pending_arg,rights[i],sizeof w->ai_pending_arg-1);
            snprintf(line,sizeof line,
                     "Noema: grant app %s permission? Confirm below - "
                     "I never change permissions silently.\n",rights[i]);
            ai_append(w,line);
            return;
        }
    }
    if(contains_ci(prompt,"delete object")){
        const char*q=strcasestr(prompt,"delete object")+13;
        while(*q==' ') q++;
        strncpy(w->ai_pending_arg,q,sizeof w->ai_pending_arg-1);
        w->ai_pending_action=2;
        snprintf(line,sizeof line,
                 "Noema: delete object '%s'? Confirm below.\n",
                 w->ai_pending_arg);
        ai_append(w,line);
        return;
    }
    char full[160];
    int pack=ai_service_is_pack();
    if(pack) snprintf(full,sizeof full,"%.120s",prompt);
    else snprintf(full,sizeof full,"User: %.100s\nNoema:",prompt);
    int req=ai_kernel_ask(PR_USER,gui_pid,full,strlen(full),
                          pack?64:160,70,1);
    if(req<0){
        snprintf(line,sizeof line,
                 "Noema: local model unavailable (rc=%d). "
                 "Try 'ai load auto' in Terminal.\n",req);
        ai_append(w,line);
        return;
    }
    w->ai_busy=1;
    ai_append(w,"Noema: ");
}
static void GUI_COLD ai_confirm(struct window*w,int yes){
    char line[160];
    if(!yes){
        ai_append(w,"Noema: cancelled, nothing changed.\n");
    } else if(w->ai_pending_action==1){
        u32 right=!strcmp(w->ai_pending_arg,"gui")?RIGHT_GUI:
                  !strcmp(w->ai_pending_arg,"ai")?RIGHT_AI:
                  !strcmp(w->ai_pending_arg,"input")?RIGHT_INPUT:RIGHT_IPC;
        cap_grant(PR_APP,right,0);
        audit_log(PR_USER,"desktop AI confirmed grant",1);
        snprintf(line,sizeof line,"Noema: granted app %s (revoke in Settings).\n",
                 w->ai_pending_arg);
        ai_append(w,line);
    } else if(w->ai_pending_action==3){
        /* sensitive sensor grant: 1h expiry, audited, revocable in tab */
        cap_grant(w->ai_pending_principal,w->ai_pending_right,3600);
        audit_log(PR_USER,"desktop confirmed sensitive grant",1);
        snprintf(line,sizeof line,
                 "Noema: granted %s 1 hour. Revoke in Permissions; "
                 "indicator lights in use.\n",
                 w->ai_pending_arg);
        ai_append(w,line);
        gui_notify("Sensitive permission granted (1h)");
    } else if(w->ai_pending_action==2){
        int rc=obj_delete(PR_USER,w->ai_pending_arg);
        snprintf(line,sizeof line,"Noema: %s '%s'.\n",
                 rc==0?"deleted":"could not delete",w->ai_pending_arg);
        ai_append(w,line);
    }
    w->ai_pending_action=0;
    dirty=1;
}
/* AI transcript as chat bubbles. Segments are split on the
 * "You: " / "Noema: " speaker markers ai_handle_prompt writes;
 * unmarked continuation text (model streaming) joins the last
 * segment. Only the tail that fits is drawn. */
struct ai_segment { int user; const char*text; int len; };
static int ai_segments(struct window*w,struct ai_segment*segs,int max){
    const char*p=w->ai_text;
    int n=0;
    while(*p&&n<max){
        int user=-1,skip=0;
        if(!strncmp(p,"You: ",5)){ user=1; skip=5; }
        else if(!strncmp(p,"Noema: ",7)){ user=0; skip=7; }
        if(user<0){                     /* continuation of previous */
            if(n==0){ user=0; }
            else { segs[n-1].len+=(int)strlen(p); break; }
        }
        p+=skip;
        const char*next=p;
        int len=0;
        while(next[len]){
            if(next[len]=='\n'&&
               (!strncmp(next+len+1,"You: ",5)||
                !strncmp(next+len+1,"Noema: ",7)))
                break;
            len++;
        }
        while(len>0&&(p[len-1]=='\n'||p[len-1]==' ')) len--;
        if(len>0||n==0){
            segs[n].user=user; segs[n].text=p; segs[n].len=len; n++;
        }
        p+=len;
        while(*p=='\n') p++;
    }
    return n;
}
static const char*ai_chips[3]={"Open Calculator","System info",
                               "Search security"};
static int ai_chip_w(int i){ return ui_text_width(F_CAP,ai_chips[i])+28; }

/* AI window tabs: Assistant | Permissions | Models | Audit.
 * Step 1 of the ai-services panel port: strip + dispatch; the
 * Assistant tab is the existing chat, other tabs show live counts
 * until their panels land (steps 2/4/5). */
static const char*ai_tab_names[4]={"Assistant","Permissions","Models","Audit"};
static const char*ai_tab_names_ne[4]=
    {"सहायक","अनुमतिहरू","मोडेलहरू","लेखापरीक्षण"};
static const char*ai_tab_label(int i){
    return lang_ne?ai_tab_names_ne[i]:ai_tab_names[i];
}
static int ai_tab_w(int i){ return ui_text_width(F_BODY,ai_tab_label(i))+24; }
static void GUI_COLD draw_ai_tabs(struct window*w,int cx,int cy){
    /* segmented glass pill, accent segment for the live tab */
    int total=8;
    for(int i=0;i<4;i++) total+=ai_tab_w(i)+4;
    inset_panel(cx,cy,total,34,16);
    int x=cx+4;
    for(int i=0;i<4;i++){
        int tw=ai_tab_w(i);
        int on=w->ai_tab==i;
        int hover=point_in(mouse_x,mouse_y,x,cy+3,tw,28);
        if(on) glass_fill(x,cy+3,tw,28,14,surf_selected());
        else if(hover) fill_rounded(x,cy+3,tw,28,14,surf_hover());
        draw_ui_text(x+12,cy+10,F_BODY,ai_tab_label(i),
                     on?COL_TEXT:COL_DIM);
        if(on) fill_rect(x+12,cy+29,tw-24,2,accent_color);
        x+=tw+4;
    }
}

/* Permissions matrix (step 2): sensor rights for PR_AI services and
 * app rights for PR_APP, driven by the real capability table.
 * Sensitive OFF->ON raises the confirm card (action 3, 1h expiry);
 * ON->OFF revokes instantly. Nothing here is UI-only state. */
struct ai_perm { const char*name; const char*desc; u32 right;
                 int principal; int sensitive; };
static const struct ai_perm ai_perms[9]={
    {"Microphone","Indicator lit while live",RIGHT_MIC,PR_AI,1},
    {"Camera","Count/location only",RIGHT_CAMERA,PR_AI,1},
    {"Screen capture","Sensitive text redacted",RIGHT_SCREEN,PR_AI,1},
    {"Screen control","Approval per action",RIGHT_SCREEN_CTRL,PR_AI,1},
    {"Voice clone","Named consent required",RIGHT_VOICE_CLONE,PR_AI,1},
    {"Graphical windows","Capability-gated windows",RIGHT_GUI,PR_APP,0},
    {"AI requests","Ask the local model",RIGHT_AI,PR_APP,0},
    {"Input events","Keyboard and mouse input",RIGHT_INPUT,PR_APP,0},
    {"Inter-process messages","IPC messages",RIGHT_IPC,PR_APP,0},
};
#define AI_PERM_ROW_H 44
static int ai_perm_row_y(int i){ return i<5?24+i*AI_PERM_ROW_H
                                            :268+(i-5)*AI_PERM_ROW_H; }
static void GUI_COLD draw_ai_permissions(struct window*w,int cx,int cy,int cw,int ch){
    draw_ui_text(cx,cy,F_CAP,
        "SENSORS - CONFIRM, 1H EXPIRY",COL_DIM);
    draw_ui_text(cx,cy+244,F_CAP,"APPS",COL_DIM);
    card_panel(cx,cy+16,cw,220);
    card_panel(cx,cy+260,cw,184);
    for(int i=0;i<9;i++){
        const struct ai_perm*p=&ai_perms[i];
        int y=cy+ai_perm_row_y(i);
        int on=(cap_rights_of(p->principal)&p->right)!=0;
        draw_ui_text(cx+16,y+4,F_BODY,p->name,COL_TEXT);
        if(p->sensitive)
            draw_ui_text(cx+26+ui_text_width(F_BODY,p->name),y+6,
                         F_CAP,"sensitive",COL_AMBER);
        draw_ui_text_clip(cx+16,y+24,F_CAP,p->desc,COL_DIM,cw-96);
        draw_switch(cx+cw-60,y+8,on);
        if(i!=4&&i!=8) fill_rect(cx+16,y+AI_PERM_ROW_H+2,cw-32,1,COL_EDGE);
    }
    if(w->ai_pending_action==3){
        int card_y=cy+ch-120;
        char buf[160];
        soft_shadow(cx,card_y,cw,104,14,1);
        glass_panel(cx,card_y,cw,104,14,COL_PANEL2);
        border_rounded(cx,card_y,cw,104,14,COL_AMBER);
        draw_icon(ICON_SHIELD,cx+16,card_y+14,20,COL_AMBER);
        draw_ui_text(cx+46,card_y+14,F_BOLD,
                     "Confirm sensitive permission",COL_TEXT);
        snprintf(buf,sizeof buf,
                 "Grant %s 1 hour? Audited, "
                 "revoke stops it.",
                 w->ai_pending_arg);
        draw_ui_wrap(cx+46,card_y+36,cw-62,F_CAP,buf,COL_DIM,2);
        draw_button(cx+cw-300,card_y+62,140,32,"Cancel",0);
        draw_button(cx+cw-148,card_y+62,132,32,"Confirm",1);
    }
}
static void GUI_COLD ai_perm_click(struct window*w,int lx,int ly,int cw,int ch){
    /* ly/ch already shifted below the tab strip */
    if(w->ai_pending_action==3){
        if(point_in(lx,ly,cw-148,ch-58,132,32)) ai_confirm(w,1);
        else if(point_in(lx,ly,cw-300,ch-58,140,32)) ai_confirm(w,0);
        dirty=1; return;
    }
    for(int i=0;i<9;i++){
        const struct ai_perm*p=&ai_perms[i];
        int y=ai_perm_row_y(i);
        if(!point_in(lx,ly,cw-68,y,60,44)) continue;
        int on=(cap_rights_of(p->principal)&p->right)!=0;
        if(on){
            cap_revoke(p->principal,p->right);
            audit_log(PR_USER,"desktop permission revoked",1);
            gui_notify("Permission revoked");
        }else if(p->sensitive){
            w->ai_pending_action=3;
            w->ai_pending_right=p->right;
            w->ai_pending_principal=p->principal;
            strncpy(w->ai_pending_arg,p->name,
                    sizeof w->ai_pending_arg-1);
            w->ai_pending_arg[sizeof w->ai_pending_arg-1]=0;
        }else{
            cap_grant(p->principal,p->right,0);
            audit_log(PR_USER,"desktop permission granted",1);
            gui_notify("Permission granted");
        }
        dirty=1; return;
    }
}

/* Models tab (step 4): read-only rows over the v1.6 model store -
 * one catalogue, consumed not duplicated. Verify runs the real
 * SHA-256 pack check; installs stay on the approval-gated
 * `ai pull ... confirm` path (network + confirm card). */
#define AI_MODEL_ROW_H 44
static int ai_model_row_count(void){
    int n=0;
    for(int i=0;pack_at(i)&&n<8;i++)
        if(pack_at(i)->state==1) n++;
    return n;
}
static const struct pack_entry*ai_model_row(int row){
    int n=0;
    for(int i=0;pack_at(i);i++){
        if(pack_at(i)->state!=1) continue;
        if(n==row) return pack_at(i);
        n++;
    }
    return NULL;
}
static void GUI_COLD draw_ai_models(struct window*w,int cx,int cy,int cw,int ch){
    (void)w;
    char buf[160];
    draw_ui_text(cx,cy,F_CAP,
        "INSTALLED PACKS",COL_DIM);
    if(ai_model_row_count()>0)
        card_panel(cx,cy+16,cw,ai_model_row_count()*AI_MODEL_ROW_H+8);
    int rows=ai_model_row_count();
    if(rows==0){
        card_panel(cx,cy+24,cw,96);
        draw_icon(ICON_AI,cx+16,cy+40,20,accent_color);
        draw_ui_wrap(cx+48,cy+40,cw-64,F_BODY,
            "No packs. Build AI image or: "
            "ai pull <name> <url> confirm (hash-"
            "verified).",COL_DIM,4);
        return;
    }
    for(int i=0;i<rows;i++){
        const struct pack_entry*e=ai_model_row(i);
        int y=cy+24+i*AI_MODEL_ROW_H;
        draw_ui_text(cx+16,y+8,F_BODY,e->name,COL_TEXT);
        snprintf(buf,sizeof buf,"%s %s - %u MiB disk, ~%u MiB RAM, rev %s",
                 e->task,e->quant,e->bytes/1048576,pack_eff_ram_mib(e),e->revision);
        draw_ui_text_clip(cx+16,y+28,F_CAP,buf,COL_DIM,cw-222);
        draw_ui_text(cx+cw-192,y+14,F_CAP,e->licence,COL_GREEN);
        draw_button(cx+cw-100,y+8,84,30,"Verify",0);
        if(i<rows-1) fill_rect(cx+16,y+AI_MODEL_ROW_H+2,cw-32,1,COL_EDGE);
    }
    snprintf(buf,sizeof buf,
             "%d installed, %u MiB free. "
             "Installs need confirm.",
             pack_count(),pack_store_free_mib());
    draw_ui_wrap(cx,cy+ch-36,cw,F_CAP,buf,COL_DIM,2);
}
static void GUI_COLD ai_model_click(struct window*w,int lx,int ly,int cw,int ch){
    (void)w; (void)ch;
    int rows=ai_model_row_count();
    for(int i=0;i<rows;i++){
        int y=24+i*AI_MODEL_ROW_H;
        if(!point_in(lx,ly,cw-100,y,92,44)) continue;
        const struct pack_entry*e=ai_model_row(i);
        char name[32],msg[80];
        strncpy(name,e->name,sizeof name-1); name[sizeof name-1]=0;
        int rc=pack_verify_command(name);
        snprintf(msg,sizeof msg,"Verify %s: %s",name,
                 rc==0?"SHA-256 ok":"FAILED - quarantined");
        gui_notify(msg);
        audit_log(PR_USER,"desktop model verify",rc==0);
        dirty=1;
        return;
    }
}

/* Audit tab (step 5): read-only view of the kernel audit ring
 * (128 entries, newest first). No clear button by design. The
 * hash-chained audit lives in ai-services; this journal is the
 * kernel's own record and is labelled as such. */
static void GUI_COLD draw_ai_audit(struct window*w,int cx,int cy,int cw,int ch){
    (void)w;
    char buf[160],action[48];
    draw_ui_text(cx,cy,F_CAP,
        "AUDIT - NEWEST FIRST, READ-ONLY",COL_DIM);
    card_panel(cx,cy+16,cw,ch-64);
    int rows=0;
    for(int i=0;i<9;i++){
        u32 tick; int principal,allowed;
        if(audit_at(i,&tick,&principal,&allowed,
                    action,sizeof action)!=0) break;
        int y=cy+24+i*40;
        draw_circle(cx+22,y+16,5,allowed?COL_GREEN:COL_RED,1);
        draw_ui_wrap(cx+38,y+8,cw-126,F_BODY,action,COL_TEXT,1);
        snprintf(buf,sizeof buf,"%s - T+%u.%02us",
                 principal_name(principal),tick/100,tick%100);
        draw_ui_text(cx+38,y+28,F_CAP,buf,COL_DIM);
        draw_ui_text(cx+cw-80,y+12,F_CAP,
                     allowed?"allowed":"DENIED",
                     allowed?COL_GREEN:COL_RED);
        if(i<8) fill_rect(cx+16,y+42,cw-32,1,COL_EDGE);
        rows++;
    }
    if(rows==0)
        draw_ui_text(cx,cy+32,F_BODY,"Audit journal is empty.",COL_DIM);
    snprintf(buf,sizeof buf,
             "%u entries, 128 ring. "
             "Cannot clear here.",
             audit_count());
    draw_ui_wrap(cx,cy+ch-36,cw,F_CAP,buf,COL_DIM,2);
}
static void GUI_COLD draw_ai(struct window*w,int cx,int cy,int cw,int ch){
    draw_ai_tabs(w,cx,cy);
    cy+=44; ch-=44;
    if(w->ai_tab==1){ draw_ai_permissions(w,cx,cy,cw,ch); return; }
    if(w->ai_tab==2){ draw_ai_models(w,cx,cy,cw,ch); return; }
    if(w->ai_tab==3){ draw_ai_audit(w,cx,cy,cw,ch); return; }
    if(w->ai_tab!=0) return;
    int area_h=ch-112;
    struct ai_segment segs[24];
    int n=ai_segments(w,segs,24);
    int bubble_max=cw*78/100;
    int heights[24];
    char buf[640];
    for(int i=0;i<n;i++){
        int len=segs[i].len<639?segs[i].len:639;
        memcpy(buf,segs[i].text,len); buf[len]=0;
        int lines=ui_wrap_lines(F_BODY,buf,bubble_max-28);
        heights[i]=16+lines*18+16+12;   /* label + bubble + gap */
    }
    int total=0,start=n;
    while(start>0&&total+heights[start-1]<=area_h){
        total+=heights[start-1]; start--;
    }
    if(n<=1&&area_h>240){
        char st[128];
        draw_ui_text(cx,cy+4,F_TITLE,"Local assistant",COL_TEXT);
        snprintf(st,sizeof st,"%d objects - %d cells - %u audit entries",
                 obj_count(),task_count_active(),audit_count());
        /* status bento: three live figures */
        const char*blab[3]={"Objects","Cells","Audit"};
        int bval[3]={obj_count(),task_count_active(),
                     (int)audit_count()};
        int bw3=(cw-16)/3;
        for(int i=0;i<3;i++){
            int bx=cx+i*(bw3+8);
            card_panel(bx,cy+36,bw3,64);
            char vb[24];
            snprintf(vb,sizeof vb,"%d",bval[i]);
            draw_ui_text(bx+14,cy+46,F_TITLE,vb,COL_TEXT);
            draw_circle(bx+bw3-18,cy+54,3,i==2?TH->glow:COL_GREEN,1);
            draw_ui_text(bx+14,cy+76,F_CAP,blab[i],COL_DIM);
        }
        draw_ui_text(cx,cy+116,F_BOLD,"Try",COL_TEXT);
        static const char*sug[4]={
            "Find security objects",
            "Summarize architecture",
            "How healthy is the system?",
            "Open an app"};
        int sw2=(cw-8)/2;
        for(int i=0;i<4;i++){
            int bx=cx+(i%2)*(sw2+8),by=cy+140+(i/2)*56;
            int hover=point_in(mouse_x,mouse_y,bx,by,sw2,48);
            card_panel(bx,by,sw2,48);
            if(hover) border_rounded(bx,by,sw2,48,12,accent_color);
            draw_icon(ICON_AI,bx+14,by+16,16,accent_color);
            draw_ui_text_clip(bx+42,by+17,F_BODY,sug[i],
                              hover?COL_TEXT:COL_DIM,sw2-56);
        }
        (void)st;
    }
    int y=cy+area_h-total;
    for(int i=start;i<n;i++){
        int len=segs[i].len<639?segs[i].len:639;
        memcpy(buf,segs[i].text,len); buf[len]=0;
        int lines=ui_wrap_lines(F_BODY,buf,bubble_max-28);
        int bw=bubble_max;
        /* shrink short bubbles to their longest line */
        if(lines==1){
            bw=ui_text_width(F_BODY,buf)+28;
            if(bw<72) bw=72;
            if(bw>bubble_max) bw=bubble_max;
        }
        int bh=lines*18+16;
        int bx=segs[i].user?cx+cw-bw:cx;
        draw_ui_text(segs[i].user?cx+cw-ui_text_width(F_CAP,"You"):cx,
                     y,F_CAP,segs[i].user?"You":"Noema",COL_DIM);
        if(segs[i].user)
            glass_panel(bx,y+16,bw,bh,14,surf_selected());
        else
            card_panel(bx,y+16,bw,bh);
        draw_ui_wrap(bx+14,y+24,bw-28,F_BODY,buf,COL_TEXT,lines);
        y+=heights[i];
    }
    if(w->ai_busy)
        draw_ui_text(cx,cy+area_h-2,F_CAP,"Thinking on-device...",COL_DIM);
    int chip_y=cy+ch-100;
    int chip_x=cx;
    for(int i=0;i<3&&!w->ai_pending_action;i++){
        int chw=ai_chip_w(i);
        if(chip_x+chw>cx+cw-236) break; /* keep voice buttons clear */
        int hover=point_in(mouse_x,mouse_y,chip_x,chip_y,chw,28);
        glass_panel(chip_x,chip_y,chw,28,14,
                    hover?surf_hover():COL_PANEL2);
        if(hover) border_rounded(chip_x,chip_y,chw,28,14,accent_color);
        draw_ui_text(chip_x+14,chip_y+7,F_CAP,ai_chips[i],COL_TEXT);
        chip_x+=chw+8;
    }
    /* v1.7 voice controls: Mic (confirm card if no grant, sensor
     * indicator in top bar while live), Speak input/greeting, Stop */
    if(!w->ai_pending_action){
        static const char*vlabels[3]={"Mic","Speak","Stop"};
        static const int vwidths[3]={64,76,64};
        int vx=cx+cw-64-76-64-16;
        int live=(sensor_active_mask()&RIGHT_MIC)!=0;
        for(int i=0;i<3;i++){
            int hover=point_in(mouse_x,mouse_y,vx,chip_y,vwidths[i],28);
            glass_panel(vx,chip_y,vwidths[i],28,14,
                        i==0&&live?COL_RED:
                        hover?surf_hover():COL_PANEL2);
            draw_ui_text(vx+(vwidths[i]-ui_text_width(F_CAP,vlabels[i]))/2,
                         chip_y+7,F_CAP,vlabels[i],
                         i==0&&live?COL_WHITE:COL_TEXT);
            vx+=vwidths[i]+8;
        }
    }
    int input_y=cy+ch-56;
    if(w->ai_pending_action){
        int card_y=cy+ch-120;
        soft_shadow(cx,card_y,cw,104,14,1);
        glass_panel(cx,card_y,cw,104,14,COL_PANEL2);
        border_rounded(cx,card_y,cw,104,14,COL_AMBER);
        draw_icon(ICON_SHIELD,cx+16,card_y+14,20,COL_AMBER);
        draw_ui_text(cx+46,card_y+14,F_BOLD,
                     "Confirm sensitive action",COL_TEXT);
        draw_ui_wrap(cx+46,card_y+36,cw-62,F_CAP,
                     "Never silent. "
                     "Review above.",
                     COL_DIM,2);
        draw_button(cx+cw-300,card_y+62,140,32,"Cancel",0);
        draw_button(cx+cw-148,card_y+62,132,32,"Confirm",1);
    } else {
        int iw=cw-92;
        inset_panel(cx,input_y,iw,40,16);
        if(w->field_focus==0)
            border_rounded(cx,input_y,iw,40,16,accent_color);
        char prev[160];
        int pn=ime_preview(w->id*4,prev,sizeof prev);
        if(w->input[0])
            draw_ui_text_clip(cx+18,input_y+12,F_BODY,w->input,
                              COL_TEXT,iw-34);
        else if(pn==0)
            draw_ui_text_clip(cx+18,input_y+12,F_BODY,
                              lang_ne?"नमस्ते, तपाईंलाई स्वागत छ...":
                                      "State an intention...",
                              COL_DIM,iw-34);
        int cur=cx+18+ui_text_width(F_BODY,w->input);
        if(pn>0&&cur<cx+iw-20){
            draw_ui_text_clip(cur,input_y+12,F_BODY,prev,
                              accent_color,cx+iw-14-cur);
            int pw=ui_text_width(F_BODY,prev);
            fill_rect(cur,input_y+29,pw,1,accent_color);
            cur+=pw;
        }
        if(w->field_focus==0&&(ticks/50)%2==0&&cur<cx+iw-14)
            fill_rect(cur,input_y+12,1,16,accent_color);
        int ax=cx+cw-80;
        int hover=point_in(mouse_x,mouse_y,ax,input_y,80,40);
        glass_fill(ax,input_y,80,40,16,
                   hover?lighten(accent_color,22):accent_color);
        const char*label=w->ai_busy?"...":"Ask";
        draw_ui_text(ax+(80-ui_text_width(F_BOLD,label))/2,input_y+12,
                     F_BOLD,label,accent_on());
    }
}
static void ai_submit(struct window*w){
    ime_flush_field(w->input,&w->input_len,sizeof w->input,w->id*4);
    if(w->ai_busy||w->input_len==0) return;
    char prompt[128];
    strncpy(prompt,w->input,sizeof prompt-1);
    prompt[sizeof prompt-1]=0;
    w->input[0]=0; w->input_len=0;
    ai_handle_prompt(w,prompt);
}
static void GUI_COLD ai_click(struct window*w,int lx,int ly,int cw,int ch){
    if(ly<36){                 /* tab strip */
        int x=4;
        for(int i=0;i<4;i++){
            int tw=ai_tab_w(i);
            if(point_in(lx,ly,x,0,tw,34)){ w->ai_tab=i; dirty=1; return; }
            x+=tw+4;
        }
        return;
    }
    if(w->ai_tab==1){ ai_perm_click(w,lx,ly-44,cw,ch-44); return; }
    if(w->ai_tab==2){ ai_model_click(w,lx,ly-44,cw,ch-44); return; }
    if(w->ai_tab!=0) return;    /* placeholder panels: no actions yet */
    ly-=44; ch-=44;
    {   /* bento suggestion cards (same geometry as draw) */
        static const char*sug_cmd[4]={
            "find security objects","summarize architecture",
            "how healthy is the system?","open calculator"};
        int sw2=(cw-8)/2;
        for(int i=0;i<4;i++){
            int bx=(i%2)*(sw2+8),by=140+(i/2)*56;
            if(point_in(lx,ly,bx,by,sw2,48)){
                ai_handle_prompt(w,sug_cmd[i]);
                dirty=1; return;
            }
        }
    }
    int chip_y=ch-100,chip_x=0;
    static const char*chip_cmds[3]={"open calculator","system info",
                                    "search security"};
    for(int i=0;i<3;i++){
        int chw=ai_chip_w(i);
        if(chip_x+chw>cw-236) break;
        if(point_in(lx,ly,chip_x,chip_y,chw,28)){
            ai_handle_prompt(w,chip_cmds[i]);
            dirty=1; return;
        }
        chip_x+=chw+8;
    }
    if(!w->ai_pending_action&&ly>=chip_y&&ly<chip_y+28){
        int vx=cw-64-76-64-16;
        if(point_in(lx,ly,vx,chip_y,64,28)){
            if(cap_rights_of(PR_AI)&RIGHT_MIC){
                ai_append(w,"Noema: listening (file audio, English)...\n");
                voice_gui_listen();
            }else{
                w->ai_pending_action=3;
                w->ai_pending_right=RIGHT_MIC;
                w->ai_pending_principal=PR_AI;
                strncpy(w->ai_pending_arg,"Microphone",
                        sizeof w->ai_pending_arg-1);
                ai_append(w,"Noema: mic off by default. Confirm "
                            "1-hour grant; indicator lights while live.\n");
            }
            dirty=1; return;
        }
        if(point_in(lx,ly,vx+72,chip_y,76,28)){
            voice_gui_speak(w->input[0]?w->input:"Noema is ready.");
            dirty=1; return;
        }
        if(point_in(lx,ly,vx+156,chip_y,64,28)){
            voice_stop_request();
            dirty=1; return;
        }
    }
    if(w->ai_pending_action&&point_in(lx,ly,cw-148,ch-58,132,32))
        ai_confirm(w,1);
    else if(w->ai_pending_action&&point_in(lx,ly,cw-300,ch-58,140,32))
        ai_confirm(w,0);
    else if(point_in(lx,ly,cw-80,ch-56,80,40)) ai_submit(w);
    else if(ly>=ch-56) w->field_focus=0;
    dirty=1;
}
static void ai_poll(struct window*w){
    if(!w->ai_busy) return;
    /* Drain every queued chunk, not one per frame: on a slow
     * (TCG/CI) host a full premium redraw between chunks left the
     * END message queued behind up to 160 tokens, so ai_busy
     * stayed set long after generation finished and starved the
     * WASM click/cleanup checks that follow in the suite. */
    for(int i=0;i<256&&w->ai_busy;i++){
        char chunk[128];
        int done=0;
        int n=ai_recv_chunk(gui_pid,chunk,sizeof chunk,0,&done);
        if(n>0){
            chunk[n]=0;
            ai_append(w,chunk);
            dirty=1;
        } else if(n==-1){
            ai_append(w,"\n");
            w->ai_busy=0;
            dirty=1;
            /* completion is visible in the transcript; no toast */
        } else if(n==-2){
            ai_append(w,"\n[service died; monitor will restart it]\n");
            w->ai_busy=0;
            dirty=1;
        } else break;               /* nothing queued yet */
    }
}

static void draw_wasm(struct window*w,int cx,int cy,int cw,int ch){
    fill_rect(cx,cy,cw,ch,COL_SUNKEN);
    clip_set(cx,cy,cw,ch);
    for(int i=0;i<w->cmd_count;i++){
        struct draw_cmd*c=&w->cmds[i];
        if(c->op==0) fill_rect(cx,cy,cw,ch,c->color);
        else if(c->op==1) fill_rect(cx+c->x,cy+c->y,c->w,c->h,c->color);
        else if(c->op==2) draw_text(cx+c->x,cy+c->y,c->text,c->color);
        else if(c->op==3) border_rect(cx+c->x,cy+c->y,c->w,c->h,c->color);
    }
    if(w->image_used)
        draw_image_rgb332(cx+w->image_x,cy+w->image_y,
                          w->image_w,w->image_h,w->image);
    clip_reset();
    if(w->cmd_count==0&&!w->image_used)
        draw_ui_text(cx+16,cy+16,F_BODY,"WASM window - no draw commands yet",COL_DIM);
}

static void draw_app_content(struct window*w,int cx,int cy,int cw,int ch){
    switch(w->type){
        case APP_TERMINAL: draw_terminal(w,cx,cy,cw,ch); break;
        case APP_FILES: draw_files(w,cx,cy,cw,ch); break;
        case APP_MONITOR: draw_monitor(w,cx,cy,cw,ch); break;
        case APP_SETTINGS: draw_settings(w,cx,cy,cw,ch); break;
        case APP_EDITOR: draw_editor(w,cx,cy,cw,ch); break;
        case APP_CALC: draw_calc(w,cx,cy,cw,ch); break;
        case APP_AI: draw_ai(w,cx,cy,cw,ch); break;
        case APP_NETWORK: draw_network(w,cx,cy,cw,ch); break;
        case APP_BROWSER: draw_browser(w,cx,cy,cw,ch); break;
        case APP_WASM: draw_wasm(w,cx,cy,cw,ch); break;
        default: break;
    }
}
static void GUI_COLD app_click(struct window*w,int lx,int ly,int cw,int ch,int button){
    (void)button;
    switch(w->type){
        case APP_FILES: files_click(w,lx,ly,cw,ch); break;
        case APP_SETTINGS: settings_click(w,lx,ly,cw,ch); break;
        case APP_EDITOR: editor_click(w,lx,ly,cw,ch); break;
        case APP_CALC: calc_click(w,lx,ly,cw,ch); break;
        case APP_NETWORK: network_click(w,lx,ly,cw,ch); break;
        case APP_BROWSER: browser_click(w,lx,ly,cw,ch); break;
        case APP_AI: ai_click(w,lx,ly,cw,ch); break;
        case APP_WASM:
            wasm_event_push(w,1,lx,ly,button,0);
            break;
        default: break;
    }
}
static void GUI_COLD app_key(struct window*w,int ch,int code,int mods){
    switch(w->type){
        case APP_TERMINAL:
            if(ime_on&&ime_compose_char(ch)){
                char dummy[2]={0,0}; int dl=0;
                ime_field_key(dummy,&dl,sizeof dummy,ch,code,w->id*4+3);
            } else if(ime_on&&ime_compose_len&&
                      ime_compose_owner==w->id*4+3&&
                      (ch=='\b'||ch==0x7F)){
                ime_compose[--ime_compose_len]=0; dirty=1;
            } else {
                if(ime_on&&ime_compose_len&&
                   ime_compose_owner==w->id*4+3){
                    char dev[160];
                    int n=ime_convert(ime_compose,dev,sizeof dev);
                    ime_compose_len=0; ime_compose[0]=0;
                    for(int i=0;i<n;i++) input_push(dev[i]);
                }
                if(ch) input_push((char)ch);
            }
            break;
        case APP_FILES:
            if(ch=='\n'){
                int idx[MAX_OBJECTS];
                int n=file_list_indices(w,idx,MAX_OBJECTS);
                if(n>0) w->selected=idx[0];
                dirty=1;
            } else text_input_key(w->input,&w->input_len,
                                  sizeof w->input,ch,code,-1);
            break;
        case APP_EDITOR: editor_key(w,ch,code,mods); break;
        case APP_CALC:
            if(ch=='\n') calc_evaluate(w);
            else if(ch=='\b') calc_press(w,"<");
            else if(ch&&(isdigit(ch)||strchr("+-*/%()",ch))){
                char key[2]={(char)ch,0};
                calc_press(w,key);
            }
            break;
        case APP_AI:
            if(ch=='\n'){
                ime_flush_field(w->input,&w->input_len,
                                sizeof w->input,w->id*4);
                ai_submit(w);
            } else text_input_key(w->input,&w->input_len,
                                sizeof w->input,ch,code,w->id*4);
            break;
        case APP_BROWSER:
            browser_key(w,ch,code);
            break;
        case APP_WASM:
            wasm_event_push(w,3,0,0,0,ch?ch:code);
            break;
        default: break;
    }
}

/* ---------------- desktop chrome ----------------
 * Slim flat top bar, ONE floating bottom-centre dock, four desktop
 * icons, and a plain Ask input when no windows are open. No left
 * dock, no taskbar pills, no hero clock, no debug text. */
static void dock_rect(int*x,int*y,int*w){
    *w=8+DOCK_ICON+8+1+8+9*DOCK_ICON+8*DOCK_GAP+8;
    *x=((int)scr_w-*w)/2;
    *y=(int)scr_h-12-DOCK_H;
}
static void dock_launcher_rect(int*x,int*y){
    int dx,dy,dw; dock_rect(&dx,&dy,&dw);
    *x=dx+8; *y=dy+8;
}
static void dock_icon_rect(int i,int*x,int*y){
    int dx,dy,dw; dock_rect(&dx,&dy,&dw);
    *x=dx+8+DOCK_ICON+17+i*(DOCK_ICON+DOCK_GAP);
    *y=dy+8;
}
static const int desktop_icon_types[4]={
    APP_FILES,APP_BROWSER,APP_AI,APP_SETTINGS
};
static void desktop_icon_rect(int i,int*x,int*y){
    *x=16; *y=TOP_H+16+i*96;           /* 88x96 grid, margin 16 */
}
static void ask_pill_rect(int*x,int*y,int*w,int*h){
    *w=560; *h=52;                     /* hero ask pill */
    if(*w>(int)scr_w-96) *w=(int)scr_w-96;
    *x=((int)scr_w-*w)/2;
    *y=(int)scr_h*52/100;
}
static int weekday_of(int y,int m,int d){
    /* days since 1970-01-01 (Thursday) via civil calendar math */
    y-=m<=2;
    int era=(y>=0?y:y-399)/400;
    int yoe=y-era*400;
    int mp=(m+(m>2?-3:9));
    int doy=(153*mp+2)/5+d-1;
    int doe=yoe*365+yoe/4-yoe/100+doy;
    int days=era*146097+doe-719468;
    int wd=(days+4)%7;                 /* 0=Sunday */
    return wd<0?wd+7:wd;
}
static void draw_window_frame(struct window*w){
    int focused=(w->id==focus_id);
    u32 age=ticks-w->anim_tick;
    int dy=age<14?(int)(14-age)*8/14:0; /* rise-in motion */
    w->y+=dy;
    soft_shadow(w->x,w->y,w->w,w->h,16,focused);
    glass_panel(w->x,w->y,w->w,w->h,16,glass_surf());
    if(focused)
        border_rounded(w->x,w->y,w->w,w->h,16,edge_hi());
    /* layered titlebar: lighter glass band over the body */
    clip_set(w->x+2,w->y+1,w->w-4,TITLE_H-2);
    glass_fill(w->x,w->y,w->w,TITLE_H+16,16,
               focused?COL_PANEL2:COL_PANEL);
    clip_reset();
    border_rounded(w->x,w->y,w->w,w->h,16,
                   focused?edge_hi():COL_EDGE);
    if(focused){                        /* accent run along the top */
        int hw=(w->w-32)/2;
        fill_rect(w->x+16,w->y,hw,1,blend_color(accent_color,
                                                COL_PANEL,170));
        fill_rect(w->x+16+hw,w->y,hw,1,blend_color(TH->glow,
                                                   COL_PANEL,150));
    }
    /* title bar: icon chip + title left, controls right */
    draw_app_icon(w->type,w->x+10,w->y+7,26);
    int title_max=w->w-170;
    draw_ui_text_clip(w->x+46,w->y+12,F_BOLD,w->title,
                      focused?COL_TEXT:COL_DIM,title_max);
    if(w->type==APP_WASM){
        char buf[32];
        snprintf(buf,sizeof buf,"cell %d",w->owner_pid);
        int tw2=ui_text_width(F_BOLD,w->title);
        int tx=w->x+46+tw2+12;
        if(tw2<title_max&&tx<w->x+w->w-170)
            draw_ui_text_clip(tx,w->y+14,F_CAP,buf,COL_DIM,
                              w->x+w->w-130-tx);
    }
    if(focused){
        int hw=(w->w-32)/2;
        fill_rect(w->x+16,w->y+TITLE_H-1,hw,1,
                  blend_color(accent_color,COL_PANEL,120));
        fill_rect(w->x+16+hw,w->y+TITLE_H-1,hw,1,
                  blend_color(TH->glow,COL_PANEL,110));
    } else
        fill_rect(w->x+16,w->y+TITLE_H-1,w->w-32,1,COL_EDGE);
    for(int i=0;i<3;i++){               /* minimize, maximize, close */
        int bx=w->x+w->w-96+i*32,by=w->y+6;
        int hover=point_in(mouse_x,mouse_y,bx,by,28,28);
        glass_fill(bx,by,28,28,14,
                   hover?(i==2?COL_RED:
                          i==1?surf_selected():surf_hover())
                        :COL_PANEL);
        border_rounded(bx,by,28,28,14,
                       hover&&i==2?COL_RED:
                       hover?edge_hi():COL_EDGE);
        u32 fg=i==2&&hover?0xFFFFFF:focused?COL_TEXT:COL_DIM;
        int icon=i==0?ICON_MINUS:
                 i==1?(w->maximized?ICON_MAXIMIZE:ICON_SQUARE):ICON_X;
        draw_icon(icon,bx+8,by+8,12,fg);
    }
    int cx,cy,cw,ch;
    content_rect(w,&cx,&cy,&cw,&ch);
    clip_set(w->x+2,w->y+TITLE_H,w->w-4,w->h-TITLE_H-2);
    draw_app_content(w,cx,cy,cw,ch);
    clip_reset();
    if(!focused)                        /* depth: recede unfocused */
        fill_rounded_alpha(w->x,w->y,w->w,w->h,16,COL_BG_BOT,
                           TH->light?10:22);
    if(age<14)                          /* fade-in veil */
        fill_rounded_alpha(w->x,w->y,w->w,w->h,16,COL_BG_BOT,
                           (int)(14-age)*10);
    if(!w->maximized&&focused)          /* resize grip: 2x2 dot grid */
        for(int i=0;i<4;i++)
            draw_circle(w->x+w->w-12+(i&1)*5,w->y+w->h-12+(i>>1)*5,
                        1,COL_DIM,1);
    w->y-=dy;
}
static void launcher_geometry(int*x,int*y,int*pw,int*ph){
    *pw=640; *ph=528;
    if(*pw>(int)scr_w-48) *pw=(int)scr_w-48;
    if(*ph>WORK_BOT-TOP_H-24) *ph=WORK_BOT-TOP_H-24;
    *x=((int)scr_w-*pw)/2;
    *y=TOP_H+44;
}
#define LAUNCH_GRID_Y 116
#define LAUNCH_CELL_H 104
static int launcher_cell_w(int pw){ return (pw-48)/5; }
static void GUI_COLD draw_launcher(void){
    int x,y,pw,ph;
    launcher_geometry(&x,&y,&pw,&ph);
    u32 lage=ticks-launcher_anim_tick;
    if(lage<12) y+=(int)(12-lage)*6/12; /* rise-in */
    fill_rect_alpha(0,0,scr_w,scr_h,0x000000,TH->light?64:110);
    soft_shadow(x,y,pw,ph,18,1);
    glass_panel(x,y,pw,ph,18,glass_surf());
    draw_logo(x+40,y+36,13);
    draw_ui_text(x+64,y+22,F_TITLE,"Applications",COL_TEXT);
    draw_ui_text(x+64,y+48,F_CAP,"Native and WASM applications",
                 COL_DIM);
    input_box_icon(x+24,y+72,pw-48,launcher_query,"Search applications",1,ICON_SEARCH);
    int shown=0,first_match=-1;
    for(int i=0;i<APP_WASM;i++){
        if(launcher_query_len&&!strcasestr(app_titles[i],launcher_query)&&
           !strcasestr(app_names[i],launcher_query))
            continue;
        if(first_match<0) first_match=i;
        int cell=launcher_cell_w(pw);
        int gx=x+24+(shown%5)*cell;
        int gy=y+LAUNCH_GRID_Y+(shown/5)*LAUNCH_CELL_H;
        int hover=point_in(mouse_x,mouse_y,gx,gy,cell,LAUNCH_CELL_H-8);
        int selected=(i==first_match&&launcher_query_len>0);
        int ksel=(shown==launcher_sel);
        if(selected){
            glass_panel(gx+4,gy,cell-8,LAUNCH_CELL_H-8,12,
                        surf_selected());
            border_rounded(gx+4,gy,cell-8,LAUNCH_CELL_H-8,12,
                           accent_color);
        } else if(hover||ksel){
            glass_panel(gx+4,gy,cell-8,LAUNCH_CELL_H-8,12,
                        surf_hover());
            if(ksel) border_rounded(gx+4,gy,cell-8,LAUNCH_CELL_H-8,12,
                                    edge_hi());
        }
        draw_app_icon(i,gx+(cell-52)/2,gy+12,52);
        if(win_by_type(i)){             /* running badge */
            draw_circle(gx+cell/2+24,gy+14,5,COL_PANEL,1);
            draw_circle(gx+cell/2+24,gy+14,3,accent_color,1);
        }
        int tw=ui_text_width(F_CAP,app_titles[i]);
        draw_ui_text_clip(gx+(cell-tw)/2,gy+72,F_CAP,app_titles[i],
                          hover||selected?COL_TEXT:COL_DIM,cell-8);
        shown++;
    }
    int wy=y+LAUNCH_GRID_Y+2*LAUNCH_CELL_H+8;
    fill_rect(x+24,wy,pw-48,1,COL_EDGE);
    draw_ui_text(x+24,wy+12,F_BOLD,"WASM applications",COL_TEXT);
    wy+=40;
    int wshown=0;
    int bw=(pw-48-24)/4;
    for(int i=0;i<wasm_app_count&&wshown<12;i++){
        if(launcher_query_len&&!strcasestr(wasm_apps[i].name,launcher_query))
            continue;
        int bx=x+24+(wshown%4)*(bw+8);
        int by=wy+(wshown/4)*40;
        if(by+32>y+ph-40) break;
        draw_button(bx,by,bw,32,wasm_apps[i].name,0);
        wshown++;
    }
    if(!shown&&!wshown)
        draw_ui_text(x+24,y+LAUNCH_GRID_Y+16,F_BODY,
                     "Nothing matches that search",COL_DIM);
    draw_ui_text(x+24,y+ph-28,F_CAP,
                 "Esc closes. WASM apps run in isolated cells.",
                 COL_DIM);
    if(lage<12)
        fill_rounded_alpha(x,y,pw,ph,18,COL_BG_BOT,(int)(12-lage)*9);
}
/* Wallpaper: vertical gradient + two soft colour glows (accent
 * top-right, glow bottom-left, like the site hero), rendered once
 * into a cache per theme/size/style; frames just copy rows. */
#define WALL_CACHE_H 800
static u32 wall_cache[GUI_MAX_W*WALL_CACHE_H];
static int wall_key_theme=-1,wall_key_style=-1;
static u32 wall_key_w,wall_key_h,wall_key_accent;
static int isqrt_i(int v){
    int r=0;
    while((r+1)*(r+1)<=v) r++;
    return r;
}
static void GUI_COLD_NOINLINE wall_render(void){
    for(u32 yy=0;yy<scr_h;yy++){
        u32 c=blend_color(COL_BG_BOT,COL_BG_TOP,
                          scr_h>1?(int)(yy*255/(scr_h-1)):0);
        u32*row=&wall_cache[yy*scr_w];
        for(u32 xx=0;xx<scr_w;xx++) row[xx]=c;
    }
    struct { int cx,cy,r; u32 col; int peak; } glows[2]={
        {(int)scr_w*84/100,-(int)scr_h/8,(int)scr_w*46/100,
         accent_color,TH->light?30:52},
        {(int)scr_w*8/100,(int)scr_h*104/100,(int)scr_w*40/100,
         TH->glow,TH->light?22:38},
    };
    for(int g=0;g<2;g++){
        int r=glows[g].r;
        for(int yy=0;yy<(int)scr_h;yy++){
            int dy=yy-glows[g].cy;
            if(dy>r||dy<-r) continue;
            int half=isqrt_i(r*r-dy*dy);
            int x0=glows[g].cx-half,x1=glows[g].cx+half;
            if(x0<0) x0=0;
            if(x1>(int)scr_w) x1=(int)scr_w;
            u32*row=&wall_cache[yy*scr_w];
            for(int xx=x0;xx<x1;xx++){
                int dx=xx-glows[g].cx;
                int d2=dx*dx+dy*dy;
                int a=glows[g].peak*(r*r-d2)/(r*r);
                if(a>0) row[xx]=blend_color(glows[g].col,row[xx],a);
            }
        }
    }
    if(wallpaper_style==1){
        u32 line=blend_color(COL_EDGE,COL_BG_BOT,TH->light?48:56);
        for(int x=40;x<(int)scr_w;x+=40)
            for(u32 yy=TOP_H;yy<scr_h;yy++) wall_cache[yy*scr_w+x]=line;
        for(int y=TOP_H+40;y<(int)scr_h;y+=40)
            for(u32 xx=0;xx<scr_w;xx++) wall_cache[y*scr_w+xx]=line;
    }
    wall_key_theme=theme_idx; wall_key_style=wallpaper_style;
    wall_key_w=scr_w; wall_key_h=scr_h; wall_key_accent=accent_color;
}
static void draw_wallpaper(void){
    if(scr_h>WALL_CACHE_H){             /* tall display: gradient */
        for(u32 yy=0;yy<scr_h;yy++){
            u32 c=blend_color(COL_BG_BOT,COL_BG_TOP,
                              (int)(yy*255/(scr_h-1)));
            u32*row=&backbuffer[yy*scr_w];
            for(u32 xx=0;xx<scr_w;xx++) row[xx]=c;
        }
        return;
    }
    if(wall_key_theme!=theme_idx||wall_key_style!=wallpaper_style||
       wall_key_w!=scr_w||wall_key_h!=scr_h||
       wall_key_accent!=accent_color)
        wall_render();
    for(u32 yy=0;yy<scr_h;yy++)
        memcpy(&backbuffer[yy*scr_w],&wall_cache[yy*scr_w],
               scr_w*4);
}
static void draw_tooltip(int cx,int top_y,const char*label){
    int tw=ui_text_width(F_CAP,label)+20;
    int x=cx-tw/2,y=top_y-36;
    if(x<8) x=8;
    if(x+tw>(int)scr_w-8) x=scr_w-8-tw;
    soft_shadow(x,y,tw,28,14,0);
    glass_panel(x,y,tw,28,14,glass_surf());
    draw_ui_text(x+10,y+7,F_CAP,label,COL_TEXT);
}
static void draw_desktop_gui(void){
    clip_reset();
    draw_wallpaper();
    int hh,mm,ss,dd,mo,yy;
    rtc_now(&hh,&mm,&ss,&dd,&mo,&yy);
    /* empty desktop: the site hero - chip, kinetic headline,
     * one glass Ask pill. Nothing else competes. */
    if(window_count()==0&&!launcher_open){
        int px,py,pw2,ph2;
        ask_pill_rect(&px,&py,&pw2,&ph2);
        const char*chip=lang_ne?"Noema - intention-native OS":
                                "AN INTENTION-NATIVE OPERATING SYSTEM";
        int chw=ui_text_width(F_CAP,chip)+44;
        int chx=((int)scr_w-chw)/2,chy=(int)scr_h*20/100;
        glass_panel(chx,chy,chw,30,14,glass_surf());
        draw_circle(chx+20,chy+15,4,COL_GREEN,1);
        draw_ui_text(chx+34,chy+8,F_CAP,chip,COL_DIM);
        const char*l1=lang_ne?"आशय भन्नुहोस्.":"State an intention.";
        const char*l2=lang_ne?"एप होइन.":"Not an app.";
        int w1=ui_text_width(F_DISP,l1),w2=ui_text_width(F_DISP,l2);
        int hx=((int)scr_w-(w1>w2?w1:w2))/2;
        draw_ui_text(hx,chy+48,F_DISP,l1,COL_TEXT);
        /* accent run into glow, per character */
        int pen=hx;
        if(lang_ne) draw_ui_text(hx,chy+94,F_DISP,l2,accent_color);
        for(const char*q=lang_ne?"":l2;*q;q++){
            char one[2]={*q,0};
            int t=w2?((pen-hx)*255/w2):0;
            draw_ui_text(pen,chy+94,F_DISP,one,
                         blend_color(TH->glow,accent_color,t));
            pen+=ui_text_width(F_DISP,one);
        }
        const char*sub=lang_ne?
            "Noema ले योजना खुला रूपमा बनाउँछ, अनुमति जाँच गर्छ.":
            "Noema plans in the open, checks permissions, and acts "
            "inside bounds you grant.";
        draw_ui_text(((int)scr_w-ui_text_width(F_BODY,sub))/2,
                     chy+150,F_BODY,sub,COL_DIM);
        int hover=point_in(mouse_x,mouse_y,px,py,pw2,ph2);
        soft_shadow(px,py,pw2,ph2,24,1);
        glass_panel(px,py,pw2,ph2,24,glass_surf());
        if(hover) border_rounded(px,py,pw2,ph2,24,accent_color);
        draw_icon(ICON_AI,px+22,py+18,16,accent_color);
        draw_ui_text(px+50,py+19,F_BODY,
                     lang_ne?"Noema लाई सोध्नुहोस्":"Ask Noema - state an intention",
                     COL_DIM);
        draw_circle(px+pw2-28,py+26,15,accent_color,1);
        draw_ui_text(px+pw2-33,py+19,F_BOLD,">",accent_on());
    }
    if(icons_visible){
        for(int i=0;i<4;i++){
            int x,y;
            desktop_icon_rect(i,&x,&y);
            int type=desktop_icon_types[i];
            int hover=point_in(mouse_x,mouse_y,x,y,88,88);
            if(hover||selected_desktop_icon==i){
                soft_shadow(x,y-6,88,88,14,0);
                glass_panel(x,y-6,88,88,14,glass_surf());
                if(selected_desktop_icon==i)
                    border_rounded(x,y-6,88,88,14,accent_color);
            }
            draw_app_icon(type,x+24,y-(hover?3:0),40);
            const char*label=lang_ne?app_titles_ne[type]:app_titles[type];
            int tw=ui_text_width(F_CAP,label);
            draw_ui_text(x+(88-tw)/2+1,y+49,F_CAP,label,
                         blend_color(TH->shadow,COL_BG_BOT,140));
            draw_ui_text(x+(88-tw)/2,y+48,F_CAP,label,COL_TEXT);
        }
    }
    /* windows in z order */
    for(int pass=0;pass<MAX_WINDOWS;pass++){
        struct window*best=NULL;
        for(int i=0;i<MAX_WINDOWS;i++){
            struct window*w=&windows[i];
            if(!w->used||w->minimized) continue;
            int rank=0;
            for(int j=0;j<MAX_WINDOWS;j++)
                if(windows[j].used&&!windows[j].minimized&&
                   windows[j].z<w->z)
                    rank++;
            if(rank==pass) best=w;
        }
        if(best) draw_window_frame(best);
    }
    if(ghost.w&&ticks-ghost.start<16){  /* close: shrink + fade */
        int age=(int)(ticks-ghost.start);
        int inset=age*3;
        fill_rounded_alpha(ghost.x+inset,ghost.y+inset/2,
                           ghost.w-2*inset,ghost.h-inset,16,
                           COL_PANEL,190-age*11);
        border_rounded(ghost.x+inset,ghost.y+inset/2,
                       ghost.w-2*inset,ghost.h-inset,16,COL_EDGE);
        draw_ui_text_clip(ghost.x+inset+20,ghost.y+inset/2+14,
                          F_BOLD,ghost.title,
                          blend_color(COL_TEXT,COL_BG_BOT,190-age*11),
                          ghost.w-2*inset-40);
    }
    /* floating glass top bar, like the site nav pill */
    soft_shadow(16,8,(int)scr_w-32,38,18,0);
    glass_panel(16,8,(int)scr_w-32,38,18,glass_surf());
    draw_logo(40,27,9);
    draw_ui_text(56,19,F_BOLD,"Noema",COL_TEXT);
    draw_circle(56+ui_text_width(F_BOLD,"Noema")+4,31,2,
                accent_color,1);
    struct window*fw=win_by_id(focus_id);
    if(fw){
        int div_x=56+ui_text_width(F_BOLD,"Noema")+18;
        fill_rect(div_x,18,1,18,COL_EDGE);
        draw_ui_text_clip(div_x+14,20,F_BODY,fw->title,COL_DIM,320);
    }
    char clockbuf[64];
    static const char*wd3[7]={"Sun","Mon","Tue","Wed","Thu","Fri","Sat"};
    static const char*mo3[12]={"Jan","Feb","Mar","Apr","May","Jun",
                               "Jul","Aug","Sep","Oct","Nov","Dec"};
    if(seconds_visible)
        snprintf(clockbuf,sizeof clockbuf,"%s %d %s   %02d:%02d:%02d",
                 wd3[weekday_of(yy,mo,dd)],dd,
                 mo3[(mo>=1&&mo<=12)?mo-1:0],hh,mm,ss);
    else
        snprintf(clockbuf,sizeof clockbuf,"%s %d %s   %02d:%02d",
                 wd3[weekday_of(yy,mo,dd)],dd,
                 mo3[(mo>=1&&mo<=12)?mo-1:0],hh,mm);
    int clock_x=(int)scr_w-36-ui_text_width(F_BODY,clockbuf);
    draw_ui_text(clock_x,20,F_BODY,clockbuf,COL_TEXT);
    /* status dots only; labels appear as tooltips on hover */
    struct net_status nst;
    int net_ok=net_status_cached(&nst)==0&&nst.dhcp_state>=2;
    int ai_ok=ai_service_pid()>=0;
    int dot2_x=clock_x-34,dot1_x=clock_x-62;
    topbar_clock_x=clock_x;
    draw_icon(ICON_AI,dot1_x-8,19,16,
              ai_ok?COL_DIM:COL_RED);
    draw_icon(ICON_WIFI,dot2_x-8,19,16,
              net_ok?COL_DIM:COL_AMBER);
    /* sensor indicators: lit ONLY while a session is live (grant
     * alone never lights them); click a live dot to stop it */
    {
        static const char*snames[3]={"Microphone","Camera","Screen"};
        static const u32 srights[3]={RIGHT_MIC,RIGHT_CAMERA,RIGHT_SCREEN};
        u32 live=sensor_active_mask();
        for(int i=0;i<3;i++){
            int sx=dot1_x-34-i*28;
            int on=(live&srights[i])!=0;
            if(on){
                draw_circle(sx,27,6,COL_RED,1);
                draw_circle(sx,27,2,0xFFFFFF,1);
            }
            if(point_in(mouse_x,mouse_y,sx-12,0,24,TOP_H)){
                char tip[64];
                snprintf(tip,sizeof tip,"%s %s",snames[i],
                         on?"live - click to stop":"off");
                draw_tooltip(sx,TOP_H+36,tip);
            }
        }
    }
    if(point_in(mouse_x,mouse_y,dot1_x-12,0,24,TOP_H))
        draw_tooltip(dot1_x,TOP_H+36,
                     ai_ok?"AI service ready":"AI service unavailable");
    else if(point_in(mouse_x,mouse_y,dot2_x-12,0,24,TOP_H))
        draw_tooltip(dot2_x,TOP_H+36,
                     net_ok?"Network connected":"Network connecting");
    /* floating glass dock: hover lift + neighbour magnification */
    int dx,dy,dw;
    dock_rect(&dx,&dy,&dw);
    soft_shadow(dx,dy,dw,DOCK_H,20,1);
    glass_panel(dx,dy,dw,DOCK_H,20,glass_surf());
    {
        int lx,ly;
        dock_launcher_rect(&lx,&ly);
        int hover=point_in(mouse_x,mouse_y,lx,ly,DOCK_ICON,DOCK_ICON);
        int lift=hover?6:0;
        if(hover) soft_shadow(lx,ly-lift,DOCK_ICON,DOCK_ICON,12,0);
        glass_panel(lx,ly-lift,DOCK_ICON,DOCK_ICON,12,
                    launcher_open?surf_selected():COL_PANEL2);
        if(launcher_open)
            border_rounded(lx,ly-lift,DOCK_ICON,DOCK_ICON,12,
                           accent_color);
        draw_icon(ICON_LAUNCHER,lx+10,ly+11-lift,20,
                  blend_color(0x000000,COL_PANEL2,100));
        draw_icon(ICON_LAUNCHER,lx+10,ly+10-lift,20,
                  launcher_open?accent_color:COL_TEXT);
        if(hover) draw_tooltip(lx+20,dy,"Applications");
        fill_rect(lx+DOCK_ICON+8,dy+12,1,DOCK_H-24,COL_EDGE);
    }
    for(int i=0;i<APP_WASM;i++){
        int x,y;
        dock_icon_rect(i,&x,&y);
        struct window*w=win_by_type(i);
        int hover=(hover_dock==i);
        int near=hover_dock>=0&&(i==hover_dock-1||i==hover_dock+1);
        int size=hover?46:near?43:DOCK_ICON;
        int lift=hover?8:near?3:0;
        int ix=x-(size-DOCK_ICON)/2,iy=y-lift-(size-DOCK_ICON);
        if(hover){
            soft_shadow(ix-3,iy-3,size+6,size+6,14,0);
            glass_panel(ix-3,iy-3,size+6,size+6,14,surf_hover());
            border_rounded(ix-3,iy-3,size+6,size+6,14,accent_color);
        }
        draw_app_icon(i,ix,iy,size);
        if(w){
            int live=w->id==focus_id&&!w->minimized;
            if(live)
                fill_rounded(x+DOCK_ICON/2-7,dy+DOCK_H-6,14,3,1,
                             accent_color);
            else
                draw_circle(x+DOCK_ICON/2,dy+DOCK_H-5,2,COL_DIM,1);
        }
        if(hover) draw_tooltip(x+DOCK_ICON/2,dy-6,app_titles[i]);
    }
    if(launcher_open) draw_launcher();
    /* notifications: bottom-right above the dock, at most two */
    for(int i=0;i<2;i++){
        if(!toasts[i].text[0]||ticks>toasts[i].expiry) continue;
        int tw=ui_text_width(F_BODY,toasts[i].text)+88;
        if(tw>400) tw=400;
        int x=(int)scr_w-tw-16,y=WORK_BOT-52-i*48;
        soft_shadow(x,y,tw,42,14,1);
        glass_panel(x,y,tw,42,14,glass_surf());
        fill_rect(x+14,y+1,36,1,blend_color(TH->glow,COL_PANEL,160));
        draw_icon(ICON_BELL,x+14,y+12,16,accent_color);
        draw_ui_text_clip(x+40,y+12,F_BODY,toasts[i].text,COL_TEXT,tw-72);
        draw_icon(ICON_X,x+tw-26,y+13,14,COL_DIM);
    }
    /* cursor: soft shadow, white body, dark outline */
    static const char*arrow[18]={
        "X...........","XX..........","XWX.........","XWWX........",
        "XWWWX.......","XWWWWX......","XWWWWWX.....","XWWWWWWX....",
        "XWWWWWWWX...","XWWWWXXXX...","XWWXWWX.....","XWX.XWWX....",
        "XX..XWWX....","X....XWWX...","......XWWX..","......XWWX..",
        ".......XX...","............"
    };
    for(int j=0;j<18;j++) for(int i=0;i<12;i++)
        if(arrow[j][i]!='.')
            fill_rect_alpha(mouse_x+i+2,mouse_y+j+3,1,1,TH->shadow,90);
    for(int j=0;j<18;j++) for(int i=0;i<12;i++){
        char c=arrow[j][i];
        if(c=='X') px(mouse_x+i,mouse_y+j,0x10131F);
        else if(c=='W') px(mouse_x+i,mouse_y+j,ICON_FG);
    }
    /* blit backbuffer to framebuffer */
    for(u32 yy=0;yy<scr_h;yy++){
        volatile u32*dst=&fb[yy*fb_pitch];
        u32*src=&backbuffer[yy*scr_w];
        for(u32 xx=0;xx<scr_w;xx++) dst[xx]=src[xx];
    }
    frames_drawn++;
    fps_count++;
    if(ticks-fps_window_start>=100){
        fps_value=fps_count;
        fps_count=0;
        fps_window_start=ticks;
    }
}

/* ---------------- mouse / keyboard handling ---------------- */
static void GUI_COLD launcher_click(int x,int y){
    int lx,ly,pw,ph;
    launcher_geometry(&lx,&ly,&pw,&ph);
    if(!point_in(x,y,lx,ly,pw,ph)){ launcher_open=0; dirty=1; return; }
    int shown=0;
    for(int i=0;i<APP_WASM;i++){
        if(launcher_query_len&&!strcasestr(app_titles[i],launcher_query)&&
           !strcasestr(app_names[i],launcher_query))
            continue;
        int cell=launcher_cell_w(pw);
        int gx=lx+24+(shown%5)*cell;
        int gy=ly+LAUNCH_GRID_Y+(shown/5)*LAUNCH_CELL_H;
        if(point_in(x,y,gx,gy,cell,LAUNCH_CELL_H-8)){
            launcher_open=0;
            launch_app(i);
            return;
        }
        shown++;
    }
    int wy=ly+LAUNCH_GRID_Y+2*LAUNCH_CELL_H+8+40;
    int bw=(pw-48-24)/4;
    int wshown=0;
    for(int i=0;i<wasm_app_count&&wshown<12;i++){
        if(launcher_query_len&&!strcasestr(wasm_apps[i].name,launcher_query))
            continue;
        int bx=lx+24+(wshown%4)*(bw+8);
        int by=wy+(wshown/4)*40;
        if(point_in(x,y,bx,by,bw,32)){
            launcher_open=0;
            int pid=wasm_launch_named(wasm_apps[i].name);
            if(pid<0){
                char msg[80];
                snprintf(msg,sizeof msg,"%s could not start",
                         wasm_apps[i].name);
                gui_notify(msg);
            }
            dirty=1;
            return;
        }
        wshown++;
    }
}
static void mouse_press(int x,int y,int button){
    if(button!=1){
        struct window*w=top_window_at(x,y);
        if(w&&w->type==APP_WASM){
            int cx,cy,cw,ch;
            content_rect(w,&cx,&cy,&cw,&ch);
            if(point_in(x,y,cx,cy,cw,ch))
                wasm_event_push(w,1,x-cx,y-cy,button,0);
        }
        return;
    }
    if(launcher_open){ launcher_click(x,y); return; }
    for(int i=0;i<2;i++){               /* toast close affordance */
        if(!toasts[i].text[0]||ticks>toasts[i].expiry) continue;
        int tw=ui_text_width(F_BODY,toasts[i].text)+88;
        if(tw>400) tw=400;
        int tx=(int)scr_w-tw-16,ty=WORK_BOT-52-i*48;
        if(point_in(x,y,tx+tw-32,ty+8,24,24)){
            toasts[i].text[0]=0;
            dirty=1;
            return;
        }
    }
    /* dock sits above windows */
    {
        int dx,dy,dw;
        dock_rect(&dx,&dy,&dw);
        if(point_in(x,y,dx,dy,dw,DOCK_H)){
            int lx,ly;
            dock_launcher_rect(&lx,&ly);
            if(point_in(x,y,lx,ly,DOCK_ICON,DOCK_ICON)){
                launcher_open=1; launcher_anim_tick=ticks; launcher_sel=0;
                launcher_query[0]=0; launcher_query_len=0;
                dirty=1;
                return;
            }
            for(int i=0;i<APP_WASM;i++){
                int ix,iy;
                dock_icon_rect(i,&ix,&iy);
                if(point_in(x,y,ix,iy,DOCK_ICON,DOCK_ICON)){
                    struct window*w=win_by_type(i);
                    if(w&&w->id==focus_id&&!w->minimized){
                        w->minimized=1;
                        focus_id=-1;
                        dirty=1;
                    } else launch_app(i);
                    return;
                }
            }
            return;
        }
    }
    if(y<TOP_H){
        static const u32 srights[3]={RIGHT_MIC,RIGHT_CAMERA,RIGHT_SCREEN};
        u32 live=sensor_active_mask();
        for(int i=0;i<3;i++){
            int sx=topbar_clock_x-62-34-i*28;
            if(!point_in(x,y,sx-12,0,24,TOP_H)) continue;
            if(live&srights[i]){
                sensor_stop(srights[i]);
                gui_notify("Sensor session stopped");
            }else{
                struct window*ai=launch_app(APP_AI);
                if(ai) ai->ai_tab=1;
            }
            dirty=1;
            return;
        }
        return;
    }
    struct window*w=top_window_at(x,y);
    if(!w){
        if(window_count()==0){
            int px,py,pw,ph;
            ask_pill_rect(&px,&py,&pw,&ph);
            if(point_in(x,y,px,py,pw,ph)){
                launch_app(APP_AI);
                return;
            }
        }
        if(icons_visible){
            for(int i=0;i<4;i++){
                int ix,iy;
                desktop_icon_rect(i,&ix,&iy);
                if(point_in(x,y,ix,iy,88,88)){
                    if(last_click_id==100+i&&ticks-last_click_tick<45){
                        launch_app(desktop_icon_types[i]);
                        last_click_id=-1;
                        selected_desktop_icon=-1;
                    } else {
                        last_click_id=100+i;
                        last_click_tick=ticks;
                        selected_desktop_icon=i;
                        dirty=1;
                    }
                    return;
                }
            }
        }
        selected_desktop_icon=-1;
        focus_id=-1;
        dirty=1;
        return;
    }
    focus_window(w->id);
    /* window controls: minimize, maximize, close */
    for(int i=0;i<3;i++){
        int bx=w->x+w->w-96+i*32,by=w->y+6;
        if(point_in(x,y,bx,by,28,28)){
            if(i==2){
                if(w->type==APP_WASM)
                    wasm_event_push(w,4,0,0,0,0);
                close_window(w->id);
            } else if(i==1) toggle_maximize(w);
            else {
                w->minimized=1;
                focus_id=-1;
                dirty=1;
            }
            return;
        }
    }
    if(point_in(x,y,w->x+w->w-18,w->y+w->h-18,18,18)&&!w->maximized){
        drag_id=w->id; drag_mode=2;
        drag_off_x=x-w->x; drag_off_y=y-w->y;
        return;
    }
    if(y<w->y+TITLE_H){
        if(last_click_id==w->id&&ticks-last_click_tick<45){
            toggle_maximize(w);
            last_click_id=-1;
            return;
        }
        last_click_id=w->id;
        last_click_tick=ticks;
        if(!w->maximized){
            drag_id=w->id; drag_mode=1;
            drag_off_x=x-w->x; drag_off_y=y-w->y;
        }
        return;
    }
    int cx,cy,cw,ch;
    content_rect(w,&cx,&cy,&cw,&ch);
    if(point_in(x,y,cx,cy,cw,ch))
        app_click(w,x-cx,y-cy,cw,ch,button);
}
static void mouse_release(int x,int y,int button){
    if(drag_id>=0&&button==1){ drag_id=-1; dirty=1; return; }
    struct window*w=top_window_at(x,y);
    if(w&&w->type==APP_WASM){
        int cx,cy,cw,ch;
        content_rect(w,&cx,&cy,&cw,&ch);
        if(point_in(x,y,cx,cy,cw,ch))
            wasm_event_push(w,2,x-cx,y-cy,button,0);
    }
}
static void process_mouse(struct in_event*e){
    mouse_rem_x+=e->dx*mouse_speed;
    mouse_rem_y+=e->dy*mouse_speed;
    int mx=mouse_rem_x/2,my=mouse_rem_y/2;
    mouse_rem_x-=mx*2; mouse_rem_y-=my*2;
    mouse_x+=mx; mouse_y+=my;
    if(mouse_x<0)mouse_x=0;
    if(mouse_y<0)mouse_y=0;
    if(mouse_x>=(int)scr_w)mouse_x=scr_w-1;
    if(mouse_y>=(int)scr_h)mouse_y=scr_h-1;
    hover_dock=-1;
    for(int i=0;i<APP_WASM;i++){
        int ix,iy;
        dock_icon_rect(i,&ix,&iy);
        if(point_in(mouse_x,mouse_y,ix,iy,DOCK_ICON,DOCK_ICON))
            hover_dock=i;
    }
    if(drag_id>=0){
        struct window*w=win_by_id(drag_id);
        if(w&&drag_mode==1){
            w->x=mouse_x-drag_off_x;
            w->y=mouse_y-drag_off_y;
            if(w->x<0) w->x=0;
            if(w->y<TOP_H) w->y=TOP_H;
            if(w->x+w->w>(int)scr_w) w->x=scr_w-w->w;
            if(w->y+w->h>WORK_BOT) w->y=WORK_BOT-w->h;
        } else if(w&&drag_mode==2){
            w->w=mouse_x-w->x+8;
            w->h=mouse_y-w->y+8;
            if(w->w<320)w->w=320;
            if(w->h<240)w->h=240;
            if(w->x+w->w>(int)scr_w) w->w=scr_w-w->x-4;
            if(w->y+w->h>WORK_BOT) w->h=WORK_BOT-w->y-4;
        }
    } else if(e->buttons&1){
        struct window*w=top_window_at(mouse_x,mouse_y);
        if(w&&w->type==APP_WASM){
            int cx,cy,cw,ch;
            content_rect(w,&cx,&cy,&cw,&ch);
            if(point_in(mouse_x,mouse_y,cx,cy,cw,ch))
                wasm_event_push(w,5,mouse_x-cx,mouse_y-cy,1,0);
        }
    }
    int pressed=e->buttons&~mouse_prev_buttons;
    int released=mouse_prev_buttons&~e->buttons;
    mouse_buttons=e->buttons;
    mouse_prev_buttons=e->buttons;
    for(int b=1;b<=4;b<<=1){
        if(pressed&b) mouse_press(mouse_x,mouse_y,b);
        if(released&b) mouse_release(mouse_x,mouse_y,b);
    }
    dirty=1;
}
static void cycle_focus(void){
    int best_id=-1,best_z=0x7FFFFFFF;
    struct window*fw=win_by_id(focus_id);
    int cur_z=fw?fw->z:0;
    for(int i=0;i<MAX_WINDOWS;i++){
        struct window*w=&windows[i];
        if(!w->used||w->minimized) continue;
        if(w->z>cur_z&&w->z<best_z){ best_z=w->z; best_id=w->id; }
    }
    if(best_id<0){
        best_z=0x7FFFFFFF;
        for(int i=0;i<MAX_WINDOWS;i++){
            struct window*w=&windows[i];
            if(w->used&&!w->minimized&&w->z<best_z){
                best_z=w->z; best_id=w->id;
            }
        }
    }
    if(best_id>=0) focus_window(best_id);
}
static void process_key(struct in_event*e){
    int ch=e->ch,code=e->code,mods=e->mods;
    if((mods&4)&&ch=='\t'){ cycle_focus(); return; }
    if((mods&4)&&code==0x113){          /* Alt+F4 */
        if(focus_id>=0) close_window(focus_id);
        return;
    }
    if((mods&6)==6&&ch==20){ launch_app(APP_TERMINAL); return; }
    if((mods&6)==6&&ch==1){ launch_app(APP_AI); return; }
    if(code==0x120){                    /* super key */
        launcher_open=!launcher_open;
        launcher_anim_tick=ticks;
        dirty=1;
        return;
    }
    if(code==0x11A){                    /* F11 */
        struct window*w=win_by_id(focus_id);
        if(w) toggle_maximize(w);
        return;
    }
    if(launcher_open){
        if(ch==27){ launcher_open=0; dirty=1; return; }
        if(code==0x103||code==0x104||code==0x101||code==0x102){
            int d=code==0x103?-1:code==0x104?1:code==0x101?-5:5;
            launcher_sel+=d;
            if(launcher_sel<0) launcher_sel=0;
            if(launcher_sel>APP_WASM-1) launcher_sel=APP_WASM-1;
            dirty=1;
            return;
        }
        if(ch=='\n'){
            int shown_idx=0;
            for(int i=0;i<APP_WASM;i++){
                if(!launcher_query_len||strcasestr(app_titles[i],launcher_query)||
                   strcasestr(app_names[i],launcher_query)){
                    if(shown_idx==launcher_sel||launcher_query_len){
                        launcher_open=0;
                        launch_app(i);
                        return;
                    }
                    shown_idx++;
                }
            }
            for(int i=0;i<wasm_app_count;i++){
                if(strcasestr(wasm_apps[i].name,launcher_query)){
                    launcher_open=0;
                    wasm_launch_named(wasm_apps[i].name);
                    return;
                }
            }
            return;
        }
        text_input_key(launcher_query,&launcher_query_len,
                       sizeof launcher_query,ch,code,-1);
        launcher_sel=0;
        return;
    }
    struct window*w=win_by_id(focus_id);
    if(!w&&ch&&ch!=27){
        w=launch_app(APP_TERMINAL);
        if(w) app_key(w,ch,code,mods);
    } else if(w) app_key(w,ch,code,mods);
    dirty=1;
}
static void cleanup_dead_windows(void){
    for(int i=0;i<MAX_WINDOWS;i++){
        struct window*w=&windows[i];
        if(!w->used||w->type!=APP_WASM) continue;
        int owner=w->owner_pid;
        if(owner<0||owner>=MAX_TASKS||
           tasks[owner].state==TASK_DEAD||
           tasks[owner].state==TASK_UNUSED){
            char msg[80];
            snprintf(msg,sizeof msg,"WASM window '%s' closed (cell ended)",
                     w->title);
            close_window(w->id);
            gui_notify(msg);
        }
    }
}

void gui_task(void*arg){
    (void)arg;
    gui_pid=current_task?current_task->id:-1;
    fps_window_start=ticks;
    for(;;){
        usb_poll();
        virtio_tablet_poll();
        struct in_event e;
        int had=0;
        while(inq_pop(&e)){
            had=1;
            if(e.type==1) process_mouse(&e);
            else if(e.type==3){
                mouse_x=e.dx*(int)scr_w/32768;
                mouse_y=e.dy*(int)scr_h/32768;
                struct in_event rel=e;
                rel.type=1; rel.dx=0; rel.dy=0;
                process_mouse(&rel);
            }
            else process_key(&e);
        }
        cleanup_dead_windows();
        if(win_by_type(APP_BROWSER)){
            browser_pump();
            if((ticks%15)==0) dirty=1;
        }
        struct window*ai=win_by_type(APP_AI);
        if(ai) ai_poll(ai);
        if(ticks-last_second_tick>=100){
            last_second_tick=ticks;
            dirty=1;
        }
        struct window*mon=win_by_type(APP_MONITOR);
        if(mon&&!mon->minimized&&(ticks%25)==0) dirty=1;
        struct window*term=win_by_type(APP_TERMINAL);
        if(term&&!term->minimized&&(ticks%10)==0) dirty=1;
        if(ghost.w&&ticks-ghost.start<16) dirty=1;
        if(launcher_open&&ticks-launcher_anim_tick<12) dirty=1;
        for(int i=0;i<MAX_WINDOWS;i++)
            if(windows[i].used&&!windows[i].minimized&&
               ticks-windows[i].anim_tick<14) dirty=1;
        /* Bound compositor CPU: a full premium redraw on slow
         * TCG hosts can take longer than the tick interval that
         * re-dirties it (terminal/monitor/animation), so the GUI
         * task redrew back-to-back and starved the AI service and
         * WASM cells. Input still redraws immediately; periodic
         * redraws coalesce to at most one frame per 5 ticks. */
        static u32 last_frame_tick;
        if(had||(dirty&&ticks-last_frame_tick>=5)){
            draw_desktop_gui();
            dirty=0;
            last_frame_tick=ticks;
        }
        sleep_ticks(2);
    }
}
void gui_init(struct boot_info*bi){
    (void)bi;
    if(console_fb_info(&fb,&fb_pitch,&scr_w,&scr_h)!=0){
        gui_active=0;
        return;
    }
    if(scr_w>GUI_MAX_W) scr_w=GUI_MAX_W;
    if(scr_h>GUI_MAX_H) scr_h=GUI_MAX_H;
    mouse_x=(int)scr_w*3/4; mouse_y=(int)scr_h*2/3;
    settings_load();
    gui_active=1;
    console_set_gui_mode(1);
    clip_reset();
    /* clean, calm desktop: no auto-opened windows, no welcome toast */
    focus_id=-1;
    draw_desktop_gui();
    dirty=0;
}

/* ---------------- WASM graphical ABI (kernel side) ---------------- */
int gui_sys_create(int owner_pid,const char*title,int w,int h){
    if(!gui_active) return -2;
    if(w<160||w>760||h<120||h>600) return -7;
    int owned=0;
    for(int i=0;i<MAX_WINDOWS;i++)
        if(windows[i].used&&windows[i].type==APP_WASM&&
           windows[i].owner_pid==owner_pid)
            owned++;
    if(owned>=2) return -6;
    int cascade=(window_count()%4)*30;
    struct window*win=create_window(APP_WASM,title,
                                    90+cascade,TOP_H+70+cascade,
                                    w,h+TITLE_H,owner_pid);
    if(!win) return -6;
    return win->id;
}
static struct window*owned_window(int owner_pid,int win_id){
    struct window*w=win_by_id(win_id);
    if(!w||w->type!=APP_WASM||w->owner_pid!=owner_pid) return NULL;
    return w;
}
static int clamp_i(int v,int lo,int hi){ return v<lo?lo:v>hi?hi:v; }
int gui_sys_draw(int owner_pid,int win_id,int op,int x,int y,int w,int h,
                 u32 color,const char*text,int text_len){
    struct window*win=owned_window(owner_pid,win_id);
    if(!win) return -2;
    if(op<0||op>3) return -1;
    if(op==0){ win->cmd_count=0; win->image_used=0; }
    if(win->cmd_count>=MAX_DRAW_CMDS) return -6;
    struct draw_cmd*c=&win->cmds[win->cmd_count++];
    c->op=op;
    c->x=clamp_i(x,-2000,4000); c->y=clamp_i(y,-2000,4000);
    c->w=clamp_i(w,0,4000); c->h=clamp_i(h,0,4000);
    c->color=color&0xFFFFFF;
    c->text[0]=0;
    if(text&&text_len>0){
        int n=text_len<39?text_len:39;
        memcpy(c->text,text,n);
        c->text[n]=0;
    }
    dirty=1;
    return 0;
}
int gui_sys_image(int owner_pid,int win_id,int x,int y,int w,int h,
                  const u8*pixels,int len){
    struct window*win=owned_window(owner_pid,win_id);
    if(!win) return -2;
    if(w<1||w>64||h<1||h>64||len<w*h) return -7;
    memcpy(win->image,pixels,w*h);
    win->image_used=1;
    win->image_x=clamp_i(x,-2000,4000);
    win->image_y=clamp_i(y,-2000,4000);
    win->image_w=w; win->image_h=h;
    dirty=1;
    return 0;
}
int gui_sys_poll(int owner_pid,int win_id,int timeout_ticks,int*out4){
    struct window*win=owned_window(owner_pid,win_id);
    if(!win) return -2;
    u32 deadline=ticks+(u32)timeout_ticks;
    for(;;){
        win=owned_window(owner_pid,win_id);
        if(!win) return -2;
        if(win->ev_count>0){
            struct win_event*e=&win->events[win->ev_tail];
            out4[0]=e->type; out4[1]=e->x; out4[2]=e->y;
            out4[3]=e->type==3?e->key:e->button;
            win->ev_tail=(win->ev_tail+1)%16;
            win->ev_count--;
            return e->type;
        }
        if(timeout_ticks==0||(i32)(ticks-deadline)>=0) return 0;
        sleep_ticks(1);
    }
}
int gui_sys_close(int owner_pid,int win_id){
    if(!owned_window(owner_pid,win_id)) return -2;
    close_window(win_id);
    return 0;
}

/* ---------------- shell command + diagnostics ---------------- */
static void GUI_COLD gui_status(void){
    kprintf("desktop: %ux%u framebuffer, double-buffered, %d fps, "
            "mouse %d,%d buttons %d (%s), focus %d, launcher %s, "
            "windows %d\n",
            scr_w,scr_h,fps_value,mouse_x,mouse_y,mouse_buttons,
            mouse_present()?"PS/2 present":"PS/2 not detected",
            focus_id,launcher_open?"open":"closed",window_count());
    kprintf("settings: theme %s accent %s wallpaper %d mouse-speed %d "
            "icons %s\n",
            TH->name,accent_idx<4?accent_names[accent_idx]:"theme",
            wallpaper_style,mouse_speed,icons_visible?"on":"off");
    for(int i=0;i<MAX_WINDOWS;i++){
        struct window*w=&windows[i];
        if(!w->used) continue;
        kprintf("  window %d %-16s type=%s x=%d y=%d w=%d h=%d z=%d%s%s "
                "owner=%d events=%d",
                w->id,w->title,app_names[w->type],w->x,w->y,w->w,w->h,w->z,
                w->minimized?" minimized":"",w->maximized?" maximized":"",
                w->owner_pid,w->event_total);
        if(w->type==APP_CALC)
            kprintf(" expr='%s' result='%s'",w->calc_expr,w->calc_result);
        if(w->type==APP_AI)
            kprintf(" ai_busy=%d",w->ai_busy);
        if(w->type==APP_EDITOR)
            kprintf(" object='%s' chars=%d",w->editor_name,w->editor_len);
        kprintf("\n");
    }
}
static int gui_diag_check(const char*name,int pass){
    console_set_color(pass?COL_GREEN:COL_RED);
    kprintf("  [%s] ",pass?"PASS":"FAIL");
    console_set_color(COL_FG);
    kprintf("%s\n",name);
    return pass?0:1;
}
static void GUI_COLD gui_diag(void){
    console_set_color(accent_color);
    kprintf("desktop diagnostics\n");
    console_set_color(COL_FG);
    int fails=0;
    fails+=gui_diag_check("framebuffer + double buffer active",
                          gui_active&&scr_w>=640&&scr_h>=480);
    /* clean-boot state is checked by the harness before diag runs;
     * here we create the windows ourselves. */
    int before_x=mouse_x,before_y=mouse_y;
    struct in_event e;
    e.type=1; e.dx=12; e.dy=6; e.buttons=0; e.ch=e.code=e.mods=0;
    process_mouse(&e);
    fails+=gui_diag_check("mouse movement pipeline",
                          mouse_x!=before_x||mouse_y!=before_y);
    struct window*calc=launch_app(APP_CALC);
    struct window*setwin=launch_app(APP_SETTINGS);
    fails+=gui_diag_check("multiple windows managed",
                          calc!=NULL&&setwin!=NULL&&window_count()>=2);
    if(setwin) close_window(setwin->id);
    if(calc) focus_window(calc->id);
    fails+=gui_diag_check("native app window created",calc!=NULL);
    if(calc){
        int ox=calc->x,oy=calc->y,ow=calc->w,oh=calc->h;
        calc->x+=24; calc->y+=12;
        fails+=gui_diag_check("window move",calc->x==ox+24&&calc->y==oy+12);
        calc->w+=40; calc->h+=30;
        fails+=gui_diag_check("window resize",calc->w==ow+40&&calc->h==oh+30);
        calc->x=ox; calc->y=oy; calc->w=ow; calc->h=oh;
        toggle_maximize(calc);
        int max_ok=calc->maximized&&calc->w>(int)scr_w/2;
        toggle_maximize(calc);
        fails+=gui_diag_check("window maximize/restore",
                              max_ok&&!calc->maximized&&calc->w==ow);
        calc->minimized=1;
        focus_window(calc->id);
        fails+=gui_diag_check("window minimize/focus restore",
                              !calc->minimized&&focus_id==calc->id);
        calc_press(calc,"7"); calc_press(calc,"*");
        calc_press(calc,"6"); calc_press(calc,"=");
        fails+=gui_diag_check("calculator app evaluates",
                              strcmp(calc->calc_result,"= 42")==0);
        close_window(calc->id);   /* leave the desktop as found */
        if(focus_id==calc->id) focus_id=-1;
    }
    int wid=gui_sys_create(gui_pid,"diag-wasm",320,220);
    fails+=gui_diag_check("WASM window created via ABI",wid>0);
    if(wid>0){
        gui_sys_draw(gui_pid,wid,0,0,0,0,0,COL_SUNKEN,NULL,0);
        gui_sys_draw(gui_pid,wid,1,-50,-50,10000,10000,0x164E63,NULL,0);
        gui_sys_draw(gui_pid,wid,2,16,16,0,0,0xFFFFFF,"diag",4);
        u8 pixels[64];
        for(int i=0;i<64;i++) pixels[i]=(u8)(i*4);
        int img_rc=gui_sys_image(gui_pid,wid,16,48,8,8,pixels,64);
        struct window*w=win_by_id(wid);
        fails+=gui_diag_check("WASM draw commands clipped + image stored",
                              w&&w->cmd_count==3&&img_rc==0&&w->image_used);
        int cx,cy,cw,ch;
        content_rect(w,&cx,&cy,&cw,&ch);
        mouse_x=cx+30; mouse_y=cy+30;
        mouse_press(mouse_x,mouse_y,1);
        int out4[4]={0,0,0,0};
        int ev=gui_sys_poll(gui_pid,wid,0,out4);
        fails+=gui_diag_check("WASM window receives mouse event",
                              ev==1&&out4[1]==30&&out4[2]==30);
        fails+=gui_diag_check("WASM window close via ABI",
                              gui_sys_close(gui_pid,wid)==0&&
                              win_by_id(wid)==NULL);
    }
    int orphan=gui_sys_create(999,"orphan",240,180);
    cleanup_dead_windows();
    fails+=gui_diag_check("dead owner window cleaned up",
                          orphan>0&&win_by_id(orphan)==NULL);
    /* ---- Aurora: theme engine + icons + UI font ---- */
    kprintf("  theme=%s themes=%d light-theme=%s\n",TH->name,THEME_COUNT,
            themes[1].light?"daylight":"none");
    fails+=gui_diag_check("theme count >= 5 incl. a light theme",
                          THEME_COUNT>=5&&themes[1].light&&
                          luminance_x10000(themes[1].panel)>7000);
    {
        int contrast_ok=1,worst=100000;
        for(int i=0;i<THEME_COUNT;i++){
            const struct theme*t=&themes[i];
            int ratios[11]={contrast_x100(t->text,t->panel),
                           contrast_x100(t->dim,t->panel),
                           contrast_x100(t->on_accent,t->accent),
                           contrast_x100(t->text,t->sunken),
                           contrast_x100(t->text,t->panel2),
                           contrast_x100(t->dim,t->panel2),
                           contrast_x100(t->dim,t->bg_bot),
                           contrast_x100(t->accent,t->panel),
                           contrast_x100(t->text,t->bg_top),
                           contrast_x100(t->dim,t->bg_top),
                           contrast_x100(t->glow,t->panel)};
            /* premium gradient must stay subtle + readable */
            if(t->bg_top==t->bg_bot) contrast_ok=0;
            for(int k=0;k<11;k++){
                if(ratios[k]<worst) worst=ratios[k];
                if(ratios[k]<450) contrast_ok=0;
            }
        }
        kprintf("  worst theme contrast %d.%02d:1 (floor 4.50:1)\n",
                worst/100,worst%100);
        fails+=gui_diag_check("all themes pass 4.5:1 contrast floor",
                              contrast_ok);
        fails+=gui_diag_check("premium depth tokens (glass/glow/edge)",
                              glass_surf()!=COL_PANEL&&
                              edge_hi()!=COL_EDGE&&TH->glow!=accent_color);
    }
    {
        int saved_theme=theme_idx,saved_accent=accent_idx;
        int saved_wallpaper=wallpaper_style,saved_speed=mouse_speed;
        int saved_icons=icons_visible,saved_seconds=seconds_visible;
        u32 saved_accent_color=accent_color;
        int apply_ok=1;
        u32 seen_panel[8]={0};
        for(int i=0;i<THEME_COUNT;i++){
            apply_theme(i);
            if(theme_idx!=i||accent_color!=themes[i].accent) apply_ok=0;
            seen_panel[i]=TH->panel;
            for(int j=0;j<i;j++)
                if(seen_panel[j]==seen_panel[i]) apply_ok=0;
        }
        fails+=gui_diag_check("applying each theme re-skins panel+accent",
                              apply_ok);
        /* persistence round-trip through the real settings object */
        apply_theme(theme_from_name("ember"));
        settings_save();
        struct object*so=obj_find("desktop-settings");
        int stored=so&&strcasestr(so->content,"theme=ember")!=NULL;
        apply_theme(0);
        settings_load();
        fails+=gui_diag_check("theme persistence round-trip (ember)",
                              stored&&theme_idx==theme_from_name("ember"));
        /* bounded parsing: bogus theme ignored, numbers clamped */
        settings_parse("theme=bogus-theme-name-that-is-far-too-long\n"
                       "wallpaper=99\naccent=-3\nmouse_speed=99\n");
        fails+=gui_diag_check("settings parse clamps + rejects bogus theme",
                              theme_idx==theme_from_name("ember")&&
                              wallpaper_style>=0&&wallpaper_style<3&&
                              accent_idx==4&&mouse_speed==4);
        /* legacy pre-1.2 settings: accent override on Aurora */
        settings_parse("accent=2\nwallpaper=1\nmouse_speed=2\n");
        fails+=gui_diag_check("legacy accent=/wallpaper= still honoured",
                              accent_idx==2&&
                              accent_color==accent_choices[2]&&
                              wallpaper_style==1);
        /* restore the user's real settings and persist them back */
        apply_theme(saved_theme);
        accent_idx=saved_accent;
        accent_color=saved_accent_color;
        wallpaper_style=saved_wallpaper;
        mouse_speed=saved_speed;
        icons_visible=saved_icons;
        seconds_visible=saved_seconds;
        settings_save();
    }
    {
        /* icon distinctness: per-app pixel checksum at 20px and 52px */
        int distinct_ok=1;
        const int sizes[2]={20,52};
        for(int sz=0;sz<2;sz++){
            int size=sizes[sz];
            u32 sums[APP_COUNT];
            for(int i=0;i<APP_COUNT;i++){
                clip_reset();
                fill_rect(120,120,64,64,COL_PANEL);
                draw_app_icon(i,120,120,size);
                u32 h=2166136261u;
                int nonzero=0;
                for(int yy=120;yy<120+size;yy++)
                    for(int xx=120;xx<120+size;xx++){
                        u32 v=backbuffer[yy*(int)scr_w+xx];
                        if(v!=COL_PANEL) nonzero++;
                        h=(h^v)*16777619u;
                    }
                sums[i]=h;
                if(nonzero<size*size/4) distinct_ok=0;
                for(int j=0;j<i;j++)
                    if(sums[j]==sums[i]) distinct_ok=0;
            }
        }
        fails+=gui_diag_check("all 10 app icons distinct at 20px + 52px",
                              distinct_ok);
    }
    {
        /* proportional font: real metrics, size ladder, alpha glyphs */
        int prop=ui_text_width(F_BODY,"iii")<ui_text_width(F_BODY,"WWW")&&
                 ui_text_width(F_CAP,"Noema")<ui_text_width(F_BODY,"Noema")&&
                 ui_text_width(F_BODY,"Noema")<ui_text_width(F_TITLE,"Noema")&&
                 ui_font_body.glyphs['A'-32].w>0;
        fails+=gui_diag_check("proportional AA UI font metrics",prop);
        int dx,dy,dw;
        dock_rect(&dx,&dy,&dw);
        int px,py,pw2,ph2;
        ask_pill_rect(&px,&py,&pw2,&ph2);
        int shell_ok=dx>=0&&dx+dw<=(int)scr_w&&dy>TOP_H&&
                     dy+DOCK_H<=(int)scr_h&&px>=0&&px+pw2<=(int)scr_w&&
                     py>TOP_H&&py+ph2<dy;
        fails+=gui_diag_check("clean shell geometry (dock + ask pill)",
                              shell_ok);
    }
    draw_desktop_gui();
    fails+=gui_diag_check("compositor redraw + blit",frames_drawn>0);
    if(fails==0)
        kprintf("desktop diagnostics: all checks passed (0 failures)\n");
    else
        kprintf("desktop diagnostics: %d check(s) failed\n",fails);
}
static char*gui_next_tok(char**p){
    char*s=*p;
    while(*s==' '||*s=='\t') s++;
    if(!*s){ *p=s; return NULL; }
    char*start=s;
    while(*s&&*s!=' '&&*s!='\t') s++;
    if(*s){ *s=0; s++; }
    *p=s;
    return start;
}

/* Semantic UI tree (v1.9 Phase B, docs/SEMANTIC_UI_TREE.md):
 * AI + Files publish bounded nodes; agent/screen reader share it.
 * Snapshot read-only + audit-logged; labels untrusted, reading
 * never authorizes. Invoke uses existing click handlers, so
 * sensitive verbs raise the same confirm card; Delete verb=none.
 * Input value always NULL. Cap 128, static storage. */
#define UI_NODE_CAP 128
struct ui_node { const char*role,*label,*value;
                 int verb,x,y,w,h; }; /* verb:0 none 1 act 2 toggle
                                          3 focus, +8 sensitive */
static struct ui_node ui_nodes[UI_NODE_CAP];
static const char*ui_verbs[4]={"none","activate","toggle","focus"};
static int ui_add(int n,const char*role,const char*label,
                  const char*value,int verb,int x,int y,int w,int h){
    if(n<UI_NODE_CAP){
        ui_nodes[n].role=role; ui_nodes[n].label=label;
        ui_nodes[n].value=value; ui_nodes[n].verb=verb;
        ui_nodes[n].x=x; ui_nodes[n].y=y;
        ui_nodes[n].w=w; ui_nodes[n].h=h; n++;
    }
    return n;
}
static int GUI_COLD_NOINLINE ui_tree_build(struct window*w){
    int cx,cy,cw,ch; content_rect(w,&cx,&cy,&cw,&ch);
    int n=ui_add(0,"window",w->title,NULL,3,0,0,cw,ch);
    if(w->type==APP_AI){
        int x=0;
        for(int i=0;i<4;i++){
            n=ui_add(n,"tab",ai_tab_names[i],
                     w->ai_tab==i?"selected":"",1,x,0,ai_tab_w(i),28);
            x+=ai_tab_w(i)+8;
        }
        if(w->ai_tab==0){
            x=0;
            for(int i=0;i<3;i++){
                n=ui_add(n,"button",ai_chips[i],NULL,1,x,ch-100,
                         ai_chip_w(i),28);
                x+=ai_chip_w(i)+8;
            }
            static const char*vl[3]={"Mic","Speak","Stop"};
            static const int vw[3]={64,76,64};
            x=cw-220;
            for(int i=0;i<3;i++){
                n=ui_add(n,"button",vl[i],NULL,i?1:9,x,ch-100,vw[i],28);
                x+=vw[i]+8;
            }
            n=ui_add(n,"input","State an intention",NULL,11,0,ch-56,cw-92,40);
            n=ui_add(n,"button","Ask",NULL,1,cw-80,ch-56,80,40);
        } else if(w->ai_tab==1){
            for(int i=0;i<9;i++){
                const struct ai_perm*pm=&ai_perms[i];
                int on=(cap_rights_of(pm->principal)&pm->right)!=0;
                n=ui_add(n,"switch",pm->name,on?"on":"off",
                         pm->sensitive?10:2,cw-44,
                         44+ai_perm_row_y(i),44,28);
            }
        } else
            n=ui_add(n,"text",ai_tab_names[w->ai_tab],NULL,0,0,44,cw,28);
    } else {
        static const char*cats[3]={"All objects","Notes","System"};
        n=ui_add(n,"input","Search objects",NULL,11,0,0,cw,36);
        for(int i=0;i<3;i++)
            n=ui_add(n,"row",cats[i],w->settings_page==i?"selected":"",
                     1,8,FILES_LIST_Y+12+i*44,FILES_SIDE_W-16,36);
        int idx[MAX_OBJECTS];
        int cnt=file_list_indices(w,idx,MAX_OBJECTS);
        for(int r=0;r<cnt&&r<24;r++)
            n=ui_add(n,"row",objects[idx[r]].name,objects[idx[r]].owner,
                     1,FILES_MAIN_X,FILES_LIST_Y+r*44,
                     files_list_w(cw),40);
        static const char*btns[4]={"Open in Editor","New Note",
                                   "Delete","Sync"};
        static const int bx[4]={0,156,268,364},bw[4]={148,104,88,80};
        for(int i=0;i<4;i++)
            n=ui_add(n,"button",btns[i],NULL,i==2?8:1,
                     FILES_MAIN_X+bx[i],ch-36,bw[i],32);
    }
    return n;
}
static void GUI_COLD_NOINLINE ui_tree_command(char*arg,int ref){
    int type=arg&&!strcasecmp(arg,"files")?APP_FILES:APP_AI;
    if(arg&&strcasecmp(arg,"ai")&&strcasecmp(arg,"files")){
        kprintf("usage: desktop ui-tree|ui-invoke <ai|files> [ref]\n");
        return;
    }
    struct window*w=launch_app(type);
    if(!w) return;
    int n=ui_tree_build(w);
    if(ref<0){
        audit_log(PR_USER,"semantic ui snapshot",1);
        kprintf("ui-tree %s %d nodes\n",app_names[type],n);
        for(int i=0;i<n;i++){
            struct ui_node*u=&ui_nodes[i];
            kprintf("[ref=e%d] %s \"%s\" value=%s verb=%s %d,%d,%d,%d%s\n",
                    i,u->role,u->label,u->value?u->value:"NULL",
                    ui_verbs[u->verb&7],u->x,u->y,u->w,u->h,
                    u->verb&8?" sensitive":"");
        }
        return;
    }
    if(ref>=n||!(ui_nodes[ref].verb&7)){
        kprintf("ui-invoke: e%d denied (no verb/ref)\n",ref);
        audit_log(PR_USER,"semantic ui invoke denied",0);
        return;
    }
    struct ui_node u=ui_nodes[ref];
    int cx,cy,cw,ch; content_rect(w,&cx,&cy,&cw,&ch);
    audit_log(PR_USER,"semantic ui invoke",1);
    app_click(w,u.x+u.w/2,u.y+u.h/2,cw,ch,1);
    dirty=1;
    kprintf("ui-invoke: e%d %s %s done\n",ref,u.role,u.label);
}

GUI_COLD void gui_command(char*rest){
    char*p=rest;
    char*sub=gui_next_tok(&p);
    while(*p==' ') p++;
    if(!gui_active){
        kprintf("desktop: no framebuffer\n");
        return;
    }
    if(!sub||!strcmp(sub,"status")){ gui_status(); return; }
    if(!strcmp(sub,"diag")){ gui_diag(); return; }
    if(!strcmp(sub,"theme")){
        char*arg=gui_next_tok(&p);
        if(!arg||!strcmp(arg,"list")||!strcmp(arg,"show")){
            kprintf("desktop theme: %s (%s)%s\n",TH->name,TH->label,
                    TH->light?" light":"");
            for(int i=0;i<THEME_COUNT;i++)
                kprintf("  %s %-10s %s%s\n",i==theme_idx?"*":" ",
                        themes[i].name,themes[i].label,
                        themes[i].light?" (light)":"");
            kprintf("usage: desktop theme <name>|next|list\n");
            return;
        }
        int idx;
        if(!strcmp(arg,"next")) idx=(theme_idx+1)%THEME_COUNT;
        else idx=theme_from_name(arg);
        if(idx<0){
            kprintf("desktop theme: unknown theme '%s' (have:",arg);
            for(int i=0;i<THEME_COUNT;i++) kprintf(" %s",themes[i].name);
            kprintf(")\n");
            return;
        }
        apply_theme(idx);
        settings_save();
        kprintf("desktop theme: %s (%s) applied and saved\n",
                TH->name,TH->label);
        return;
    }

    if(!strcmp(sub,"open")){
        char*name=gui_next_tok(&p);
        if(!name){ kprintf("usage: desktop open <app>\n"); return; }
        for(int i=0;i<APP_WASM;i++)
            if(!strcasecmp(name,app_names[i])||
               (i==APP_CALC&&!strcasecmp(name,"calc"))){
                struct window*w=launch_app(i);
                kprintf("desktop: %s window %d at %d,%d %dx%d\n",
                        app_titles[i],w?w->id:-1,w?w->x:0,w?w->y:0,
                        w?w->w:0,w?w->h:0);
                return;
            }
        int pid=wasm_launch_named(name);
        if(pid>=0) kprintf("desktop: WASM app %s started as cell %d\n",name,pid);
        else kprintf("desktop: no app named '%s'\n",name);
        return;
    }
    if(!strcmp(sub,"demo")){
        /* two windows tiled with margins, no overlap */
        for(int i=0;i<MAX_WINDOWS;i++)
            if(windows[i].used) windows[i].minimized=1;
        struct window*term=launch_app(APP_TERMINAL);
        struct window*ai=launch_app(APP_AI);
        int area_h=WORK_BOT-TOP_H-48;
        if(term){
            term->minimized=0; term->maximized=0;
            term->x=24; term->y=TOP_H+24;
            term->w=(int)scr_w*54/100; term->h=area_h;
        }
        if(ai){
            ai->minimized=0; ai->maximized=0;
            ai->x=term?term->x+term->w+16:(int)scr_w/2;
            ai->y=TOP_H+24;
            ai->w=(int)scr_w-ai->x-24; ai->h=area_h;
        }
        if(term) focus_window(term->id);
        dirty=1;
        kprintf("desktop: demo layout ready (%d windows)\n",window_count());
        return;
    }
    if(!strcmp(sub,"browse")){
        struct window*browser=launch_app(APP_BROWSER);
        browser_init();
        if(browser&&*p) browser_navigate(p);
        if(browser) browser_sync_input(browser);
        kprintf("desktop: browser %s\n",browser_status());
        return;
    }
    if(!strcmp(sub,"ai-tab")){
        char*name=gui_next_tok(&p);
        struct window*ai=launch_app(APP_AI);
        int tab=-1;
        for(int i=0;i<4;i++)
            if(name&&!strcasecmp(name,ai_tab_names[i])) tab=i;
        if(ai&&tab>=0){ ai->ai_tab=tab; dirty=1; }
        kprintf("desktop: AI tab %s\n",tab>=0?ai_tab_names[tab]:"?");
        return;
    }
    if(!strcmp(sub,"ai-perm")||!strcmp(sub,"ai-confirm")){
        /* deterministic test hooks: same code paths as switch/card clicks */
        struct window*ai=launch_app(APP_AI);
        if(!ai){ kprintf("desktop: no AI window\n"); return; }
        ai->ai_tab=1;
        if(!strcmp(sub,"ai-confirm")){
            char*yn=gui_next_tok(&p);
            ai_confirm(ai,yn&&!strcmp(yn,"yes"));
            kprintf("desktop: AI confirm %s, PR_AI rights 0x%x\n",
                    yn?yn:"?",cap_rights_of(PR_AI));
        }else{
            char*name=gui_next_tok(&p);
            int done=0;
            for(int i=0;i<9&&name;i++)
                if(!strcasecmp(name,ai_perms[i].name)||
                   (i==0&&!strcasecmp(name,"mic"))){
                    ai_click(ai,654,44+ai_perm_row_y(i)+10,680,484);
                    done=1;
                }
            kprintf("desktop: AI perm %s %s, PR_AI rights 0x%x pending %d\n",
                    name?name:"?",done?"toggled":"unknown",
                    cap_rights_of(PR_AI),ai->ai_pending_action);
        }
        dirty=1;
        return;
    }
    if(!strcmp(sub,"sensor")){
        char*name=gui_next_tok(&p);
        char*act=gui_next_tok(&p);
        u32 right=!name?0:!strcmp(name,"mic")?RIGHT_MIC:
                  !strcmp(name,"camera")?RIGHT_CAMERA:
                  !strcmp(name,"screen")?RIGHT_SCREEN:0;
        int rc=-2;
        if(right&&act&&!strcmp(act,"start"))
            rc=sensor_start(right,"sensor session request");
        else if(right&&act&&!strcmp(act,"stop")){
            sensor_stop(right); rc=0;
        }
        dirty=1;
        kprintf("desktop: sensor %s %s rc=%d live mask 0x%x\n",
                name?name:"?",act?act:"?",rc,sensor_active_mask());
        return;
    }
    if(!strcmp(sub,"ask")){
        struct window*ai=launch_app(APP_AI);
        if(ai&&*p) ai_handle_prompt(ai,p);
        kprintf("desktop: AI assistant handling '%s'\n",p);
        return;
    }
    if(!strcmp(sub,"notify")){
        gui_notify(p);
        kprintf("desktop: notification shown\n");
        return;
    }
    if(!strcmp(sub,"ime")||!strcmp(sub,"lang")){
        char*arg=gui_next_tok(&p);
        if(!strcmp(sub,"ime")){
            ime_on=arg&&(!strcmp(arg,"roman")||!strcmp(arg,"on"));
            if(!ime_on){ ime_compose_len=0; ime_compose[0]=0; }
            settings_save(); dirty=1;
            kprintf("desktop: ime %s\n",ime_on?"roman":"off");
        } else {
            lang_ne=arg&&!strcmp(arg,"ne");
            settings_save(); dirty=1;
            kprintf("desktop: lang %s\n",lang_ne?"ne":"en");
        }
        return;
    }
    if(!strcmp(sub,"nepali-demo")){
        /* v1.7 text-stack proof: Editor (mono clusters) + AI chat
         * (proportional) tiled, Nepali UI labels on (not saved),
         * and a Nepali-named object for Files. */
        static const char demo_text[]=
            "नेपाल - काठमाडौं\n"
            "नमस्ते! तपाईंलाई स्वागत छ।\n"
            "शिक्षा, स्वास्थ्य, संविधान\n"
            "क्षत्रिय ज्ञानी विद्यार्थी\n"
            "प्रधानमन्त्री बुद्धिमत्ता\n"
            "धन्यवाद! Mixed English text 123\n"
            "किताब कुर्सी केरा कोठा कृपा\n";
        lang_ne=1;
        for(int i=0;i<MAX_WINDOWS;i++)
            if(windows[i].used) windows[i].minimized=1;
        struct window*ed=launch_app(APP_EDITOR);
        struct window*ai=launch_app(APP_AI);
        int area_h=WORK_BOT-TOP_H-48;
        if(ed){
            ed->minimized=0; ed->maximized=0;
            ed->x=24; ed->y=TOP_H+24;
            ed->w=(int)scr_w*54/100; ed->h=area_h;
            strncpy(ed->title,"Nepali demo - नेपाल",
                    sizeof ed->title-1);
            strncpy(ed->editor_name,"नेपाली-नोट",
                    sizeof ed->editor_name-1);
            strncpy(ed->editor,demo_text,sizeof ed->editor-1);
            ed->editor_len=strlen(ed->editor);
            ed->editor_cursor=ed->editor_len;
            ed->editor_dirty=0; ed->field_focus=0;
        }
        if(ai){
            ai->minimized=0; ai->maximized=0; ai->ai_tab=0;
            ai->x=ed?ed->x+ed->w+16:(int)scr_w/2;
            ai->y=TOP_H+24;
            ai->w=(int)scr_w-ai->x-24; ai->h=area_h;
            strncpy(ai->ai_text,
                "Noema: नमस्ते! तपाईंलाई स्वागत छ।\n"
                "You: शिक्षा र स्वास्थ्य\n"
                "Noema: काठमाडौं नेपालको राजधानी हो। "
                "क्षत्रिय, ज्ञानी, विद्यार्थी - conjuncts are "
                "shaped, mixed with English. धन्यवाद!\n",
                sizeof ai->ai_text-1);
            ai->ai_text[sizeof ai->ai_text-1]=0;
        }
        obj_replace(PR_USER,"नेपाली-नोट","note nepali",demo_text);
        if(ai) focus_window(ai->id);
        dirty=1;
        char dev[96];
        int ime_ok=ime_convert("namaste kathmandu",dev,sizeof dev)>0&&
                   !strcmp(dev,"नमस्ते काठमाडौं");
        kprintf("nepali-demo utf8 ok %d\n",(int)strlen(demo_text));
        kprintf("nepali-demo ime %s\n",ime_ok?"ok":"FAIL");
        return;
    }
    if(!strcmp(sub,"ui-tree")||!strcmp(sub,"ui-invoke")){
        char*arg=gui_next_tok(&p);
        int ref=-1;
        if(!strcmp(sub,"ui-invoke")){
            char*rt=gui_next_tok(&p);
            if(rt&&rt[0]=='e') rt++;
            ref=rt?atoi(rt):-1;
            if(ref<0){ kprintf("usage: desktop ui-invoke <ai|files> <ref>\n"); return; }
        }
        ui_tree_command(arg,ref);
        return;
    }
    if(!strcmp(sub,"launcher")){
        launcher_open=!launcher_open;
        launcher_anim_tick=ticks;
        dirty=1;
        kprintf("desktop: launcher %s\n",launcher_open?"open":"closed");
        return;
    }
    char*id_tok=gui_next_tok(&p);
    int id=id_tok?atoi(id_tok):0;
    struct window*w=win_by_id(id);
    if(!strcmp(sub,"close")||!strcmp(sub,"focus")||
       !strcmp(sub,"minimize")||!strcmp(sub,"maximize")||
       !strcmp(sub,"move")||!strcmp(sub,"resize")){
        if(!w){ kprintf("desktop: no window %d\n",id); return; }
        if(!strcmp(sub,"close")) close_window(id);
        else if(!strcmp(sub,"focus")) focus_window(id);
        else if(!strcmp(sub,"minimize")){ w->minimized=1; dirty=1; }
        else if(!strcmp(sub,"maximize")) toggle_maximize(w);
        else if(!strcmp(sub,"move")){
            char*xs=gui_next_tok(&p),*ys=gui_next_tok(&p);
            if(xs&&ys){ w->x=atoi(xs); w->y=atoi(ys); dirty=1; }
        } else if(!strcmp(sub,"resize")){
            char*xs=gui_next_tok(&p),*ys=gui_next_tok(&p);
            if(xs&&ys){
                w->w=atoi(xs); w->h=atoi(ys);
                if(w->w<240)w->w=240;
                if(w->h<170)w->h=170;
                dirty=1;
            }
        }
        kprintf("desktop: window %d %s\n",id,sub);
        return;
    }
    kprintf("usage: desktop status|theme|open|close|"
            "focus|min|max|move|resize|demo|ask|"
            "browse|launcher|notify|diag|nepali-demo|ui-tree|ui-invoke|"
            "ime roman|off|lang en|ne\n");
}
