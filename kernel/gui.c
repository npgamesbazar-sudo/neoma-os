/* Noema native graphical desktop ("quiet orbit" design language).
 *
 * A kernel compositor + window manager on the VESA framebuffer:
 * double-buffered rendering, draggable/resizable/minimizable/maximizable
 * windows with z-order and focus, a left orbit dock, top status bar,
 * bottom window pills, desktop icons, an application launcher (native +
 * WASM apps), notifications, RTC clock, and native applications
 * (terminal, files, monitor, settings, editor, calculator, AI assistant).
 *
 * WASM apps get windows only through the capability-gated graphical ABI
 * (RIGHT_GUI): the kernel owns every window, clips every draw command to
 * the window content, caps command counts, queues validated input events,
 * and removes windows when the owning cell dies. One app crashing cannot
 * take down the desktop or the kernel.
 *
 * The terminal window is a view of the existing intent-console grid and
 * forwards keystrokes to the shell cell, so serial and GUI share one
 * session and all previous behaviour is preserved. */
#include "kernel.h"
#include "syscall.h"
#include "font.h"

#define MAX_WINDOWS 12
#define TITLE_H 30
#define DOCK_W 64
#define TOP_H 36
#define TASKBAR_H 40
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
static const u32 app_colors[APP_COUNT]={
    0x164E63,0x7C5C10,0x14532D,0x3B2F63,0x5B21B6,0x7C2D12,0x155E75,0x0F766E,0x0369A1,0x334155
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
    char ai_pending_arg[64];
    int settings_page;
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
static char launcher_query[48]; static int launcher_query_len;
static int hover_dock=-1;
static u32 last_click_tick; static int last_click_id=-1;
static int frames_drawn;
static u32 fps_window_start; static int fps_count,fps_value;
static u32 last_second_tick;

/* settings (persisted to the desktop-settings object on change) */
static u32 accent_color=0x6EE7FF;
static int accent_idx;
static int wallpaper_style;             /* 0 orbit, 1 grid, 2 plain */
static int mouse_speed=2;               /* 1..4 -> 0.5x..2x */
static int icons_visible=1;
static int seconds_visible=1;
static const u32 accent_choices[4]={0x6EE7FF,0xA78BFA,0xFFC978,0x7EE2A8};
static const char *accent_names[4]={"cyan","violet","amber","green"};

#define COL_BG_TOP 0x0B1026
#define COL_BG_BOT 0x05070F
#define COL_PANEL  0x10172E
#define COL_PANEL2 0x161F42
#define COL_EDGE   0x2B3766
#define COL_TEXT   0xE6E9F5
#define COL_DIM    0x8A93B2
#define COL_WHITE  0xFFFFFF
#define COL_RED    0xFF7A90
#define COL_AMBER  0xFFC978
#define COL_GREEN  0x7EE2A8
#define COL_VIOLET 0xA78BFA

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
static struct toast toasts[3];
void gui_notify(const char*text){
    for(int i=2;i>0;i--) toasts[i]=toasts[i-1];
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
static void draw_line(int x0,int y0,int x1,int y1,u32 c){
    int dx=x1-x0,dy=y1-y0;
    int steps=(dx<0?-dx:dx)>(dy<0?-dy:dy)?(dx<0?-dx:dx):(dy<0?-dy:dy);
    if(!steps){ px(x0,y0,c); return; }
    for(int i=0;i<=steps;i++)
        px(x0+dx*i/steps,y0+dy*i/steps,c);
}
static void draw_circle(int cx,int cy,int r,u32 c,int filled){
    for(int j=-r;j<=r;j++) for(int i=-r;i<=r;i++){
        int d=i*i+j*j;
        if(filled?(d<=r*r):(d>=r*r-2*r&&d<=r*r)) px(cx+i,cy+j,c);
    }
}
static u32 lerp_color(u32 a,u32 b,int t,int max){
    if(max<=0) return a;
    int ar=(a>>16)&255,ag=(a>>8)&255,ab=a&255;
    int br=(b>>16)&255,bg=(b>>8)&255,bb=b&255;
    return (u32)(((ar+(br-ar)*t/max)<<16)|((ag+(bg-ag)*t/max)<<8)|
                 (ab+(bb-ab)*t/max));
}
static void draw_glyph(int x,int y,char ch,u32 fg){
    if(ch<32||ch>126) ch='?';
    const unsigned char*g=font8x16[ch-32];
    for(int j=0;j<16;j++){
        unsigned char bits=g[j];
        for(int i=0;i<8;i++) if(bits&(0x80>>i)) px(x+i,y+j,fg);
    }
}
static int text_width(const char*s){ return (int)strlen(s)*8; }
static void draw_text(int x,int y,const char*s,u32 fg){
    for(;*s;s++,x+=8) draw_glyph(x,y,*s,fg);
}
static void draw_text_bold(int x,int y,const char*s,u32 fg){
    draw_text(x,y,s,fg); draw_text(x+1,y,s,fg);
}
static void draw_text_clip(int x,int y,const char*s,u32 fg,int max_px){
    int n=max_px/8;
    for(int i=0;s[i]&&i<n;i++) draw_glyph(x+i*8,y,s[i],fg);
}
/* wrapped text; returns y after last line */
static int draw_text_wrap(int x,int y,int w,const char*s,u32 fg,int max_lines){
    int cols=w/8; if(cols<1) cols=1;
    int col=0,lines=0;
    for(int i=0;s[i];i++){
        if(s[i]=='\n'||col>=cols){
            col=0; y+=16; lines++;
            if(lines>=max_lines) return y;
            if(s[i]=='\n') continue;
            if(s[i]==' ') continue;
        }
        draw_glyph(x+col*8,y,s[i],fg);
        col++;
    }
    return y+16;
}
static void draw_image_rgb332(int x,int y,int w,int h,const u8*pixels){
    for(int j=0;j<h;j++) for(int i=0;i<w;i++){
        u8 v=pixels[j*w+i];
        u32 r=((v>>5)&7)*255/7,g=((v>>2)&7)*255/7,b=(v&3)*255/3;
        px(x+i,y+j,(r<<16)|(g<<8)|b);
    }
}
static void draw_logo(int cx,int cy,int r){
    draw_circle(cx,cy,r,accent_color,0);
    draw_circle(cx,cy,r/3,COL_VIOLET,1);
    fill_rect(cx+r-2,cy-r-2,4,4,COL_WHITE);
}
static void draw_app_icon(int type,int x,int y,int size){
    fill_rounded(x,y,size,size,8,app_colors[type]);
    border_rect(x+1,y+1,size-2,size-2,COL_EDGE);
    int cx=x+size/2,cy=y+size/2;
    switch(type){
        case APP_TERMINAL:
            draw_text(cx-12,cy-8,">_",COL_WHITE); break;
        case APP_FILES:
            fill_rect(cx-11,cy-4,22,13,0xF59E0B);
            fill_rect(cx-11,cy-8,10,5,0xFBBF24); break;
        case APP_MONITOR:
            for(int i=0;i<4;i++)
                fill_rect(cx-12+i*7,cy+8-(4+i*4),4,4+i*4,COL_GREEN);
            break;
        case APP_SETTINGS:
            draw_circle(cx,cy,8,COL_WHITE,0);
            draw_circle(cx,cy,3,COL_WHITE,1);
            for(int i=0;i<8;i++){
                int dx=(i%3-1)*10,dy=(i/3-1)*10;
                if(dx||dy) px(cx+dx,cy+dy,COL_WHITE);
            }
            break;
        case APP_EDITOR:
            fill_rect(cx-8,cy-11,16,22,COL_WHITE);
            for(int i=0;i<4;i++) fill_rect(cx-5,cy-7+i*5,10,2,COL_DIM);
            break;
        case APP_CALC:
            for(int r=0;r<3;r++) for(int cix=0;cix<3;cix++)
                fill_rect(cx-10+cix*8,cy-10+r*8,5,5,
                          (r==2&&cix==2)?accent_color:COL_WHITE);
            break;
        case APP_AI:
            draw_logo(cx,cy,11); break;
        case APP_BROWSER:
            draw_circle(cx,cy,11,COL_WHITE,0);
            draw_line(cx-11,cy-4,cx+11,cy-4,COL_WHITE);
            draw_line(cx-11,cy+5,cx+11,cy+5,COL_WHITE);
            draw_circle(cx,cy,3,accent_color,1); break;
        case APP_NETWORK:
            draw_circle(cx,cy,11,COL_WHITE,0);
            draw_line(cx-11,cy,cx+11,cy,COL_WHITE);
            draw_line(cx,cy-11,cx,cy+11,COL_WHITE);
            draw_circle(cx,cy,3,accent_color,1); break;
        default:
            draw_text(cx-4,cy-8,"W",COL_WHITE); break;
    }
}
static void draw_button(int x,int y,int w,int h,const char*label,int primary){
    fill_rounded(x,y,w,h,6,primary?accent_color:COL_PANEL2);
    border_rect(x,y,w,h,primary?accent_color:COL_EDGE);
    int tx=x+(w-text_width(label))/2;
    draw_text_clip(tx,y+(h-16)/2,label,primary?0x06202B:COL_TEXT,w-6);
}
static int point_in(int x,int y,int rx,int ry,int rw,int rh){
    return x>=rx&&y>=ry&&x<rx+rw&&y<ry+rh;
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
    w->minimized=0;
    w->z=++z_counter;
    focus_id=id;
    dirty=1;
}
static void close_window(int id){
    struct window*w=win_by_id(id);
    if(!w) return;
    int was_focus=(focus_id==id);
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
        if(w<220) w=220;
        if(h<150) h=150;
        if(w>(int)scr_w-DOCK_W-8) w=(int)scr_w-DOCK_W-8;
        if(h>(int)scr_h-TOP_H-TASKBAR_H-8) h=(int)scr_h-TOP_H-TASKBAR_H-8;
        if(x<DOCK_W+4) x=DOCK_W+4;
        if(y<TOP_H+4) y=TOP_H+4;
        if(x+w>(int)scr_w-4) x=(int)scr_w-4-w;
        if(y+h>(int)scr_h-TASKBAR_H-4) y=(int)scr_h-TASKBAR_H-4-h;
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
                "Ask me anything.\nTry: open calculator\n"
                "search security\nsystem info\n");
        }
        focus_window(win->id);
        return win;
    }
    gui_notify("window limit reached");
    return NULL;
}
static struct window*launch_app(int type){
    if(type<0||type>=APP_WASM) return NULL;
    struct window*existing=win_by_type(type);
    if(existing){ focus_window(existing->id); return existing; }
    int cascade=(window_count()%5)*28;
    int x=DOCK_W+24+cascade,y=TOP_H+24+cascade,w=520,h=380;
    switch(type){
        case APP_TERMINAL: x=DOCK_W+20; y=TOP_H+20; w=560; h=440; break;
        case APP_AI: x=(int)scr_w-356; y=TOP_H+20; w=336; h=440; break;
        case APP_CALC: w=300; h=400; break;
        case APP_SETTINGS: w=560; h=430; break;
        case APP_FILES: w=620; h=430; break;
        case APP_MONITOR: w=520; h=400; break;
        case APP_EDITOR: w=560; h=430; break;
        case APP_NETWORK: w=540; h=430; break;
        case APP_BROWSER: w=680; h=500; break;
        default: break;
    }
    struct window*win=create_window(type,app_titles[type],x,y,w,h,-1);
    if(win){
        char msg[64];
        snprintf(msg,sizeof msg,"%s opened",app_titles[type]);
        gui_notify(msg);
    }
    return win;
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
        w->x=DOCK_W+4; w->y=TOP_H+4;
        w->w=(int)scr_w-DOCK_W-8;
        w->h=(int)scr_h-TOP_H-TASKBAR_H-8;
        w->maximized=1;
    }
    dirty=1;
}
static void content_rect(struct window*w,int*x,int*y,int*cw,int*ch){
    *x=w->x+8; *y=w->y+TITLE_H+6;
    *cw=w->w-16; *ch=w->h-TITLE_H-14;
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
static const u32 console_palette[8]={
    0xE6E9F5,0x8A93B2,0x6EE7FF,0xA78BFA,0x7EE2A8,0xFFC978,0xFF7A90,0xFFFFFF
};
static void input_box(int x,int y,int w,const char*text,const char*placeholder,int focused){
    fill_rounded(x,y,w,30,6,0x0A0F22);
    border_rect(x,y,w,30,focused?accent_color:COL_EDGE);
    if(text[0]) draw_text_clip(x+8,y+7,text,COL_TEXT,w-24);
    else draw_text_clip(x+8,y+7,placeholder,COL_DIM,w-24);
    if(focused&&(ticks/50)%2==0){
        int cx=x+8+text_width(text);
        if(cx<x+w-10) fill_rect(cx,y+6,2,18,accent_color);
    }
}
static void text_input_key(char*buf,int*len,int max,int ch,int code){
    if(ch=='\b'||ch==0x7F||code==0x109){
        if(*len>0) buf[--(*len)]=0;
    } else if(ch>=32&&ch<127&&*len<max-1){
        buf[*len]=(char)ch;
        buf[++(*len)]=0;
    }
    dirty=1;
}

static void draw_terminal(struct window*w,int cx,int cy,int cw,int ch){
    (void)w;
    fill_rounded(cx-4,cy-4,cw+8,ch+8,8,0x070B18);
    int cols=cw/8,rows=ch/16;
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
    for(int r=0;r<rows;r++){
        int gy=start_row+r;
        if(gy>=total_rows) break;
        for(int cix=0;cix<cols;cix++){
            int gx=start_col+cix;
            if(gx>=total_cols) break;
            char ch=console_grid_char(gx,gy);
            if(ch!=' ')
                draw_glyph(cx+cix*8,cy+r*16,ch,
                           console_palette[console_grid_color(gx,gy)&7]);
        }
    }
    int cur_x=console_cursor_x()-start_col;
    int cur_y=console_cursor_y()-start_row;
    if(cur_x>=0&&cur_x<cols&&cur_y>=0&&cur_y<rows&&(ticks/50)%2==0)
        fill_rect(cx+cur_x*8,cy+cur_y*16+14,8,2,accent_color);
}

static int file_list_indices(struct window*w,int*idx,int max){
    if(w->input_len>0) return obj_search(w->input,idx,max);
    int n=0;
    for(int i=0;i<MAX_OBJECTS&&n<max;i++)
        if(objects[i].used) idx[n++]=i;
    return n;
}
static void draw_files(struct window*w,int cx,int cy,int cw,int ch){
    input_box(cx,cy,cw-8,w->input,"search objects by meaning...",w->field_focus==0);
    int list_w=cw*45/100;
    int list_y=cy+40,list_h=ch-92;
    fill_rounded(cx,list_y,list_w,list_h,8,0x0A0F22);
    int idx[MAX_OBJECTS];
    int n=file_list_indices(w,idx,MAX_OBJECTS);
    int rows=list_h/24;
    for(int r=0;r<rows;r++){
        int i=w->scroll+r;
        if(i>=n) break;
        struct object*o=&objects[idx[i]];
        int ry=list_y+4+r*24;
        if(idx[i]==w->selected)
            fill_rounded(cx+4,ry,list_w-8,22,5,COL_PANEL2);
        draw_app_icon(APP_FILES,cx+8,ry+2,18);
        draw_text_clip(cx+32,ry+3,o->name,
                       idx[i]==w->selected?COL_WHITE:COL_TEXT,list_w-40);
    }
    if(n==0) draw_text(cx+12,list_y+12,"no objects match",COL_DIM);
    int px=cx+list_w+12,pw=cw-list_w-20;
    fill_rounded(px,list_y,pw,list_h,8,0x0A0F22);
    struct object*sel=(w->selected>=0&&w->selected<MAX_OBJECTS&&
                       objects[w->selected].used)?&objects[w->selected]:NULL;
    if(sel){
        draw_text_bold(px+10,list_y+8,sel->name,COL_WHITE);
        char meta[96];
        snprintf(meta,sizeof meta,"%u B  owner %s",sel->len,sel->owner);
        draw_text_clip(px+10,list_y+28,meta,COL_DIM,pw-20);
        draw_text_clip(px+10,list_y+46,sel->tags,accent_color,pw-20);
        draw_text_wrap(px+10,list_y+70,pw-20,sel->content,COL_TEXT,
                       (list_h-80)/16);
    } else {
        draw_text(px+10,list_y+12,"select an object",COL_DIM);
    }
    int by=cy+ch-42;
    draw_button(cx,by,118,32,"Open Editor",1);
    draw_button(cx+126,by,82,32,"Delete",0);
    draw_button(cx+216,by,96,32,"New Note",0);
    draw_button(cx+320,by,82,32,"Sync",0);
}
static void files_click(struct window*w,int lx,int ly,int cw,int ch){
    if(ly<34){ w->field_focus=0; return; }
    int list_w=cw*45/100;
    int list_y=40,list_h=ch-92;
    if(point_in(lx,ly,0,list_y,list_w,list_h)){
        int idx[MAX_OBJECTS];
        int n=file_list_indices(w,idx,MAX_OBJECTS);
        int i=w->scroll+(ly-list_y-4)/24;
        if(i>=0&&i<n){ w->selected=idx[i]; dirty=1; }
        return;
    }
    int by=ch-42;
    struct object*sel=(w->selected>=0&&w->selected<MAX_OBJECTS&&
                       objects[w->selected].used)?&objects[w->selected]:NULL;
    if(point_in(lx,ly,0,by,118,32)&&sel){
        struct window*ed=launch_app(APP_EDITOR);
        if(ed){
            strncpy(ed->editor_name,sel->name,sizeof ed->editor_name-1);
            strncpy(ed->editor,sel->content,sizeof ed->editor-1);
            ed->editor_len=strlen(ed->editor);
            ed->editor_cursor=ed->editor_len;
            gui_notify("object opened in editor");
        }
    } else if(point_in(lx,ly,126,by,82,32)&&sel){
        char msg[80];
        snprintf(msg,sizeof msg,"deleted object %s",sel->name);
        obj_delete(PR_USER,sel->name);
        w->selected=-1;
        gui_notify(msg);
    } else if(point_in(lx,ly,216,by,96,32)){
        for(int i=1;i<100;i++){
            char name[32];
            snprintf(name,sizeof name,"note-%d",i);
            if(!obj_find(name)){
                obj_create(PR_USER,name,"user note","new note\n");
                w->selected=(int)(obj_find(name)-objects);
                gui_notify("new object created");
                break;
            }
        }
    } else if(point_in(lx,ly,320,by,82,32)){
        gui_notify(obj_sync()==0?"object store synced":"sync failed");
    }
    dirty=1;
}

static void draw_bar(int x,int y,int w,int pct,u32 color,const char*label,
                     const char*value){
    draw_text(x,y,label,COL_DIM);
    draw_text_clip(x+w-text_width(value),y,value,COL_TEXT,w);
    fill_rounded(x,y+18,w,10,5,0x0A0F22);
    if(pct<0) pct=0;
    if(pct>100) pct=100;
    if(pct) fill_rounded(x,y+18,w*pct/100,10,5,color);
}
static void draw_monitor(struct window*w,int cx,int cy,int cw,int ch){
    (void)w;
    u32 total_kb,used_kb,ht,hu,fb;
    pmm_stats(&total_kb,&used_kb);
    heap_stats(&ht,&hu,&fb);
    char buf[96];
    snprintf(buf,sizeof buf,"%u / %u MiB",used_kb/1024,total_kb/1024);
    draw_bar(cx,cy,cw-8,total_kb?used_kb*100/total_kb:0,accent_color,
             "physical memory",buf);
    snprintf(buf,sizeof buf,"%u / %u KiB",hu/1024,ht/1024);
    draw_bar(cx,cy+44,cw-8,ht?hu*100/ht:0,COL_VIOLET,"kernel heap",buf);
    int y=cy+92;
    snprintf(buf,sizeof buf,"uptime %u:%02u:%02u   cells %d   objects %d",
             ticks/360000,(ticks/6000)%60,(ticks/100)%60,
             task_count_active(),obj_count());
    draw_text_clip(cx,y,buf,COL_TEXT,cw); y+=22;
    snprintf(buf,sizeof buf,"desktop %ux%u  %d fps  mouse %d,%d  windows %d",
             scr_w,scr_h,fps_value,mouse_x,mouse_y,window_count());
    draw_text_clip(cx,y,buf,COL_DIM,cw); y+=22;
    snprintf(buf,sizeof buf,"AI cell %d   net service cell %d   audit %u entries",
             ai_service_pid(),net_service_pid(),audit_count());
    draw_text_clip(cx,y,buf,COL_DIM,cw); y+=28;
    draw_text_bold(cx,y,"cells",COL_WHITE); y+=20;
    for(int i=0;i<MAX_TASKS&&y<cy+ch-16;i++){
        struct task*t=&tasks[i];
        if(t->state==TASK_UNUSED) continue;
        snprintf(buf,sizeof buf,"%-3d %-16s %-8s %s ticks %u",t->id,t->name,
                 t->state==TASK_DEAD?"dead":t->state==TASK_SLEEPING?"sleeping":
                 t->state==TASK_WAITING?"waiting":"ready",
                 t->is_user?"ring3":"kernel",t->ticks_used);
        draw_text_clip(cx,y,buf,t->state==TASK_DEAD?COL_DIM:COL_TEXT,cw);
        y+=17;
    }
}

static void settings_save(void){
    char buf[160];
    snprintf(buf,sizeof buf,"accent=%d\nwallpaper=%d\nmouse_speed=%d\nicons=%d\nseconds=%d\n",
             accent_idx,wallpaper_style,mouse_speed,icons_visible,seconds_visible);
    obj_replace(PR_USER,"desktop-settings","desktop settings",buf);
    obj_sync();
}
static void settings_load(void){
    struct object*o=obj_find("desktop-settings");
    if(!o) return;
    const char*p;
    if((p=strcasestr(o->content,"accent="))) accent_idx=atoi(p+7)%4;
    if(accent_idx<0) accent_idx=0;
    accent_color=accent_choices[accent_idx];
    if((p=strcasestr(o->content,"wallpaper="))) wallpaper_style=atoi(p+10)%3;
    if((p=strcasestr(o->content,"mouse_speed="))){
        mouse_speed=atoi(p+12);
        if(mouse_speed<1)mouse_speed=1;
        if(mouse_speed>4)mouse_speed=4;
    }
    if((p=strcasestr(o->content,"icons="))) icons_visible=atoi(p+6)!=0;
    if((p=strcasestr(o->content,"seconds="))) seconds_visible=atoi(p+8)!=0;
}
static void draw_settings(struct window*w,int cx,int cy,int cw,int ch){
    (void)w; (void)ch;
    int y=cy;
    char buf[128];
    draw_text_bold(cx,y,"Display",COL_WHITE); y+=22;
    snprintf(buf,sizeof buf,"VESA framebuffer %ux%u x32, double-buffered, %d fps",
             scr_w,scr_h,fps_value);
    draw_text_clip(cx,y,buf,COL_DIM,cw); y+=26;
    draw_text(cx,y,"Accent",COL_TEXT);
    for(int i=0;i<4;i++){
        int x=cx+110+i*44;
        fill_rounded(x,y-4,34,24,6,accent_choices[i]);
        if(i==accent_idx) border_rect(x-2,y-6,38,28,COL_WHITE);
    }
    draw_text(cx+292,y,accent_names[accent_idx],COL_DIM); y+=34;
    draw_text(cx,y,"Wallpaper",COL_TEXT);
    const char*wp[3]={"Orbit","Grid","Plain"};
    for(int i=0;i<3;i++)
        draw_button(cx+110+i*92,y-6,84,28,wp[i],wallpaper_style==i);
    y+=38;
    draw_text_bold(cx,y,"Input",COL_WHITE); y+=24;
    draw_text(cx,y,"Mouse speed",COL_TEXT);
    draw_button(cx+110,y-6,34,28,"-",0);
    snprintf(buf,sizeof buf,"%d",mouse_speed);
    draw_text(cx+158,y,buf,COL_WHITE);
    draw_button(cx+182,y-6,34,28,"+",0);
    snprintf(buf,sizeof buf,"PS/2 mouse %s, keyboard IRQ1",
             mouse_present()?"present":"not detected");
    draw_text_clip(cx+232,y,buf,COL_DIM,cw-232); y+=36;
    draw_button(cx,y,190,30,icons_visible?"Desktop icons: on":"Desktop icons: off",0);
    draw_button(cx+200,y,190,30,seconds_visible?"Clock seconds: on":"Clock seconds: off",0);
    y+=44;
    draw_text_bold(cx,y,"App permissions (app-sandbox)",COL_WHITE); y+=24;
    struct { const char*name; u32 right; } perms[4]={
        {"GUI",RIGHT_GUI},{"AI",RIGHT_AI},{"INPUT",RIGHT_INPUT},{"IPC",RIGHT_IPC}
    };
    for(int i=0;i<4;i++){
        int on=(cap_rights_of(PR_APP)&perms[i].right)!=0;
        char label[48];
        snprintf(label,sizeof label,"%s: %s",perms[i].name,on?"granted":"withheld");
        draw_button(cx+(i%2)*200,y+(i/2)*38,190,30,label,on);
    }
    y+=84;
    draw_text_bold(cx,y,"Network & system",COL_WHITE); y+=22;
    {
        struct net_status nst;
        if(net_status_cached(&nst)==0)
            snprintf(buf,sizeof buf,"%s %u.%u.%u.%u via %u.%u.%u.%u (DHCP %s)",
                     virtio_present()?"virtio-net":"e1000",
                     nst.ip>>24,(nst.ip>>16)&255,(nst.ip>>8)&255,nst.ip&255,
                     nst.gateway>>24,(nst.gateway>>16)&255,
                     (nst.gateway>>8)&255,nst.gateway&255,
                     nst.dhcp_state==2?"bound":"pending");
        else
            snprintf(buf,sizeof buf,"network service not answering");
    }
    draw_text_clip(cx,y,buf,COL_DIM,cw-110);
    draw_button(cx+cw-104,y-6,96,28,"Ping",0);
    y+=30;
    snprintf(buf,sizeof buf,"Noema 1.1, %d objects, AI cell %d, audit %u",
             obj_count(),ai_service_pid(),audit_count());
    draw_text_clip(cx,y,buf,COL_DIM,cw);
}
static void settings_click(struct window*w,int lx,int ly,int cw,int ch){
    (void)w;(void)cw;(void)ch;
    int y=22+26;                        /* accent row */
    if(ly>=y-4&&ly<y+20){
        for(int i=0;i<4;i++) if(point_in(lx,ly,110+i*44,y-4,34,24)){
            accent_idx=i; accent_color=accent_choices[i];
            settings_save(); gui_notify("accent changed"); dirty=1; return;
        }
    }
    y+=34;                              /* wallpaper row */
    if(ly>=y-6&&ly<y+22){
        for(int i=0;i<3;i++) if(point_in(lx,ly,110+i*92,y-6,84,28)){
            wallpaper_style=i; settings_save();
            gui_notify("wallpaper changed"); dirty=1; return;
        }
    }
    y+=38+24;                           /* mouse speed row */
    if(point_in(lx,ly,110,y-6,34,28)&&mouse_speed>1){
        mouse_speed--; settings_save(); dirty=1; return;
    }
    if(point_in(lx,ly,182,y-6,34,28)&&mouse_speed<4){
        mouse_speed++; settings_save(); dirty=1; return;
    }
    y+=36;                              /* toggles */
    if(point_in(lx,ly,0,y,190,30)){
        icons_visible=!icons_visible; settings_save(); dirty=1; return;
    }
    if(point_in(lx,ly,200,y,190,30)){
        seconds_visible=!seconds_visible; settings_save(); dirty=1; return;
    }
    y+=44+24;                           /* permissions */
    struct { const char*name; u32 right; } perms[4]={
        {"GUI",RIGHT_GUI},{"AI",RIGHT_AI},{"INPUT",RIGHT_INPUT},{"IPC",RIGHT_IPC}
    };
    for(int i=0;i<4;i++){
        if(point_in(lx,ly,(i%2)*200,y+(i/2)*38,190,30)){
            if(cap_rights_of(PR_APP)&perms[i].right)
                cap_revoke(PR_APP,perms[i].right);
            else
                cap_grant(PR_APP,perms[i].right,0);
            char msg[64];
            snprintf(msg,sizeof msg,"app %s permission toggled",perms[i].name);
            gui_notify(msg);
            audit_log(PR_USER,"desktop permission toggle",1);
            dirty=1; return;
        }
    }
    y+=84+22;                           /* network ping */
    if(point_in(lx,ly,cw-104,y-6,96,28)){
        gui_notify(net_ping_as(PR_USER)==0?"gateway ping ok":"gateway ping failed");
        dirty=1;
    }
}

static void fmt_ip(char*buf,int cap,u32 ip){
    snprintf(buf,cap,"%u.%u.%u.%u",ip>>24,(ip>>16)&255,(ip>>8)&255,ip&255);
}
/* ---------------- Browser (HTTP/HTTPS, HTML subset, no JS) ---------- */
#define BROWSER_MAX_LINES 220
struct browser_line { char text[104]; char url[160]; int is_link,heading; };
static struct browser_line browser_lines[BROWSER_MAX_LINES];
static int browser_line_count;
static char browser_status[192]="Enter an http:// or https:// address";
static char browser_current_url[256];
static char browser_history[8][256];
static int browser_history_count;
static char browser_trust_fp[65];
static char browser_trust_host[128];
static u8 browser_response[24576];

static void browser_add_line(const char*text,int heading){
    if(browser_line_count>=BROWSER_MAX_LINES) return;
    struct browser_line*l=&browser_lines[browser_line_count++];
    memset(l,0,sizeof *l);
    strncpy(l->text,text,sizeof l->text-1);
    l->heading=heading;
}
static char browser_cur[104];
static int browser_cur_len,browser_cur_heading;
static char browser_link_url[160];
static int browser_link_line;
static void browser_flush_line(void){
    while(browser_cur_len>0&&browser_cur[browser_cur_len-1]==' ')
        browser_cur[--browser_cur_len]=0;
    if(browser_cur_len>0){
        browser_add_line(browser_cur,browser_cur_heading);
        if(browser_link_url[0]&&browser_link_line<0)
            browser_link_line=browser_line_count-1;
    }
    browser_cur_len=0;
    browser_cur[0]=0;
}
static void browser_putc(char c){
    if(c=='\n'){ browser_flush_line(); return; }
    if(c=='\t') c=' ';
    if(c==' '&&(browser_cur_len==0||browser_cur[browser_cur_len-1]==' '))
        return;
    if(browser_cur_len>=100){
        /* wrap at last space if possible */
        int cut=browser_cur_len;
        for(int i=browser_cur_len-1;i>40;i--)
            if(browser_cur[i]==' '){ cut=i; break; }
        char rest[104];
        strncpy(rest,browser_cur+cut+(browser_cur[cut]==' '?1:0),
                sizeof rest-1);
        rest[sizeof rest-1]=0;
        browser_cur[cut]=0;
        browser_cur_len=cut;
        browser_flush_line();
        strncpy(browser_cur,rest,sizeof browser_cur-1);
        browser_cur_len=strlen(browser_cur);
        if(c==' ') return;
    }
    if(browser_cur_len<103){
        browser_cur[browser_cur_len++]=c;
        browser_cur[browser_cur_len]=0;
    }
}
static void browser_puts(const char*s){
    while(*s) browser_putc(*s++);
}
static int tag_is(const char*tag,const char*name){
    int n=strlen(name);
    return !strncasecmp(tag,name,n)&&
           (tag[n]==0||tag[n]==' '||tag[n]=='/'||tag[n]=='>');
}
static void browser_render_html(const char*html,int len){
    browser_line_count=0;
    browser_cur_len=0; browser_cur[0]=0; browser_cur_heading=0;
    browser_link_url[0]=0; browser_link_line=-1;
    int i=0,in_script=0,in_style=0,in_title=0;
    char title[96]={0};
    while(i<len){
        if(html[i]=='<'){
            int j=i+1;
            while(j<len&&html[j]!='>'&&j-i<512) j++;
            char tag[512];
            int taglen=j-i-1;
            if(taglen>511) taglen=511;
            memcpy(tag,html+i+1,taglen);
            tag[taglen]=0;
            int closing=tag[0]=='/';
            const char*t=closing?tag+1:tag;
            if(tag_is(t,"script")) in_script=!closing;
            else if(tag_is(t,"style")) in_style=!closing;
            else if(tag_is(t,"title")){
                in_title=!closing;
                if(closing&&title[0]){
                    browser_flush_line();
                    browser_cur_heading=1;
                    browser_puts(title);
                    browser_flush_line();
                    browser_cur_heading=0;
                    browser_flush_line();
                }
            }
            else if(!in_script&&!in_style){
                if(tag_is(t,"h1")||tag_is(t,"h2")||tag_is(t,"h3")){
                    browser_flush_line();
                    browser_cur_heading=closing?0:1;
                    if(closing) browser_flush_line();
                } else if(tag_is(t,"p")||tag_is(t,"div")||tag_is(t,"br")||
                          tag_is(t,"tr")||tag_is(t,"li")||
                          tag_is(t,"ul")||tag_is(t,"ol")||
                          tag_is(t,"blockquote")||tag_is(t,"pre")){
                    browser_flush_line();
                    if(tag_is(t,"li")&&!closing) browser_puts("- ");
                } else if(tag_is(t,"a")){
                    if(!closing){
                        const char*href=strcasestr(tag,"href=");
                        browser_link_url[0]=0;
                        browser_link_line=-1;
                        if(href){
                            href+=5;
                            char quote=0;
                            if(*href=='"'||*href=='\'') quote=*href++;
                            int k=0;
                            while(*href&&k<159&&
                                  (quote?*href!=quote:
                                         (*href!=' '&&*href!='>')))
                                browser_link_url[k++]=*href++;
                            browser_link_url[k]=0;
                        }
                        browser_puts(" [");
                    } else {
                        browser_puts("] ");
                        if(browser_link_url[0]){
                            browser_flush_line();
                            if(browser_link_line>=0){
                                struct browser_line*l=
                                    &browser_lines[browser_link_line];
                                strncpy(l->url,browser_link_url,
                                        sizeof l->url-1);
                                l->is_link=1;
                            }
                            browser_link_url[0]=0;
                            browser_link_line=-1;
                        }
                    }
                }
            }
            i=j+1;
            continue;
        }
        if(in_script||in_style){ i++; continue; }
        if(html[i]=='&'){
            int semi=i;
            while(semi<len&&html[semi]!=';'&&semi-i<10) semi++;
            if(semi<len&&html[semi]==';'){
                char ent[12];
                int elen=semi-i-1;
                if(elen>11) elen=11;
                memcpy(ent,html+i+1,elen); ent[elen]=0;
                char c=0;
                if(!strcmp(ent,"amp")) c='&';
                else if(!strcmp(ent,"lt")) c='<';
                else if(!strcmp(ent,"gt")) c='>';
                else if(!strcmp(ent,"quot")) c='"';
                else if(!strcmp(ent,"apos")||!strcmp(ent,"#39")) c='\'';
                else if(!strcmp(ent,"nbsp")) c=' ';
                else if(ent[0]=='#'){
                    int v=atoi(ent+1);
                    if(v>=32&&v<127) c=(char)v;
                }
                if(c){
                    if(in_title){
                        int tl=strlen(title);
                        if(tl<94){ title[tl]=c; title[tl+1]=0; }
                    } else browser_putc(c);
                    i=semi+1;
                    continue;
                }
            }
        }
        char c=html[i++];
        if(c=='\r') continue;
        if(in_title){
            int tl=strlen(title);
            if(tl<94&&c!='\n'){ title[tl]=c; title[tl+1]=0; }
            continue;
        }
        browser_putc(c=='\n'?' ':c);
    }
    browser_flush_line();
    if(browser_line_count==0)
        browser_add_line("(empty page)",0);
}
static int browser_chunked_decode(char*body,int len){
    char*readp=body,*writep=body,*end=body+len;
    while(readp<end){
        char*line_end=(char*)strstr(readp,"\r\n");
        if(!line_end) break;
        int chunk=0;
        for(char*p=readp;p<line_end;p++){
            int v;
            if(*p>='0'&&*p<='9') v=*p-'0';
            else if(*p>='a'&&*p<='f') v=*p-'a'+10;
            else if(*p>='A'&&*p<='F') v=*p-'A'+10;
            else break;
            chunk=chunk*16+v;
        }
        readp=line_end+2;
        if(chunk==0) break;
        if(readp+chunk>end) chunk=(int)(end-readp);
        memmove(writep,readp,chunk);
        writep+=chunk;
        readp+=chunk+2;
    }
    *writep=0;
    return (int)(writep-body);
}
static void browser_resolve_url(const char*base,const char*link,
                                char*out,int max){
    if(!strncmp(link,"http://",7)||!strncmp(link,"https://",8)){
        strncpy(out,link,max-1); out[max-1]=0; return;
    }
    /* split base into scheme://authority + path */
    const char*auth=strstr(base,"://");
    if(!auth){ strncpy(out,link,max-1); out[max-1]=0; return; }
    auth+=3;
    const char*path=strchr(auth,'/');
    int prefix_len=path?(int)(path-base):(int)strlen(base);
    if(link[0]=='/'&&link[1]=='/'){
        const char*colon=strchr(base,':');
        snprintf(out,max,"%.*s:%s",(int)(colon-base),base,link);
    } else if(link[0]=='/'){
        snprintf(out,max,"%.*s%s",prefix_len,base,link);
    } else if(link[0]=='#'){
        strncpy(out,base,max-1); out[max-1]=0;
    } else {
        const char*last=path?strrchr(path,'/'):NULL;
        int dir_len=last?(int)(last-base)+1:prefix_len+1;
        if(!path)
            snprintf(out,max,"%s/%s",base,link);
        else
            snprintf(out,max,"%.*s%s",dir_len,base,link);
    }
}
static void browser_navigate(struct window*w,const char*url,int push){
    char full[256];
    if(!strncmp(url,"http://",7)||!strncmp(url,"https://",8))
        strncpy(full,url,sizeof full-1);
    else
        snprintf(full,sizeof full,"https://%s",url);
    full[sizeof full-1]=0;
    if(push&&browser_current_url[0]&&
       strcmp(browser_current_url,full)!=0&&
       browser_history_count<8){
        strncpy(browser_history[browser_history_count++],
                browser_current_url,255);
    }
    strncpy(browser_current_url,full,sizeof browser_current_url-1);
    strncpy(w->input,full,sizeof w->input-1);
    w->input_len=strlen(w->input);
    w->scroll=0;
    browser_trust_fp[0]=0;
    snprintf(browser_status,sizeof browser_status,"Loading %s ...",full);
    dirty=1;
    char err[128]={0},fingerprint[65]={0};
    int owner=current_task?current_task->id:0;
    int total=web_fetch(owner,full,browser_response,
                        sizeof browser_response,err,sizeof err,fingerprint);
    if(total<0){
        browser_line_count=0;
        browser_add_line("Could not load page",1);
        browser_add_line(err,0);
        if(fingerprint[0]){
            browser_add_line("Leaf certificate fingerprint:",0);
            browser_add_line(fingerprint,0);
            browser_add_line("Trust it explicitly to continue. "
                             "The pin is stored as an object you can "
                             "inspect and delete.",0);
            strncpy(browser_trust_fp,fingerprint,
                    sizeof browser_trust_fp-1);
            const char*auth=strstr(full,"://");
            auth=auth?auth+3:full;
            int hlen=0;
            while(auth[hlen]&&auth[hlen]!='/'&&auth[hlen]!=':'&&
                  hlen<127)
                hlen++;
            memcpy(browser_trust_host,auth,hlen);
            browser_trust_host[hlen]=0;
        }
        snprintf(browser_status,sizeof browser_status,"Error: %s",err);
        dirty=1;
        return;
    }
    char*resp=(char*)browser_response;
    char*headers_end=(char*)strstr(resp,"\r\n\r\n");
    char*body=headers_end?headers_end+4:resp;
    int body_len=total-(int)(body-resp);
    int status=0;
    if(!strncmp(resp,"HTTP/",5)){
        const char*sp=strchr(resp,' ');
        if(sp) status=atoi(sp+1);
    }
    if(headers_end&&strcasestr(resp,"transfer-encoding: chunked")&&
       strcasestr(resp,"transfer-encoding: chunked")<headers_end)
        body_len=browser_chunked_decode(body,body_len);
    browser_render_html(body,body_len);
    snprintf(browser_status,sizeof browser_status,
             "HTTP %d - %d bytes - %s",status,total,
             !strncmp(full,"https://",8)?"TLS 1.3 validated":"plain HTTP");
    dirty=1;
}
static void draw_browser(struct window*w,int cx,int cy,int cw,int ch){
    draw_button(cx,cy,44,30,"<",0);
    draw_button(cx+50,cy,44,30,"R",0);
    input_box(cx+100,cy,cw-176,w->input,"https://example.com/",1);
    draw_button(cx+cw-70,cy,62,30,"Go",1);
    int sy=cy+38;
    draw_text_clip(cx,sy,browser_status,
                   browser_trust_fp[0]?COL_AMBER:COL_DIM,cw);
    int page_y=sy+22;
    int page_h=ch-(page_y-cy)-(browser_trust_fp[0]?42:8);
    fill_rounded(cx,page_y,cw,page_h,8,0x0A0F22);
    border_rect(cx,page_y,cw,page_h,COL_EDGE);
    int rows=(page_h-16)/16;
    for(int r=0;r<rows;r++){
        int idx=w->scroll+r;
        if(idx>=browser_line_count) break;
        struct browser_line*l=&browser_lines[idx];
        u32 color=l->heading?COL_WHITE:l->is_link?accent_color:COL_TEXT;
        if(l->heading)
            draw_text_bold(cx+10,page_y+8+r*16,l->text,color);
        else
            draw_text_clip(cx+10,page_y+8+r*16,l->text,color,cw-20);
    }
    if(browser_trust_fp[0]){
        int by=cy+ch-36;
        draw_button(cx,by,190,32,"Trust certificate",1);
        draw_text_clip(cx+202,by+8,"pin stored as tls-pin object",
                       COL_DIM,cw-202);
    }
}
static void browser_click(struct window*w,int lx,int ly,int cw,int ch){
    if(point_in(lx,ly,0,0,44,30)){
        if(browser_history_count>0){
            char url[256];
            strncpy(url,browser_history[--browser_history_count],
                    sizeof url-1);
            url[sizeof url-1]=0;
            browser_current_url[0]=0;
            browser_navigate(w,url,0);
        }
        return;
    }
    if(point_in(lx,ly,50,0,44,30)){
        if(browser_current_url[0])
            browser_navigate(w,browser_current_url,0);
        return;
    }
    if(point_in(lx,ly,cw-70,0,62,30)){
        if(w->input[0]) browser_navigate(w,w->input,1);
        return;
    }
    if(browser_trust_fp[0]&&point_in(lx,ly,0,ch-36,190,32)){
        if(tls_trust_store(browser_trust_host,browser_trust_fp)==0){
            gui_notify("certificate pinned");
            browser_navigate(w,browser_current_url,0);
        }
        return;
    }
    int page_y=38+22;
    if(ly>=page_y){
        int row=(ly-page_y-8)/16;
        int idx=w->scroll+row;
        if(idx>=0&&idx<browser_line_count&&browser_lines[idx].is_link){
            char resolved[256];
            browser_resolve_url(browser_current_url,
                                browser_lines[idx].url,
                                resolved,sizeof resolved);
            browser_navigate(w,resolved,1);
        }
    }
    dirty=1;
}
static void browser_key(struct window*w,int ch,int code){
    if(ch=='\n'){
        if(w->input[0]) browser_navigate(w,w->input,1);
    } else if(code==0x101){             /* up */
        if(w->scroll>0) w->scroll--;
        dirty=1;
    } else if(code==0x102){             /* down */
        if(w->scroll<browser_line_count-1) w->scroll++;
        dirty=1;
    } else if(code==0x107){             /* PgUp */
        w->scroll-=12; if(w->scroll<0) w->scroll=0;
        dirty=1;
    } else if(code==0x108){             /* PgDn */
        w->scroll+=12;
        if(w->scroll>browser_line_count-1)
            w->scroll=browser_line_count>0?browser_line_count-1:0;
        dirty=1;
    } else {
        text_input_key(w->input,&w->input_len,sizeof w->input,ch,code);
    }
}

static void draw_network(struct window*w,int cx,int cy,int cw,int ch){
    (void)ch;
    struct net_link_info info;
    virtio_link_info(&info);
    struct net_status st;
    int have=net_status_cached(&st)==0;
    char buf[160],ipb[24];
    int y=cy;
    draw_text_bold(cx,y,info.virtio?"virtio0 - virtio-net":
                   info.present?"e1000 - intel fallback":"no network device",
                   COL_WHITE);
    y+=24;
    snprintf(buf,sizeof buf,"MAC %02x:%02x:%02x:%02x:%02x:%02x   link %s   queue %u   irq %u (%u)",
             info.mac[0],info.mac[1],info.mac[2],info.mac[3],info.mac[4],
             info.mac[5],info.link_up?"up":"down",info.queue_size,
             info.irq,info.irq_count);
    draw_text_clip(cx,y,buf,COL_DIM,cw); y+=26;
    if(have){
        fmt_ip(ipb,sizeof ipb,st.ip);
        snprintf(buf,sizeof buf,"IPv4        %s",ipb);
        draw_text(cx,y,buf,COL_TEXT); y+=20;
        fmt_ip(ipb,sizeof ipb,st.mask);
        snprintf(buf,sizeof buf,"Subnet      %s",ipb);
        draw_text(cx,y,buf,COL_TEXT); y+=20;
        fmt_ip(ipb,sizeof ipb,st.gateway);
        snprintf(buf,sizeof buf,"Gateway     %s",ipb);
        draw_text(cx,y,buf,COL_TEXT); y+=20;
        fmt_ip(ipb,sizeof ipb,st.dns);
        snprintf(buf,sizeof buf,"DNS         %s",ipb);
        draw_text(cx,y,buf,COL_TEXT); y+=20;
        snprintf(buf,sizeof buf,"DHCP        %s%s",
                 st.dhcp_state==2?"bound":st.dhcp_state==3?"static fallback":
                 st.dhcp_state==1?"discovering":"init",
                 st.dhcp_state==2?" (lease active)":"");
        draw_text(cx,y,buf,st.dhcp_state>=2?COL_GREEN:COL_AMBER); y+=20;
        snprintf(buf,sizeof buf,"Service     cell %d, stack in ring 3",
                 net_service_pid());
        draw_text(cx,y,buf,COL_TEXT); y+=20;
        snprintf(buf,sizeof buf,"Frames      tx %u (%u B)  rx %u (%u B)  dropped %u",
                 st.tx_frames,st.tx_bytes,st.rx_frames,st.rx_bytes,st.dropped);
        draw_text_clip(cx,y,buf,COL_DIM,cw); y+=20;
        snprintf(buf,sizeof buf,"Sockets     %u open, %u TCP established, %u ARP entries",
                 st.sockets_open,st.tcp_conns,st.arp_entries);
        draw_text_clip(cx,y,buf,COL_DIM,cw); y+=28;
    } else {
        draw_text(cx,y,"Network service not answering yet.",COL_AMBER);
        y+=28;
    }
    draw_button(cx,y,150,30,"Renew DHCP",0);
    draw_button(cx+162,y,150,30,"Ping Gateway",0);
    draw_button(cx+324,y,150,30,"DNS Test",0);
    y+=42;
    if(w->input[0]) draw_text_clip(cx,y,w->input,accent_color,cw);
    y+=24;
    draw_text_clip(cx,y,"Apps need NET capability: grant app network 60",
                   COL_DIM,cw);
}
static void network_click(struct window*w,int lx,int ly,int cw,int ch){
    (void)cw;(void)ch;
    int y=24+26;
    struct net_status st;
    if(net_status_cached(&st)==0) y+=20*6+28;
    else y+=28;
    if(point_in(lx,ly,0,y,150,30)){
        char cmd[]="dhcp";
        net_command(cmd);
        snprintf(w->input,sizeof w->input,"DHCP renewal requested");
        gui_notify("DHCP renewal requested");
    } else if(point_in(lx,ly,162,y,150,30)){
        int ok=net_ping_as(PR_USER)==0;
        snprintf(w->input,sizeof w->input,"gateway ping %s",
                 ok?"ok - network path works":"failed");
        gui_notify(w->input);
    } else if(point_in(lx,ly,324,y,150,30)){
        u32 ip=0;
        if(net_dns_resolve("example.com",0,0,&ip)==0)
            snprintf(w->input,sizeof w->input,"example.com -> %u.%u.%u.%u",
                     ip>>24,(ip>>16)&255,(ip>>8)&255,ip&255);
        else
            snprintf(w->input,sizeof w->input,
                     "DNS test failed (resolver unreachable?)");
        gui_notify(w->input);
    }
    dirty=1;
}
static void draw_editor(struct window*w,int cx,int cy,int cw,int ch){
    draw_text(cx,cy+7,"Object",COL_DIM);
    input_box(cx+64,cy,cw-72,w->editor_name,"object name",w->field_focus==1);
    int ey=cy+42,eh=ch-96;
    fill_rounded(cx,ey,cw-8,eh,8,0x0A0F22);
    border_rect(cx,ey,cw-8,eh,w->field_focus==0?accent_color:COL_EDGE);
    int cols=(cw-28)/8,rows=(eh-16)/16;
    int line=0,col=0,cur_line=0,cur_col=0;
    for(int i=0;i<w->editor_cursor&&i<w->editor_len;i++){
        if(w->editor[i]=='\n'){ cur_line++; cur_col=0; }
        else if(++cur_col>=cols){ cur_line++; cur_col=0; }
    }
    int start_line=cur_line-rows+1;
    if(start_line<0) start_line=0;
    line=0; col=0;
    for(int i=0;i<w->editor_len;i++){
        char c=w->editor[i];
        if(c=='\n'){ line++; col=0; continue; }
        if(line>=start_line&&line<start_line+rows)
            draw_glyph(cx+10+col*8,ey+8+(line-start_line)*16,c,COL_TEXT);
        if(++col>=cols){ line++; col=0; }
    }
    if(w->field_focus==0&&(ticks/50)%2==0&&cur_line>=start_line)
        fill_rect(cx+10+cur_col*8,ey+8+(cur_line-start_line)*16+14,8,2,accent_color);
    int by=cy+ch-42;
    draw_button(cx,by,92,32,"Load",0);
    draw_button(cx+100,by,92,32,"Save",1);
    draw_button(cx+200,by,92,32,"Clear",0);
    char buf[64];
    snprintf(buf,sizeof buf,"%d chars",w->editor_len);
    draw_text(cx+308,by+8,buf,COL_DIM);
}
static void editor_load(struct window*w){
    struct object*o=obj_find(w->editor_name);
    if(!o){ gui_notify("object not found"); return; }
    strncpy(w->editor,o->content,sizeof w->editor-1);
    w->editor[sizeof w->editor-1]=0;
    w->editor_len=strlen(w->editor);
    w->editor_cursor=w->editor_len;
    gui_notify("object loaded");
    dirty=1;
}
static void editor_save(struct window*w){
    if(!w->editor_name[0]){ gui_notify("name the object first"); return; }
    int rc=obj_replace(PR_USER,w->editor_name,"editor note",w->editor);
    if(rc==0) obj_sync();
    gui_notify(rc==0?"saved and synced":"save failed");
    dirty=1;
}
static void editor_click(struct window*w,int lx,int ly,int cw,int ch){
    if(point_in(lx,ly,64,0,cw-72,30)){ w->field_focus=1; dirty=1; return; }
    int by=ch-42;
    if(point_in(lx,ly,0,by,92,32)) editor_load(w);
    else if(point_in(lx,ly,100,by,92,32)) editor_save(w);
    else if(point_in(lx,ly,200,by,92,32)){
        w->editor_len=0; w->editor_cursor=0; w->editor[0]=0; dirty=1;
    } else if(ly>=42&&ly<by-8){
        w->field_focus=0; dirty=1;
    }
}
static void editor_key(struct window*w,int ch,int code,int mods){
    if(w->field_focus==1){
        int len=strlen(w->editor_name);
        text_input_key(w->editor_name,&len,sizeof w->editor_name,ch,code);
        if(ch=='\n') editor_load(w);
        return;
    }
    if((mods&2)&&ch=='s'){ editor_save(w); return; }
    if(ch=='\b'||ch==0x7F){
        if(w->editor_cursor>0){
            memmove(w->editor+w->editor_cursor-1,w->editor+w->editor_cursor,
                    w->editor_len-w->editor_cursor+1);
            w->editor_cursor--; w->editor_len--;
        }
    } else if(code==0x109){             /* delete */
        if(w->editor_cursor<w->editor_len){
            memmove(w->editor+w->editor_cursor,w->editor+w->editor_cursor+1,
                    w->editor_len-w->editor_cursor);
            w->editor_len--;
        }
    } else if(code==0x103){ if(w->editor_cursor>0) w->editor_cursor--; }
    else if(code==0x104){ if(w->editor_cursor<w->editor_len) w->editor_cursor++; }
    else if(code==0x105) w->editor_cursor=0;
    else if(code==0x106) w->editor_cursor=w->editor_len;
    else if((ch=='\n'||ch=='\t'||(ch>=32&&ch<127))&&
            w->editor_len<(int)sizeof w->editor-2){
        memmove(w->editor+w->editor_cursor+1,w->editor+w->editor_cursor,
                w->editor_len-w->editor_cursor+1);
        w->editor[w->editor_cursor++]=(char)(ch=='\t'?' ':ch);
        w->editor_len++;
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
static void draw_calc(struct window*w,int cx,int cy,int cw,int ch){
    fill_rounded(cx,cy,cw-8,74,8,0x0A0F22);
    border_rect(cx,cy,cw-8,74,COL_EDGE);
    draw_text_clip(cx+12,cy+10,w->calc_expr[0]?w->calc_expr:"0",COL_WHITE,cw-32);
    draw_text_clip(cx+12,cy+40,w->calc_result,accent_color,cw-32);
    int bw=(cw-8-18)/4,bh=(ch-96-24)/5;
    for(int i=0;i<20;i++){
        int x=cx+(i%4)*(bw+6),y=cy+86+(i/4)*(bh+6);
        draw_button(x,y,bw,bh,calc_keys[i],
                    calc_keys[i][0]=='='||calc_keys[i][0]=='C');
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
static void calc_click(struct window*w,int lx,int ly,int cw,int ch){
    int bw=(cw-8-18)/4,bh=(ch-96-24)/5;
    for(int i=0;i<20;i++){
        int x=(i%4)*(bw+6),y=86+(i/4)*(bh+6);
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
static void ai_handle_prompt(struct window*w,const char*prompt){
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
    snprintf(full,sizeof full,"User: %.100s\nNoema:",prompt);
    int req=ai_kernel_ask(PR_USER,gui_pid,full,strlen(full),160,70,1);
    if(req<0){
        snprintf(line,sizeof line,
                 "Noema: local model unavailable (rc=%d). "
                 "Try 'ai load noema-tiny' in Terminal.\n",req);
        ai_append(w,line);
        return;
    }
    w->ai_busy=1;
    ai_append(w,"Noema: ");
}
static void ai_confirm(struct window*w,int yes){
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
    } else if(w->ai_pending_action==2){
        int rc=obj_delete(PR_USER,w->ai_pending_arg);
        snprintf(line,sizeof line,"Noema: %s '%s'.\n",
                 rc==0?"deleted":"could not delete",w->ai_pending_arg);
        ai_append(w,line);
    }
    w->ai_pending_action=0;
    dirty=1;
}
static void draw_ai(struct window*w,int cx,int cy,int cw,int ch){
    int transcript_h=ch-118;
    fill_rounded(cx,cy,cw-8,transcript_h,8,0x0A0F22);
    /* show tail of transcript */
    int cols=(cw-28)/8,rows=(transcript_h-16)/16;
    int total_lines=1,col=0;
    for(int i=0;w->ai_text[i];i++){
        if(w->ai_text[i]=='\n'){ total_lines++; col=0; }
        else if(++col>=cols){ total_lines++; col=0; }
    }
    int skip=total_lines-rows;
    if(skip<0) skip=0;
    const char*p=w->ai_text;
    int line=0;
    col=0;
    while(*p&&line<skip){
        if(*p=='\n'){ line++; col=0; }
        else if(++col>=cols){ line++; col=0; }
        p++;
    }
    draw_text_wrap(cx+10,cy+8,cw-28,p,COL_TEXT,rows);
    if(w->ai_busy)
        draw_text(cx+10,cy+transcript_h-20,"streaming from local model...",
                  accent_color);
    int chip_y=cy+transcript_h+8;
    draw_button(cx,chip_y,132,28,"Open Calculator",0);
    draw_button(cx+140,chip_y,112,28,"System info",0);
    draw_button(cx+260,chip_y,132,28,"Search security",0);
    int input_y=cy+ch-42;
    if(w->ai_pending_action){
        draw_button(cx,input_y,130,32,"Confirm",1);
        draw_button(cx+138,input_y,130,32,"Cancel",0);
    } else {
        input_box(cx,input_y,cw-104,w->input,"ask Noema...",w->field_focus==0);
        draw_button(cx+cw-96,input_y,88,32,w->ai_busy?"...":"Ask",1);
    }
}
static void ai_submit(struct window*w){
    if(w->ai_busy||w->input_len==0) return;
    char prompt[128];
    strncpy(prompt,w->input,sizeof prompt-1);
    prompt[sizeof prompt-1]=0;
    w->input[0]=0; w->input_len=0;
    ai_handle_prompt(w,prompt);
}
static void ai_click(struct window*w,int lx,int ly,int cw,int ch){
    int transcript_h=ch-118;
    int chip_y=transcript_h+8;
    if(point_in(lx,ly,0,chip_y,132,28)) ai_handle_prompt(w,"open calculator");
    else if(point_in(lx,ly,140,chip_y,112,28)) ai_handle_prompt(w,"system info");
    else if(point_in(lx,ly,260,chip_y,132,28)) ai_handle_prompt(w,"search security");
    else if(w->ai_pending_action&&point_in(lx,ly,0,ch-42,130,32)) ai_confirm(w,1);
    else if(w->ai_pending_action&&point_in(lx,ly,138,ch-42,130,32)) ai_confirm(w,0);
    else if(point_in(lx,ly,cw-96,ch-42,88,32)) ai_submit(w);
    else if(ly>=ch-42) w->field_focus=0;
    dirty=1;
}
static void ai_poll(struct window*w){
    if(!w->ai_busy) return;
    char chunk[128];
    int done=0;
    int n=ai_recv_chunk(gui_pid,chunk,sizeof chunk,0,&done);
    if(n>0){
        chunk[n]=0;
        ai_append(w,chunk);
    } else if(n==-1){
        ai_append(w,"\n");
        w->ai_busy=0;
        gui_notify("AI response complete");
    } else if(n==-2){
        ai_append(w,"\n[service died; monitor will restart it]\n");
        w->ai_busy=0;
    }
}

static void draw_wasm(struct window*w,int cx,int cy,int cw,int ch){
    fill_rect(cx-4,cy-4,cw+8,ch+8,0x0A0F22);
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
        draw_text(cx+12,cy+12,"WASM window (no draw commands yet)",COL_DIM);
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
static void app_click(struct window*w,int lx,int ly,int cw,int ch,int button){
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
static void app_key(struct window*w,int ch,int code,int mods){
    switch(w->type){
        case APP_TERMINAL:
            if(ch) input_push((char)ch);
            break;
        case APP_FILES:
            if(ch=='\n'){
                int idx[MAX_OBJECTS];
                int n=file_list_indices(w,idx,MAX_OBJECTS);
                if(n>0) w->selected=idx[0];
                dirty=1;
            } else text_input_key(w->input,&w->input_len,
                                  sizeof w->input,ch,code);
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
            if(ch=='\n') ai_submit(w);
            else text_input_key(w->input,&w->input_len,
                                sizeof w->input,ch,code);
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

/* ---------------- desktop chrome ---------------- */
static void dock_icon_rect(int i,int*x,int*y){
    *x=10; *y=TOP_H+64+i*58;
}
static void desktop_icon_rect(int i,int*x,int*y){
    *x=(int)scr_w-88; *y=TOP_H+14+i*72;
}
static void draw_window_frame(struct window*w){
    int focused=(w->id==focus_id);
    fill_rounded(w->x+4,w->y+6,w->w,w->h,12,0x02040A);       /* shadow */
    fill_rounded(w->x,w->y,w->w,w->h,12,focused?accent_color:COL_EDGE);
    fill_rounded(w->x+1,w->y+1,w->w-2,w->h-2,11,COL_PANEL);
    fill_rounded(w->x+1,w->y+1,w->w-2,TITLE_H,11,
                 focused?COL_PANEL2:0x111830);
    fill_rect(w->x+1,w->y+TITLE_H-8,w->w-2,8,
               focused?COL_PANEL2:0x111830);
    draw_app_icon(w->type,w->x+8,w->y+5,20);
    draw_text_clip(w->x+36,w->y+7,w->title,
                   focused?COL_WHITE:COL_DIM,w->w-150);
    if(w->type==APP_WASM){
        char buf[32];
        snprintf(buf,sizeof buf,"cell %d",w->owner_pid);
        draw_text(w->x+w->w-150,w->y+7,buf,COL_DIM);
    }
    const char*glyphs[3]={"x","[]","_"}; /* close,max,min right-to-left */
    for(int i=0;i<3;i++){
        int bx=w->x+w->w-34-i*34,by=w->y+5;
        fill_rounded(bx,by,28,20,5,i==0?0x3A1620:COL_PANEL);
        draw_text(bx+(28-text_width(glyphs[i]))/2,by+2,glyphs[i],
                  i==0?COL_RED:COL_TEXT);
    }
    int cx,cy,cw,ch;
    content_rect(w,&cx,&cy,&cw,&ch);
    clip_set(cx,cy,cw,ch);
    draw_app_content(w,cx,cy,cw,ch);
    clip_reset();
    /* resize grip */
    for(int i=0;i<3;i++)
        draw_line(w->x+w->w-6-i*5,w->y+w->h-2,
                  w->x+w->w-2,w->y+w->h-6-i*5,COL_DIM);
}
static void draw_launcher(void){
    int pw=600,ph=500;
    if(pw>(int)scr_w-80) pw=(int)scr_w-80;
    if(ph>(int)scr_h-90) ph=(int)scr_h-90;
    int x=((int)scr_w-pw)/2,y=TOP_H+18;
    fill_rounded(x+4,y+6,pw,ph,16,0x02040A);
    fill_rounded(x,y,pw,ph,16,accent_color);
    fill_rounded(x+1,y+1,pw-2,ph-2,15,0x0D1430);
    draw_logo(x+30,y+28,13);
    draw_text_bold(x+52,y+20,"Launch",COL_WHITE);
    draw_text(x+52,y+38,"native apps and WASM apps, capability-gated",COL_DIM);
    input_box(x+20,y+64,pw-40,launcher_query,"search applications...",1);
    int shown=0;
    for(int i=0;i<APP_WASM;i++){
        if(launcher_query_len&&!strcasestr(app_titles[i],launcher_query)&&
           !strcasestr(app_names[i],launcher_query))
            continue;
        int gx=x+24+(shown%4)*((pw-48)/4);
        int gy=y+112+(shown/4)*96;
        draw_app_icon(i,gx+((pw-48)/4-52)/2,gy,52);
        int tw=text_width(app_titles[i]);
        draw_text_clip(gx+((pw-48)/4-tw)/2,gy+58,app_titles[i],COL_TEXT,
                       (pw-48)/4);
        shown++;
    }
    int wy=y+112+((shown+3)/4)*96+8;
    draw_text_bold(x+20,wy,"WASM applications",COL_WHITE);
    wy+=24;
    int wshown=0;
    for(int i=0;i<wasm_app_count&&wshown<12;i++){
        if(launcher_query_len&&!strcasestr(wasm_apps[i].name,launcher_query))
            continue;
        int bx=x+20+(wshown%3)*((pw-40)/3);
        int by=wy+(wshown/3)*38;
        if(by+32>y+ph-12) break;
        draw_button(bx,by,(pw-40)/3-8,32,wasm_apps[i].name,0);
        wshown++;
    }
    if(!shown&&!wshown)
        draw_text(x+20,y+130,"nothing matches that search",COL_DIM);
}
static void launcher_geometry(int*x,int*y,int*pw,int*ph){
    *pw=600; *ph=500;
    if(*pw>(int)scr_w-80) *pw=(int)scr_w-80;
    if(*ph>(int)scr_h-90) *ph=(int)scr_h-90;
    *x=((int)scr_w-*pw)/2; *y=TOP_H+18;
}
static void draw_desktop_gui(void){
    clip_reset();
    for(u32 yy=0;yy<scr_h;yy++){
        u32 c=lerp_color(COL_BG_TOP,COL_BG_BOT,(int)yy,(int)scr_h);
        u32*row=&backbuffer[yy*scr_w];
        for(u32 xx=0;xx<scr_w;xx++) row[xx]=c;
    }
    if(wallpaper_style==0){
        int cx=(int)scr_w*68/100,cy=(int)scr_h*42/100;
        for(int r=70;r<=300;r+=46)
            draw_circle(cx,cy,r,lerp_color(COL_EDGE,accent_color,r,420),0);
        draw_circle(cx,cy,26,COL_VIOLET,1);
        draw_circle(cx,cy,13,accent_color,1);
        fill_rect(cx+196,cy-150,7,7,COL_WHITE);
        fill_rect(cx-238,cy+96,5,5,accent_color);
    } else if(wallpaper_style==1){
        for(int x=DOCK_W;x<(int)scr_w;x+=36)
            fill_rect(x,TOP_H,1,scr_h-TOP_H-TASKBAR_H,0x141C3A);
        for(int y=TOP_H;y<(int)scr_h-TASKBAR_H;y+=36)
            fill_rect(DOCK_W,y,scr_w-DOCK_W,1,0x141C3A);
    }
    if(icons_visible){
        for(int i=0;i<APP_WASM;i++){
            int x,y;
            desktop_icon_rect(i,&x,&y);
            if(y+78>(int)scr_h-TASKBAR_H) break;
            draw_app_icon(i,x+12,y,48);
            static const char*short_names[APP_WASM]={
                "Terminal","Files","Monitor","Settings","Editor","Calc","AI","Network","Browser"
            };
            int tw=text_width(short_names[i]);
            draw_text_clip(x+(72-tw)/2,y+54,short_names[i],COL_TEXT,72);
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
    /* top bar */
    fill_rect(0,0,scr_w,TOP_H,0x0A0F22);
    fill_rect(0,TOP_H-1,scr_w,1,COL_EDGE);
    draw_logo(22,TOP_H/2,11);
    draw_text_bold(48,10,"NOEMA",COL_WHITE);
    struct window*fw=win_by_id(focus_id);
    draw_text_clip(128,10,fw?fw->title:"Desktop",COL_DIM,300);
    int hh,mm,ss,dd,mo,yy;
    rtc_now(&hh,&mm,&ss,&dd,&mo,&yy);
    char clockbuf[64];
    if(seconds_visible)
        snprintf(clockbuf,sizeof clockbuf,"%04d-%02d-%02d  %02d:%02d:%02d",
                 yy,mo,dd,hh,mm,ss);
    else
        snprintf(clockbuf,sizeof clockbuf,"%04d-%02d-%02d  %02d:%02d",
                 yy,mo,dd,hh,mm);
    draw_text((int)scr_w-text_width(clockbuf)-14,10,clockbuf,COL_TEXT);
    int tray_x=(int)scr_w-text_width(clockbuf)-150;
    draw_circle(tray_x,18,5,ai_service_pid()>=0?COL_GREEN:COL_RED,1);
    draw_text(tray_x+10,10,"AI",COL_DIM);
    {
        struct net_status nst;
        u32 net_col=COL_RED;
        if(net_status_cached(&nst)==0)
            net_col=nst.dhcp_state>=2?COL_GREEN:COL_AMBER;
        draw_circle(tray_x+44,18,5,net_col,1);
    }
    draw_text(tray_x+54,10,"NET",COL_DIM);
    /* dock */
    fill_rect(0,TOP_H,DOCK_W,scr_h-TOP_H,0x0A0F22);
    fill_rect(DOCK_W-1,TOP_H,1,scr_h-TOP_H,COL_EDGE);
    fill_rounded(10,TOP_H+8,44,44,10,launcher_open?accent_color:COL_PANEL2);
    draw_logo(32,TOP_H+30,13);
    for(int i=0;i<APP_WASM;i++){
        int x,y;
        dock_icon_rect(i,&x,&y);
        if(y+44>(int)scr_h-TASKBAR_H-4) break;
        struct window*w=win_by_type(i);
        if(w&&w->id==focus_id)
            fill_rounded(x-4,y-4,52,52,12,COL_PANEL2);
        draw_app_icon(i,x,y,44);
        if(w) draw_circle(x+22,y+50,3,accent_color,1);
        if(hover_dock==i){
            fill_rounded(DOCK_W+8,y+8,text_width(app_titles[i])+18,28,6,
                         COL_PANEL2);
            border_rect(DOCK_W+8,y+8,text_width(app_titles[i])+18,28,COL_EDGE);
            draw_text(DOCK_W+17,y+14,app_titles[i],COL_WHITE);
        }
    }
    /* bottom taskbar with window pills */
    int bar_y=(int)scr_h-TASKBAR_H;
    fill_rect(DOCK_W,bar_y,scr_w-DOCK_W,TASKBAR_H,0x0A0F22);
    fill_rect(DOCK_W,bar_y,scr_w-DOCK_W,1,COL_EDGE);
    int pill_x=DOCK_W+10;
    for(int i=0;i<MAX_WINDOWS;i++){
        struct window*w=&windows[i];
        if(!w->used) continue;
        int pw=154;
        if(pill_x+pw>(int)scr_w-10) break;
        fill_rounded(pill_x,bar_y+6,pw,28,7,
                     w->id==focus_id?COL_PANEL2:COL_PANEL);
        border_rect(pill_x,bar_y+6,pw,28,
                    w->id==focus_id?accent_color:COL_EDGE);
        draw_app_icon(w->type,pill_x+5,bar_y+10,20);
        draw_text_clip(pill_x+30,bar_y+12,w->title,
                       w->minimized?COL_DIM:COL_TEXT,pw-36);
        pill_x+=pw+8;
    }
    if(launcher_open) draw_launcher();
    /* notifications */
    for(int i=0;i<3;i++){
        if(!toasts[i].text[0]||ticks>toasts[i].expiry) continue;
        int tw=text_width(toasts[i].text)+28;
        if(tw>420) tw=420;
        int x=(int)scr_w-tw-16,y=TOP_H+12+i*44;
        fill_rounded(x,y,tw,36,8,COL_PANEL2);
        border_rect(x,y,tw,36,accent_color);
        draw_circle(x+16,y+18,5,accent_color,1);
        draw_text_clip(x+28,y+10,toasts[i].text,COL_WHITE,tw-36);
    }
    /* mouse cursor */
    static const char*arrow[18]={
        "X...........","XX..........","XWX.........","XWWX........",
        "XWWWX.......","XWWWWX......","XWWWWWX.....","XWWWWWWX....",
        "XWWWWWWWX...","XWWWWXXXX...","XWWXWWX.....","XWX.XWWX....",
        "XX..XWWX....","X....XWWX...","......XWWX..","......XWWX..",
        ".......XX...","............"
    };
    for(int j=0;j<18;j++) for(int i=0;i<12;i++){
        char c=arrow[j][i];
        if(c=='X') px(mouse_x+i,mouse_y+j,0x02040A);
        else if(c=='W') px(mouse_x+i,mouse_y+j,COL_WHITE);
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
static void launcher_click(int x,int y){
    int lx,ly,pw,ph;
    launcher_geometry(&lx,&ly,&pw,&ph);
    if(!point_in(x,y,lx,ly,pw,ph)){ launcher_open=0; dirty=1; return; }
    int shown=0;
    for(int i=0;i<APP_WASM;i++){
        if(launcher_query_len&&!strcasestr(app_titles[i],launcher_query)&&
           !strcasestr(app_names[i],launcher_query))
            continue;
        int gx=lx+24+(shown%4)*((pw-48)/4);
        int gy=ly+112+(shown/4)*96;
        if(point_in(x,y,gx,gy,(pw-48)/4,84)){
            launcher_open=0;
            launch_app(i);
            return;
        }
        shown++;
    }
    int wy=ly+112+((shown+3)/4)*96+8+24;
    int wshown=0;
    for(int i=0;i<wasm_app_count&&wshown<12;i++){
        if(launcher_query_len&&!strcasestr(wasm_apps[i].name,launcher_query))
            continue;
        int bx=lx+20+(wshown%3)*((pw-40)/3);
        int by=wy+(wshown/3)*38;
        if(point_in(x,y,bx,by,(pw-40)/3-8,32)){
            launcher_open=0;
            int pid=wasm_launch_named(wasm_apps[i].name);
            char msg[80];
            if(pid>=0)
                snprintf(msg,sizeof msg,"%s started as cell %d",
                         wasm_apps[i].name,pid);
            else
                snprintf(msg,sizeof msg,"%s could not start",
                         wasm_apps[i].name);
            gui_notify(msg);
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
    if(point_in(x,y,10,TOP_H+8,44,44)){
        launcher_open=1;
        launcher_query[0]=0; launcher_query_len=0;
        dirty=1;
        return;
    }
    for(int i=0;i<APP_WASM;i++){
        int ix,iy;
        dock_icon_rect(i,&ix,&iy);
        if(point_in(x,y,ix,iy,44,44)){ launch_app(i); return; }
    }
    int bar_y=(int)scr_h-TASKBAR_H;
    if(y>=bar_y){
        int pill_x=DOCK_W+10;
        for(int i=0;i<MAX_WINDOWS;i++){
            struct window*w=&windows[i];
            if(!w->used) continue;
            if(point_in(x,y,pill_x,bar_y+6,154,28)){
                if(w->id==focus_id&&!w->minimized){
                    w->minimized=1;
                    focus_id=-1;
                    dirty=1;
                } else focus_window(w->id);
                return;
            }
            pill_x+=162;
        }
        return;
    }
    struct window*w=top_window_at(x,y);
    if(!w){
        if(icons_visible){
            for(int i=0;i<APP_WASM;i++){
                int ix,iy;
                desktop_icon_rect(i,&ix,&iy);
                if(point_in(x,y,ix,iy,72,80)){
                    if(last_click_id==100+i&&ticks-last_click_tick<45){
                        launch_app(i);
                        last_click_id=-1;
                    } else {
                        last_click_id=100+i;
                        last_click_tick=ticks;
                        gui_notify("double-click to open");
                    }
                    return;
                }
            }
        }
        focus_id=-1;
        dirty=1;
        return;
    }
    focus_window(w->id);
    /* window controls: close, maximize, minimize (right to left) */
    for(int i=0;i<3;i++){
        int bx=w->x+w->w-34-i*34,by=w->y+5;
        if(point_in(x,y,bx,by,28,20)){
            if(i==0){
                if(w->type==APP_WASM)
                    wasm_event_push(w,4,0,0,0,0);
                char msg[64];
                snprintf(msg,sizeof msg,"%s closed",w->title);
                close_window(w->id);
                gui_notify(msg);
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
        if(point_in(mouse_x,mouse_y,ix,iy,44,44)) hover_dock=i;
    }
    if(drag_id>=0){
        struct window*w=win_by_id(drag_id);
        if(w&&drag_mode==1){
            w->x=mouse_x-drag_off_x;
            w->y=mouse_y-drag_off_y;
            if(w->x<DOCK_W) w->x=DOCK_W;
            if(w->y<TOP_H) w->y=TOP_H;
            if(w->x+w->w>(int)scr_w) w->x=scr_w-w->w;
            if(w->y+w->h>(int)scr_h-TASKBAR_H)
                w->y=scr_h-TASKBAR_H-w->h;
        } else if(w&&drag_mode==2){
            w->w=mouse_x-w->x+8;
            w->h=mouse_y-w->y+8;
            if(w->w<240)w->w=240;
            if(w->h<170)w->h=170;
            if(w->x+w->w>(int)scr_w) w->w=scr_w-w->x-4;
            if(w->y+w->h>(int)scr_h-TASKBAR_H)
                w->h=scr_h-TASKBAR_H-w->y-4;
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
        if(ch=='\n'){
            for(int i=0;i<APP_WASM;i++){
                if(!launcher_query_len||strcasestr(app_titles[i],launcher_query)||
                   strcasestr(app_names[i],launcher_query)){
                    launcher_open=0;
                    launch_app(i);
                    return;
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
                       sizeof launcher_query,ch,code);
        return;
    }
    struct window*w=win_by_id(focus_id);
    if(w) app_key(w,ch,code,mods);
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
            snprintf(msg,sizeof msg,"WASM window '%s' cleaned up (cell ended)",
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
        if(dirty||had){
            draw_desktop_gui();
            dirty=0;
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
    mouse_x=scr_w/2; mouse_y=scr_h/2;
    settings_load();
    gui_active=1;
    console_set_gui_mode(1);
    clip_reset();
    launch_app(APP_TERMINAL);
    launch_app(APP_AI);
    focus_window(win_by_type(APP_TERMINAL)->id);
    gui_notify("Welcome to Noema Desktop - click the orbit to launch apps");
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
                                    DOCK_W+90+cascade,TOP_H+70+cascade,
                                    w,h+TITLE_H+14,owner_pid);
    if(!win) return -6;
    char msg[80];
    snprintf(msg,sizeof msg,"WASM window '%s' opened by cell %d",
             win->title,owner_pid);
    gui_notify(msg);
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
static void gui_status(void){
    kprintf("desktop: %ux%u framebuffer, double-buffered, %d fps, "
            "mouse %d,%d buttons %d (%s), focus %d, launcher %s\n",
            scr_w,scr_h,fps_value,mouse_x,mouse_y,mouse_buttons,
            mouse_present()?"PS/2 present":"PS/2 not detected",
            focus_id,launcher_open?"open":"closed");
    kprintf("settings: accent %s wallpaper %d mouse-speed %d icons %s\n",
            accent_names[accent_idx],wallpaper_style,mouse_speed,
            icons_visible?"on":"off");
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
static void gui_diag(void){
    console_set_color(COL_VIOLET);
    kprintf("desktop diagnostics\n");
    console_set_color(COL_FG);
    int fails=0;
    fails+=gui_diag_check("framebuffer + double buffer active",
                          gui_active&&scr_w>=640&&scr_h>=480);
    fails+=gui_diag_check("multiple windows managed",window_count()>=2);
    int before_x=mouse_x,before_y=mouse_y;
    struct in_event e;
    e.type=1; e.dx=12; e.dy=6; e.buttons=0; e.ch=e.code=e.mods=0;
    process_mouse(&e);
    fails+=gui_diag_check("mouse movement pipeline",
                          mouse_x!=before_x||mouse_y!=before_y);
    struct window*calc=launch_app(APP_CALC);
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
    }
    int wid=gui_sys_create(gui_pid,"diag-wasm",320,220);
    fails+=gui_diag_check("WASM window created via ABI",wid>0);
    if(wid>0){
        gui_sys_draw(gui_pid,wid,0,0,0,0,0,0x0A0F22,NULL,0);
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
void gui_command(char*rest){
    char*p=rest;
    char*sub=gui_next_tok(&p);
    while(*p==' ') p++;
    if(!gui_active){
        kprintf("desktop: no framebuffer (VGA text fallback)\n");
        return;
    }
    if(!sub||!strcmp(sub,"status")){ gui_status(); return; }
    if(!strcmp(sub,"diag")){ gui_diag(); return; }
    if(!strcmp(sub,"open")){
        char*name=gui_next_tok(&p);
        if(!name){ kprintf("usage: desktop open <terminal|files|monitor|settings|editor|calculator|ai>\n"); return; }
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
        launch_app(APP_TERMINAL);
        launch_app(APP_AI);
        launch_app(APP_CALC);
        struct window*calc=win_by_type(APP_CALC);
        if(calc){ calc->x=96; calc->y=356; calc->h=340; }
        struct window*mon=launch_app(APP_MONITOR);
        if(mon){ mon->x=430; mon->y=356; mon->w=440; mon->h=340; }
        struct window*term=win_by_type(APP_TERMINAL);
        if(term){ term->x=DOCK_W+20; term->y=TOP_H+16; term->w=560; term->h=290; }
        struct window*ai=win_by_type(APP_AI);
        if(ai){ ai->x=(int)scr_w-356; ai->y=TOP_H+16; ai->w=336; ai->h=290; }
        if(term) focus_window(term->id);
        gui_notify("Noema Desktop demo layout");
        dirty=1;
        kprintf("desktop: demo layout ready (%d windows)\n",window_count());
        return;
    }
    if(!strcmp(sub,"browse")){
        struct window*browser=launch_app(APP_BROWSER);
        if(browser&&*p) browser_navigate(browser,p,1);
        kprintf("desktop: browser %s\n",browser_status);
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
    if(!strcmp(sub,"launcher")){
        launcher_open=!launcher_open;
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
    kprintf("usage: desktop status|open <app>|close|focus|minimize|maximize|"
            "move|resize <id> ...|demo|ask <text>|browse <url>|launcher|notify <text>|diag\n");
}
