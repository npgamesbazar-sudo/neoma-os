/* Noema console: a graphical intent-console window on the VESA framebuffer,
 * with a VGA text-mode fallback and a serial mirror of everything printed
 * (the mirror is what the automated QEMU tests read).
 *
 * Design language "quiet orbit": deep indigo field, one calm window, cyan
 * accent, violet secondary. No taskbar, no icons - the intent line is the UI. */
#include "kernel.h"
#define FONT8X16_DEFINE
#include "font.h"

#define MAX_COLS 140
#define MAX_ROWS 48

static int gfx;
static volatile u32 *lfb;
static u32 pitch_px, scr_w, scr_h;
static int cols, rows;
static int cx, cy;
static int cur_color = COL_FG;
static char grid_ch[MAX_ROWS][MAX_COLS];
static u8   grid_col[MAX_ROWS][MAX_COLS];
static int cursor_visible = 1;
static int gui_mode;

static const u32 palette[] = {
    0xE6E9F5, /* FG     */
    0x8A93B2, /* DIM    */
    0x6EE7FF, /* ACCENT */
    0xA78BFA, /* VIOLET */
    0x7EE2A8, /* GREEN  */
    0xFFC978, /* AMBER  */
    0xFF7A90, /* RED    */
    0xFFFFFF, /* WHITE  */
};
#define C_BG_TOP    0x0B1026
#define C_BG_BOT    0x05070F
#define C_WIN       0x10172E
#define C_WIN_EDGE  0x2B3766
#define C_TITLE     0x161F42
#define C_BAR       0x0A0F22

/* window geometry (gfx) */
static int win_x, win_y, win_w, win_h, txt_x, txt_y;
#define TITLE_H 30

static u32 lerp_color(u32 a, u32 b, int t, int max){
    int ar=(a>>16)&255, ag=(a>>8)&255, ab=a&255;
    int br=(b>>16)&255, bg=(b>>8)&255, bb=b&255;
    int r=ar+(br-ar)*t/max, g=ag+(bg-ag)*t/max, bl=ab+(bb-ab)*t/max;
    return (u32)((r<<16)|(g<<8)|bl);
}
static void px(int x,int y,u32 c){
    if(x>=0 && y>=0 && x<(int)scr_w && y<(int)scr_h) lfb[y*pitch_px+x]=c;
}
static void fill_rect(int x,int y,int w,int h,u32 c){
    for(int j=0;j<h;j++){
        volatile u32 *row=&lfb[(y+j)*pitch_px+x];
        for(int i=0;i<w;i++) row[i]=c;
    }
}
static void fill_rounded(int x,int y,int w,int h,int r,u32 c){
    for(int j=0;j<h;j++){
        int inset=0;
        int dy = j<r ? r-1-j : (j>=h-r ? j-(h-r) : -1);
        if(dy>=0){
            /* inset = r - sqrt(r^2-dy^2), integer approximation */
            int v=r*r-dy*dy, s=0;
            while((s+1)*(s+1)<=v) s++;
            inset=r-s;
        }
        fill_rect(x+inset,y+j,w-2*inset,1,c);
    }
}
static void draw_glyph(int x,int y,char ch,u32 fg,u32 bg){
    if(ch<32||ch>126) ch='?';
    const unsigned char *g=font8x16[ch-32];
    for(int j=0;j<16;j++){
        volatile u32 *row=&lfb[(y+j)*pitch_px+x];
        unsigned char bits=g[j];
        for(int i=0;i<8;i++) row[i]=(bits&(0x80>>i))?fg:bg;
    }
}
static void draw_text(int x,int y,const char*s,u32 fg,u32 bg){
    for(;*s;s++,x+=8) draw_glyph(x,y,*s,fg,bg);
}
static void draw_logo(int cxp,int cyp){
    for(int j=-11;j<=11;j++) for(int i=-11;i<=11;i++){
        int d=i*i+j*j;
        if(d>=72 && d<=100) px(cxp+i,cyp+j,palette[COL_ACCENT]);      /* orbit ring */
        else if(d<=9) px(cxp+i,cyp+j,palette[COL_VIOLET]);            /* core */
    }
    fill_rect(cxp+7,cyp-10,4,4,palette[COL_WHITE]);                   /* satellite */
}
static void draw_desktop(void){
    for(u32 y=0;y<scr_h;y++){
        u32 c=lerp_color(C_BG_TOP,C_BG_BOT,(int)y,(int)scr_h);
        volatile u32 *row=&lfb[y*pitch_px];
        for(u32 x=0;x<scr_w;x++) row[x]=c;
    }
    fill_rect(0,0,(int)scr_w,34,C_BAR);
    fill_rect(0,34,(int)scr_w,1,C_WIN_EDGE);
    draw_logo(24,17);
    draw_text(44,9,"NOEMA",palette[COL_WHITE],C_BAR);
    draw_text(45,9,"NOEMA",palette[COL_WHITE],C_BAR); /* faux bold */
    draw_text(96,9,"intention-native OS",palette[COL_DIM],C_BAR);
    fill_rounded(win_x,win_y,win_w,win_h,12,C_WIN_EDGE);
    fill_rounded(win_x+1,win_y+1,win_w-2,win_h-2,11,C_WIN);
    fill_rounded(win_x+1,win_y+1,win_w-2,TITLE_H,11,C_TITLE);
    fill_rect(win_x+1,win_y+1+TITLE_H-11,win_w-2,11,C_TITLE);
    /* three quiet dots + title */
    const u32 dots[3]={palette[COL_RED],palette[COL_AMBER],palette[COL_GREEN]};
    for(int k=0;k<3;k++)
        for(int j=-4;j<=4;j++) for(int i=-4;i<=4;i++)
            if(i*i+j*j<=16) px(win_x+22+k*20+i,win_y+16+j,dots[k]);
    draw_text(win_x+88,win_y+8,"intent console  -  say what you want, Noema plans it",
              palette[COL_DIM],C_TITLE);
    const char *hint="type 'help'  -  or just ask:   do find files about security";
    int hx=((int)scr_w-(int)strlen(hint)*8)/2;
    draw_text(hx,(int)scr_h-28,hint,palette[COL_DIM],
              lerp_color(C_BG_TOP,C_BG_BOT,(int)scr_h-28,(int)scr_h));
}

/* ---------- text-mode fallback ---------- */
static volatile u16 *vga=(volatile u16*)0xB8000;
static const u8 vga_attr[]={0x0F,0x08,0x0B,0x0D,0x0A,0x0E,0x0C,0x0F};
static void vga_cursor(void){
    u16 pos=(u16)(cy*80+cx);
    outb(0x3D4,0x0F); outb(0x3D5,(u8)(pos&0xFF));
    outb(0x3D4,0x0E); outb(0x3D5,(u8)(pos>>8));
}

/* ---------- shared terminal logic ---------- */
static void draw_cell(int x,int y){
    if(!gfx){
        vga[y*80+x]=(u16)(grid_ch[y][x] | (vga_attr[grid_col[y][x]&7]<<8));
        return;
    }
    draw_glyph(txt_x+x*8,txt_y+y*16,grid_ch[y][x],palette[grid_col[y][x]&7],C_WIN);
}
static void draw_cursor(void){
    if(!gfx){ vga_cursor(); return; }
    draw_cell(cx,cy);
    if(cursor_visible)
        fill_rect(txt_x+cx*8,txt_y+cy*16+14,8,2,palette[COL_ACCENT]);
}
static void scroll_up(void){
    memmove(&grid_ch[0][0],&grid_ch[1][0],(size_t)(rows-1)*MAX_COLS);
    memmove(&grid_col[0][0],&grid_col[1][0],(size_t)(rows-1)*MAX_COLS);
    for(int x=0;x<cols;x++){ grid_ch[rows-1][x]=' '; grid_col[rows-1][x]=COL_FG; }
    if(gfx){
        if(!gui_mode){
            fill_rect(txt_x,txt_y,cols*8,rows*16,C_WIN);
            for(int y=0;y<rows;y++) for(int x=0;x<cols;x++)
                if(grid_ch[y][x]!=' ') draw_cell(x,y);
        }
    } else {
        for(int y=0;y<rows;y++) for(int x=0;x<cols;x++) draw_cell(x,y);
    }
}
static void newline(void){
    cx=0;
    if(++cy>=rows){ cy=rows-1; scroll_up(); }
}

/* console lock: cells (tasks) may print concurrently; IRQs never print */
static volatile int lock_owner=-1;
void console_panic_mode(void){
    lock_owner=-2;
    if(gfx&&gui_mode){           /* panic must be visible on screen */
        gui_mode=0;
        draw_desktop();
        for(int y=0;y<rows;y++) for(int x=0;x<cols;x++)
            if(grid_ch[y][x]!=' ') draw_cell(x,y);
    }
}
void console_set_gui_mode(int on){ gui_mode=on; }
int console_gui_mode(void){ return gui_mode; }
int console_fb_info(volatile u32**out_lfb,u32*out_pitch,u32*out_w,u32*out_h){
    if(!gfx) return -1;
    *out_lfb=lfb; *out_pitch=pitch_px; *out_w=scr_w; *out_h=scr_h;
    return 0;
}
char console_grid_char(int x,int y){
    if(x<0||y<0||x>=cols||y>=rows) return ' ';
    return grid_ch[y][x];
}
int console_grid_color(int x,int y){
    if(x<0||y<0||x>=cols||y>=rows) return COL_FG;
    return grid_col[y][x];
}
int console_cursor_x(void){ return cx; }
int console_cursor_y(void){ return cy; }
void console_unlock_force(void){ if(lock_owner!=-2) lock_owner=-1; }
static void console_lock(void){
    if(lock_owner==-2||!current_task) return;
    int me=current_task->id;
    for(;;){
        u32 f=irq_save();
        if(lock_owner==-1||lock_owner==me||
           (lock_owner>=0&&lock_owner<MAX_TASKS&&
            (tasks[lock_owner].state==TASK_DEAD||tasks[lock_owner].state==TASK_UNUSED))){
            lock_owner=me; irq_restore(f); return; }  /* steal from a dead cell */
        irq_restore(f);
        yield();
    }
}
static void console_unlock(void){
    if(lock_owner!=-2 && current_task && lock_owner==current_task->id) lock_owner=-1;
}

static void putc_locked(char c){
    serial_putc(c);
    if(c=='\r') return;
    if(c=='\n'){
        if(!gui_mode) draw_cell(cx,cy);
        newline();
        if(!gui_mode) draw_cursor();
        return;
    }
    if(c=='\t'){ int n=4-(cx%4); while(n--) putc_locked(' '); return; }
    if(c<32||c>126) c='?';
    grid_ch[cy][cx]=c;
    grid_col[cy][cx]=(u8)cur_color;
    if(!gui_mode) draw_cell(cx,cy);
    if(++cx>=cols) newline();
    cursor_visible=1;
    if(!gui_mode) draw_cursor();
}
void console_putc(char c){ console_lock(); putc_locked(c); console_unlock(); }
void console_write(const char*s,int len){
    console_lock();
    for(int i=0;i<len;i++) putc_locked(s[i]);
    console_unlock();
}
void console_puts(const char*s){
    console_lock();
    while(*s) putc_locked(*s++);
    console_unlock();
}
void console_backspace(void){
    console_lock();
    serial_puts("\b \b");
    if(cx>0){ if(!gui_mode) draw_cell(cx,cy); cx--;
              grid_ch[cy][cx]=' '; if(!gui_mode) draw_cell(cx,cy); }
    cursor_visible=1; if(!gui_mode) draw_cursor();
    console_unlock();
}
void console_set_color(int col){ cur_color=col; }
int console_color(void){ return cur_color; }
int console_is_gfx(void){ return gfx; }
int console_cols(void){ return cols; }
int console_rows(void){ return rows; }

void console_clear(void){
    console_lock();
    for(int y=0;y<MAX_ROWS;y++) for(int x=0;x<MAX_COLS;x++){
        grid_ch[y][x]=' '; grid_col[y][x]=COL_FG;
    }
    cx=cy=0;
    if(gfx){ if(!gui_mode) draw_desktop(); }
    else for(int i=0;i<80*25;i++) vga[i]=0x0F20;
    if(!gui_mode) draw_cursor();
    console_unlock();
}
void console_status_right(const char*s){
    if(!gfx||gui_mode) return;
    console_lock();
    int w=(int)strlen(s)*8;
    fill_rect((int)scr_w-w-16,0,w+16,34,C_BAR);
    draw_text((int)scr_w-w-16,9,s,palette[COL_DIM],C_BAR);
    console_unlock();
}
void console_cursor_tick(void){
    if(!gfx||gui_mode) return;
    if(lock_owner!=-1 && current_task && lock_owner!=current_task->id) return;
    cursor_visible=!cursor_visible;
    draw_cursor();
}

void console_init(struct boot_info*bi){
    if(bi && bi->magic==0x42454F4E && bi->lfb && bi->bpp==32 && bi->width>=640){
        gfx=1;
        lfb=(volatile u32*)bi->lfb;
        pitch_px=bi->pitch/4;
        scr_w=bi->width; scr_h=bi->height;
        win_x=42; win_y=56; win_w=(int)scr_w-84; win_h=(int)scr_h-56-42;
        txt_x=win_x+16; txt_y=win_y+TITLE_H+10;
        cols=(win_w-32)/8; if(cols>MAX_COLS) cols=MAX_COLS;
        rows=(win_h-TITLE_H-20)/16; if(rows>MAX_ROWS) rows=MAX_ROWS;
    } else {
        gfx=0; cols=80; rows=25;
    }
    console_clear();
}
