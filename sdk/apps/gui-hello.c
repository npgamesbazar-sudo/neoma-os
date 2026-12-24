/* gui-hello: a WASM app with a real desktop window.
 * Needs the GUI capability:  grant app gui 60
 * Click inside the window to change its color; press q or close it. */
#include "noema.h"

static unsigned char pixels[32*32];
static void text(int win,int x,int y,const char*s,int color){
    noema_gui_text(win,x,y,s,noema_strlen(s),color);
}

static void draw_scene(int win,int clicks){
    static const int colors[4]={0x164E63,0x5B21B6,0x14532D,0x7C2D12};
    noema_gui_clear(win,0x0A0F22);
    noema_gui_rect(win,16,16,288,64,colors[clicks&3]);
    text(win,28,28,"Hello from WASM",0xFFFFFF);
    text(win,28,48,"click me - press q to quit",0xE6E9F5);
    for(int y=0;y<32;y++)
        for(int x=0;x<32;x++)
            pixels[y*32+x]=(unsigned char)((x<<3)|(y>>2));
    noema_gui_image(win,16,96,32,32,pixels,32*32);
    text(win,60,104,"RGB332 image via gui_image",0x8A93B2);
    text(win,16,150,"window owned by kernel, clipped, capped",
                   0x6EE7FF);
}

NOEMA_MAIN {
    const char*title="gui-hello (WASM)";
    int win=noema_gui_create(title,noema_strlen(title),320,220);
    if(win==NOEMA_DENIED){
        noema_print_str("[gui-hello] gui denied: 'grant app gui 60'\n");
        return 3;
    }
    if(win<0){
        noema_print_str("[gui-hello] could not create window\n");
        return 1;
    }
    noema_print_str("[gui-hello] window created, waiting for events\n");
    int clicks=0;
    draw_scene(win,clicks);
    for(;;){
        int event[4]={0,0,0,0};
        int type=noema_gui_poll(win,500,event,4);
        if(type==NOEMA_EV_PRESS){
            clicks++;
            noema_print_str("[gui-hello] click at ");
            noema_print_int(event[1]);
            noema_print_str(",");
            noema_print_int(event[2]);
            noema_print_str("\n");
            draw_scene(win,clicks);
        } else if(type==NOEMA_EV_KEY){
            if(event[3]=='q'){
                noema_print_str("[gui-hello] q pressed, closing\n");
                noema_gui_close(win);
                return 0;
            }
        } else if(type==NOEMA_EV_CLOSE||type==-2){
            noema_print_str("[gui-hello] window closed by user\n");
            return 0;
        }
    }
}
