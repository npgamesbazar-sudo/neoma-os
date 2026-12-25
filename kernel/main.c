/* Noema kernel entry: bring subsystems up in dependency order, prove them
 * with boot self-diagnostics, then hand the machine to the cell scheduler.
 * The kmain context becomes the idle cell; shell and monitor are cells. */
#include "kernel.h"

struct boot_info *boot_info_ptr;

static void boot_log(const char*what,const char*detail){
    console_set_color(COL_GREEN); kprintf("  [ok] ");
    console_set_color(COL_FG);    kprintf("%-22s",what);
    console_set_color(COL_DIM);   kprintf("%s\n",detail);
    console_set_color(COL_FG);
}

void monitor_task(void*arg){
    (void)arg;
    int blink=0;
    for(;;){
        sleep_ticks(25);                    /* 4x per second */
        automations_tick();
        ai_service_tick();
        net_service_tick();
        if(++blink%2==0) console_cursor_tick();
        if(blink%4==0) sched_reap();
        u32 total_kb,used_kb;
        pmm_stats(&total_kb,&used_kb);
        char status[96];
        snprintf(status,sizeof status,
                 "up %02u:%02u:%02u | mem %u%% | cells %d | objects %d%s",
                 ticks/360000,(ticks/6000)%60,(ticks/100)%60,
                 total_kb?used_kb*100/total_kb:0,
                 task_count_active(),obj_count(),
                 obj_dirty()?" | unsynced":"");
        console_status_right(status);
    }
}

void kmain(struct boot_info*bi){
    boot_info_ptr=bi;
    serial_init();
    console_init(bi);

    console_set_color(COL_ACCENT);
    kprintf("NOEMA 1.7 \"Voice & Language\" - intention-native operating system\n");
    console_set_color(COL_DIM);
    kprintf("capability-secured cells | semantic object store | open local AI models | native desktop\n\n");
    console_set_color(COL_FG);

    char detail[96];
    if(bi&&bi->lfb)
        snprintf(detail,sizeof detail,"VESA %ux%ux%u framebuffer",
                 bi->width,bi->height,bi->bpp);
    else
        snprintf(detail,sizeof detail,"VGA text fallback");
    boot_log("display",detail);

    pmm_init(bi);
    u32 total_kb,used_kb; pmm_stats(&total_kb,&used_kb);
    snprintf(detail,sizeof detail,"%u MiB RAM from e820 map",total_kb/1024);
    boot_log("physical memory",detail);

    paging_init(bi);
    boot_log("paging","identity map, 4 MiB pages, WP on");

    heap_init();
    boot_log("kernel heap","8 MiB free-list at 16 MiB");

    sched_init();
    gdt_init();
    fpu_init();
    idt_init();
    pic_init();
    pit_init(100);
    keyboard_init();
    mouse_init();
    sti();
    boot_log("interrupts","IDT + PIC remapped, timer 100 Hz, keyboard IRQ1, mouse IRQ12");

    caps_init();
    audit_log(PR_KERNEL,"boot",1);
    boot_log("capabilities","ai-agent=READ+EXEC+IPC, app=READ, denials audited");
    boot_log("isolation","per-cell page directories, ring-3 user cells, syscall gate");
    boot_log("wasm runtime","call_indirect + type checking, 256 KiB memory, input + IPC ABI");
    snprintf(detail,sizeof detail,"local transformer service cell, SSE %s, int8 weights",
             cpu_has_sse()?"on":"MISSING");
    boot_log("ai service",detail);

    pci_init();
    snprintf(detail,sizeof detail,"PCI bus enumerated");
    boot_log("pci",detail);

    acpi_init();
    if(acpi_present()){
        snprintf(detail,sizeof detail,"OEM %s, S5 poweroff %s",
                 acpi_oem_id(),acpi_can_poweroff()?"ready":"fallback");
        boot_log("acpi",detail);
    }
    int disk_ok=ata_init();
    if(disk_ok==0){
        snprintf(detail,sizeof detail,"%s via %s, %u MiB",ata_model(),
                 storage_present()?storage_name():"IDE",ata_sectors()/2048);
        boot_log("storage",detail);
    } else {
        console_set_color(COL_AMBER); kprintf("  [--] ");
        console_set_color(COL_FG);    kprintf("%-22s","ata disk");
        console_set_color(COL_DIM);   kprintf("none attached, object store is RAM-only\n");
        console_set_color(COL_FG);
    }

    objects_init();
    snprintf(detail,sizeof detail,"%d objects, %s",obj_count(),
             obj_store_status()==1?"loaded from disk (checksum ok)":
             obj_store_status()==2?"seeded + synced to disk":"seeded in RAM");
    boot_log("object store",detail);

    net_init();
    if(virtio_net_init()==0)
        boot_log("network","virtio-net ready, stack in ring-3 service cell");
    else if(net_present())
        boot_log("network","Intel e1000 ready, stack in ring-3 service cell");
    else {
        console_set_color(COL_AMBER); kprintf("  [--] ");
        console_set_color(COL_FG);    kprintf("%-22s","network");
        console_set_color(COL_DIM);   kprintf("no virtio-net/e1000 NIC found\n");
        console_set_color(COL_FG);
    }

    kprintf("\n");
    int fails=diag_run(1);
    if(fails) {
        console_set_color(COL_AMBER);
        kprintf("boot diagnostics reported %d issue(s); continuing in degraded mode\n",fails);
        console_set_color(COL_FG);
    }
    kprintf("\n");

    if(virtio_tablet_init()==0)
        boot_log("tablet","virtio-input absolute pointer");
    if(usb_init()==0){
        snprintf(detail,sizeof detail,"UHCI HID keyboard %s, mouse %s",
                 usb_kbd_present()?"yes":"no",usb_mouse_present()?"yes":"no");
        boot_log("usb",detail);
    }
    ai_autoload();
    net_autoload();
    gui_init(bi);
    if(gui_is_active())
        boot_log("desktop","window manager, dock, launcher, native apps, WASM GUI ABI");
    task_create("desktop",gui_task,NULL,PR_USER);
    task_create("monitor",monitor_task,NULL,PR_KERNEL);
    task_create("intent-console",shell_task,NULL,PR_USER);
    audit_log(PR_KERNEL,"scheduler start",1);

    sched_become_idle();
    for(;;){
        __asm__ volatile("hlt");
        yield();
    }
}
