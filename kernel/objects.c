/* Capability security + the object store.
 *
 * Noema has no ambient authority. Every principal (user, AI agent, sandboxed
 * app cell) holds explicit rights; the AI starts with READ+EXEC only, so it
 * can look and plan but cannot write, use the network, touch system controls
 * or call cloud models until the user grants that right - optionally with an
 * expiry. Every denial, and every sensitive grant/use, lands in the audit
 * journal. This is the permission boundary the whole design rests on.
 *
 * Storage is an object store, not a folder tree: each object has a name,
 * semantic tags, content hash and provenance (owner). Search matches meaning
 * (name/tags/content), not just paths. Objects persist to a reserved disk
 * region with a checksummed superblock. */
#include "kernel.h"

/* ---------------- principals & capabilities ---------------- */
static const char *pr_names[PR_COUNT]={"kernel","user","ai-agent","app-sandbox","net-service","renderer","agent-cell","robot-cell"};
const char *principal_name(int p){
    return (p>=0&&p<PR_COUNT)?pr_names[p]:"?";
}
#define RIGHT_BITS 16
static u32 cap_rights[PR_COUNT];
static u32 cap_expiry[PR_COUNT][RIGHT_BITS];

static int bit_index(u32 right){
    for(int i=0;i<RIGHT_BITS;i++) if(right==(1u<<i)) return i;
    return -1;
}
void caps_init(void){
    memset(cap_rights,0,sizeof cap_rights);
    memset(cap_expiry,0,sizeof cap_expiry);
    cap_rights[PR_KERNEL]=0xFFFF;
    cap_rights[PR_USER]=0xFFFF;
    cap_rights[PR_AI]=RIGHT_READ|RIGHT_EXEC|RIGHT_IPC;
    cap_rights[PR_APP]=RIGHT_READ;
    cap_rights[PR_NET]=RIGHT_NET|RIGHT_IPC;
    cap_rights[PR_RENDERER]=RIGHT_IPC; /* JS renderer cells: IPC to broker only */
    cap_rights[PR_AGENT]=RIGHT_IPC;    /* Rust agent cell: IPC to broker only */
    cap_rights[PR_ROBOT]=RIGHT_IPC|RIGHT_ROBOT; /* robot cell: IPC + COM2 body */
}
static void purge_expired(int p){
    for(int i=0;i<RIGHT_BITS;i++){
        if((cap_rights[p]&(1u<<i)) && cap_expiry[p][i] &&
           (i32)(ticks-cap_expiry[p][i])>=0){
            cap_rights[p]&=~(1u<<i);
            cap_expiry[p][i]=0;
            audit_log(p,"capability expired",0);
        }
    }
}
bool cap_check(int principal,u32 right,const char*action){
    if(principal==PR_KERNEL||principal==PR_USER) return true;
    purge_expired(principal);
    if(cap_rights[principal]&right){
        if(right&(RIGHT_WRITE|RIGHT_NET|RIGHT_SYS|RIGHT_CLOUD|RIGHT_INPUT|
                  RIGHT_MIC|RIGHT_CAMERA|RIGHT_SCREEN|RIGHT_SCREEN_CTRL|
                  RIGHT_VOICE_CLONE|RIGHT_ROBOT))
            audit_log(principal,action,1);
        return true;
    }
    audit_log(principal,action,0);
    return false;
}
bool cap_check_cell(struct task*t,u32 right,const char*action){
    if(!t) return cap_check(PR_APP,right,action);
    if(t->rights_ceiling && !(t->rights_ceiling&right)){
        char buf[44]; memcpy(buf,"ceiling: ",9);
        strncpy(buf+9,action,sizeof buf-10); buf[sizeof buf-1]=0;
        audit_log(t->principal,buf,0);
        return false;
    }
    return cap_check(t->principal,right,action);
}
void cap_grant(int principal,u32 rights,u32 seconds){
    cap_rights[principal]|=rights;
    for(int i=0;i<RIGHT_BITS;i++)
        if(rights&(1u<<i))
            cap_expiry[principal][i]=seconds?ticks+seconds*100:0;
    audit_log(PR_USER,"grant capability",1);
}
static u32 sensor_live;   /* RIGHT_MIC|RIGHT_CAMERA|RIGHT_SCREEN bits */
void cap_revoke(int principal,u32 rights){
    cap_rights[principal]&=~rights;
    if(principal==PR_AI) sensor_live&=~rights;  /* revoke kills session */
    audit_log(PR_USER,"revoke capability",1);
}
u32 cap_rights_of(int principal){ purge_expired(principal); return cap_rights[principal]; }
int sensor_start(u32 right,const char*what){
    if(!cap_check(PR_AI,right,what)) return -1;  /* denial audited */
    sensor_live|=right;
    audit_log(PR_AI,"sensor session started",1);
    return 0;
}
void sensor_stop(u32 right){
    if(sensor_live&right){
        sensor_live&=~right;
        audit_log(PR_USER,"sensor session stopped",1);
    }
}
u32 sensor_active_mask(void){
    purge_expired(PR_AI);
    sensor_live&=cap_rights[PR_AI];  /* expired grant ends session */
    return sensor_live;
}
u32 cap_expiry_of(int principal,u32 right){
    int i=bit_index(right);
    return i<0?0:cap_expiry[principal][i];
}

/* ---------------- audit journal ---------------- */
#define AUDIT_SIZE 128
struct audit_entry { u32 tick; int principal; int allowed; char action[44]; };
static struct audit_entry audit_ring[AUDIT_SIZE];
static u32 audit_total;
void audit_log(int principal,const char*action,int allowed){
    u32 f=irq_save();
    struct audit_entry*e=&audit_ring[audit_total%AUDIT_SIZE];
    e->tick=ticks; e->principal=principal; e->allowed=allowed;
    strncpy(e->action,action,sizeof e->action-1);
    e->action[sizeof e->action-1]=0;
    audit_total++;
    irq_restore(f);
}
u32 audit_count(void){ return audit_total; }
int audit_at(int newest_index,u32*tick,int*principal,int*allowed,
             char*action,int cap){
    if(newest_index<0||(u32)newest_index>=audit_total) return -1;
    if((u32)newest_index>=AUDIT_SIZE) return -1;
    struct audit_entry*e=
        &audit_ring[(audit_total-1-(u32)newest_index)%AUDIT_SIZE];
    if(tick) *tick=e->tick;
    if(principal) *principal=e->principal;
    if(allowed) *allowed=e->allowed;
    if(action&&cap>0){
        strncpy(action,e->action,cap-1);
        action[cap-1]=0;
    }
    return 0;
}
static u32 approval_arg_hash(const char*s){
    u32 h=2166136261u;
    if(s) while(*s){ h^=(u8)*s++; h*=16777619u; }
    return h?h:1;
}
/* pending registry: distinct stamp slots, max 3 live (fail-closed).
 * Same slot re-arm is supersede/dedupe, not a new pending entry. */
static struct approval_stamp*approval_pending[8];
static int approval_pending_count(struct approval_stamp*exclude){
    int n=0;
    for(int i=0;i<8;i++){
        struct approval_stamp*s=approval_pending[i];
        if(!s) continue;
        if(!s->expiry_tick||approval_expired(s->expiry_tick)){
            approval_pending[i]=NULL; continue;
        }
        if(s!=exclude) n++;
    }
    return n;
}
int approval_stamp_set_args(struct approval_stamp*st,u32 deadline_tick,
                            const char*canonical){
    u32 hash=approval_arg_hash(canonical);
    int pid=current_task?current_task->id:0;
    if(st->expiry_tick&&!approval_expired(st->expiry_tick)&&
       st->arg_hash==hash&&st->requester_pid==pid)
        return 1;               /* dedupe: one card, one stamp */
    if(approval_pending_count(st)>=3){
        st->expiry_tick=0; st->arg_hash=0;
        audit_log(PR_AI,"approval queue full",0);
        return -1;
    }
    st->expiry_tick=deadline_tick;
    st->requester_pid=pid;
    st->requester_principal=current_task?current_task->principal:PR_KERNEL;
    st->requester_generation=current_task?current_task->generation:0;
    st->arg_hash=hash;
    for(int i=0;i<8;i++)
        if(!approval_pending[i]||approval_pending[i]==st){
            approval_pending[i]=st; break;
        }
    return 0;
}
void approval_stamp_set(struct approval_stamp*st,u32 deadline_tick){
    approval_stamp_set_args(st,deadline_tick,"");
}
static void approval_unregister(struct approval_stamp*st){
    for(int i=0;i<8;i++)
        if(approval_pending[i]==st) approval_pending[i]=NULL;
}
static int stamp_fail(struct approval_stamp*st,const char*kind,
                      const char*what){
    char buf[44]; st->expiry_tick=0; approval_unregister(st);
    snprintf(buf,sizeof buf,"approval %s: %s",kind,what);
    audit_log(PR_AI,buf,0);
    return -1;
}
int approval_stamp_check_args(struct approval_stamp*st,
                              const char*what,const char*canonical){
    if(st->expiry_tick&&!approval_expired(st->expiry_tick)&&
       st->arg_hash!=approval_arg_hash(canonical))
        return stamp_fail(st,"argument swap",what);
    if(!st->expiry_tick||approval_expired(st->expiry_tick))
        return stamp_fail(st,st->expiry_tick?"expired":"missing",what);
    if(st->requester_pid>0){
        struct task*r=st->requester_pid<MAX_TASKS?
                      &tasks[st->requester_pid]:NULL;
        if(!r||r->state==TASK_UNUSED||r->state==TASK_DEAD||
           r->principal!=st->requester_principal||
           r->generation!=st->requester_generation)
            return stamp_fail(st,"requester gone",what);
    } else if(st->requester_generation)
        return stamp_fail(st,"requester gone",what);
    st->expiry_tick=0;    /* single-use */
    approval_unregister(st);
    return 0;
}
int approval_stamp_check(struct approval_stamp*st,const char*what){
    return approval_stamp_check_args(st,what,"");
}
void audit_print(int last_n){
    u32 n=audit_total<(u32)last_n?audit_total:(u32)last_n;
    if(!n){ kprintf("audit journal is empty\n"); return; }
    for(u32 i=audit_total-n;i<audit_total;i++){
        struct audit_entry*e=&audit_ring[i%AUDIT_SIZE];
        console_set_color(e->allowed?COL_DIM:COL_RED);
        kprintf("  [%4u.%02us] %-11s %-28s %s\n",e->tick/100,e->tick%100,
                principal_name(e->principal),e->action,
                e->allowed?"allowed":"DENIED");
    }
    console_set_color(COL_FG);
}

/* ---------------- object store ---------------- */
struct object objects[MAX_OBJECTS];
static int store_dirty;
static int store_status;
int obj_dirty(void){ return store_dirty; }
void obj_restore_clean(void){ store_dirty=0; }
int obj_store_status(void){ return store_status; }
int obj_count(void){
    int n=0; for(int i=0;i<MAX_OBJECTS;i++) if(objects[i].used) n++;
    return n;
}
struct object *obj_find(const char*name){
    for(int i=0;i<MAX_OBJECTS;i++)
        if(objects[i].used && strcasecmp(objects[i].name,name)==0)
            return &objects[i];
    return NULL;
}
static int obj_fill(const char*name,const char*tags,const char*content,const char*owner){
    for(int i=0;i<MAX_OBJECTS;i++){
        if(objects[i].used) continue;
        struct object*o=&objects[i];
        memset(o,0,sizeof *o);
        o->used=1;
        strncpy(o->name,name,OBJ_NAME_MAX-1);
        strncpy(o->tags,tags,OBJ_TAGS_MAX-1);
        strncpy(o->content,content,OBJ_CONTENT_MAX-1);
        o->len=strlen(o->content);
        o->hash=fnv1a(o->content,o->len);
        o->created_tick=ticks;
        strncpy(o->owner,owner,sizeof o->owner-1);
        store_dirty=1;
        return 0;
    }
    return -2;
}
int obj_create(int principal,const char*name,const char*tags,const char*content){
    if(!cap_check(principal,RIGHT_WRITE,"create object")) return -3;
    if(obj_find(name)) return -2;
    return obj_fill(name,tags,content,principal_name(principal));
}
int obj_append(int principal,const char*name,const char*text){
    if(!cap_check(principal,RIGHT_WRITE,"modify object")) return -3;
    struct object*o=obj_find(name);
    if(!o) return -1;
    size_t cur=strlen(o->content), add=strlen(text);
    if(cur+add+2>=OBJ_CONTENT_MAX) return -2;
    if(cur && o->content[cur-1]!='\n') strcat(o->content,"\n");
    strcat(o->content,text);
    strcat(o->content,"\n");
    o->len=strlen(o->content);
    o->hash=fnv1a(o->content,o->len);
    store_dirty=1;
    return 0;
}
int obj_replace(int principal,const char*name,const char*tags,const char*content){
    if(!cap_check(principal,RIGHT_WRITE,"replace object")) return -3;
    struct object*o=obj_find(name);
    if(o) o->used=0;
    return obj_fill(name,tags,content,principal_name(principal));
}
int obj_delete(int principal,const char*name){
    if(!cap_check(principal,RIGHT_WRITE,"delete object")) return -3;
    struct object*o=obj_find(name);
    if(!o) return -1;
    o->used=0;
    store_dirty=1;
    return 0;
}
int obj_set_tags(int principal,const char*name,const char*tags){
    if(!cap_check(principal,RIGHT_WRITE,"retag object")) return -3;
    struct object*o=obj_find(name);
    if(!o) return -1;
    strncpy(o->tags,tags,OBJ_TAGS_MAX-1);
    o->tags[OBJ_TAGS_MAX-1]=0;
    store_dirty=1;
    return 0;
}
int obj_search(const char*query,int*out_idx,int max_out){
    /* score per query word: name 10, tags 6, content 3 */
    char q[128]; strncpy(q,query,sizeof q-1); q[sizeof q-1]=0;
    char *words[12]; int nw=0;
    for(char*p=q;*p&&nw<12;){
        while(*p&&isspace((u8)*p)) p++;
        if(!*p) break;
        words[nw++]=p;
        while(*p&&!isspace((u8)*p)) p++;
        if(*p) *p++=0;
    }
    int scores[MAX_OBJECTS]; memset(scores,0,sizeof scores);
    for(int i=0;i<MAX_OBJECTS;i++){
        if(!objects[i].used) continue;
        for(int w=0;w<nw;w++){
            if(strlen(words[w])<3) continue;
            if(strcasestr(objects[i].name,words[w])) scores[i]+=10;
            if(strcasestr(objects[i].tags,words[w])) scores[i]+=6;
            if(strcasestr(objects[i].content,words[w])) scores[i]+=3;
        }
    }
    int found=0;
    for(int k=0;k<max_out;k++){
        int best=-1,best_score=0;
        for(int i=0;i<MAX_OBJECTS;i++)
            if(scores[i]>best_score){ best_score=scores[i]; best=i; }
        if(best<0) break;
        out_idx[found++]=best;
        scores[best]=0;
    }
    return found;
}

/* ---------------- persistence (reserved disk region) ----------------
 * Store v2 layout: model store LBA 2048..8191 (3 MiB), object store
 * at LBA 8192. Pre-1.3 disks kept objects at LBA 4096; objects_init
 * detects that layout, loads it, and migrates by syncing to the new
 * location - user objects are never silently dropped. */
#define PERSIST_LBA 8192
#define PERSIST_LBA_OLD 4096
struct store_header { u32 magic, version, count, checksum; };
#define STORE_MAGIC 0x4F454F4Eu   /* 'NOEO' */

int obj_sync(void){
    if(!ata_sectors()) return -1;
    int count=obj_count();
    u32 payload=(u32)count*sizeof(struct object);
    u32 total=sizeof(struct store_header)+payload;
    u32 sectors=(total+511)/512;
    u8 *buf=kcalloc(sectors*512);
    if(!buf) return -2;
    struct store_header*h=(struct store_header*)buf;
    h->magic=STORE_MAGIC; h->version=1; h->count=(u32)count;
    struct object*dst=(struct object*)(buf+sizeof *h);
    int j=0;
    for(int i=0;i<MAX_OBJECTS;i++)
        if(objects[i].used) dst[j++]=objects[i];
    h->checksum=fnv1a(dst,payload);
    int rc=ata_write(PERSIST_LBA,(u8)sectors,buf);
    kfree(buf);
    if(rc==0){ store_dirty=0; audit_log(PR_USER,"sync object store",1); }
    return rc;
}
static int obj_load_from(u32 lba){
    if(!ata_sectors()) return -1;
    u8 sector[512];
    if(ata_read(lba,1,sector)!=0) return -1;
    struct store_header*h=(struct store_header*)sector;
    if(h->magic!=STORE_MAGIC||h->version!=1||h->count>MAX_OBJECTS) return -1;
    u32 payload=h->count*sizeof(struct object);
    u32 sectors=(sizeof *h+payload+511)/512;
    u8 *buf=kmalloc(sectors*512);
    if(!buf) return -1;
    if(ata_read(lba,(u8)sectors,buf)!=0){ kfree(buf); return -1; }
    struct store_header*h2=(struct store_header*)buf;
    struct object*src=(struct object*)(buf+sizeof *h2);
    if(fnv1a(src,payload)!=h2->checksum){ kfree(buf); return -1; }
    memset(objects,0,sizeof objects);
    for(u32 i=0;i<h2->count;i++) objects[i]=src[i];
    kfree(buf);
    store_dirty=0;
    return 0;
}

static void seed_objects(void){
    memset(objects,0,sizeof objects);
    obj_fill("welcome","noema guide start help",
        "Welcome to Noema, an intention-native operating system.\n"
        "You do not launch apps here. You state an intention and the\n"
        "system plans it, checks permissions, and acts - in the open.\n"
        "Try:  do find files about security\n"
        "      do summarize architecture\n"
        "      do how healthy is the system\n"
        "Type 'help' for the direct command language.\n","kernel");
    obj_fill("architecture","kernel design security capability cells",
        "Noema is a capability-secured hybrid kernel. Cells are the unit\n"
        "of execution: own stack, principal, CPU quota and - for user\n"
        "cells - own page directory in ring 3. There is\n"
        "no ambient authority - the AI agent holds READ+EXEC by default\n"
        "and must be granted WRITE, NET, SYS or CLOUD rights explicitly,\n"
        "optionally with an expiry. Every denial is audited.\n"
        "Storage is a semantic object store: name, tags, content hash,\n"
        "provenance. Search matches meaning, not folder paths.\n","kernel");
    obj_fill("security-model","security permission ai audit privacy sandbox",
        "Security model: local-first, privacy by architecture. The AI\n"
        "broker runs on-device; cloud models are a capability (CLOUD)\n"
        "that is off until granted. Sensitive actions need a right the\n"
        "agent does not hold by default, so the user approves them.\n"
        "The audit journal records grants, denials and sensitive uses.\n"
        "Sandboxed app cells start with READ only, run in ring 3 in their\n"
        "own address space, and page-fault if they touch kernel memory.\n","kernel");
    obj_fill("roadmap","plan future phases development",
        "Next: per-cell address spaces (MMU isolation), a WASM app\n"
        "runtime with capability imports, virtio drivers, a local LLM\n"
        "service cell behind the AI broker, and a compositor with\n"
        "intent surfaces instead of overlapping windows.\n"
        "See docs/ROADMAP.md in the source tree for the full plan.\n","kernel");
    obj_fill("notes","personal ideas journal",
        "Ideas to explore: computing by intention instead of by app.\n"
        "What if the filesystem understood meaning? What if the AI\n"
        "could act, but only inside permissions I can see and revoke?\n"
        "That is the experiment Noema is running.\n","user");
    store_dirty=1;
}
void objects_init(void){
    if(obj_load_from(PERSIST_LBA)==0){ store_status=1; return; }
    if(obj_load_from(PERSIST_LBA_OLD)==0){
        /* pre-v2 layout: migrate objects to LBA 8192, verified by
         * the checksum already checked during load */
        store_status=1;
        store_dirty=1;
        if(obj_sync()==0)
            audit_log(PR_KERNEL,"object store migrated to v2 layout",1);
        return;
    }
    seed_objects();
    store_status=0;
    if(ata_sectors() && obj_sync()==0) store_status=2;
}
