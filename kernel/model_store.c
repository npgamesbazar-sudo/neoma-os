/* Model store v2 + open-model pack services (v1.4 "Open Mind",
 * v1.6 "Many Minds": 360M/Coder/Qwen3/bge catalogue entries are
 * real measured packs; router RAM budgets govern loading, the full
 * AI image bundles all packs).
 *
 * On-disk layout: pack directory at LBA 16384 (header sector + up to
 * 32 entries), pack extents after it to the end of the disk. The
 * 16 MiB core image has an 8 MiB pack region; the AI image carries
 * SmolLM2 + MiniLM packs. Core .noem models keep their own region
 * (LBA 2321..8191) and registry; this store is for .noempack open
 * models (Apache-2.0/MIT catalogue, pinned revisions, SHA-256).
 *
 * Trust rules: a pack is installed only after explicit user approval
 * (`ai pull ... confirm`) and SHA-256 verification of the downloaded
 * bytes against the catalogue (or a user-supplied hash for mirrors).
 * At load, the ring-3 service cell verifies every tensor CRC32 and
 * refuses a corrupt pack; the kernel keeps the previous service.
 * Weights are loaded once into frames owned by this cache and mapped
 * read-only shared into the service cell - restarts remap the same
 * pages. The LLM/embed cells hold only the ai-agent principal.
 *
 * Router: deterministic (ported from prep tools/router.py, 28/28
 * host tests): task + RAM budget + installed set -> highest quality
 * rank that fits, licence filter Apache-2.0/MIT/core, planned models
 * never route, core fallback when nothing fits. The LLM is advisory;
 * routing and plan validation stay deterministic kernel code. */
#include "kernel.h"
#include "syscall.h"
#include "tls.h"

extern const u8 user_llm_service_start[],user_llm_service_end[];
extern const u8 user_embed_service_start[],user_embed_service_end[];

#define PACK_DIR_SECTORS 16
#define PACK_MAX_ENTRIES 32
#define PACK_EXTENT_LBA (PACK_STORE_LBA+PACK_DIR_SECTORS)
struct pack_dir_header { u32 magic,version,count,checksum; };
#define PACK_DIR_MAGIC 0x50454F4Eu   /* 'NOEP' */

static struct pack_entry entries[PACK_MAX_ENTRIES];
static char embed_desired[32];  /* fwd: cache eviction checks it */
static int entry_count;
static int store_loaded;

static u32 dir_checksum(void){
    return fnv1a(entries,sizeof entries);
}
void pack_store_init(void){
    entry_count=0; store_loaded=0;
    memset(entries,0,sizeof entries);
    if(!ata_sectors()||ata_sectors()<=PACK_STORE_LBA) return;
    u8*buf=kmalloc(PACK_DIR_SECTORS*512);
    if(!buf) return;
    if(ata_read(PACK_STORE_LBA,PACK_DIR_SECTORS,buf)==0){
        struct pack_dir_header*h=(struct pack_dir_header*)buf;
        if(h->magic==PACK_DIR_MAGIC&&h->version==1&&
           h->count<=PACK_MAX_ENTRIES){
            memcpy(entries,buf+512,sizeof entries);
            if(dir_checksum()==h->checksum){
                entry_count=(int)h->count;
                store_loaded=1;
            }else{
                memset(entries,0,sizeof entries);
                kprintf("[ai] pack directory checksum mismatch; "
                        "ignoring pack store\n");
                audit_log(PR_KERNEL,"pack directory corrupt",0);
            }
        }
    }
    kfree(buf);
}
static int pack_dir_save(void){
    if(!ata_sectors()||ata_sectors()<=PACK_STORE_LBA) return -1;
    u8*buf=kcalloc(PACK_DIR_SECTORS*512);
    if(!buf) return -1;
    struct pack_dir_header*h=(struct pack_dir_header*)buf;
    h->magic=PACK_DIR_MAGIC; h->version=1;
    h->count=(u32)entry_count;
    h->checksum=dir_checksum();
    memcpy(buf+512,entries,sizeof entries);
    int rc=ata_write(PACK_STORE_LBA,PACK_DIR_SECTORS,buf);
    kfree(buf);
    if(rc==0) store_loaded=1;
    return rc;
}
int pack_count(void){
    int n=0;
    for(int i=0;i<entry_count;i++) if(entries[i].state==1) n++;
    return n;
}
const struct pack_entry*pack_at(int i){
    if(i<0||i>=entry_count) return NULL;
    return &entries[i];
}
const struct pack_entry*pack_find(const char*name){
    for(int i=0;i<entry_count;i++)
        if(entries[i].state==1&&strcasecmp(entries[i].name,name)==0)
            return &entries[i];
    return NULL;
}
static u32 pack_sectors(u32 bytes){ return (bytes+511)/512; }
static u32 pack_store_free_bytes(void){
    if(!ata_sectors()||ata_sectors()<=PACK_EXTENT_LBA) return 0;
    u32 used=0;
    for(int i=0;i<entry_count;i++)
        if(entries[i].state==1) used+=pack_sectors(entries[i].bytes);
    u32 total=ata_sectors()-PACK_EXTENT_LBA;
    if(used>=total) return 0;
    return (total-used)*512u;
}
u32 pack_store_free_mib(void){ return pack_store_free_bytes()/1048576u; }
/* First-fit extent allocation over installed entries. */
static u32 pack_alloc_extent(u32 bytes){
    u32 need=pack_sectors(bytes);
    u32 disk_end=ata_sectors();
    u32 cursor=PACK_EXTENT_LBA;
    for(;;){
        u32 next_start=disk_end;
        int overlap=0;
        for(int i=0;i<entry_count;i++){
            if(entries[i].state!=1) continue;
            u32 s=entries[i].lba,e=s+pack_sectors(entries[i].bytes);
            if(cursor<e&&cursor+need>s){ overlap=1; cursor=e; break; }
            if(s>=cursor&&s<next_start) next_start=s;
        }
        if(overlap) continue;
        if(cursor+need<=next_start) return cursor;
        if(next_start>=disk_end) return 0;
        cursor=next_start;
    }
}

/* ---------- catalogue (prep catalogue/router_catalogue.json) ---------- */
struct catalogue_entry {
    const char*name,*task,*licence,*quant;
    u32 bytes;                  /* 0 = estimate only, not pullable as-is */
    u32 disk_mib,ram_mib;
    int rank_chat,rank_code,rank_embed;
    int runtime_ready;
    const char*blocker;         /* NULL when ready */
    const char*source,*revision,*sha256hex;
    u32 ctx_cap;                /* catalogue ctx profile, 0=default */
    int kv_mode;                /* 0=fp16 KV, 1=int8 KV (kv8) */
};
static const struct catalogue_entry catalogue[]={
 {"smollm2-135m-q8","chat","apache-2.0","q8_0",144171520,138,175,50,35,0,1,NULL,
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct",
  "12fd25f77366fa6b3b4b768ec3050bf629380bac",
  "702ae3f0611ac6f9143d30aa2e9c89f058d2845905b674cac2b80e76f4681b70",0,0},
 {"smollm2-135m-q4","chat","apache-2.0","q4_0-imatrix",91087168,87,119,48,33,0,1,NULL,
  "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF",
  "09816acd5d99df7be770d85ea30822623dab342c",
  "cd62e1a3e2acfb842874edb900830f31e75251bcf7f88537df95d1365e0a9408",0,0},
 {"all-minilm-l6-v2","embed","apache-2.0","q8_0",24403264,24,28,0,0,50,1,NULL,
  "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
  "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
  "3c242a9f8457bc207128bdf7b75ea4e10c2239403c721ad43a41bbcda562d68c",0,0},
 {"smollm2-360m-q8","chat","apache-2.0","q8_0",0,367,447,70,50,0,1,
  "planned: pack not built/hosted yet (convert with tools/convert_pack.py)",
  "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct",
  "a10cc1512eabd3dde888204e902eca88bddb4951",NULL,0,0},
 {"smollm2-360m-q4","chat","apache-2.0","q4_0-imatrix",233394496,223,303,65,45,0,1,NULL,
  "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF",
  "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec",
  "20ce7667edd05c432c799b546fbd75c1a7c8f859753577738e6778cb44101b41",0,0},
 /* Qwen3 kv8 profiles: ram_mib 465 = pack 407 + int8 KV ctx1024
  * (57.75 MiB); budget>=523 -> ctx2048 profile, ram 523. Host-
  * verified needle/PPL in prep runtime/KV8_NOTES.md. Catalogue ram
  * is authoritative over the store-dir copy for known packs, so
  * existing full AI images route correctly without a rebuild. */
 {"qwen3-0.6b-q4","chat","apache-2.0","q4_0-imatrix",426468224,407,465,90,75,0,1,NULL,
  "https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF",
  "60b85c0e3d8fe0f6474f406922a26d12aca4550d",
  "c02432f6724a9c190aae41f9ddd5383dcd32333c6e1ba347eebe23ebde18bccc",
  1024,1},
 {"qwen2.5-coder-0.5b-q4","code","apache-2.0","q4_0-imatrix",356192064,340,364,55,90,0,1,NULL,
  "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF",
  "69a2c192eed24297fb09a34d8ba948b8624cc3e2",
  "1fee21e04f69190e2127e0e586dd10e3867ab76f43495c13180ad8da6c8e2c68",0,0},
 {"bge-small-en-v1.5","embed","mit","q8_0",35811200,34,38,0,0,60,1,NULL,
  "https://huggingface.co/BAAI/bge-small-en-v1.5",
  "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
  "d8e60d39fbfc0ca6a333b3c459a750800660f21eafef1700390cb10cf25977ca",0,0},
 {"whisper-tiny-en","transcribe","mit","q8/q4",31826416,30,96,50,0,0,1,NULL,
  "https://huggingface.co/openai/whisper-tiny.en",
  "87c7102498dcde7456f24cfd30239ca606ed9063",
  "2653f5f41ed591cf7c453905b67c169fd7d2bf8bfbd859734b7fcb9a8eb1a902",0,0},
 {"g2p-dict","speak","bsd-2-clause","dict",144269,0,8,40,0,0,1,NULL,
  "cmudict-pruned (own G2P + formant synth, docs/VOICE_TTS.md)",
  "cmudict-pruned",
  "d36386394360b767e8476de8c9c08e43055ce4ca5bd405b519f1898a2f8be94e",0,0},
 /* v1.8.1 Kitten native: own C StyleTTS2-class runtime in the
  * voice cell (user/kitten/), no ONNX. Rank 60 > formant 40, so
  * the speak router picks kitten when installed; formant stays
  * the pack-absent fallback. RAM 128 = 18 MiB pack frames +
  * ~110 MiB demand (fp32 weights + bounded chunk scratch). */
 {"kitten-nano","speak","apache-2.0","int8/fp16",17926716,18,128,60,0,0,1,NULL,
  "https://huggingface.co/KittenML/kitten-tts-nano-0.8",
  "nano-0.8-nkit1",
  "150e373f0afaad8c3a0cdfbfb621a4df678c8246686ae5ec23a3bc52cb0d7274",0,0},
 /* Kokoro quality voice: native C runtime user/kokoro/, rank
  * 70 > kitten 60, but ram 640 (82 MiB pack frames + 512 MiB
  * demand quota: fp32 weights + chunk scratch + int8 cache),
  * so the router only picks it on >=736 MiB-total machines;
  * Kitten/formant fallback below that. Catalogue-optional:
  * never in base/default AI image. */
 {"kokoro-82m","speak","apache-2.0","int8/fp16",86004520,82,640,70,0,0,1,NULL,
  "https://huggingface.co/hexgrad/Kokoro-82M",
  "f3ff3571791e39611d31c381e3a41a3af07b4987",
  "f840c8738561c1a137efff1fb36a1289c35959fdf0bcd1f9a8b54498275dc463",0,0},
 {"ngo-nepali-asr-v2-q4","transcribe","mit","q4_k",0,452,900,0,0,0,0,
  "experimental: accurate Nepali (WER 14%) but slow, "
  ">768 MiB; host/large-RAM only, never router-picked",
  "https://huggingface.co/nepalgetonline/ngo-nepali-asr-v2",
  "b4a5ef1f56d7614e7e1d7948151effb3d46cdac9",NULL,0,0},
 {"smolvlm-256m-q4","describe","apache-2.0","q4_0",0,138,286,50,0,0,0,
  "no vision cell yet (SigLIP encoder + projector)",
  "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct",
  "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",NULL,0,0},
};
#define CATALOGUE_COUNT (int)(sizeof catalogue/sizeof catalogue[0])
static const struct catalogue_entry*catalogue_find(const char*name){
    for(int i=0;i<CATALOGUE_COUNT;i++)
        if(strcasecmp(catalogue[i].name,name)==0) return &catalogue[i];
    return NULL;
}
static int licence_ok(const char*lic){
    return !strcmp(lic,"apache-2.0")||!strcmp(lic,"mit")||
           !strcmp(lic,"MIT")||!strcmp(lic,"bsd-2-clause")||
           !strcmp(lic,"BSD-2-Clause")||!strcmp(lic,"core");
}
/* Effective RAM for routing: kv8 entries have two ctx profiles
 * (ctx_cap at ram_mib; double ctx at ram_mib+58 for Qwen3-class
 * 59 KiB/tok int8 KV). Budget is MiB available to the model
 * (total RAM - 96 MiB reserve by default), prep-router semantics:
 * chat budget 512 -> Qwen3 ctx1024; budget 640 -> ctx2048. A
 * 512 MiB-total machine (budget 416) still routes chat to 360M. */
static int default_budget_mib(void);
static u32 eff_ram_mib(const struct catalogue_entry*c,
                       const struct pack_entry*e,int budget){
    if(c&&c->kv_mode==1){
        u32 hi=c->ram_mib+58;
        return budget>=(int)hi?hi:c->ram_mib;
    }
    return e->ram_mib;
}
/* Display RAM (ai status / GUI Models): catalogue-effective at
 * the default budget, so kv8 profiles show 465/523 not the stale
 * store-dir 631 on existing images. */
u32 pack_eff_ram_mib(const struct pack_entry*e){
    return eff_ram_mib(catalogue_find(e->name),e,default_budget_mib());
}
static int rank_for(const struct catalogue_entry*c,const char*task){
    if(!strcmp(task,"chat")) return c->rank_chat;
    if(!strcmp(task,"code")) return c->rank_code;
    if(!strcmp(task,"embed")) return c->rank_embed;
    return c->rank_chat;
}
static int task_matches(const char*entry_task,const char*task){
    if(!strcmp(entry_task,task)) return 1;
    /* chat packs also serve code (ranked lower), as in router.py */
    if(!strcmp(task,"code")&&!strcmp(entry_task,"chat")) return 1;
    if(!strcmp(task,"chat")&&!strcmp(entry_task,"code")) return 1;
    return 0;
}
static u32 total_ram_mib(void){
    u32 total_kb,used_kb;
    pmm_stats(&total_kb,&used_kb);
    return total_kb/1024;
}
static int default_budget_mib(void){
    int total=(int)total_ram_mib();
    int budget=total-96;        /* OS+desktop+net+embed headroom */
    return budget<32?32:budget;
}
/* Deterministic router. Returns installed pack name, "core", or
 * NULL when the task has no runtime at all. Optionally prints the
 * per-candidate verdicts (broker audit trail). */
static const char*route_internal(const char*task,int budget,int verbose){
    int known=!strcmp(task,"chat")||!strcmp(task,"code")||
              !strcmp(task,"embed")||!strcmp(task,"transcribe")||
              !strcmp(task,"speak")||!strcmp(task,"describe");
    if(!known){
        if(verbose) kprintf("ai route: unknown task '%s' "
            "(chat|code|embed|transcribe|speak|describe)\n",task);
        return NULL;
    }
    const char*best=NULL;
    int best_rank=-1;
    u32 best_ram=0;
    for(int i=0;i<entry_count;i++){
        const struct pack_entry*e=&entries[i];
        if(e->state!=1) continue;
        const struct catalogue_entry*c=catalogue_find(e->name);
        const char*verdict=NULL;
        int rank=c?rank_for(c,task):40;
        u32 ram=eff_ram_mib(c,e,budget);
        if(!task_matches(e->task,task)) verdict="task mismatch";
        else if(!licence_ok(e->licence)) verdict="licence filtered";
        else if(c&&!c->runtime_ready) verdict=c->blocker;
        else if((int)ram>budget) verdict="over RAM budget";
        else{
            verdict="candidate";
            if(rank>best_rank||(rank==best_rank&&ram<best_ram)){
                best=e->name; best_rank=rank; best_ram=ram;
            }
        }
        if(verbose)
            kprintf("  %-24s installed ram %u MiB rank %d: %s\n",
                    e->name,ram,rank,verdict);
    }
    if(verbose){
        for(int i=0;i<CATALOGUE_COUNT;i++){
            const struct catalogue_entry*c=&catalogue[i];
            if(pack_find(c->name)) continue;
            if(!task_matches(c->task,task)) continue;
            kprintf("  %-24s planned   ram %u MiB rank %d: %s\n",
                    c->name,c->ram_mib,rank_for(c,task),
                    c->runtime_ready?"not installed (ai pull)":
                    c->blocker);
        }
    }
    if(best) return best;
    if(!strcmp(task,"chat")||!strcmp(task,"code")||!strcmp(task,"embed"))
        return "core";
    return NULL;
}
const char*pack_route_pick(const char*task,int ram_budget_mib){
    if(ram_budget_mib<=0) ram_budget_mib=default_budget_mib();
    return route_internal(task,ram_budget_mib,0);
}
void pack_route_command(const char*task,int ram_budget_mib){
    int budget=ram_budget_mib>0?ram_budget_mib:default_budget_mib();
    console_set_color(COL_VIOLET);
    kprintf("ai route: task '%s', RAM budget %d MiB "
            "(total %u MiB, reserve 96 MiB)\n",
            task,budget,total_ram_mib());
    console_set_color(COL_FG);
    const char*pick=route_internal(task,budget,1);
    if(!pick)
        kprintf("  -> unavailable: no runtime for '%s' yet "
                "(planned catalogue above)\n",task);
    else if(!strcmp(pick,"core"))
        kprintf("  -> core fallback (%s)\n",
                !strcmp(task,"embed")?"keyword retrieval":"noema-mind");
    else
        kprintf("  -> %s (load with: ai load %s)\n",pick,pick);
    audit_log(PR_USER,"ai route",pick!=NULL);
}
void pack_print_models(void){
    if(pack_count()>0||store_loaded){
        kprintf("installed packs (model store v2, LBA %d, %u MiB free):\n",
                PACK_STORE_LBA,pack_store_free_mib());
        for(int i=0;i<entry_count;i++){
            const struct pack_entry*e=&entries[i];
            if(e->state!=1) continue;
            kprintf("  %-24s %-6s %-12s %u MiB disk, ~%u MiB RAM, "
                    "%s, rev %s\n",e->name,e->task,e->quant,
                    e->bytes/1048576,
                    eff_ram_mib(catalogue_find(e->name),e,
                                default_budget_mib()),
                    e->licence,e->revision);
        }
    }else{
        kprintf("installed packs: none (build AI image or "
                "ai pull <name> <url> confirm)\n");
    }
    kprintf("catalogue (planned, Apache-2.0/MIT only):\n");
    for(int i=0;i<CATALOGUE_COUNT;i++){
        const struct catalogue_entry*c=&catalogue[i];
        if(pack_find(c->name)) continue;
        kprintf("  %-24s %-10s %-12s ~%u MiB disk, ~%u MiB RAM, %s%s\n",
                c->name,c->task,c->quant,c->disk_mib,c->ram_mib,
                c->licence,c->runtime_ready?"":" [runtime not ready]");
    }
}
static void print_sha(const u8*sha){
    for(int i=0;i<32;i++) kprintf("%02x",sha[i]);
}
void pack_info_command(const char*name){
    const struct pack_entry*e=pack_find(name);
    const struct catalogue_entry*c=catalogue_find(name);
    if(!e&&!c){
        kprintf("ai info: no model named '%s' (ai models)\n",name);
        return;
    }
    console_set_color(COL_VIOLET);
    kprintf("model %s\n",name);
    console_set_color(COL_FG);
    if(e){
        kprintf("  state        installed (pack store LBA %u, %u bytes)\n",
                e->lba,e->bytes);
        kprintf("  task/quant   %s / %s\n",e->task,e->quant);
        kprintf("  params       %u, ctx %u, resident ~%u MiB\n",
                e->params,e->ctx,e->ram_mib);
        kprintf("  licence      %s\n",e->licence);
        kprintf("  revision     %s\n",e->revision);
        kprintf("  sha256       "); print_sha(e->sha256); kprintf("\n");
        kprintf("  cached       %d weight frames resident (RO shared)\n",
                pack_cache_frames(e->name));
    }
    if(c){
        kprintf("  catalogue    %s, %s, ~%u MiB disk, ~%u MiB RAM\n",
                c->task,c->quant,c->disk_mib,c->ram_mib);
        kprintf("  licence      %s\n",c->licence);
        kprintf("  source       %s\n",c->source);
        kprintf("  revision     %s\n",c->revision);
        if(c->sha256hex) kprintf("  pack sha256  %s\n",c->sha256hex);
        if(!c->runtime_ready||c->blocker)
            kprintf("  status       %s\n",c->blocker?c->blocker:"planned");
        if(!e&&c->bytes)
            kprintf("  install      ai pull %s <mirror-url> confirm "
                    "(hash-verified, approval-gated)\n",c->name);
    }
}

/* ---------- weight frame cache (RO shared pages) ---------- */
#define PACK_CACHE_SLOTS 3
struct pack_cache {
    char name[32];
    u32*frames;
    u32 count;
    u32 bytes;
};
static struct pack_cache caches[PACK_CACHE_SLOTS];
static struct pack_cache*cache_find(const char*name){
    for(int i=0;i<PACK_CACHE_SLOTS;i++)
        if(caches[i].frames&&strcasecmp(caches[i].name,name)==0)
            return &caches[i];
    return NULL;
}
int pack_cache_frames(const char*name){
    struct pack_cache*c=cache_find(name);
    return c?(int)c->count:0;
}
void pack_cache_release(const char*name){
    struct pack_cache*c=cache_find(name);
    if(!c) return;
    for(u32 i=0;i<c->count;i++) frame_free(c->frames[i]);
    kfree(c->frames);
    memset(c,0,sizeof *c);
}
/* Load pack bytes from disk into frames (once; restarts remap).
 * Prints progress for large packs. Returns cache or NULL. */
static struct pack_cache*cache_load(const struct pack_entry*e){
    struct pack_cache*c=cache_find(e->name);
    if(c) return c;
    for(int i=0;i<PACK_CACHE_SLOTS;i++)
        if(!caches[i].frames){ c=&caches[i]; break; }
    if(!c){
        /* Evict a cached pack no live service is mapping (not the
         * current llm pack, not the embed pack). */
        for(int i=0;i<PACK_CACHE_SLOTS;i++){
            if(ai_current_is_pack(caches[i].name)) continue;
            if(embed_desired[0]&&
               strcasecmp(embed_desired,caches[i].name)==0) continue;
            kprintf("[ai] evicting cached pack '%s' (frames freed)\n",
                    caches[i].name);
            pack_cache_release(caches[i].name);
            c=&caches[i];
            break;
        }
    }
    if(!c){
        kprintf("[ai] pack cache full; unload a model first\n");
        return NULL;
    }
    u32 count=(e->bytes+4095)/4096;
    /* RAM-aware eviction (v1.6): big packs cannot co-reside with
     * the previous model at 512 MiB (360M 223 MiB + Coder 340 MiB).
     * Evict non-live caches first; if still short, unload the
     * current llm pack service and drop its frames — ai_load_pack
     * restores the previous pack from disk if the candidate then
     * fails validation, so a corrupt candidate never leaves the
     * user without a service. Embed pack is never evicted here. */
    {
        u32 total_kb,used_kb;
        pmm_stats(&total_kb,&used_kb);
        u32 free_kb=total_kb>used_kb?total_kb-used_kb:0;
        u32 need_kb=count*4+32*1024;   /* weights + OS/KV reserve */
        for(int pass=0;pass<2&&free_kb<need_kb;pass++){
            for(int i=0;i<PACK_CACHE_SLOTS&&free_kb<need_kb;i++){
                if(!caches[i].frames) continue;
                if(strcasecmp(caches[i].name,e->name)==0) continue;
                if(embed_desired[0]&&
                   strcasecmp(embed_desired,caches[i].name)==0)
                    continue;
                int live=ai_current_is_pack(caches[i].name);
                if(pass==0&&live) continue;
                if(live){
                    kprintf("[ai] unloading '%s' to free RAM for "
                            "'%s' (restored if load fails)\n",
                            caches[i].name,e->name);
                    ai_unload_pack_if(caches[i].name);
                }else
                    kprintf("[ai] evicting cached pack '%s' "
                            "(RAM pressure)\n",caches[i].name);
                free_kb+=caches[i].count*4;
                pack_cache_release(caches[i].name);
            }
        }
    }
    u32*frames=kmalloc(count*4);
    u8*bounce=kmalloc(64*512);
    if(!frames||!bounce){ if(frames)kfree(frames); if(bounce)kfree(bounce);
        return NULL; }
    u32 start=ticks;
    for(u32 i=0;i<count;i++){
        u32 f=frame_alloc();
        if(!f){
            for(u32 j=0;j<i;j++) frame_free(frames[j]);
            kfree(frames); kfree(bounce);
            kprintf("[ai] out of frames loading '%s' (%u MiB); "
                    "more RAM needed\n",e->name,e->bytes/1048576);
            audit_log(PR_KERNEL,"pack load out of memory",0);
            return NULL;
        }
        frames[i]=f;
    }
    /* 64-sector bounce reads, copied into the scattered frames */
    u32 total_sectors=count*8;
    for(u32 done=0;done<total_sectors;done+=64){
        u32 chunk=total_sectors-done>64?64:total_sectors-done;
        if(ata_read(e->lba+done,(u8)chunk,bounce)!=0){
            for(u32 j=0;j<count;j++) frame_free(frames[j]);
            kfree(frames); kfree(bounce);
            kprintf("[ai] disk read failed loading '%s' at sector %u\n",
                    e->name,done);
            return NULL;
        }
        for(u32 s2=0;s2<chunk;s2++){
            u32 frame_idx=(done+s2)/8;
            u32 off=((done+s2)%8)*512;
            memcpy((u8*)frames[frame_idx]+off,bounce+s2*512,512);
        }
        if(count>8192&&done>0&&(done&65535)==0)
            kprintf("[ai] loading '%s': %u/%u MiB\n",e->name,
                    done/2048,count/256);
    }
    kfree(bounce);
    memset(c,0,sizeof *c);
    strncpy(c->name,e->name,sizeof c->name-1);
    c->frames=frames; c->count=count; c->bytes=e->bytes;
    kprintf("[ai] pack '%s' resident: %u MiB weight frames in %u.%02u s "
            "(RO shared pages)\n",e->name,e->bytes/1048576,
            (ticks-start)/100,(ticks-start)%100);
    audit_log(PR_KERNEL,"pack weights loaded",1);
    return c;
}
static int choose_ctx(const struct pack_entry*e){
    u32 total=total_ram_mib();
    int ctx;
    const struct catalogue_entry*c=catalogue_find(e->name);
    if(!strcmp(e->task,"embed")) ctx=96;
    /* kv8 Qwen3: ctx2048 only when total RAM covers the 523 MiB
     * profile + 96 reserve (736); else ctx1024 profile. Spawn ctx
     * never exceeds what the router accounted for. */
    else if(c&&c->kv_mode==1) ctx=total>=736?2048:(int)c->ctx_cap;
    else if(total>=448) ctx=1024;
    else if(total>=288) ctx=512;
    else ctx=256;
    if(e->ctx&&(u32)ctx>e->ctx) ctx=(int)e->ctx;
    return ctx;
}
/* Spawn the ring-3 service cell for an installed pack. */
int pack_spawn_service(const char*name,int*is_embed_out){
    const struct pack_entry*e=pack_find(name);
    if(!e) return -1;
    int is_embed=!strcmp(e->task,"embed");
    if(is_embed_out) *is_embed_out=is_embed;
    struct pack_cache*c=cache_load(e);
    if(!c) return -1;
    int ctx=choose_ctx(e);
    /* demand quota: KV (llm: layers unknown here, use generous bound
     * from pack size class) + tokenizer/scratch headroom */
    u32 demand_cap;
    if(is_embed) demand_cap=16u*1024*1024;
    else{
        /* fp16 KV per token by pack class (layers*kv_dim*2*2B):
         * 135M 23 KiB, 360M 40 KiB, Coder 12 KiB, Qwen3 112 KiB.
         * Params is the proxy the kernel has; classes are generous
         * bounds, capped by the 256 MiB demand window. Headroom
         * covers the tokenizer merge hash (Qwen 151k merges = 8 MiB)
         * + logits/scratch. Quota only: pages fault in as touched. */
        const struct catalogue_entry*cat=catalogue_find(e->name);
        u32 kv_per_tok=32*1024;
        /* kv8 Qwen3 int8 KV is 59,136 B/tok; 64 KiB bound. At
         * ctx2048 demand=152 MiB, inside the 256 MiB window
         * (fp16 ctx2048 would cap out). Coder stays fp16: kv8
         * was not A/B'd on qwen2. */
        if(cat&&cat->kv_mode==1) kv_per_tok=64*1024;
        else if(e->params>600000000u) kv_per_tok=120*1024; /* Qwen3 fp16 */
        else if(e->params>300000000u) kv_per_tok=48*1024; /* 360M/Coder */
        demand_cap=(u32)ctx*kv_per_tok+24u*1024*1024;
        if(demand_cap>USER_DEMAND_SIZE) demand_cap=USER_DEMAND_SIZE;
    }
    u8 preload[512];
    memset(preload,0,sizeof preload);
    struct pack_launch*cfg=(struct pack_launch*)preload;
    cfg->magic=PACK_LAUNCH_MAGIC;
    cfg->pack_len=e->bytes;
    cfg->ctx_cap=(u32)ctx;
    cfg->demand_cap=demand_cap;
    strncpy(cfg->name,e->name,sizeof cfg->name-1);
    { const struct catalogue_entry*cat=catalogue_find(e->name);
      cfg->kv_mode=(cat&&cat->kv_mode==1&&!is_embed)?1:0; }
    struct cell_spawn opts;
    memset(&opts,0,sizeof opts);
    opts.preload=preload;
    opts.preload_len=sizeof preload;
    opts.arena_size=512*1024;
    opts.stack_size=64*1024; /* Kokoro AdaIN/LSTM stack frames */
    opts.shared_frames=c->frames;
    opts.shared_count=c->count;
    opts.shared_va=USER_SHARED_VA;
    opts.demand_va=USER_DEMAND_VA;
    opts.demand_size=USER_DEMAND_SIZE;
    opts.demand_cap=demand_cap;
    opts.rights_ceiling=RIGHT_READ|RIGHT_EXEC|RIGHT_IPC;
    const u8*blob=is_embed?user_embed_service_start:user_llm_service_start;
    u32 blob_len=is_embed?
        (u32)(user_embed_service_end-user_embed_service_start):
        (u32)(user_llm_service_end-user_llm_service_start);
    int pid=task_create_user2(is_embed?"embed-service":"llm-service",
                              blob,blob_len,PR_AI,&opts);
    if(pid>=0)
        audit_log(PR_AI,is_embed?"embed cell spawned":"llm cell spawned",1);
    return pid;
}

/* Spawn the ring-3 voice cell (v1.7) for a voice pack (asr/tts).
 * Blob comes from the hash-verified disk extent (voice_cmd.c);
 * pack bytes are RO shared frames from the same cache as llm/embed. */
int pack_spawn_voice(const char*name,const u8*blob,u32 blob_len,
                     u32 demand_cap){
    const struct pack_entry*e=pack_find(name);
    if(!e) return -1;
    struct pack_cache*c=cache_load(e);
    if(!c) return -1;
    int big=!strcmp(name,"kokoro-82m");
    if(big&&e->bytes>256u*1024*1024) return -1;
    if(demand_cap>(big?USER_DEMAND_SIZE_BIG:USER_DEMAND_SIZE))
        demand_cap=big?USER_DEMAND_SIZE_BIG:USER_DEMAND_SIZE;
    u8 preload[512];
    memset(preload,0,sizeof preload);
    struct pack_launch*cfg=(struct pack_launch*)preload;
    cfg->magic=PACK_LAUNCH_MAGIC;
    cfg->pack_len=e->bytes;
    cfg->ctx_cap=0;
    cfg->demand_cap=demand_cap;
    strncpy(cfg->name,e->name,sizeof cfg->name-1);
    struct cell_spawn opts;
    memset(&opts,0,sizeof opts);
    opts.preload=preload;
    opts.preload_len=sizeof preload;
    opts.arena_size=512*1024;
    opts.stack_size=64*1024; /* Kokoro AdaIN/LSTM stack frames */
    opts.shared_frames=c->frames;
    opts.shared_count=c->count;
    opts.shared_va=USER_SHARED_VA;
    opts.demand_va=big?USER_DEMAND_VA_BIG:USER_DEMAND_VA;
    opts.demand_size=big?USER_DEMAND_SIZE_BIG:USER_DEMAND_SIZE;
    opts.demand_cap=demand_cap;
    opts.rights_ceiling=RIGHT_READ|RIGHT_EXEC|RIGHT_IPC;
    int pid=task_create_user2("voice-service",blob,blob_len,PR_AI,&opts);
    if(pid>=0) audit_log(PR_AI,"voice cell spawned",1);
    return pid;
}


/* ---------- install-time pack structure validation (v1.6) ----------
 * Mirror of tools/validate_pack.py / user/packrt.h pack_parse
 * (fuzz-hardened): `ai pull` runs this after SHA-256 verification
 * and before the pack enters the store, so a hash-valid but
 * structurally hostile pack (self-consistent CRCs prove nothing)
 * is refused at install, not discovered by the ring-3 parser.
 * Differences from the Python mirror: no manifest JSON parse
 * (bounds/overlap only; C loaders ignore the manifest) and no
 * tensor CRC32 (the service cell verifies every CRC at load).
 * Streaming sector reader: the pack is never loaded whole. */
struct pack_reader { u32 lba,total,sec_idx; int have; u8 sec[512]; };
static int pr_read(struct pack_reader*r,u64 off,void*dst,u32 len){
    if(off>r->total||len>r->total-(u32)off) return -1;
    u8*d=dst;
    while(len){
        u32 idx=(u32)(off/512),so=(u32)(off%512);
        if(!r->have||r->sec_idx!=idx){
            if(ata_read(r->lba+idx,1,r->sec)!=0) return -1;
            r->sec_idx=idx; r->have=1;
        }
        u32 take=512-so;
        if(take>len) take=len;
        memcpy(d,r->sec+so,take);
        d+=take; off+=take; len-=take;
    }
    return 0;
}
static u32 pr_rd32(const u8*p){ u32 v; memcpy(&v,p,4); return v; }
static u64 pr_rd64(const u8*p){ u64 v; memcpy(&v,p,8); return v; }
static int pack_range_ok(u64 off,u64 len,u64 size){
    return off<=size&&len<=size-off;
}
static int pack_overlap(u64 a,u64 al,u64 b,u64 bl){
    return al&&bl&&a<b+bl&&b<a+al;
}
struct val_tensor { char name[32]; u32 dims[2]; int ndims,dtype; };
static const struct val_tensor*val_find(const struct val_tensor*t,
                                        int n,const char*name){
    for(int i=0;i<n;i++) if(!strcmp(t[i].name,name)) return &t[i];
    return NULL;
}
static int val_expect2(const struct val_tensor*t,int n,const char*name,
                       u32 rows,u32 cols){
    const struct val_tensor*x=val_find(t,n,name);
    return x&&x->ndims==2&&x->dims[0]==rows&&x->dims[1]==cols&&
           (x->dtype==0||x->dtype==2);
}
static int val_expect1(const struct val_tensor*t,int n,const char*name,
                       u32 len){
    const struct val_tensor*x=val_find(t,n,name);
    return x&&x->ndims==1&&x->dims[0]==len&&x->dtype==1;
}
/* NULL = structurally valid; else a static reason string. */
static const char*pack_validate_extent(u32 lba,u32 total){
    struct pack_reader r;
    memset(&r,0,sizeof r); r.lba=lba; r.total=total;
    u8 hdr[128];
    if(total<128||pr_read(&r,0,hdr,128)!=0||
       memcmp(hdr,"NOEMPACK",8)!=0) return "bad magic / too small";
    u32 version=pr_rd32(hdr+8);
    if((version!=1&&version!=2)||pr_rd32(hdr+12)!=128)
        return "unsupported pack version/header";
    u32 arch=pr_rd32(hdr+16),layers=pr_rd32(hdr+20),
        hidden=pr_rd32(hdr+24),ffn=pr_rd32(hdr+28),
        heads=pr_rd32(hdr+32),kv=pr_rd32(hdr+36),
        head_dim=pr_rd32(hdr+40),vocab=pr_rd32(hdr+44),
        ctx=pr_rd32(hdr+48);
    u32 rope_bits=pr_rd32(hdr+52),eps_bits=pr_rd32(hdr+56);
    u32 tied=pr_rd32(hdr+60),bos=pr_rd32(hdr+64),eos=pr_rd32(hdr+68),
        im_start=pr_rd32(hdr+72),im_end=pr_rd32(hdr+76);
    u64 dir_off=pr_rd64(hdr+80);
    u32 n_tensors=pr_rd32(hdr+88),flags=pr_rd32(hdr+92);
    u64 tok_off=pr_rd64(hdr+96),tok_len=pr_rd64(hdr+104);
    u64 man_off=pr_rd64(hdr+112),man_len=pr_rd64(hdr+120);
    if(arch<1||arch>4) return "unknown arch";
    int bert=arch==2;
    /* cell caps mirror user/packrt.h; eps/rope checked as f32
     * bits (kernel has no SSE float): positive finite, eps<1,
     * rope<=1e9 (bits 0x4E6E6B28) */
    if(layers<1||layers>(bert?64u:128u)||
       hidden<32||hidden>8192||hidden%32||
       ffn<32||ffn>65536||ffn%32||
       heads<1||heads>256||head_dim<2||head_dim>256||
       vocab<1||vocab>262144||
       ctx<1||ctx>(bert?8192u:131072u)||
       n_tensors<1||n_tensors>320||
       bos>=vocab||eos>=vocab||
       eps_bits==0||eps_bits>=0x3F800000u)
        return "config out of range";
    if(bert){
        if(kv!=heads||(u64)heads*head_dim!=hidden)
            return "bert heads/head_dim/hidden mismatch";
    }else{
        if(kv<1||kv>heads||heads%kv||head_dim%2||
           (u64)heads*head_dim>32768||((u64)heads*head_dim)%32||
           (u64)kv*head_dim>32768||tied>1||
           im_start>=vocab||im_end>=vocab||
           rope_bits==0||rope_bits>0x4E6E6B28u)
            return "decoder config out of range";
    }
    u32 flags_allowed=arch==3?1u:arch==4?2u:arch==2?4u:0u;
    if((version==1&&flags)||(flags&~flags_allowed))
        return "flags invalid for arch/version";
    u64 dir_len=(u64)n_tensors*80;
    if(dir_off<128||tok_off<128||tok_off%4||
       !pack_range_ok(dir_off,dir_len,total)||
       !pack_range_ok(tok_off,tok_len,total)||
       !pack_range_ok(man_off,man_len,total)||
       (man_len&&man_off<128)||
       pack_overlap(dir_off,dir_len,tok_off,tok_len)||
       pack_overlap(dir_off,dir_len,man_off,man_len)||
       pack_overlap(tok_off,tok_len,man_off,man_len))
        return "section bounds/overlap";
    u8*dir=kmalloc((size_t)dir_len);
    struct val_tensor*ts=kmalloc(n_tensors*sizeof *ts);
    if(!dir||!ts){
        if(dir) kfree(dir);
        if(ts) kfree(ts);
        return "out of memory validating";
    }
    const char*bad=NULL;
    if(pr_read(&r,dir_off,dir,(u32)dir_len)!=0) bad="dir read failed";
    for(u32 i=0;!bad&&i<n_tensors;i++){
        const u8*e=dir+i*80;
        struct val_tensor*t=&ts[i];
        memcpy(t->name,e,32); t->name[31]=0;
        size_t nl=strlen(t->name);
        if(!nl||nl>=32) bad="tensor bad name";
        for(size_t k=0;!bad&&k<nl;k++)
            if(t->name[k]<0x21||t->name[k]>0x7E) bad="tensor bad name";
        u32 dims[4];
        for(int d=0;d<4;d++) dims[d]=pr_rd32(e+32+4*d);
        t->dims[0]=dims[0]; t->dims[1]=dims[1];
        t->ndims=e[48]; t->dtype=e[49];
        u64 off=pr_rd64(e+52),len=pr_rd64(e+60);
        if(!bad&&(!pack_range_ok(off,len,total)||off<128||
           (t->dtype==1&&off%4)||
           pack_overlap(off,len,dir_off,dir_len)||
           pack_overlap(off,len,tok_off,tok_len)||
           pack_overlap(off,len,man_off,man_len)))
            bad="tensor bounds/overlap";
        u64 expect=0;
        if(!bad){
            if(t->ndims<1||t->ndims>2) bad="tensor dims";
            for(int d=0;!bad&&d<t->ndims;d++)
                if(dims[d]<1||dims[d]>262144) bad="tensor dims";
        }
        if(!bad){
            if(t->dtype==1)
                expect=(u64)dims[0]*(t->ndims==2?dims[1]:1)*4;
            else if(t->dtype==0||t->dtype==2){
                if(t->ndims!=2||dims[1]%32) bad="tensor quant shape";
                else expect=(u64)dims[0]*(dims[1]/32)*
                            (t->dtype==0?34:18);
            }else bad="tensor dtype";
            if(!bad&&len!=expect) bad="tensor length != dims/dtype";
        }
        for(u32 j=0;!bad&&j<i;j++)
            if(!strcmp(ts[j].name,t->name)) bad="duplicate tensor";
    }
    /* per-arch tensor shapes vs config (mirror model_init) */
    char nm[32];
    if(!bad&&bert){
        const struct val_tensor*pos=val_find(ts,n_tensors,"embed.pos");
        const struct val_tensor*typ=val_find(ts,n_tensors,"embed.type");
        if(!val_expect2(ts,n_tensors,"embed.word",vocab,hidden)||
           !pos||pos->ndims!=2||pos->dims[0]<ctx||
           pos->dims[1]!=hidden||(pos->dtype!=0&&pos->dtype!=2)||
           !typ||typ->ndims!=2||typ->dims[0]<2||
           typ->dims[1]!=hidden||(typ->dtype!=0&&typ->dtype!=2)||
           !val_expect1(ts,n_tensors,"embed.norm_w",hidden)||
           !val_expect1(ts,n_tensors,"embed.norm_b",hidden))
            bad="embedding tensor shape/dtype";
        for(u32 i=0;!bad&&i<layers;i++){
            static const char*const q2[4]={"q","k","v","attn_out"};
            for(int j=0;j<4&&!bad;j++){
                snprintf(nm,sizeof nm,"L%02u.%s",i,q2[j]);
                if(!val_expect2(ts,n_tensors,nm,hidden,hidden))
                    bad="layer tensor shape/dtype";
                snprintf(nm,sizeof nm,"L%02u.%s_b",i,q2[j]);
                if(!bad&&!val_expect1(ts,n_tensors,nm,hidden))
                    bad="layer tensor shape/dtype";
            }
            static const char*const e1[4]={"attn_norm_w","attn_norm_b",
                                          "ffn_norm_w","ffn_norm_b"};
            for(int j=0;j<4&&!bad;j++){
                snprintf(nm,sizeof nm,"L%02u.%s",i,e1[j]);
                if(!val_expect1(ts,n_tensors,nm,hidden))
                    bad="layer tensor shape/dtype";
            }
            snprintf(nm,sizeof nm,"L%02u.ffn_in",i);
            if(!bad&&!val_expect2(ts,n_tensors,nm,ffn,hidden))
                bad="layer tensor shape/dtype";
            snprintf(nm,sizeof nm,"L%02u.ffn_in_b",i);
            if(!bad&&!val_expect1(ts,n_tensors,nm,ffn))
                bad="layer tensor shape/dtype";
            snprintf(nm,sizeof nm,"L%02u.ffn_out",i);
            if(!bad&&!val_expect2(ts,n_tensors,nm,hidden,ffn))
                bad="layer tensor shape/dtype";
            snprintf(nm,sizeof nm,"L%02u.ffn_out_b",i);
            if(!bad&&!val_expect1(ts,n_tensors,nm,hidden))
                bad="layer tensor shape/dtype";
        }
    }
    if(!bad&&!bert){
        u32 q_dim=heads*head_dim,kv_dim=kv*head_dim;
        if(!val_expect2(ts,n_tensors,"embed",vocab,hidden)||
           (!tied&&!val_expect2(ts,n_tensors,"head",vocab,hidden))||
           !val_expect1(ts,n_tensors,"norm",hidden))
            bad="embed/head/norm shape/dtype";
        for(u32 i=0;!bad&&i<layers;i++){
            struct { const char*suf; u32 rows,cols; int quant; }
            spec[9]={{"attn_norm",hidden,0,0},{"ffn_norm",hidden,0,0},
                     {"q",q_dim,hidden,1},{"k",kv_dim,hidden,1},
                     {"v",kv_dim,hidden,1},{"o",hidden,q_dim,1},
                     {"gate",ffn,hidden,1},{"up",ffn,hidden,1},
                     {"down",hidden,ffn,1}};
            for(int j=0;j<9&&!bad;j++){
                snprintf(nm,sizeof nm,"L%02u.%s",i,spec[j].suf);
                int ok=spec[j].quant?
                    val_expect2(ts,n_tensors,nm,spec[j].rows,spec[j].cols):
                    val_expect1(ts,n_tensors,nm,spec[j].rows);
                if(!ok) bad="layer tensor shape/dtype";
            }
            if(!bad&&(flags&1)){
                snprintf(nm,sizeof nm,"L%02u.q_b",i);
                if(!val_expect1(ts,n_tensors,nm,q_dim)) bad="bias shape";
                snprintf(nm,sizeof nm,"L%02u.k_b",i);
                if(!bad&&!val_expect1(ts,n_tensors,nm,kv_dim))
                    bad="bias shape";
                snprintf(nm,sizeof nm,"L%02u.v_b",i);
                if(!bad&&!val_expect1(ts,n_tensors,nm,kv_dim))
                    bad="bias shape";
            }
            if(!bad&&(flags&2)){
                snprintf(nm,sizeof nm,"L%02u.q_norm",i);
                if(!val_expect1(ts,n_tensors,nm,head_dim))
                    bad="qk-norm shape";
                snprintf(nm,sizeof nm,"L%02u.k_norm",i);
                if(!bad&&!val_expect1(ts,n_tensors,nm,head_dim))
                    bad="qk-norm shape";
            }
        }
    }
    /* tokenizer section */
    u64 tok_min=16+1024+(u64)(vocab+1)*4+(vocab+7)/8;
    u32 tok_hdr[2]={0,0};
    if(!bad&&(tok_len<tok_min||
       pr_read(&r,tok_off,tok_hdr,8)!=0||tok_hdr[0]!=vocab))
        bad="tokenizer section invalid";
    u32 n_merges=tok_hdr[1];
    if(!bad&&!bert&&n_merges>1048576) bad="merges count";
    u64 offsets_off=tok_off+16+1024;
    u64 blob_off=offsets_off+(u64)(vocab+1)*4+(vocab+7)/8;
    u32 prev=0,blob_len=0;
    int have_cls=0,have_sep=0,have_unk=0;
    for(u32 i=0;!bad&&i<=vocab;i++){
        u32 cur;
        if(pr_read(&r,offsets_off+(u64)i*4,&cur,4)!=0){
            bad="tokenizer read failed"; break;
        }
        if(i==0&&cur!=0) bad="token offsets do not start at 0";
        if(i>0&&(cur<prev||cur-prev>1024))
            bad="token offsets non-monotonic/too long";
        if(bert&&i>0&&cur-prev==5){
            char tok5[5];
            if(pack_range_ok(blob_off-tok_off,cur,tok_len)&&
               pr_read(&r,blob_off+prev,tok5,5)==0){
                if(!memcmp(tok5,"[CLS]",5)) have_cls=1;
                else if(!memcmp(tok5,"[SEP]",5)) have_sep=1;
                else if(!memcmp(tok5,"[UNK]",5)) have_unk=1;
            }
        }
        prev=cur;
        if(i==vocab) blob_len=cur;
    }
    if(!bad&&!pack_range_ok(blob_off-tok_off,blob_len,tok_len))
        bad="token blob out of bounds";
    if(!bad&&bert&&(!have_cls||!have_sep||!have_unk))
        bad="tokenizer lacks [CLS]/[SEP]/[UNK]";
    if(!bad&&!bert){
        u32 byte_ids[256];
        if(pr_read(&r,tok_off+16,byte_ids,sizeof byte_ids)!=0)
            bad="tokenizer read failed";
        for(int i=0;!bad&&i<256;i++)
            if(byte_ids[i]!=0xFFFFFFFFu&&byte_ids[i]>=vocab)
                bad="byte_token_id out of range";
        if(!bad&&(byte_ids[0xEF]==0xFFFFFFFFu||
                  byte_ids[0xBF]==0xFFFFFFFFu||
                  byte_ids[0xBD]==0xFFFFFFFFu))
            bad="tokenizer lacks U+FFFD byte tokens";
        u64 merges_off=blob_off+blob_len;
        if(!bad&&!pack_range_ok(merges_off-tok_off,
                                (u64)n_merges*12,tok_len))
            bad="merges out of bounds";
        for(u32 i=0;!bad&&i<n_merges;i++){
            u32 m[3];
            if(pr_read(&r,merges_off+(u64)i*12,m,12)!=0)
                bad="merges read failed";
            else if(m[0]>=vocab||m[1]>=vocab||m[2]>=vocab)
                bad="merge token id out of range";
        }
    }
    kfree(dir); kfree(ts);
    return bad;
}

/* ---------- pull / remove / verify ---------- */
static int hexval(char c){
    if(c>='0'&&c<='9') return c-'0';
    if(c>='a'&&c<='f') return c-'a'+10;
    if(c>='A'&&c<='F') return c-'A'+10;
    return -1;
}
static int parse_sha256hex(const char*hex,u8 out[32]){
    if(strlen(hex)!=64) return -1;
    for(int i=0;i<32;i++){
        int hi=hexval(hex[2*i]),lo=hexval(hex[2*i+1]);
        if(hi<0||lo<0) return -1;
        out[i]=(u8)(hi*16+lo);
    }
    return 0;
}
struct pull_sink {
    u32 lba;                    /* next sector to write */
    u32 limit_bytes;            /* expected size, 0 = unknown (cap 512MiB) */
    u32 written;
    u8*buf; int buf_len;        /* sector staging */
    struct sha256_ctx sha;
    int io_error;
};
static int pull_sink_write(void*ctx,const u8*data,int len){
    struct pull_sink*s=ctx;
    if(s->limit_bytes&&s->written+(u32)len>s->limit_bytes) return 1;
    if(s->written+(u32)len>512u*1024*1024) return 1;
    noema_sha256_update(&s->sha,data,len);
    s->written+=(u32)len;
    int i=0;
    while(i<len){
        int take=512-s->buf_len;
        if(take>len-i) take=len-i;
        memcpy(s->buf+s->buf_len,data+i,take);
        s->buf_len+=take; i+=take;
        if(s->buf_len==512){
            if(ata_write(s->lba,1,s->buf)!=0){ s->io_error=1; return 1; }
            s->lba++;
            s->buf_len=0;
        }
    }
    return 0;
}
static char*next_arg(char**p){
    char*s=*p;
    while(*s==' '||*s=='\t') s++;
    if(!*s){ *p=s; return NULL; }
    char*start=s;
    while(*s&&*s!=' '&&*s!='\t') s++;
    if(*s){ *s=0; s++; }
    *p=s;
    return start;
}
/* ai pull <name> [url] [sha256hex] [confirm]
 * Approval-gated: without the exact `confirm` token nothing is
 * downloaded or written. Hash comes from the catalogue when known;
 * a user-supplied hash is required for non-catalogue packs. */
int pack_pull_command(char*args){
    char*p=args;
    char*name=next_arg(&p);
    if(!name){
        kprintf("usage: ai pull <name> <mirror-url> [sha256hex] confirm\n"
                "       (ai models = catalogue; hash-verified, confirm)\n");
        return -1;
    }
    const struct catalogue_entry*c=catalogue_find(name);
    if(pack_find(name)){
        kprintf("ai pull: '%s' already installed (ai remove %s confirm "
                "to reinstall)\n",name,name);
        return -1;
    }
    char*url=NULL,*shahex=NULL;
    int confirmed=0;
    char*arg;
    while((arg=next_arg(&p))!=NULL){
        if(!strcmp(arg,"confirm")) confirmed=1;
        else if(!strncmp(arg,"http://",7)||!strncmp(arg,"https://",8))
            url=arg;
        else if(strlen(arg)==64) shahex=arg;
        else{
            kprintf("ai pull: unexpected argument '%s'\n",arg);
            return -1;
        }
    }
    u8 expect_sha[32];
    int have_sha=0;
    if(shahex) have_sha=parse_sha256hex(shahex,expect_sha)==0;
    else if(c&&c->sha256hex)
        have_sha=parse_sha256hex(c->sha256hex,expect_sha)==0;
    u32 expect_bytes=c?c->bytes:0;
    kprintf("ai pull plan: %s\n",name);
    if(c){
        kprintf("  source     %s (rev %s)\n",c->source,c->revision);
        kprintf("  licence    %s, quant %s, ~%u MiB disk, ~%u MiB RAM\n",
                c->licence,c->quant,c->disk_mib,c->ram_mib);
        if(!c->runtime_ready)
            kprintf("  WARNING    runtime not ready: %s\n",c->blocker);
    }else{
        kprintf("  WARNING    not in catalogue: licence unknown, "
                "your hash is the anchor\n");
    }
    kprintf("  url        %s\n",url?url:"(none - supply a mirror URL; "
            "packs are not hosted by Noema)");
    kprintf("  sha256     %s\n",have_sha?
            (shahex?"user-supplied":"catalogue (pinned)"):"MISSING");
    kprintf("  free space %u MiB in pack store\n",pack_store_free_mib());
    if(!confirmed){
        kprintf("Nothing downloaded. Re-run with 'confirm' to approve "
                "this install.\n");
        audit_log(PR_USER,"ai pull shown, not approved",0);
        return 0;
    }
    if(!url){ kprintf("ai pull: mirror URL required\n"); return -1; }
    if(!have_sha){
        kprintf("ai pull: refusing unverified download - supply the "
                "pack sha256hex\n");
        audit_log(PR_USER,"ai pull refused (no hash)",0);
        return -1;
    }
    if(entry_count>=PACK_MAX_ENTRIES){
        kprintf("ai pull: pack directory full\n");
        return -1;
    }
    /* Allocate a real extent up front; the sink is hard-limited to
     * it so a hostile/oversized download can never overwrite other
     * packs. Unknown-size packs get at most the free space. */
    u32 free_bytes=pack_store_free_bytes();
    u32 alloc_bytes=expect_bytes?expect_bytes:512u*1024*1024;
    if(alloc_bytes>free_bytes) alloc_bytes=free_bytes;
    if(alloc_bytes<65536||(expect_bytes&&alloc_bytes<expect_bytes)){
        kprintf("ai pull: not enough pack-store space (%u MiB free)\n",
                pack_store_free_mib());
        return -1;
    }
    u32 lba=pack_alloc_extent(alloc_bytes);
    if(!lba){ kprintf("ai pull: no contiguous extent available\n"); return -1; }
    struct pull_sink sink;
    memset(&sink,0,sizeof sink);
    sink.lba=lba;
    sink.limit_bytes=alloc_bytes;
    sink.buf=kmalloc(512);
    if(!sink.buf) return -1;
    noema_sha256_init(&sink.sha);
    audit_log(PR_USER,"ai pull approved by user",1);
    kprintf("ai pull: downloading %s from %s ...\n",name,url);
    char err[96]={0};
    u32 total=0;
    int owner=current_task?current_task->id:0;
    int rc=web_stream(owner,url,pull_sink_write,&sink,&total,err,sizeof err);
    if(rc==0&&sink.buf_len>0){
        memset(sink.buf+sink.buf_len,0,512-sink.buf_len);
        if(ata_write(sink.lba,1,sink.buf)!=0) rc=-30;
    }
    kfree(sink.buf);
    if(rc!=0){
        kprintf("ai pull: download failed (%s%s); nothing installed\n",
                err[0]?err:"error",sink.io_error?", disk write error":"");
        audit_log(PR_USER,"ai pull download failed",0);
        return -1;
    }
    if(expect_bytes&&total!=expect_bytes){
        kprintf("ai pull: size mismatch (%u bytes, expected %u); "
                "nothing installed\n",total,expect_bytes);
        audit_log(PR_USER,"ai pull size mismatch",0);
        return -1;
    }
    u8 got_sha[32];
    noema_sha256_final(&sink.sha,got_sha);
    if(memcmp(got_sha,expect_sha,32)!=0){
        kprintf("ai pull: SHA-256 MISMATCH - refusing install\n  got      ");
        print_sha(got_sha);
        kprintf("\n  expected "); print_sha(expect_sha); kprintf("\n");
        audit_log(PR_USER,"ai pull hash mismatch refused",0);
        return -1;
    }
    /* structure validation (fuzz-hardened mirror of packrt.h):
     * hash-valid bytes can still be a hostile pack */
    const char*invalid=pack_validate_extent(lba,total);
    if(invalid){
        kprintf("ai pull: pack structure invalid (%s) - refusing "
                "install; nothing installed\n",invalid);
        audit_log(PR_USER,"ai pull invalid pack structure refused",0);
        return -1;
    }
    struct pack_entry*e=&entries[entry_count];
    memset(e,0,sizeof *e);
    strncpy(e->name,name,sizeof e->name-1);
    strncpy(e->task,c?c->task:"chat",sizeof e->task-1);
    strncpy(e->licence,c?c->licence:"unknown",sizeof e->licence-1);
    strncpy(e->quant,c?c->quant:"-",sizeof e->quant-1);
    e->bytes=total;
    e->lba=lba;
    e->params=0;
    e->ctx=8192;
    e->ram_mib=c?c->ram_mib:total/1048576+32;
    memcpy(e->sha256,expect_sha,32);
    strncpy(e->revision,c?c->revision:"user-mirror",
            sizeof e->revision-1);
    e->state=1;
    entry_count++;
    if(pack_dir_save()!=0){
        entry_count--;
        kprintf("ai pull: could not save pack directory\n");
        return -1;
    }
    kprintf("ai pull: installed '%s' (%u bytes, sha256 + structure "
            "verified). "
            "Load with: ai load %s\n",name,total,name);
    audit_log(PR_USER,"ai pull installed (hash+structure verified)",1);
    return 0;
}
int pack_remove_command(const char*name,int confirmed){
    const struct pack_entry*found=pack_find(name);
    if(!found){
        kprintf("ai remove: '%s' is not installed\n",name);
        return -1;
    }
    if(!confirmed){
        kprintf("ai remove: this deletes pack '%s' (%u MiB). "
                "Re-run: ai remove %s confirm\n",
                name,found->bytes/1048576,name);
        return 0;
    }
    ai_unload_pack_if(name);
    if(ai_current_is_pack(name)){
        kprintf("ai remove: '%s' is loaded; ai unload first\n",name);
        return -1;
    }
    if(embed_model_name()&&strcasecmp(embed_model_name(),name)==0)
        embed_stop();
    pack_cache_release(name);
    for(int i=0;i<entry_count;i++){
        if(entries[i].state==1&&strcasecmp(entries[i].name,name)==0){
            entries[i].state=0;
            break;
        }
    }
    if(pack_dir_save()!=0){
        kprintf("ai remove: could not save pack directory\n");
        return -1;
    }
    kprintf("ai remove: '%s' removed, extent returned to pack store\n",
            name);
    audit_log(PR_USER,"ai pack removed",1);
    return 0;
}
int pack_verify_command(const char*name){
    const struct pack_entry*e=pack_find(name);
    if(!e){
        kprintf("ai verify: '%s' is not installed\n",name);
        return -1;
    }
    struct sha256_ctx sha;
    noema_sha256_init(&sha);
    u8*buf=kmalloc(32*512);
    if(!buf) return -1;
    u32 start=ticks;
    u32 remaining=e->bytes;
    u32 lba=e->lba;
    int rc=0;
    while(remaining>0){
        u32 chunk=remaining>32*512?32*512:remaining;
        u32 sectors=(chunk+511)/512;
        if(ata_read(lba,(u8)sectors,buf)!=0){ rc=-1; break; }
        noema_sha256_update(&sha,buf,(int)chunk);
        remaining-=chunk;
        lba+=sectors;
    }
    kfree(buf);
    if(rc!=0){
        kprintf("ai verify: disk read error\n");
        return -1;
    }
    u8 got[32];
    noema_sha256_final(&sha,got);
    int ok=memcmp(got,e->sha256,32)==0;
    kprintf("ai verify: '%s' sha256 %s (%u MiB in %u.%02u s)\n",name,
            ok?"MATCH":"MISMATCH - pack corrupt or tampered",
            e->bytes/1048576,(ticks-start)/100,(ticks-start)%100);
    audit_log(PR_USER,"ai pack verify",ok);
    return ok?0:-1;
}

/* ---------- embedding service + semantic search ---------- */
static int embed_pid=-1;
static int embed_is_ready;
static int embed_pending;
static char embed_desired[32];
static int embed_next_req=1;
static int embed_restarts;
static u32 embed_last_restart;

static int embed_alive(void){
    if(embed_pid<0||embed_pid>=MAX_TASKS) return 0;
    struct task*t=&tasks[embed_pid];
    return t->state!=TASK_UNUSED&&t->state!=TASK_DEAD&&
           strcmp(t->name,"embed-service")==0;
}
int embed_service_pid(void){ return embed_alive()?embed_pid:-1; }
int embed_ready(void){ return embed_alive()&&embed_is_ready; }
/* Per-model cosine floor (milli) for grounded retrieval: bge
 * cosines run higher than MiniLM (host-measured paraphrase 0.944 /
 * unrelated ~0.35 vs MiniLM 0.893 / -0.08), so one threshold would
 * either starve MiniLM or admit bge noise. */
int embed_threshold_milli(void){
    if(embed_desired[0]&&strstr(embed_desired,"bge")) return 500;
    return 200;
}
const char*embed_model_name(void){
    return embed_desired[0]?embed_desired:NULL;
}
void embed_autoload(void){
    const char*pick=pack_route_pick("embed",0);
    if(!pick||!strcmp(pick,"core")) return;
    strncpy(embed_desired,pick,sizeof embed_desired-1);
    embed_pending=1;            /* monitor spawns it (disk load) */
}
void embed_service_tick(void){
    if(embed_pending&&embed_desired[0]){
        embed_pending=0;
        int is_embed=0;
        int pid=pack_spawn_service(embed_desired,&is_embed);
        if(pid>=0){
            embed_pid=pid;
            embed_is_ready=0;
            embed_last_restart=ticks;
        }else{
            kprintf("[embed] could not spawn '%s'\n",embed_desired);
            embed_desired[0]=0;
        }
        return;
    }
    if(!embed_desired[0]) return;
    if(embed_alive()){
        if(!embed_is_ready){
            /* probe readiness without blocking the monitor long */
            int my_pid=current_task?current_task->id:0;
            ipc_enqueue(embed_pid,my_pid,"PING",4);
            char buf[64];
            int n=ai_ipc_take(my_pid,embed_pid,buf,sizeof buf);
            if(n>=0&&strcmp(buf,"PONG")==0){
                embed_is_ready=1;
                kprintf("[embed] '%s' ready for semantic search\n",
                        embed_desired);
            }
        }
        return;
    }
    /* died: restart with backoff, bounded */
    if(embed_restarts>=5){
        kprintf("[embed] service failed repeatedly; giving up\n");
        embed_desired[0]=0;
        return;
    }
    if(ticks-embed_last_restart<200) return;
    embed_last_restart=ticks;
    embed_restarts++;
    embed_pending=1;
    embed_is_ready=0;
}
void embed_stop(void){
    embed_desired[0]=0;
    embed_pending=0;
    embed_is_ready=0;
    if(embed_alive()){ task_kill(embed_pid); task_reap_now(embed_pid); }
    embed_pid=-1;
}
/* Embed text via the service cell. Returns dim or -1.
 * Vector is int16 scaled by 30000 (unit vector). */
int embed_text(const char*text,i16*out,int max_dim){
    if(!embed_ready()) return -1;
    int my_pid=current_task?current_task->id:0;
    int req=embed_next_req++;
    char msg[1100];
    int n=snprintf(msg,sizeof msg,"EMBED %d ",req);
    if(n<0) return -1;
    u32 room=sizeof msg-1-(u32)n;
    u32 tl=strlen(text);
    if(tl>room) tl=room;
    memcpy(msg+n,text,tl);
    msg[n+tl]=0;
    if(ipc_enqueue(embed_pid,my_pid,msg,(u32)n+tl)!=0) return -1;
    /* BERT forward in TCG: a 60-token object text is ~1.2 s host
     * but minutes of guest ticks under emulation/contention; a
     * 30 s deadline silently dropped 4 of 5 objects from search
     * ranking (only welcome embedded). 300 guest-seconds. */
    u32 deadline=ticks+30000;
    static char reply[1200];
    while((i32)(ticks-deadline)<0){
        int got=ai_ipc_take(my_pid,embed_pid,reply,sizeof reply);
        if(got>=0){
            if(strncmp(reply,"EMBV ",5)!=0) continue;
            const char*p=reply+5;
            int r=0,dim=0;
            while(*p>='0'&&*p<='9') r=r*10+(*p++-'0');
            while(*p==' ') p++;
            while(*p>='0'&&*p<='9') dim=dim*10+(*p++-'0');
            if(*p==' ') p++;
            if(r!=req) continue;
            int avail=(got-(int)(p-reply))/2;
            if(dim>avail) dim=avail;
            if(dim>max_dim) dim=max_dim;
            for(int i=0;i<dim;i++){
                int v=(u8)p[2*i]|((u8)p[2*i+1]<<8);
                if(v>=32768) v-=65536;
                out[i]=(i16)v;
            }
            return dim;
        }
        if(!embed_alive()){ embed_is_ready=0; return -1; }
        sleep_ticks(2);
    }
    return -1;
}
static u64 isqrt64(u64 v){
    u64 r=0,bit=1ull<<62;
    while(bit>v) bit>>=2;
    while(bit){
        if(v>=r+bit){ v-=r+bit; r=(r>>1)+bit; }
        else r>>=1;
        bit>>=2;
    }
    return r;
}
static int cosine_milli(const i16*a,const i16*b,int dim){
    i64 dot=0,na=0,nb=0;
    for(int i=0;i<dim;i++){
        dot+=(i64)a[i]*b[i];
        na+=(i64)a[i]*a[i];
        nb+=(i64)b[i]*b[i];
    }
    if(na==0||nb==0) return 0;
    u64 denom=isqrt64((u64)na)*isqrt64((u64)nb);
    if(denom==0) return 0;
    /* scale to 32-bit division (no __divdi3 in freestanding kernel) */
    i32 d32=(i32)(dot>>20);
    u32 n32=(u32)(denom>>20);
    if(n32==0) return 0;
    return d32*1000/(i32)n32;
}
/* Object embedding cache, keyed by content hash. */
#define EMB_DIM_MAX 384
static i16 obj_emb[MAX_OBJECTS][EMB_DIM_MAX];
static u32 obj_emb_hash[MAX_OBJECTS];
static int obj_emb_dim;
static int object_embedding(int idx,i16*out){
    struct object*o=&objects[idx];
    /* keyed by content + embed model: MiniLM/bge vectors differ */
    u32 h=o->hash^fnv1a(o->name,strlen(o->name))^
          fnv1a(embed_desired,strlen(embed_desired));
    if(obj_emb_dim>0&&obj_emb_hash[idx]==h){
        memcpy(out,obj_emb[idx],obj_emb_dim*2);
        return obj_emb_dim;
    }
    char text[720];
    snprintf(text,sizeof text,"%s %s %.240s",o->name,o->tags,o->content);
    int dim=embed_text(text,obj_emb[idx],EMB_DIM_MAX);
    if(dim<=0) return -1;
    obj_emb_dim=dim;
    obj_emb_hash[idx]=h;
    memcpy(out,obj_emb[idx],dim*2);
    return dim;
}
/* Rank objects by embedding cosine to the query. System/memory
 * objects excluded, same rule as keyword retrieval. */
int embed_rank_objects(const char*query,int*out_idx,int*out_score_milli,
                       int max_out){
    if(!embed_ready()) return -1;
    static i16 qvec[EMB_DIM_MAX];
    /* Raw query for both embed models. bge's optional retrieval
     * instruction prefix was measured WORSE on this object corpus
     * (name+tags+excerpt texts, not passages): in-OS it ranked
     * notes 0.638 over security-model 0.630 for "how are
     * permissions enforced"; plain query ranks security-model
     * first 0.660/0.648, and host A/B over 5 seed-object queries
     * ranked 5/5 correct both ways with larger plain margins. */
    int dim=embed_text(query,qvec,EMB_DIM_MAX);
    if(dim<=0) return -1;
    int scores[MAX_OBJECTS];
    for(int i=0;i<MAX_OBJECTS;i++) scores[i]=-1001;
    for(int i=0;i<MAX_OBJECTS;i++){
        struct object*o=&objects[i];
        if(!o->used||strstr(o->tags,"ai-memory")||
           strstr(o->tags,"system")||
           !strcmp(o->name,"desktop-settings")) continue;
        static i16 ovec[EMB_DIM_MAX];
        if(object_embedding(i,ovec)!=dim) continue;
        scores[i]=cosine_milli(qvec,ovec,dim);
    }
    int found=0;
    for(int k=0;k<max_out;k++){
        int best=-1,best_score=-1001;
        for(int i=0;i<MAX_OBJECTS;i++)
            if(scores[i]>best_score){ best_score=scores[i]; best=i; }
        if(best<0||best_score<=-1000) break;
        out_idx[found]=best;
        out_score_milli[found]=best_score;
        found++;
        scores[best]=-1001;
    }
    audit_log(PR_AI,"embedding retrieval",found>0);
    return found;
}
void ai_search_command(const char*query){
    if(!*query){
        kprintf("usage: ai search <query>  (semantic embeddings)\n");
        return;
    }
    if(embed_ready()){
        int idx[5],score[5];
        int n=embed_rank_objects(query,idx,score,5);
        if(n>0){
            kprintf("semantic search '%s' (%s embeddings):\n",
                    query,embed_desired);
            for(int i=0;i<n;i++){
                struct object*o=&objects[idx[i]];
                char excerpt[121];
                strncpy(excerpt,o->content,120);
                excerpt[120]=0;
                for(char*p=excerpt;*p;p++) if(*p=='\n') *p=' ';
                kprintf("  %d. [object:%s] cosine %d.%03d - %s\n",
                        i+1,o->name,score[i]/1000,
                        score[i]<0?-score[i]%1000:score[i]%1000,excerpt);
            }
            return;
        }
        kprintf("semantic search: no embedded objects matched\n");
        return;
    }
    /* honest fallback: keyword ranking, labeled as such */
    int idx[5];
    int n=obj_search(query,idx,5);
    kprintf("keyword search '%s' (embedding service %s):\n",query,
            embed_desired[0]?"loading":"not installed");
    for(int i=0;i<n;i++)
        kprintf("  %d. [object:%s]\n",i+1,objects[idx[i]].name);
    if(n==0) kprintf("  no objects matched\n");
}
