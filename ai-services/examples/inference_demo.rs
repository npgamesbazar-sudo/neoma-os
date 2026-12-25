//! Phase 19L demo: detected inventory + execution plans.

use noema_ai_services::inference::{
    kv_cache_bytes, memory_plan, plan_execution, AcceleratorInventory, Quantization,
};
use noema_ai_services::registry::ModelType;

fn main() {
    let inventory = AcceleratorInventory::detect();
    println!(
        "inventory: providers={:?} cores={} ram={}MiB gpu={} npu={} features=[{}]",
        inventory
            .available_providers
            .iter()
            .map(|p| p.name())
            .collect::<Vec<_>>(),
        inventory.cpu_cores,
        inventory.ram_mib,
        inventory.gpu_present,
        inventory.npu_present,
        inventory.cpu_features.join(",")
    );
    for (label, model_type) in [
        ("language (SmolLM2)", ModelType::Language),
        ("vision (DETR)", ModelType::VisionEncoder),
        ("speech (Whisper)", ModelType::SpeechRecognition),
        ("embedding (CLIP)", ModelType::Embedding),
    ] {
        let plan = plan_execution(model_type, &inventory, true, 2);
        println!(
            "{label}: provider={} threads={} chain={:?}\n  {}",
            plan.provider.name(),
            plan.threads,
            plan.fallback_chain.iter().map(|p| p.name()).collect::<Vec<_>>(),
            plan.reason
        );
    }
    // Memory planning for SmolLM2-135M at 2048 context.
    let kv = kv_cache_bytes(30, 3, 64, 2048, Quantization::Fp16);
    for quantization in [Quantization::Fp32, Quantization::Int8, Quantization::Int4] {
        let plan = memory_plan(135_000_000, quantization, kv, 1024);
        println!(
            "SmolLM2-135M {}: weights {:.0}MiB kv {:.0}MiB total {:.0}MiB fits-1GiB={} ({})",
            quantization.name(),
            plan.weights_bytes as f64 / 1_048_576.0,
            plan.kv_cache_bytes as f64 / 1_048_576.0,
            plan.total_bytes as f64 / 1_048_576.0,
            plan.fits_ram,
            quantization.quality_note()
        );
    }
    println!("PHASE 19L DEMO PASS");
}
