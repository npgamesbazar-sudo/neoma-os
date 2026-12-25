//! Phase 19L GPU/NPU acceleration (`noema-inference-engine`).
//!
//! Honest acceleration: detect what hardware actually exists,
//! select an execution provider per model with an explicit
//! fallback chain ending at CPU, never assume a GPU/NPU, and
//! never silently route inference to a cloud provider (the
//! Azure EP present in this VM's ONNX Runtime is policy-excluded
//! for offline/privacy). CPU is a first-class target: thread
//! policy, quantization size/RAM estimation, KV-cache memory
//! planning, batch sizing under a latency budget, and benchmark
//! records with regression detection. Measured benchmarks live
//! in tools/bench_inference.py.

use std::path::Path;

use crate::registry::ModelType;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Provider {
    Cpu,
    Cuda,
    Rocm,
    DirectMl,
    CoreMl,
    OpenVino,
    Nnapi,
    Qnn,
    /// Cloud execution (e.g. Azure EP). Exists in runtimes;
    /// Noema policy excludes it unless the user explicitly
    /// opts into cloud inference for a specific request.
    Cloud,
}

impl Provider {
    pub fn name(self) -> &'static str {
        match self {
            Provider::Cpu => "CPUExecutionProvider",
            Provider::Cuda => "CUDAExecutionProvider",
            Provider::Rocm => "ROCMExecutionProvider",
            Provider::DirectMl => "DmlExecutionProvider",
            Provider::CoreMl => "CoreMLExecutionProvider",
            Provider::OpenVino => "OpenVINOExecutionProvider",
            Provider::Nnapi => "NnapiExecutionProvider",
            Provider::Qnn => "QNNExecutionProvider",
            Provider::Cloud => "AzureExecutionProvider",
        }
    }
    pub fn is_accelerator(self) -> bool {
        !matches!(self, Provider::Cpu | Provider::Cloud)
    }
    pub fn is_npu_class(self) -> bool {
        matches!(self, Provider::Qnn | Provider::Nnapi | Provider::OpenVino)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AcceleratorInventory {
    pub available_providers: Vec<Provider>,
    pub cpu_cores: u32,
    pub cpu_features: Vec<String>,
    pub gpu_present: bool,
    pub npu_present: bool,
    pub ram_mib: u32,
}

impl AcceleratorInventory {
    /// Detect from the live system. GPU only if a device node
    /// exists; NPU only if an accel node exists; provider list
    /// starts at CPU and gains accelerators only with evidence.
    pub fn detect() -> Self {
        let gpu_present = Path::new("/dev/nvidia0").exists()
            || Path::new("/dev/dri/renderD128").exists()
            || Path::new("/dev/kfd").exists();
        let npu_present = Path::new("/dev/accel/accel0").exists()
            || Path::new("/dev/apex_0").exists();
        let mut providers = vec![Provider::Cpu];
        if Path::new("/dev/nvidia0").exists() {
            providers.push(Provider::Cuda);
        }
        if Path::new("/dev/kfd").exists() {
            providers.push(Provider::Rocm);
        }
        if npu_present {
            providers.push(Provider::OpenVino);
        }
        let cpu_features = std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find(|line| line.starts_with("flags"))
                    .map(|line| {
                        line.split_whitespace()
                            .filter(|flag| {
                                matches!(
                                    *flag,
                                    "avx" | "avx2" | "avx512f" | "avx512_vnni" | "fma"
                                        | "sse4_2" | "bmi2" | "amx_int8" | "neon"
                                )
                            })
                            .map(|flag| flag.to_string())
                            .collect()
                    })
            })
            .unwrap_or_default();
        let hardware = crate::model_manager::detect_hardware();
        Self {
            available_providers: providers,
            cpu_cores: hardware.cpu_cores,
            cpu_features,
            gpu_present,
            npu_present,
            ram_mib: hardware.ram_mib,
        }
    }

    pub fn has(&self, provider: Provider) -> bool {
        self.available_providers.contains(&provider)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionPlan {
    pub provider: Provider,
    /// Ordered fallbacks if the primary fails to load/run;
    /// always ends at CPU.
    pub fallback_chain: Vec<Provider>,
    pub threads: u32,
    pub reason: String,
}

/// Select a provider for a model. Policy:
/// - Cloud is never selected when `offline_required` (default in
///   Noema); even otherwise it is last resort, never silent.
/// - Vision/embedding/audio-classification prefer NPU-class,
///   language/speech prefer GPU-class, everything falls back to CPU.
/// - Threads divide cores among concurrently active services so
///   parallel sidecars do not oversubscribe the machine.
pub fn plan_execution(
    model_type: ModelType,
    inventory: &AcceleratorInventory,
    offline_required: bool,
    concurrent_services: u32,
) -> ExecutionPlan {
    let preference: &[Provider] = match model_type {
        ModelType::VisionEncoder
        | ModelType::Embedding
        | ModelType::AudioClassification
        | ModelType::VideoUnderstanding => &[
            Provider::Qnn,
            Provider::Nnapi,
            Provider::OpenVino,
            Provider::CoreMl,
            Provider::Cuda,
            Provider::Rocm,
            Provider::DirectMl,
        ],
        ModelType::Language
        | ModelType::SpeechRecognition
        | ModelType::TextToSpeech
        | ModelType::ImageGeneration
        | ModelType::MultimodalFusion => &[
            Provider::Cuda,
            Provider::Rocm,
            Provider::DirectMl,
            Provider::CoreMl,
            Provider::OpenVino,
            Provider::Qnn,
            Provider::Nnapi,
        ],
    };
    let mut chain: Vec<Provider> = preference
        .iter()
        .copied()
        .filter(|provider| inventory.has(*provider))
        .collect();
    chain.push(Provider::Cpu);
    if !offline_required && inventory.has(Provider::Cloud) {
        // Explicit opt-in only, and still after local CPU.
        chain.push(Provider::Cloud);
    }
    let provider = chain[0];
    let threads = (inventory.cpu_cores / concurrent_services.max(1)).max(1);
    let reason = if provider == Provider::Cpu {
        format!(
            "no accelerator detected (gpu={} npu={}); CPU with {} thread(s), features [{}]",
            inventory.gpu_present,
            inventory.npu_present,
            threads,
            inventory.cpu_features.join(",")
        )
    } else {
        format!(
            "{} selected for {:?}; fallback chain ends at CPU{}",
            provider.name(),
            model_type,
            if offline_required {
                "; cloud excluded by offline policy"
            } else {
                ""
            }
        )
    };
    ExecutionPlan {
        provider,
        fallback_chain: chain,
        threads,
        reason,
    }
}

// -------------------------------------------------------------- quantization

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantization {
    Fp32,
    Fp16,
    Int8,
    Int4,
}

impl Quantization {
    pub fn bytes_per_param(self) -> f64 {
        match self {
            Quantization::Fp32 => 4.0,
            Quantization::Fp16 => 2.0,
            Quantization::Int8 => 1.0,
            // Packed 4-bit weights + scales overhead.
            Quantization::Int4 => 0.55,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Quantization::Fp32 => "fp32",
            Quantization::Fp16 => "fp16",
            Quantization::Int8 => "int8",
            Quantization::Int4 => "int4",
        }
    }
    /// Honest quality guidance, from 19E/19G measurements:
    /// int8 DETR confidences saturated; CLIP int8 embeddings kept
    /// ranking. Quantization is per-model validated, never assumed.
    pub fn quality_note(self) -> &'static str {
        match self {
            Quantization::Fp32 => "reference quality",
            Quantization::Fp16 => "near-lossless on most models; validate per model",
            Quantization::Int8 => {
                "ranking usually preserved, confidences may saturate (DETR), and dynamic-int8 can be SLOWER on CPU conv nets (MobileNet 22ms->610ms measured 19L); validate outputs AND latency per model"
            }
            Quantization::Int4 => {
                "LLM weights only with group scales; measurable quality loss; validate perplexity"
            }
        }
    }
}

pub fn estimate_weight_bytes(parameters: u64, quantization: Quantization) -> u64 {
    (parameters as f64 * quantization.bytes_per_param()) as u64
}

/// KV-cache bytes for a decoder transformer at a context length.
pub fn kv_cache_bytes(
    layers: u32,
    kv_heads: u32,
    head_dim: u32,
    context_tokens: u32,
    quantization: Quantization,
) -> u64 {
    // 2 = keys + values.
    let elements = 2u64
        * layers as u64
        * kv_heads as u64
        * head_dim as u64
        * context_tokens as u64;
    (elements as f64 * quantization.bytes_per_param()) as u64
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryPlan {
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub activation_allowance_bytes: u64,
    pub total_bytes: u64,
    pub fits_ram: bool,
}

pub fn memory_plan(
    parameters: u64,
    quantization: Quantization,
    kv_cache: u64,
    ram_mib: u32,
) -> MemoryPlan {
    let weights = estimate_weight_bytes(parameters, quantization);
    // Activations + runtime overhead allowance: 25% of weights,
    // minimum 64 MiB (sidecar + ORT arena reality).
    let allowance = (weights / 4).max(64 * 1024 * 1024);
    let total = weights + kv_cache + allowance;
    MemoryPlan {
        weights_bytes: weights,
        kv_cache_bytes: kv_cache,
        activation_allowance_bytes: allowance,
        total_bytes: total,
        fits_ram: total <= ram_mib as u64 * 1024 * 1024,
    }
}

// ----------------------------------------------------------------- batching

/// Largest batch whose estimated latency stays within budget.
/// Batching trades latency for throughput; interactive paths pass
/// a tight budget and effectively get batch=1.
pub fn choose_batch_size(per_item_ms: f64, latency_budget_ms: f64, max_batch: u32) -> u32 {
    if per_item_ms <= 0.0 || latency_budget_ms <= 0.0 {
        return 1;
    }
    // Batched execution is sublinear; model effective cost as
    // per_item * (0.6 + 0.4*batch) normalized at batch=1.
    let mut batch = 1u32;
    while batch < max_batch {
        let candidate = batch + 1;
        let estimated = per_item_ms * (0.6 + 0.4 * candidate as f64);
        if estimated <= latency_budget_ms {
            batch = candidate;
        } else {
            break;
        }
    }
    batch
}

// --------------------------------------------------------------- benchmarks

#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkRecord {
    pub model_id: String,
    pub provider: Provider,
    pub threads: u32,
    pub quantization: Quantization,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub items_per_second: f64,
}

impl BenchmarkRecord {
    pub fn from_samples(
        model_id: &str,
        provider: Provider,
        threads: u32,
        quantization: Quantization,
        samples_ms: &[f64],
    ) -> Self {
        let mut sorted = samples_ms.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = if sorted.is_empty() {
            0.0
        } else {
            sorted.iter().sum::<f64>() / sorted.len() as f64
        };
        let p95 = if sorted.is_empty() {
            0.0
        } else {
            sorted[((sorted.len() as f64 * 0.95) as usize).min(sorted.len() - 1)]
        };
        Self {
            model_id: model_id.into(),
            provider,
            threads,
            quantization,
            mean_ms: mean,
            p95_ms: p95,
            items_per_second: if mean > 0.0 { 1000.0 / mean } else { 0.0 },
        }
    }

    /// Speedup of `self` relative to a baseline (>1 = faster).
    pub fn speedup_vs(&self, baseline: &BenchmarkRecord) -> f64 {
        if self.mean_ms <= 0.0 {
            return 0.0;
        }
        baseline.mean_ms / self.mean_ms
    }

    /// Regression if mean latency grew more than `threshold`
    /// fraction versus baseline for the same model/provider.
    pub fn is_regression_vs(&self, baseline: &BenchmarkRecord, threshold: f64) -> bool {
        self.model_id == baseline.model_id
            && self.provider == baseline.provider
            && self.mean_ms > baseline.mean_ms * (1.0 + threshold)
    }

    pub fn summary(&self) -> String {
        format!(
            "{} on {} ({} threads, {}): mean {:.2} ms, p95 {:.2} ms, {:.1}/s",
            self.model_id,
            self.provider.name(),
            self.threads,
            self.quantization.name(),
            self.mean_ms,
            self.p95_ms,
            self.items_per_second
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_only() -> AcceleratorInventory {
        AcceleratorInventory {
            available_providers: vec![Provider::Cpu, Provider::Cloud],
            cpu_cores: 4,
            cpu_features: vec!["avx2".into(), "avx512f".into()],
            gpu_present: false,
            npu_present: false,
            ram_mib: 8192,
        }
    }

    #[test]
    fn cpu_only_machine_plans_cpu_and_excludes_cloud() {
        let inventory = cpu_only();
        for model_type in [
            ModelType::Language,
            ModelType::VisionEncoder,
            ModelType::SpeechRecognition,
            ModelType::Embedding,
        ] {
            let plan = plan_execution(model_type, &inventory, true, 1);
            assert_eq!(plan.provider, Provider::Cpu);
            assert!(!plan.fallback_chain.contains(&Provider::Cloud));
            assert_eq!(plan.threads, 4);
        }
        // Even with cloud allowed, local CPU comes first.
        let plan = plan_execution(ModelType::Language, &inventory, false, 1);
        assert_eq!(plan.provider, Provider::Cpu);
        assert_eq!(plan.fallback_chain.last(), Some(&Provider::Cloud));
        // Concurrent services divide cores.
        let plan = plan_execution(ModelType::Language, &inventory, true, 2);
        assert_eq!(plan.threads, 2);
    }

    #[test]
    fn accelerator_preference_by_model_class() {
        let mut inventory = cpu_only();
        inventory.available_providers = vec![
            Provider::Cpu,
            Provider::Cuda,
            Provider::Qnn,
            Provider::OpenVino,
        ];
        inventory.gpu_present = true;
        inventory.npu_present = true;
        // Vision prefers NPU, language prefers GPU.
        assert_eq!(
            plan_execution(ModelType::VisionEncoder, &inventory, true, 1).provider,
            Provider::Qnn
        );
        assert_eq!(
            plan_execution(ModelType::Language, &inventory, true, 1).provider,
            Provider::Cuda
        );
        // Fallback chain always ends at CPU.
        let plan = plan_execution(ModelType::Language, &inventory, true, 1);
        assert_eq!(plan.fallback_chain.last(), Some(&Provider::Cpu));
    }

    #[test]
    fn quantization_and_memory_planning() {
        // SmolLM2-135M at int8 ~135 MB weights; fp32 ~540 MB.
        assert_eq!(estimate_weight_bytes(135_000_000, Quantization::Int8), 135_000_000);
        assert_eq!(estimate_weight_bytes(135_000_000, Quantization::Fp32), 540_000_000);
        // Its KV cache: 30 layers, 3 KV heads, 64 dim, 2048 ctx, fp16.
        let kv = kv_cache_bytes(30, 3, 64, 2048, Quantization::Fp16);
        assert_eq!(kv, 2 * 30 * 3 * 64 * 2048 * 2);
        let plan = memory_plan(135_000_000, Quantization::Int8, kv, 1024);
        assert!(plan.fits_ram, "{plan:?}");
        let huge = memory_plan(7_000_000_000, Quantization::Fp32, kv, 8192);
        assert!(!huge.fits_ram);
    }

    #[test]
    fn batch_and_benchmark_logic() {
        assert_eq!(choose_batch_size(50.0, 60.0, 32), 1);
        assert!(choose_batch_size(10.0, 200.0, 32) > 4);
        assert_eq!(choose_batch_size(0.0, 200.0, 32), 1);
        let baseline = BenchmarkRecord::from_samples(
            "mobilenetv2",
            Provider::Cpu,
            1,
            Quantization::Fp32,
            &[100.0, 110.0, 105.0, 95.0, 102.0],
        );
        let faster = BenchmarkRecord::from_samples(
            "mobilenetv2",
            Provider::Cpu,
            4,
            Quantization::Int8,
            &[40.0, 42.0, 41.0],
        );
        assert!(faster.speedup_vs(&baseline) > 2.0);
        assert!(!faster.is_regression_vs(&baseline, 0.1));
        let slower = BenchmarkRecord::from_samples(
            "mobilenetv2",
            Provider::Cpu,
            1,
            Quantization::Fp32,
            &[130.0, 128.0],
        );
        assert!(slower.is_regression_vs(&baseline, 0.1));
    }
}
