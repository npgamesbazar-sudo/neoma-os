//! Phase 19J model manager (`noema-model-manager`).
//!
//! The 19A registry contracts made operational: a built-in catalogue
//! of every model integrated in 19B-19I with real SHA-256 hashes,
//! sizes, licenses, and RAM needs; on-disk scan + streaming hash
//! verification (mismatch = quarantine, never run); install from a
//! local source behind ModelInstall grant + user approval + license
//! acknowledgement for non-permissive licenses; active-version
//! pointer with rollback; storage accounting; hardware-fit and
//! recommendation queries. Downloads are deliberately not built in:
//! network fetch is a separate approved step, verification here is
//! the gate every byte must pass regardless of source.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::bus::MessageBus;
use crate::permission::Permission;
use crate::registry::{
    place, GpuKind, HardwareProfile, Modality, ModelDescriptor, ModelRegistry, ModelStatus,
    ModelType, Placement, ServiceId,
};
use crate::sha256::{to_hex, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseClass {
    /// MIT / Apache-2.0 / BSD / CC0 / public domain.
    Permissive,
    /// CC-BY-SA etc: usable, redistribution carries obligations.
    ShareAlike,
    /// Verify-before-redistribution or non-commercial terms.
    Restricted,
    Unknown,
}

impl LicenseClass {
    pub fn name(self) -> &'static str {
        match self {
            LicenseClass::Permissive => "permissive",
            LicenseClass::ShareAlike => "share-alike",
            LicenseClass::Restricted => "restricted",
            LicenseClass::Unknown => "unknown",
        }
    }
    pub fn needs_acknowledgement(self) -> bool {
        !matches!(self, LicenseClass::Permissive)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    /// Path relative to the models root (e.g. "vision/detr-resnet50-int8.onnx").
    pub relative_path: String,
    pub sha256_hex: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelPackage {
    pub id: String,
    pub version: String,
    pub display_name: String,
    pub service: ServiceId,
    pub model_type: ModelType,
    pub inputs: Vec<Modality>,
    pub outputs: Vec<Modality>,
    pub files: Vec<ModelFile>,
    pub license: String,
    pub license_class: LicenseClass,
    pub min_ram_mib: u32,
    pub languages: Vec<String>,
    /// Relative quality tier within its task (higher = better/slower).
    pub quality_tier: u32,
    pub notes: String,
}

impl ModelPackage {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size_bytes).sum()
    }
    pub fn descriptor(&self, status: ModelStatus) -> ModelDescriptor {
        ModelDescriptor {
            id: self.id.clone(),
            version: self.version.clone(),
            model_type: self.model_type,
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            min_ram_mib: self.min_ram_mib,
            min_vram_mib: 0,
            license: self.license.clone(),
            // Registry requires a checksum; packages use the first
            // file's (full per-file verification is the manager's job).
            sha256_hex: self
                .files
                .first()
                .map(|f| f.sha256_hex.clone())
                .unwrap_or_default(),
            status,
            offline: true,
            languages: self.languages.clone(),
        }
    }
}

fn file(path: &str, sha256: &str, size: u64) -> ModelFile {
    ModelFile {
        relative_path: path.into(),
        sha256_hex: sha256.into(),
        size_bytes: size,
    }
}

/// Every model integrated in Phases 19B-19I, with the hashes recorded
/// in docs/MODEL_INVENTORY.md at integration time.
pub fn builtin_catalogue() -> Vec<ModelPackage> {
    use Modality::*;
    vec![
        ModelPackage {
            id: "whisper-tiny".into(), version: "ct2".into(),
            display_name: "faster-whisper tiny".into(), service: ServiceId::Speech,
            model_type: ModelType::SpeechRecognition, inputs: vec![Audio], outputs: vec![Text],
            files: vec![file("tiny-local/model.bin", "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1", 75_538_270)],
            license: "MIT".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 512, languages: vec!["en".into(), "ne".into()], quality_tier: 1,
            notes: "English good; Nepali poor (measured 19B)".into(),
        },
        ModelPackage {
            id: "whisper-base".into(), version: "ct2".into(),
            display_name: "faster-whisper base (default ASR)".into(), service: ServiceId::Speech,
            model_type: ModelType::SpeechRecognition, inputs: vec![Audio], outputs: vec![Text],
            files: vec![file("base-local/model.bin", "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9", 145_217_532)],
            license: "MIT".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 1024, languages: vec!["en".into(), "ne".into()], quality_tier: 2,
            notes: "English word-perfect on JFK clip; Nepali poor".into(),
        },
        ModelPackage {
            id: "whisper-small".into(), version: "ct2".into(),
            display_name: "faster-whisper small".into(), service: ServiceId::Speech,
            model_type: ModelType::SpeechRecognition, inputs: vec![Audio], outputs: vec![Text],
            files: vec![file("small-local/model.bin", "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671", 483_546_902)],
            license: "MIT".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 2048, languages: vec!["en".into(), "ne".into()], quality_tier: 3,
            notes: "Best local ASR; Nepali still poor, needs fine-tune (19K)".into(),
        },
        ModelPackage {
            id: "piper-en-ljspeech".into(), version: "medium".into(),
            display_name: "Piper en_US-ljspeech (English TTS default)".into(), service: ServiceId::Voice,
            model_type: ModelType::TextToSpeech, inputs: vec![Text], outputs: vec![Speech],
            files: vec![file("voices/en_US-ljspeech-medium.onnx", "6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22", 63_531_379)],
            license: "Public domain dataset".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 256, languages: vec!["en".into()], quality_tier: 2,
            notes: "Round-trip WER 1/31 words (19C)".into(),
        },
        ModelPackage {
            id: "piper-en-lessac".into(), version: "medium".into(),
            display_name: "Piper en_US-lessac".into(), service: ServiceId::Voice,
            model_type: ModelType::TextToSpeech, inputs: vec![Text], outputs: vec![Speech],
            files: vec![file("voices/en_US-lessac-medium.onnx", "5efe09e69902187827af646e1a6e9d269dee769f9877d17b16b1b46eeaaf019f", 63_201_294)],
            license: "Blizzard 2013 (verify before redistribution)".into(),
            license_class: LicenseClass::Restricted,
            min_ram_mib: 256, languages: vec!["en".into()], quality_tier: 2,
            notes: "Do not redistribute without checking Blizzard terms".into(),
        },
        ModelPackage {
            id: "piper-ne-chitwan".into(), version: "medium".into(),
            display_name: "Piper ne_NP-chitwan (Nepali TTS default)".into(), service: ServiceId::Voice,
            model_type: ModelType::TextToSpeech, inputs: vec![Text], outputs: vec![Speech],
            files: vec![file("voices/ne_NP-chitwan-medium.onnx", "093c497b0cbe9385bb3af2f2cf3fbc400fe1e07803b2ab43e369c49991ba7e82", 63_221_984)],
            license: "CC0".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 256, languages: vec!["ne".into()], quality_tier: 2,
            notes: "Nepali synthesis verified by ear-test assets (19C)".into(),
        },
        ModelPackage {
            id: "piper-ne-google".into(), version: "medium".into(),
            display_name: "Piper ne_NP-google (18 speakers)".into(), service: ServiceId::Voice,
            model_type: ModelType::TextToSpeech, inputs: vec![Text], outputs: vec![Speech],
            files: vec![file("voices/ne_NP-google-medium.onnx", "4c917f2346a79d2f8d66eac1ecf5e7ca88777036e5930564d514c1e01f1e833c", 76_786_611)],
            license: "CC-BY-SA-4.0".into(), license_class: LicenseClass::ShareAlike,
            min_ram_mib: 256, languages: vec!["ne".into()], quality_tier: 2,
            notes: "Share-alike obligations on redistribution".into(),
        },
        ModelPackage {
            id: "detr-resnet50".into(), version: "int8".into(),
            display_name: "DETR ResNet-50 object detection".into(), service: ServiceId::Vision,
            model_type: ModelType::VisionEncoder, inputs: vec![Image], outputs: vec![Text],
            files: vec![file("vision/detr-resnet50-int8.onnx", "57bdcaccc2cefb1819b4b9a390b51732e7d8425df426f59105905f95f1cb9ef0", 42_959_592)],
            license: "Apache-2.0".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 512, languages: vec![], quality_tier: 2,
            notes: "COCO classes; int8 confidences saturate (ranking only)".into(),
        },
        ModelPackage {
            id: "mobilenetv2".into(), version: "12".into(),
            display_name: "MobileNetV2 ImageNet classification".into(), service: ServiceId::Vision,
            model_type: ModelType::VisionEncoder, inputs: vec![Image], outputs: vec![Text],
            files: vec![file("vision/mobilenetv2-12.onnx", "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5", 13_964_571)],
            license: "Apache-2.0".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 256, languages: vec![], quality_tier: 1,
            notes: "ONNX model zoo".into(),
        },
        ModelPackage {
            id: "ultraface".into(), version: "rfb320".into(),
            display_name: "UltraFace face detection (no identity)".into(), service: ServiceId::Vision,
            model_type: ModelType::VisionEncoder, inputs: vec![Image], outputs: vec![Text],
            files: vec![file("vision/ultraface-rfb320.onnx", "34cd7e60aeff28744c657de7a3dc64e872d506741de66987f3426f2b79f88017", 1_270_727)],
            license: "MIT".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 128, languages: vec![], quality_tier: 1,
            notes: "Count/location only; identity recognition refused by design".into(),
        },
        ModelPackage {
            id: "clip-vit-b32".into(), version: "quantized".into(),
            display_name: "CLIP ViT-B/32 vision+text".into(), service: ServiceId::Image,
            model_type: ModelType::Embedding, inputs: vec![Image, Text], outputs: vec![Embedding],
            files: vec![
                file("image/clip-vision-quantized.onnx", "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299", 89_117_001),
                file("image/clip-text-quantized.onnx", "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a", 64_504_507),
            ],
            license: "MIT".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 1024, languages: vec!["en".into()], quality_tier: 2,
            notes: "Zero-shot + text-image search; English prompts".into(),
        },
        ModelPackage {
            id: "vit-gpt2-caption".into(), version: "quantized".into(),
            display_name: "ViT-GPT2 image captioning".into(), service: ServiceId::Image,
            model_type: ModelType::VisionEncoder, inputs: vec![Image], outputs: vec![Text],
            files: vec![
                file("image/caption-encoder-quantized.onnx", "6f6e2e27c11303cf533682184543333e7ecb930a734197a0272a1e408aba2766", 87_453_213),
                file("image/caption-decoder-merged-quantized.onnx", "1f3ec53b5fc3614c0b54ee786755a7ec3007841f57543f8e241499edfadfa98f", 158_599_996),
            ],
            license: "Apache-2.0".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 1536, languages: vec!["en".into()], quality_tier: 1,
            notes: "Alt-text; can hallucinate details (cat->dog measured)".into(),
        },
        ModelPackage {
            id: "smollm2-135m".into(), version: "instruct-quantized".into(),
            display_name: "SmolLM2-135M-Instruct (advisory LLM)".into(), service: ServiceId::Multimodal,
            model_type: ModelType::Language, inputs: vec![Text], outputs: vec![Text],
            files: vec![file("llm/smollm2-135m-quantized.onnx", "ecc1a19eece6494e2963cf74f78ace35916e8d0b803168ddd41db00979f18e39", 137_147_981)],
            license: "Apache-2.0".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 1024, languages: vec!["en".into()], quality_tier: 1,
            notes: "Phrasing/suggestions only; deterministic router authoritative".into(),
        },
        ModelPackage {
            id: "noema-tiny-gpt".into(), version: "shakespeare-v1".into(),
            display_name: "Noema tiny GPT (own-trained, 1.33M params)".into(), service: ServiceId::Multimodal,
            model_type: ModelType::Language, inputs: vec![Text], outputs: vec![Text],
            files: vec![file("own/noema-tiny-gpt.onnx", "747bf6717e824f2806f96552959e3330fba66027b482de586c821db84c761f25", 5_368_177)],
            license: "Public domain (dataset); own-trained weights".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 256, languages: vec!["en".into()], quality_tier: 1,
            notes: "Trained from scratch 19K on TinyShakespeare; val ppl 71.6; toy scale".into(),
        },
        ModelPackage {
            id: "noema-trigram".into(), version: "shakespeare-v1".into(),
            display_name: "Noema trigram LM (own-trained baseline)".into(), service: ServiceId::Multimodal,
            model_type: ModelType::Language, inputs: vec![Text], outputs: vec![Text],
            files: vec![file("own/noema-trigram.txt", "8e6f7f92bf94ffd168992d712f29cce53e346c88167305857ba1c838b4554ad4", 3_923_422)],
            license: "Public domain (dataset); own-trained weights".into(), license_class: LicenseClass::Permissive,
            min_ram_mib: 128, languages: vec!["en".into()], quality_tier: 1,
            notes: "Backoff trigram over own BPE-1024; val ppl ~94".into(),
        },
    ]
}

// ------------------------------------------------------------------ hashing

pub fn hash_file(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(to_hex(&hasher.finalize()))
}

// ------------------------------------------------------------------ manager

#[derive(Debug, Clone, PartialEq)]
pub struct PackageState {
    pub package: ModelPackage,
    pub status: ModelStatus,
    pub present_bytes: u64,
    pub verified: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StorageReport {
    pub total_catalogue_bytes: u64,
    pub present_bytes: u64,
    pub installed_packages: usize,
    pub quarantined_packages: usize,
    pub missing_packages: usize,
}

pub struct ModelManager {
    pub root: PathBuf,
    pub catalogue: Vec<ModelPackage>,
    pub registry: ModelRegistry,
    pub states: Vec<PackageState>,
    /// id -> active version
    pub active: HashMap<String, String>,
    /// id -> previously active version (rollback target)
    pub previous: HashMap<String, String>,
    pub log: Vec<String>,
}

impl ModelManager {
    pub fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            catalogue: builtin_catalogue(),
            registry: ModelRegistry::new(),
            states: Vec::new(),
            active: HashMap::new(),
            previous: HashMap::new(),
            log: Vec::new(),
        }
    }

    pub fn with_catalogue(root: &Path, catalogue: Vec<ModelPackage>) -> Self {
        Self {
            catalogue,
            ..Self::new(root)
        }
    }

    fn state_file(&self) -> PathBuf {
        self.root.join("manager-state.txt")
    }

    pub fn load_state(&mut self) {
        if let Ok(text) = std::fs::read_to_string(self.state_file()) {
            for line in text.lines() {
                if let Some((kind, rest)) = line.split_once(':') {
                    if let Some((id, version)) = rest.split_once('=') {
                        match kind {
                            "active" => {
                                self.active.insert(id.into(), version.into());
                            }
                            "previous" => {
                                self.previous.insert(id.into(), version.into());
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    fn save_state(&self) -> Result<(), String> {
        let mut text = String::new();
        for (id, version) in &self.active {
            text.push_str(&format!("active:{id}={version}\n"));
        }
        for (id, version) in &self.previous {
            text.push_str(&format!("previous:{id}={version}\n"));
        }
        std::fs::create_dir_all(&self.root)
            .map_err(|e| format!("create {}: {e}", self.root.display()))?;
        std::fs::write(self.state_file(), text)
            .map_err(|e| format!("write state: {e}"))
    }

    /// Scan the models root against the catalogue. With `verify`,
    /// every present file is stream-hashed; any mismatch quarantines
    /// the package. Without verify, presence+size only (fast, weaker).
    pub fn scan(&mut self, verify: bool) -> &Vec<PackageState> {
        self.states.clear();
        self.registry = ModelRegistry::new();
        for package in self.catalogue.clone() {
            let mut present_bytes = 0u64;
            let mut missing = Vec::new();
            let mut mismatched = Vec::new();
            for model_file in &package.files {
                let path = self.root.join(&model_file.relative_path);
                match std::fs::metadata(&path) {
                    Ok(meta) => {
                        present_bytes += meta.len();
                        if meta.len() != model_file.size_bytes {
                            mismatched.push(format!(
                                "{} size {} != catalogue {}",
                                model_file.relative_path,
                                meta.len(),
                                model_file.size_bytes
                            ));
                        } else if verify {
                            match hash_file(&path) {
                                Ok(digest) if digest == model_file.sha256_hex => {}
                                Ok(_) => mismatched.push(format!(
                                    "{} sha256 mismatch",
                                    model_file.relative_path
                                )),
                                Err(e) => mismatched.push(e),
                            }
                        }
                    }
                    Err(_) => missing.push(model_file.relative_path.clone()),
                }
            }
            let (status, detail) = if !mismatched.is_empty() {
                (
                    ModelStatus::Quarantined,
                    format!("QUARANTINED: {}", mismatched.join("; ")),
                )
            } else if missing.is_empty() {
                (
                    ModelStatus::Installed,
                    if verify {
                        "all files present, sha256 verified".into()
                    } else {
                        "all files present (size only, not hash-verified)".into()
                    },
                )
            } else {
                (
                    ModelStatus::Available,
                    format!("missing: {}", missing.join(", ")),
                )
            };
            let verified = verify && status == ModelStatus::Installed;
            let _ = self.registry.register(package.descriptor(status));
            self.states.push(PackageState {
                package,
                status,
                present_bytes,
                verified,
                detail,
            });
        }
        &self.states
    }

    pub fn storage_report(&self) -> StorageReport {
        StorageReport {
            total_catalogue_bytes: self.catalogue.iter().map(|p| p.total_bytes()).sum(),
            present_bytes: self.states.iter().map(|s| s.present_bytes).sum(),
            installed_packages: self
                .states
                .iter()
                .filter(|s| s.status == ModelStatus::Installed)
                .count(),
            quarantined_packages: self
                .states
                .iter()
                .filter(|s| s.status == ModelStatus::Quarantined)
                .count(),
            missing_packages: self
                .states
                .iter()
                .filter(|s| s.status == ModelStatus::Available)
                .count(),
        }
    }

    pub fn license_warnings(&self) -> Vec<String> {
        self.catalogue
            .iter()
            .filter(|p| p.license_class.needs_acknowledgement())
            .map(|p| {
                format!(
                    "{}: {} ({}) — {}",
                    p.id,
                    p.license,
                    p.license_class.name(),
                    p.notes
                )
            })
            .collect()
    }

    /// Placement per installed package on a hardware profile.
    pub fn fit_report(&self, hardware: &HardwareProfile) -> Vec<(String, Placement)> {
        self.states
            .iter()
            .map(|state| {
                (
                    state.package.id.clone(),
                    place(&state.package.descriptor(state.status), hardware),
                )
            })
            .collect()
    }

    /// Recommend the best installed package for a task that fits the
    /// hardware (and language, when specified). Highest quality tier
    /// that fits; quarantined/missing never recommended.
    pub fn recommend(
        &self,
        model_type: ModelType,
        language: Option<&str>,
        hardware: &HardwareProfile,
    ) -> Option<&PackageState> {
        self.states
            .iter()
            .filter(|s| s.status == ModelStatus::Installed)
            .filter(|s| s.package.model_type == model_type)
            .filter(|s| match language {
                Some(lang) => {
                    s.package.languages.is_empty()
                        || s.package.languages.iter().any(|l| l == lang)
                }
                None => true,
            })
            .filter(|s| {
                !matches!(
                    place(&s.package.descriptor(s.status), hardware),
                    Placement::DoesNotFit { .. }
                )
            })
            // Highest quality tier; ties prefer permissive licenses
            // (CC0 Nepali voice over CC-BY-SA at equal tier).
            .max_by_key(|s| {
                (
                    s.package.quality_tier,
                    match s.package.license_class {
                        LicenseClass::Permissive => 3,
                        LicenseClass::ShareAlike => 2,
                        LicenseClass::Restricted => 1,
                        LicenseClass::Unknown => 0,
                    },
                )
            })
    }

    /// Install a package from a local source directory (files laid
    /// out by relative_path). Gates, in order: user approval,
    /// ModelInstall grant for the model-manager service, license
    /// acknowledgement for non-permissive licenses, then copy +
    /// hash verification. A verification failure quarantines the
    /// installed copy and reports it — it is never marked installed.
    pub fn install_from_local(
        &mut self,
        bus: &MessageBus,
        package: &ModelPackage,
        source_root: &Path,
        user_approved: bool,
        license_acknowledged: bool,
    ) -> Result<String, String> {
        if !user_approved {
            return Err(format!(
                "install of {} requires explicit user approval",
                package.id
            ));
        }
        if !bus
            .permissions
            .check(ServiceId::ModelManager.code(), Permission::ModelInstall)
        {
            return Err(
                "model-install permission not granted to noema-model-manager".into(),
            );
        }
        if package.license_class.needs_acknowledgement() && !license_acknowledged {
            return Err(format!(
                "{} is {} licensed ({}); explicit license acknowledgement required",
                package.id,
                package.license_class.name(),
                package.license
            ));
        }
        // Verify source bytes before copying anything.
        for model_file in &package.files {
            let source = source_root.join(&model_file.relative_path);
            let digest = hash_file(&source)?;
            if digest != model_file.sha256_hex {
                self.log.push(format!(
                    "install {}@{} rejected: source {} sha256 mismatch",
                    package.id, package.version, model_file.relative_path
                ));
                return Err(format!(
                    "source {} failed sha256 verification; nothing installed",
                    model_file.relative_path
                ));
            }
        }
        for model_file in &package.files {
            let source = source_root.join(&model_file.relative_path);
            let destination = self.root.join(&model_file.relative_path);
            if let Some(parent) = destination.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create {}: {e}", parent.display()))?;
            }
            // Copy via temp + rename so a crash never leaves a
            // half-written weights file at the final path.
            let temp = destination.with_extension("partial");
            std::fs::copy(&source, &temp)
                .map_err(|e| format!("copy {}: {e}", model_file.relative_path))?;
            let digest = hash_file(&temp)?;
            if digest != model_file.sha256_hex {
                let _ = std::fs::remove_file(&temp);
                return Err(format!(
                    "installed copy of {} failed verification; removed",
                    model_file.relative_path
                ));
            }
            std::fs::rename(&temp, &destination)
                .map_err(|e| format!("rename {}: {e}", model_file.relative_path))?;
        }
        if !self
            .catalogue
            .iter()
            .any(|p| p.id == package.id && p.version == package.version)
        {
            self.catalogue.push(package.clone());
        }
        self.log.push(format!(
            "installed {}@{} ({} bytes, sha256 verified)",
            package.id,
            package.version,
            package.total_bytes()
        ));
        self.scan(true);
        Ok(format!(
            "installed {}@{} verified",
            package.id, package.version
        ))
    }

    /// Set the active version of a model (update or rollback).
    /// Target must be installed and not quarantined.
    pub fn set_active(&mut self, id: &str, version: &str) -> Result<String, String> {
        let state = self
            .states
            .iter()
            .find(|s| s.package.id == id && s.package.version == version)
            .ok_or_else(|| format!("{id}@{version} not in catalogue scan"))?;
        if state.status != ModelStatus::Installed {
            return Err(format!(
                "{id}@{version} is {:?}, cannot activate",
                state.status
            ));
        }
        if let Some(current) = self.active.get(id).cloned() {
            if current != version {
                self.previous.insert(id.into(), current);
            }
        }
        self.active.insert(id.into(), version.into());
        self.save_state()?;
        self.log.push(format!("active {id} = {version}"));
        Ok(format!("{id} active version: {version}"))
    }

    pub fn rollback(&mut self, id: &str) -> Result<String, String> {
        let previous = self
            .previous
            .get(id)
            .cloned()
            .ok_or_else(|| format!("no previous version recorded for {id}"))?;
        self.set_active(id, &previous)
    }

    /// Remove a package's files. Requires approval; refuses to remove
    /// the active version (switch or rollback first).
    pub fn uninstall(
        &mut self,
        id: &str,
        version: &str,
        user_approved: bool,
    ) -> Result<String, String> {
        if !user_approved {
            return Err(format!("uninstall of {id}@{version} requires approval"));
        }
        if self.active.get(id).map(|v| v.as_str()) == Some(version) {
            return Err(format!(
                "{id}@{version} is the active version; switch or rollback first"
            ));
        }
        let package = self
            .catalogue
            .iter()
            .find(|p| p.id == id && p.version == version)
            .cloned()
            .ok_or_else(|| format!("{id}@{version} not in catalogue"))?;
        for model_file in &package.files {
            let path = self.root.join(&model_file.relative_path);
            if path.exists() {
                std::fs::remove_file(&path)
                    .map_err(|e| format!("remove {}: {e}", path.display()))?;
            }
        }
        self.log.push(format!("uninstalled {id}@{version}"));
        self.scan(false);
        Ok(format!("uninstalled {id}@{version}"))
    }
}

/// Measure this machine honestly: RAM from /proc/meminfo, cores from
/// the OS, GPU only if a DRM device node exists (kind unknown ->
/// Integrated), NPU never assumed.
pub fn detect_hardware() -> HardwareProfile {
    let ram_mib = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("MemTotal:"))
                .and_then(|line| {
                    line.split_whitespace()
                        .nth(1)
                        .and_then(|kb| kb.parse::<u64>().ok())
                })
        })
        .map(|kb| (kb / 1024) as u32)
        .unwrap_or(0);
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);
    let gpu = if Path::new("/dev/dri/renderD128").exists() {
        Some(GpuKind::Integrated)
    } else {
        None
    };
    HardwareProfile {
        ram_mib,
        cpu_cores,
        gpu,
        vram_mib: 0,
        npu_present: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let root = crate::test_tmp_dir(&format!("model-manager-{name}"));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn fake_package(root: &Path, license_class: LicenseClass) -> ModelPackage {
        let weights = b"fake weights for testing";
        std::fs::create_dir_all(root.join("fake")).unwrap();
        std::fs::write(root.join("fake/model.onnx"), weights).unwrap();
        ModelPackage {
            id: "fake-model".into(),
            version: "1.0".into(),
            display_name: "Fake".into(),
            service: ServiceId::Vision,
            model_type: ModelType::VisionEncoder,
            inputs: vec![Modality::Image],
            outputs: vec![Modality::Text],
            files: vec![ModelFile {
                relative_path: "fake/model.onnx".into(),
                sha256_hex: to_hex(&crate::sha256::sha256(weights)),
                size_bytes: weights.len() as u64,
            }],
            license: "MIT".into(),
            license_class,
            min_ram_mib: 128,
            languages: vec![],
            quality_tier: 1,
            notes: String::new(),
        }
    }

    #[test]
    fn catalogue_is_complete_and_licensed() {
        let catalogue = builtin_catalogue();
        assert_eq!(catalogue.len(), 15);
        for package in &catalogue {
            assert!(!package.license.is_empty(), "{}", package.id);
            assert!(!package.files.is_empty(), "{}", package.id);
            for model_file in &package.files {
                assert_eq!(model_file.sha256_hex.len(), 64, "{}", package.id);
                assert!(model_file.size_bytes > 0);
            }
        }
        let manager = ModelManager::new(Path::new("/nonexistent"));
        let warnings = manager.license_warnings();
        assert_eq!(warnings.len(), 2, "{warnings:?}"); // lessac + google
    }

    #[test]
    fn install_gates_and_verification() {
        let source = temp_root("src");
        let dest = temp_root("dest");
        let package = fake_package(&source, LicenseClass::Permissive);
        let mut manager = ModelManager::with_catalogue(&dest, vec![package.clone()]);
        let mut bus = MessageBus::new([0x4E; 32]);
        // No approval.
        assert!(manager
            .install_from_local(&bus, &package, &source, false, false)
            .is_err());
        // Approval but no grant.
        assert!(manager
            .install_from_local(&bus, &package, &source, true, false)
            .is_err());
        bus.grant(
            ServiceId::ModelManager.code(),
            Permission::ModelInstall,
            true,
            None,
            100_000,
        )
        .unwrap();
        let message = manager
            .install_from_local(&bus, &package, &source, true, false)
            .unwrap();
        assert!(message.contains("verified"));
        assert_eq!(manager.states[0].status, ModelStatus::Installed);
        assert!(manager.states[0].verified);
        // Tamper with installed file -> scan quarantines it.
        std::fs::write(dest.join("fake/model.onnx"), b"tampered weights here!").unwrap();
        manager.scan(true);
        assert_eq!(manager.states[0].status, ModelStatus::Quarantined);
        assert!(manager.states[0].detail.contains("QUARANTINED"));
        // Quarantined cannot activate.
        assert!(manager.set_active("fake-model", "1.0").is_err());
        let _ = std::fs::remove_dir_all(&source);
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn license_gate_and_rollback() {
        let source = temp_root("lic-src");
        let dest = temp_root("lic-dest");
        let mut package = fake_package(&source, LicenseClass::Restricted);
        package.license = "Proprietary-ish".into();
        let mut manager = ModelManager::with_catalogue(&dest, vec![package.clone()]);
        let mut bus = MessageBus::new([0x4E; 32]);
        bus.grant(
            ServiceId::ModelManager.code(),
            Permission::ModelInstall,
            true,
            None,
            100_000,
        )
        .unwrap();
        // Restricted license without acknowledgement refused.
        assert!(manager
            .install_from_local(&bus, &package, &source, true, false)
            .is_err());
        manager
            .install_from_local(&bus, &package, &source, true, true)
            .unwrap();
        manager.set_active("fake-model", "1.0").unwrap();
        // v2 arrives.
        let mut v2 = package.clone();
        v2.version = "2.0".into();
        v2.files[0].relative_path = "fake/model-v2.onnx".into();
        std::fs::write(source.join("fake/model-v2.onnx"), b"fake weights for testing").unwrap();
        manager
            .install_from_local(&bus, &v2, &source, true, true)
            .unwrap();
        manager.set_active("fake-model", "2.0").unwrap();
        assert_eq!(manager.active["fake-model"], "2.0");
        // Active version cannot be uninstalled; rollback then works.
        assert!(manager.uninstall("fake-model", "2.0", true).is_err());
        manager.rollback("fake-model").unwrap();
        assert_eq!(manager.active["fake-model"], "1.0");
        manager.uninstall("fake-model", "2.0", true).unwrap();
        // State persists.
        let mut reloaded = ModelManager::with_catalogue(&dest, manager.catalogue.clone());
        reloaded.load_state();
        assert_eq!(reloaded.active["fake-model"], "1.0");
        let _ = std::fs::remove_dir_all(&source);
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[test]
    fn recommend_respects_fit_and_language() {
        let root = temp_root("rec");
        let mut manager = ModelManager::new(&root);
        // Simulate scan results without real files.
        manager.states = manager
            .catalogue
            .iter()
            .map(|package| PackageState {
                package: package.clone(),
                status: ModelStatus::Installed,
                present_bytes: package.total_bytes(),
                verified: true,
                detail: String::new(),
            })
            .collect();
        let big = HardwareProfile {
            ram_mib: 16384,
            cpu_cores: 8,
            gpu: None,
            vram_mib: 0,
            npu_present: false,
        };
        let small = HardwareProfile { ram_mib: 768, ..big };
        // Big machine: whisper-small; small machine: whisper-tiny.
        assert_eq!(
            manager
                .recommend(ModelType::SpeechRecognition, Some("en"), &big)
                .unwrap()
                .package
                .id,
            "whisper-small"
        );
        assert_eq!(
            manager
                .recommend(ModelType::SpeechRecognition, Some("en"), &small)
                .unwrap()
                .package
                .id,
            "whisper-tiny"
        );
        // Nepali TTS recommends the CC0 voice tier tie -> either ne voice,
        // but never an English one.
        let ne_tts = manager
            .recommend(ModelType::TextToSpeech, Some("ne"), &big)
            .unwrap();
        assert!(ne_tts.package.languages.contains(&"ne".to_string()));
        let report = manager.storage_report();
        assert_eq!(report.installed_packages, 15);
        assert!(report.total_catalogue_bytes > 1_500_000_000);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hash_file_matches_one_shot() {
        let root = temp_root("hash");
        let data: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(root.join("blob.bin"), &data).unwrap();
        assert_eq!(
            hash_file(&root.join("blob.bin")).unwrap(),
            to_hex(&crate::sha256::sha256(&data))
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
