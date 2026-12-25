//! Service catalogue and model registry — the Phase 19A contracts for
//! *what exists* and *what may run where*.
//!
//! The catalogue lists all 15 services from the Phase 19 specification
//! with their modalities, required permissions, offline capability, and
//! the sub-phase that implements each one. Listing a service here does
//! NOT mean it is implemented: `phase` says when it lands, and only the
//! contracts + reference bus exist in 19A. Honest inventory, no theatre.
//!
//! The model registry validates descriptors (license and checksum are
//! mandatory — no anonymous weights) and makes placement decisions from
//! a measured hardware profile. It never assumes a GPU/NPU exists.

use crate::permission::Permission;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modality {
    Text,
    Speech,
    Audio,
    Image,
    Video,
    CameraFrame,
    ScreenFrame,
    Document,
    Embedding,
    Control,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum ServiceId {
    AiCore = 1,
    Speech = 2,
    Listening = 3,
    Voice = 4,
    Audio = 5,
    Vision = 6,
    Camera = 7,
    Screen = 8,
    Image = 9,
    Video = 10,
    Multimodal = 11,
    ModelManager = 12,
    Inference = 13,
    AiMemory = 14,
    AiSecurity = 15,
}

impl ServiceId {
    pub fn code(self) -> u16 {
        self as u16
    }

    pub fn from_code(code: u16) -> Option<Self> {
        Some(match code {
            1 => Self::AiCore,
            2 => Self::Speech,
            3 => Self::Listening,
            4 => Self::Voice,
            5 => Self::Audio,
            6 => Self::Vision,
            7 => Self::Camera,
            8 => Self::Screen,
            9 => Self::Image,
            10 => Self::Video,
            11 => Self::Multimodal,
            12 => Self::ModelManager,
            13 => Self::Inference,
            14 => Self::AiMemory,
            15 => Self::AiSecurity,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::AiCore => "noema-ai-core",
            Self::Speech => "noema-speech-engine",
            Self::Listening => "noema-listening-engine",
            Self::Voice => "noema-voice-engine",
            Self::Audio => "noema-audio-engine",
            Self::Vision => "noema-vision-engine",
            Self::Camera => "noema-camera-engine",
            Self::Screen => "noema-screen-engine",
            Self::Image => "noema-image-engine",
            Self::Video => "noema-video-engine",
            Self::Multimodal => "noema-multimodal-engine",
            Self::ModelManager => "noema-model-manager",
            Self::Inference => "noema-inference-engine",
            Self::AiMemory => "noema-ai-memory",
            Self::AiSecurity => "noema-ai-security",
        }
    }

    pub const ALL: [ServiceId; 15] = [
        Self::AiCore,
        Self::Speech,
        Self::Listening,
        Self::Voice,
        Self::Audio,
        Self::Vision,
        Self::Camera,
        Self::Screen,
        Self::Image,
        Self::Video,
        Self::Multimodal,
        Self::ModelManager,
        Self::Inference,
        Self::AiMemory,
        Self::AiSecurity,
    ];
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceDescriptor {
    pub id: ServiceId,
    pub inputs: &'static [Modality],
    pub outputs: &'static [Modality],
    /// Permissions the service must hold (via user grant) to do its job.
    /// The bus denies sensor work without them; see src/bus.rs.
    pub required_permissions: &'static [Permission],
    pub offline_capable: bool,
    /// Sub-phase that implements this service. 19A = contracts only.
    pub implemented_in_phase: &'static str,
}

use Modality::*;
use Permission as P;

pub fn catalogue() -> Vec<ServiceDescriptor> {
    vec![
        ServiceDescriptor { id: ServiceId::AiCore, inputs: &[Text, Control], outputs: &[Text, Control], required_permissions: &[], offline_capable: true, implemented_in_phase: "19A contracts; 19I reasoning" },
        ServiceDescriptor { id: ServiceId::Speech, inputs: &[Audio], outputs: &[Text], required_permissions: &[P::Microphone], offline_capable: true, implemented_in_phase: "19B" },
        ServiceDescriptor { id: ServiceId::Listening, inputs: &[Audio], outputs: &[Control, Text], required_permissions: &[P::Microphone], offline_capable: true, implemented_in_phase: "19B" },
        ServiceDescriptor { id: ServiceId::Voice, inputs: &[Text], outputs: &[Speech], required_permissions: &[P::AudioPlayback], offline_capable: true, implemented_in_phase: "19C" },
        ServiceDescriptor { id: ServiceId::Audio, inputs: &[Audio], outputs: &[Text, Embedding], required_permissions: &[P::FileRead], offline_capable: true, implemented_in_phase: "19D" },
        ServiceDescriptor { id: ServiceId::Vision, inputs: &[Image, CameraFrame], outputs: &[Text, Embedding], required_permissions: &[], offline_capable: true, implemented_in_phase: "19E" },
        ServiceDescriptor { id: ServiceId::Camera, inputs: &[Control], outputs: &[CameraFrame], required_permissions: &[P::Camera], offline_capable: true, implemented_in_phase: "19E" },
        ServiceDescriptor { id: ServiceId::Screen, inputs: &[Control], outputs: &[ScreenFrame, Text], required_permissions: &[P::ScreenWindow], offline_capable: true, implemented_in_phase: "19F" },
        ServiceDescriptor { id: ServiceId::Image, inputs: &[Image, Text], outputs: &[Image, Text, Embedding], required_permissions: &[P::FileRead], offline_capable: true, implemented_in_phase: "19G" },
        ServiceDescriptor { id: ServiceId::Video, inputs: &[Video], outputs: &[Text, Embedding], required_permissions: &[P::FileRead], offline_capable: true, implemented_in_phase: "19H" },
        ServiceDescriptor { id: ServiceId::Multimodal, inputs: &[Text, Speech, Audio, Image, Video, CameraFrame, ScreenFrame, Document], outputs: &[Text, Speech], required_permissions: &[], offline_capable: true, implemented_in_phase: "19I" },
        ServiceDescriptor { id: ServiceId::ModelManager, inputs: &[Control], outputs: &[Control], required_permissions: &[P::ModelInstall], offline_capable: true, implemented_in_phase: "19J" },
        ServiceDescriptor { id: ServiceId::Inference, inputs: &[Text, Audio, Image, Video], outputs: &[Text, Speech, Image, Embedding], required_permissions: &[], offline_capable: true, implemented_in_phase: "19J/19L" },
        ServiceDescriptor { id: ServiceId::AiMemory, inputs: &[Text, Embedding], outputs: &[Text, Embedding], required_permissions: &[P::FileRead, P::FileWrite], offline_capable: true, implemented_in_phase: "19I" },
        ServiceDescriptor { id: ServiceId::AiSecurity, inputs: &[Control], outputs: &[Control], required_permissions: &[], offline_capable: true, implemented_in_phase: "19A contracts; 19N hardening" },
    ]
}

pub fn descriptor(id: ServiceId) -> ServiceDescriptor {
    catalogue()
        .into_iter()
        .find(|d| d.id == id)
        .expect("every ServiceId is in the catalogue")
}

// ---------------------------------------------------------------- models

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Language,
    SpeechRecognition,
    TextToSpeech,
    VisionEncoder,
    ImageGeneration,
    Embedding,
    AudioClassification,
    VideoUnderstanding,
    MultimodalFusion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStatus {
    /// Known to the registry, not downloaded.
    Available,
    Installed,
    Loaded,
    /// Checksum mismatch or failed verification: must never run.
    Quarantined,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: String,
    pub version: String,
    pub model_type: ModelType,
    pub inputs: Vec<Modality>,
    pub outputs: Vec<Modality>,
    pub min_ram_mib: u32,
    pub min_vram_mib: u32,
    /// Mandatory. A model without a stated license does not enter the
    /// registry — "free to download" is not a license.
    pub license: String,
    /// Lowercase hex SHA-256 of the weights file. Mandatory.
    pub sha256_hex: String,
    pub status: ModelStatus,
    pub offline: bool,
    /// Languages the model actually supports (e.g. ["en", "ne"]).
    /// Empty means language-agnostic (vision, embeddings).
    pub languages: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryError {
    EmptyField(&'static str),
    BadChecksum,
    Duplicate(String, String),
    NotFound(String, String),
    Quarantined(String),
}

impl core::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyField(name) => write!(f, "model descriptor field '{name}' is empty"),
            Self::BadChecksum => write!(f, "sha256_hex must be 64 lowercase hex characters"),
            Self::Duplicate(id, v) => write!(f, "model {id}@{v} already registered"),
            Self::NotFound(id, v) => write!(f, "model {id}@{v} not found"),
            Self::Quarantined(id) => write!(f, "model {id} is quarantined and must not run"),
        }
    }
}
impl std::error::Error for RegistryError {}

#[derive(Debug, Default)]
pub struct ModelRegistry {
    models: Vec<ModelDescriptor>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, model: ModelDescriptor) -> Result<(), RegistryError> {
        if model.id.is_empty() {
            return Err(RegistryError::EmptyField("id"));
        }
        if model.version.is_empty() {
            return Err(RegistryError::EmptyField("version"));
        }
        if model.license.is_empty() {
            return Err(RegistryError::EmptyField("license"));
        }
        let hex_ok = model.sha256_hex.len() == 64
            && model
                .sha256_hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        if !hex_ok {
            return Err(RegistryError::BadChecksum);
        }
        if self
            .models
            .iter()
            .any(|m| m.id == model.id && m.version == model.version)
        {
            return Err(RegistryError::Duplicate(model.id, model.version));
        }
        self.models.push(model);
        Ok(())
    }

    pub fn get(&self, id: &str, version: &str) -> Option<&ModelDescriptor> {
        self.models
            .iter()
            .find(|m| m.id == id && m.version == version)
    }

    pub fn set_status(
        &mut self,
        id: &str,
        version: &str,
        status: ModelStatus,
    ) -> Result<(), RegistryError> {
        let m = self
            .models
            .iter_mut()
            .find(|m| m.id == id && m.version == version)
            .ok_or_else(|| RegistryError::NotFound(id.into(), version.into()))?;
        // A quarantined model cannot be silently un-quarantined by a
        // status flip; it must be re-registered after re-verification.
        if m.status == ModelStatus::Quarantined && status != ModelStatus::Quarantined {
            return Err(RegistryError::Quarantined(id.into()));
        }
        m.status = status;
        Ok(())
    }

    pub fn by_input_modality(&self, modality: Modality) -> Vec<&ModelDescriptor> {
        self.models
            .iter()
            .filter(|m| m.inputs.contains(&modality) && m.status != ModelStatus::Quarantined)
            .collect()
    }

    pub fn all(&self) -> &[ModelDescriptor] {
        &self.models
    }
}

// ------------------------------------------------------------- placement

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuKind {
    Nvidia,
    Amd,
    Integrated,
}

/// Measured hardware, never assumed. `None` means "not detected",
/// and placement treats it as absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareProfile {
    pub ram_mib: u32,
    pub cpu_cores: u32,
    pub gpu: Option<GpuKind>,
    pub vram_mib: u32,
    pub npu_present: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placement {
    Cpu,
    Gpu(GpuKind),
    Npu,
    DoesNotFit { reason: String },
}

/// Decide where a model runs. Conservative by design: RAM is a hard
/// gate, GPU requires detected hardware *and* enough VRAM, NPU is only
/// chosen for model types NPUs actually accelerate well, and CPU is
/// the always-available offline fallback.
pub fn place(model: &ModelDescriptor, hw: &HardwareProfile) -> Placement {
    if model.status == ModelStatus::Quarantined {
        return Placement::DoesNotFit {
            reason: format!("model {} is quarantined", model.id),
        };
    }
    if hw.ram_mib < model.min_ram_mib {
        return Placement::DoesNotFit {
            reason: format!(
                "needs {} MiB RAM, machine has {} MiB",
                model.min_ram_mib, hw.ram_mib
            ),
        };
    }
    if let Some(gpu) = hw.gpu {
        if model.min_vram_mib > 0 && hw.vram_mib >= model.min_vram_mib {
            return Placement::Gpu(gpu);
        }
    }
    let npu_suitable = matches!(
        model.model_type,
        ModelType::VisionEncoder
            | ModelType::AudioClassification
            | ModelType::SpeechRecognition
            | ModelType::Embedding
    );
    if hw.npu_present && npu_suitable {
        return Placement::Npu;
    }
    Placement::Cpu
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(ram: u32, vram: u32, ty: ModelType) -> ModelDescriptor {
        ModelDescriptor {
            id: "test-model".into(),
            version: "1.0".into(),
            model_type: ty,
            inputs: vec![Modality::Audio],
            outputs: vec![Modality::Text],
            min_ram_mib: ram,
            min_vram_mib: vram,
            license: "MIT".into(),
            sha256_hex: "a".repeat(64),
            status: ModelStatus::Installed,
            offline: true,
            languages: vec!["en".into(), "ne".into()],
        }
    }

    #[test]
    fn catalogue_is_complete_and_unique() {
        let cat = catalogue();
        assert_eq!(cat.len(), 15);
        for id in ServiceId::ALL {
            assert_eq!(ServiceId::from_code(id.code()), Some(id));
            assert!(id.name().starts_with("noema-"));
            let d = descriptor(id);
            assert_eq!(d.id, id);
            assert!(d.offline_capable, "{} must work offline", id.name());
        }
        // Sensor services must declare their sensitive permission.
        assert!(descriptor(ServiceId::Camera)
            .required_permissions
            .contains(&Permission::Camera));
        assert!(descriptor(ServiceId::Speech)
            .required_permissions
            .contains(&Permission::Microphone));
        assert!(descriptor(ServiceId::Screen)
            .required_permissions
            .contains(&Permission::ScreenWindow));
    }

    #[test]
    fn registry_rejects_anonymous_or_unchecksummed_models() {
        let mut r = ModelRegistry::new();
        let mut m = model(512, 0, ModelType::SpeechRecognition);
        m.license = String::new();
        assert_eq!(r.register(m.clone()), Err(RegistryError::EmptyField("license")));
        m.license = "MIT".into();
        m.sha256_hex = "not-a-checksum".into();
        assert_eq!(r.register(m.clone()), Err(RegistryError::BadChecksum));
        m.sha256_hex = "b".repeat(64);
        r.register(m.clone()).unwrap();
        assert_eq!(
            r.register(m),
            Err(RegistryError::Duplicate("test-model".into(), "1.0".into()))
        );
    }

    #[test]
    fn placement_never_assumes_hardware() {
        let cpu_only = HardwareProfile {
            ram_mib: 8192,
            cpu_cores: 4,
            gpu: None,
            vram_mib: 0,
            npu_present: false,
        };
        // Wants VRAM, none detected -> CPU, not a pretend GPU.
        assert_eq!(
            place(&model(1024, 4096, ModelType::Language), &cpu_only),
            Placement::Cpu
        );
        // RAM gate is hard.
        assert!(matches!(
            place(&model(16384, 0, ModelType::Language), &cpu_only),
            Placement::DoesNotFit { .. }
        ));
        let with_gpu = HardwareProfile {
            gpu: Some(GpuKind::Nvidia),
            vram_mib: 8192,
            npu_present: true,
            ..cpu_only
        };
        assert_eq!(
            place(&model(1024, 4096, ModelType::Language), &with_gpu),
            Placement::Gpu(GpuKind::Nvidia)
        );
        // Small vision model, no VRAM requirement, NPU present -> NPU.
        assert_eq!(
            place(&model(256, 0, ModelType::VisionEncoder), &with_gpu),
            Placement::Npu
        );
        // Quarantined never runs anywhere.
        let mut q = model(256, 0, ModelType::VisionEncoder);
        q.status = ModelStatus::Quarantined;
        assert!(matches!(place(&q, &with_gpu), Placement::DoesNotFit { .. }));
    }
}
