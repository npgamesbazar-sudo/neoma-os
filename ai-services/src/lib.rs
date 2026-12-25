//! NOEMA OS — Phase 19A: multimodal architecture and IPC contracts.
//!
//! What this crate is:
//! * The contract layer for all 15 Phase 19 AI services: catalogue,
//!   modalities, required permissions, offline capability, and the
//!   sub-phase that implements each service (`registry`).
//! * A versioned, CRC-checked IPC envelope with shared-buffer media
//!   references and HMAC-signed capability tokens (`ipc`).
//! * A default-deny permission engine where sensitive access
//!   (microphone, camera, screen, voice cloning) requires explicit
//!   user confirmation, expires, and revokes instantly (`permission`).
//! * A model registry that refuses anonymous/unchecksummed weights
//!   and places models only on measured hardware (`registry`).
//! * An enforcing reference message bus with recording indicators
//!   and a tamper-evident audit hash chain (`bus`).
//!
//! What this crate is NOT (yet):
//! * Not running inside the NOEMA kernel. The kernel is at Phase 1
//!   (Limine boot skeleton); there is no scheduler, userspace, or
//!   kernel IPC to host services. This crate is host-testable today
//!   and ports onto kernel IPC when it exists — contracts unchanged.
//! * No models are integrated or trained in 19A. Speech is 19B,
//!   voice 19C, camera/vision 19E, and so on. The inventory in
//!   docs/MODEL_INVENTORY.md says exactly what is planned vs present.

pub mod audio;
pub mod audio_intel;
pub mod bus;
pub mod desktop;
pub mod dsp;
pub mod image_intel;
pub mod inference;
pub mod ipc;
pub mod model_manager;
pub mod multimodal;
pub mod permission;
pub mod registry;
pub mod screen;
pub mod security;
pub mod sha256;
pub mod speech;
pub mod vision;
pub mod training;
pub mod video;
pub mod voice;

pub use bus::{AuditLog, BusError, MessageBus};
pub use ipc::{CapabilityToken, Envelope, MessageKind, Payload, Priority};
pub use permission::{Permission, PermissionEngine};
pub use registry::{
    catalogue, descriptor, place, HardwareProfile, Modality, ModelDescriptor, ModelRegistry,
    ModelStatus, ModelType, Placement, ServiceDescriptor, ServiceId,
};

/// Workspace-local temp directory for tests and transient files.
/// /tmp is a small tmpfs shared with parallel workloads and fills
/// up (measured 19L: 512MiB at 100%, tests failing ENOSPC);
/// durable disk under target/ does not have that failure mode.
pub fn test_tmp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target/test-tmp")
        .join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}
