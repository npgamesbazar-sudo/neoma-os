//! Phase 19A integration tests: the spec's example flows, end to end,
//! through the public API only. Services here are simulated handlers —
//! these tests verify contracts and security semantics, not hardware
//! or model quality, and must never be reported as doing so.

use noema_ai_services::ipc::{Envelope, MessageKind, Payload, Priority};
use noema_ai_services::registry::{
    catalogue, place, GpuKind, HardwareProfile, Modality, ModelDescriptor, ModelRegistry,
    ModelStatus, ModelType, Placement, ServiceId,
};
use noema_ai_services::{MessageBus, Permission};

fn request(
    id: u64,
    source: ServiceId,
    dest: ServiceId,
    perm: Option<Permission>,
    text: &str,
) -> Envelope {
    Envelope {
        message_id: id,
        correlation_id: 0,
        source: source.code(),
        destination: dest.code(),
        kind: MessageKind::Request,
        priority: Priority::Normal,
        deadline_tick: 0,
        required_permission: perm,
        payload: Payload::Text(text.into()),
    }
}

#[test]
fn spec_example_camera_question_full_lifecycle() {
    let mut bus = MessageBus::new([1u8; 32]);
    bus.register(
        ServiceId::Camera.code(),
        Box::new(|env| {
            Ok(Some(Envelope {
                message_id: env.message_id + 100,
                correlation_id: env.message_id,
                source: env.destination,
                destination: env.source,
                kind: MessageKind::Response,
                priority: Priority::Realtime,
                deadline_tick: 0,
                required_permission: None,
                payload: Payload::SharedBuffer {
                    handle: 5,
                    len: 1024,
                    sha256: noema_ai_services::sha256::sha256(b"simulated"),
                    media_type: "image/rgb24;simulated=true".into(),
                },
            }))
        }),
    );
    let token = bus.issue_token(ServiceId::Multimodal.code(), &[Permission::Camera], 500);
    let ask = request(
        1,
        ServiceId::Multimodal,
        ServiceId::Camera,
        Some(Permission::Camera),
        "What is happening in front of my camera?",
    );

    // Denied before consent; denied grant without confirmation.
    assert!(bus.dispatch(&token, &ask).is_err());
    assert!(bus
        .grant(ServiceId::Multimodal.code(), Permission::Camera, false, None, 500)
        .is_err());

    // Confirmed: session + indicator + successful roundtrip over wire.
    bus.grant(ServiceId::Multimodal.code(), Permission::Camera, true, None, 500)
        .unwrap();
    bus.grant(ServiceId::Camera.code(), Permission::Camera, true, None, 500)
        .unwrap();
    bus.start_sensor_session(ServiceId::Camera.code(), Permission::Camera)
        .unwrap();
    assert_eq!(bus.active_indicators(), vec![Permission::Camera]);

    let wire = ask.encode().unwrap();
    let decoded = Envelope::decode(&wire).unwrap();
    let reply = bus.dispatch(&token, &decoded).unwrap().unwrap();
    assert!(matches!(reply.payload, Payload::SharedBuffer { .. }));

    // Revoke kills everything immediately.
    bus.revoke(ServiceId::Camera.code(), Permission::Camera);
    bus.revoke(ServiceId::Multimodal.code(), Permission::Camera);
    assert!(bus.active_indicators().is_empty());
    assert!(bus.dispatch(&token, &ask).is_err());
    assert!(bus.audit.verify_chain());
}

#[test]
fn screen_window_is_narrower_than_full_capture() {
    // A grant for one selected window must not satisfy a request that
    // needs full screen capture: permissions do not imply each other.
    let mut bus = MessageBus::new([2u8; 32]);
    bus.register(
        ServiceId::Screen.code(),
        Box::new(|_| Ok(Some(request(9, ServiceId::Screen, ServiceId::Multimodal, None, "ok")))),
    );
    let token = bus.issue_token(
        ServiceId::Multimodal.code(),
        &[Permission::ScreenWindow, Permission::ScreenCapture],
        500,
    );
    bus.grant(
        ServiceId::Multimodal.code(),
        Permission::ScreenWindow,
        true,
        None,
        500,
    )
    .unwrap();
    let window_ask = request(
        2,
        ServiceId::Multimodal,
        ServiceId::Screen,
        Some(Permission::ScreenWindow),
        "Explain this window",
    );
    assert!(bus.dispatch(&token, &window_ask).is_ok());
    let full_ask = request(
        3,
        ServiceId::Multimodal,
        ServiceId::Screen,
        Some(Permission::ScreenCapture),
        "Capture everything",
    );
    assert!(bus.dispatch(&token, &full_ask).is_err());
}

#[test]
fn catalogue_covers_spec_and_every_service_is_offline_capable() {
    let expected = [
        "noema-ai-core",
        "noema-speech-engine",
        "noema-listening-engine",
        "noema-voice-engine",
        "noema-audio-engine",
        "noema-vision-engine",
        "noema-camera-engine",
        "noema-screen-engine",
        "noema-image-engine",
        "noema-video-engine",
        "noema-multimodal-engine",
        "noema-model-manager",
        "noema-inference-engine",
        "noema-ai-memory",
        "noema-ai-security",
    ];
    let cat = catalogue();
    assert_eq!(cat.len(), expected.len());
    for name in expected {
        let d = cat.iter().find(|d| d.id.name() == name).unwrap();
        assert!(d.offline_capable, "{name} must be offline-capable");
        assert!(!d.inputs.is_empty() && !d.outputs.is_empty());
    }
}

#[test]
fn model_registry_and_placement_end_to_end() {
    let mut registry = ModelRegistry::new();
    // Candidate descriptor shape for 19B (NOT an integrated model:
    // checksum here is a placeholder pattern, status stays Available).
    let whisper_candidate = ModelDescriptor {
        id: "whisper-small-candidate".into(),
        version: "candidate".into(),
        model_type: ModelType::SpeechRecognition,
        inputs: vec![Modality::Audio],
        outputs: vec![Modality::Text],
        min_ram_mib: 1024,
        min_vram_mib: 0,
        license: "MIT (verify exact weights repo before install)".into(),
        sha256_hex: "0".repeat(64),
        status: ModelStatus::Available,
        offline: true,
        languages: vec!["en".into(), "ne".into()],
    };
    registry.register(whisper_candidate.clone()).unwrap();
    assert_eq!(registry.by_input_modality(Modality::Audio).len(), 1);

    let laptop = HardwareProfile {
        ram_mib: 16384,
        cpu_cores: 8,
        gpu: Some(GpuKind::Integrated),
        vram_mib: 0,
        npu_present: false,
    };
    // No VRAM requirement and no NPU: CPU placement, honestly.
    assert_eq!(place(&whisper_candidate, &laptop), Placement::Cpu);

    let tiny = HardwareProfile { ram_mib: 512, ..laptop };
    assert!(matches!(
        place(&whisper_candidate, &tiny),
        Placement::DoesNotFit { .. }
    ));
}
