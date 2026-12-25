//! Phase 19I integration tests without downloaded models.
//! Real LLM phrasing quality is verified by multimodal_demo and
//! recorded in docs/DEVELOPMENT_LOG.md.

use noema_ai_services::bus::MessageBus;
use noema_ai_services::multimodal::{
    grounded_answer, plan_from_intent, route_intent, validate_plan, IntentKind, Modality,
    MultimodalContext, Observation, StepStatus,
};
use noema_ai_services::permission::Permission;
use noema_ai_services::registry::ServiceId;
use noema_ai_services::speech::{Language, TranscriptSegment};

#[test]
fn fusion_timeline_end_to_end() {
    let mut context = MultimodalContext::new();
    context.add_transcript(&[TranscriptSegment {
        start_ms: 2000,
        end_ms: 5000,
        text: "The alarm is ringing now.".into(),
        language: Language::English,
        confidence: 0.9,
        speaker: Some(0),
    }]);
    context.add(Observation {
        modality: Modality::Audio,
        start_ms: 2500,
        end_ms: 4500,
        summary: "sound: tonal-alarm/beep".into(),
        confidence: 0.8,
        embedding: Vec::new(),
    });
    context.add(Observation {
        modality: Modality::Screen,
        start_ms: 3000,
        end_ms: 4000,
        summary: "screen alert: Sign-in failed".into(),
        confidence: 0.85,
        embedding: Vec::new(),
    });
    assert_eq!(context.modalities_present().len(), 3);
    let answer = grounded_answer(
        &context,
        "What was happening when it said \"alarm is ringing\"?",
        None,
    );
    assert!(answer.contains("tonal-alarm"), "{answer}");
    assert!(answer.contains("Sign-in failed"), "{answer}");
    let notes = context.consistency_checks();
    assert!(
        notes.iter().any(|n| n.contains("same system event")),
        "{notes:?}"
    );
}

#[test]
fn router_never_grants_sensitive_actions_free() {
    let bus = MessageBus::new([0x4E; 32]);
    for request in [
        "Click OK",
        "Turn on the camera",
        "Record my voice",
        "Screenshot my screen",
        "Clone her voice",
        "Download model x",
    ] {
        let intent = route_intent(request);
        assert!(
            intent.requires_approval,
            "{request} must require approval: {intent:?}"
        );
        assert!(
            intent
                .required_permissions
                .iter()
                .any(|p| p.is_sensitive() || *p == Permission::ModelInstall),
            "{request} must need a sensitive permission"
        );
        let statuses = validate_plan(&bus, &plan_from_intent(&intent), false);
        assert_ne!(statuses[0], StepStatus::Ready, "{request} ready without grants!");
    }
    // Benign chat needs nothing.
    let intent = route_intent("Hello Noema, how are you?");
    assert_eq!(intent.kind, IntentKind::Chat);
    let statuses = validate_plan(&bus, &plan_from_intent(&intent), false);
    assert_eq!(statuses[0], StepStatus::Ready);
    let _ = ServiceId::Multimodal;
}
