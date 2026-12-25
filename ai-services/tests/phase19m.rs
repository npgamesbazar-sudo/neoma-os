//! Phase 19M integration: full desktop request flow.

use std::path::PathBuf;

use noema_ai_services::desktop::DesktopState;

#[test]
fn desktop_end_to_end_flow() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut state = DesktopState::new(&base.join(".models"));

    // Shell loads.
    let (status, _, html) = state.handle("GET", "/", "");
    assert_eq!(status, 200);
    for marker in ["Assistant", "Permission Center", "Model Manager", "Audit Log"] {
        assert!(html.contains(marker), "missing {marker}");
    }
    // State reflects the real catalogue on disk.
    let (_, _, body) = state.handle("GET", "/api/state", "");
    assert!(body.contains("noema-tiny-gpt"), "own-trained model listed");
    assert!(body.contains("\"total\":15"), "15 catalogue models: {body:.200}");

    // Chat intent is gated; grant opens it to approval stage.
    let (_, _, body) = state.handle("POST", "/api/intent", "Listen to me");
    assert!(body.contains("blocked"), "{body}");
    state.handle(
        "POST",
        "/api/grant",
        "service=3&permission=microphone&confirmed=1",
    );
    let (_, _, body) = state.handle(
        "POST",
        "/api/sensor",
        "service=listening&permission=microphone&action=start",
    );
    assert!(body.contains("\"ok\":true"), "{body}");
    let (_, _, body) = state.handle("GET", "/api/state", "");
    assert!(body.contains("\"indicators\":[\"microphone\"]"), "{body:.300}");
    // Audit recorded the whole flow and chain verifies.
    assert!(body.contains("sensor-session-started"));
    assert!(body.contains("\"audit_valid\":true"));
}
