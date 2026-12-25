//! Phase 19F integration tests without downloaded models.
//! Real-OCR results on the generated screenshots are verified by
//! the screen_demo example and recorded in docs/DEVELOPMENT_LOG.md.

use noema_ai_services::registry::ServiceId;
use noema_ai_services::screen::{
    analyze_screen, answer_screen_question, describe_screen, execute_action, propose_click,
    CaptureScope, ElementKind, ScreenSession, ScreenSource, SimulatedDesktop,
};
use noema_ai_services::vision::MockVisionBackend;
use noema_ai_services::{MessageBus, Permission};

#[test]
fn simulated_desktop_end_to_end() {
    let mut bus = MessageBus::new([0x4E; 32]);
    let mut desktop = SimulatedDesktop::new(1280, 800);
    // Window grant cannot start full-screen; full grant can.
    bus.grant(
        ServiceId::Screen.code(),
        Permission::ScreenWindow,
        true,
        None,
        100_000,
    )
    .unwrap();
    assert!(ScreenSession::start(&mut bus, CaptureScope::FullScreen, &desktop).is_err());
    bus.grant(
        ServiceId::Screen.code(),
        Permission::ScreenCapture,
        true,
        None,
        100_000,
    )
    .unwrap();
    let mut session =
        ScreenSession::start(&mut bus, CaptureScope::FullScreen, &desktop).unwrap();
    assert!(!session.real_hardware);
    let frame = session.capture(&mut bus, &mut desktop).unwrap();
    session.stop(&mut bus);

    let mut backend = MockVisionBackend;
    let report = analyze_screen(&mut backend, &frame).unwrap();
    assert!(report
        .elements
        .iter()
        .any(|e| e.kind == ElementKind::Window));
    assert!(report
        .elements
        .iter()
        .any(|e| e.kind == ElementKind::Taskbar));
    assert!(!report.clickable().is_empty());
    let description = describe_screen(&report);
    assert!(description.contains("taskbar"), "{description}");
    assert!(answer_screen_question(&report, "What's on my screen?").contains("window"));
    assert!(bus.audit.verify_chain());
}

#[test]
fn click_proposal_never_executes_silently() {
    let mut bus = MessageBus::new([0x4E; 32]);
    let mut desktop = SimulatedDesktop::new(1280, 800);
    let frame = desktop.capture().unwrap();
    let mut backend = MockVisionBackend;
    let mut report = analyze_screen(&mut backend, &frame).unwrap();
    // Label a detected button as a real OCR pass would.
    let button = report
        .elements
        .iter_mut()
        .find(|e| e.kind == ElementKind::Button)
        .expect("button detected");
    button.label = Some("Get Started".into());
    let plan = propose_click(&report, "Get Started").expect("plan proposed");
    assert!(plan.requires_approval);
    assert!(execute_action(&mut bus, &plan, false).is_err());
    assert!(execute_action(&mut bus, &plan, true).is_err(), "no grant yet");
    assert!(propose_click(&report, "Nonexistent Button").is_none());
    assert!(bus.audit.verify_chain());
}
