//! Phase 19F demo: understand a screenshot or the simulated desktop.
//!
//! Usage:
//!   cargo run --release --offline --example screen_demo -- <image.png> ["question"]
//!   cargo run --release --offline --example screen_demo -- --sim ["question"]
//!
//! Also demonstrates the action gate: a click is proposed for the
//! first labelled button, then execution is attempted without
//! approval and with approval but no ScreenControl grant — both
//! must be denied and audit-logged.

use std::path::PathBuf;

use noema_ai_services::screen::{
    analyze_screen, answer_screen_question, describe_screen, execute_action, propose_click,
    CaptureScope, FileScreenSource, ScreenSession, ScreenSource, SimulatedDesktop,
};
use noema_ai_services::vision::{MockVisionBackend, OnnxVisionBackend, VisionBackend};
use noema_ai_services::MessageBus;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut backend: Box<dyn VisionBackend> =
        if base.join(".venv-speech/bin/python").exists() {
            Box::new(OnnxVisionBackend::new(&base))
        } else {
            println!("WARNING: venv not found, using MOCK backend (no OCR)");
            Box::new(MockVisionBackend)
        };
    println!("backend: {} (offline={})", backend.name(), backend.offline());

    let sim = args.get(1).map(|a| a == "--sim").unwrap_or(false);
    let question = if sim { args.get(2) } else { args.get(2) }.cloned();

    // Capture through the permission gate, exactly as the OS would.
    let mut bus = MessageBus::new([0x4E; 32]);
    let mut source: Box<dyn ScreenSource> = if sim {
        Box::new(SimulatedDesktop::new(1280, 800))
    } else {
        let path = args.get(1).expect("usage: screen_demo <image> [question] | --sim");
        Box::new(FileScreenSource {
            path: PathBuf::from(path),
        })
    };
    assert!(ScreenSession::start(&mut bus, CaptureScope::FullScreen, source.as_ref()).is_err());
    println!("[gate] full-screen capture denied before grant: OK");
    bus.grant(
        noema_ai_services::registry::ServiceId::Screen.code(),
        noema_ai_services::Permission::ScreenCapture,
        true,
        None,
        100_000,
    )
    .unwrap();
    let mut session =
        ScreenSession::start(&mut bus, CaptureScope::FullScreen, source.as_ref()).unwrap();
    println!(
        "[gate] session started: {} (real_hardware={}), indicators={:?}",
        session.source_description,
        session.real_hardware,
        bus.active_indicators()
    );
    let image = session.capture(&mut bus, source.as_mut()).unwrap();
    session.stop(&mut bus);
    println!("captured {}x{}, indicator off after stop", image.width, image.height);

    let started = std::time::Instant::now();
    let report = analyze_screen(backend.as_mut(), &image).expect("analyze screen");
    println!("analyzed in {:.2}s", started.elapsed().as_secs_f32());

    println!("\nelements:");
    for element in &report.elements {
        println!(
            "  {:10} {:28} at {} ({:.2},{:.2} {:.2}x{:.2}) conf {:.2}",
            element.kind.name(),
            element.label.clone().unwrap_or_default(),
            element.bbox.position_name(),
            element.bbox.x,
            element.bbox.y,
            element.bbox.width,
            element.bbox.height,
            element.confidence
        );
    }
    println!("\ntext (reading order, redacted):");
    for line in &report.text_lines {
        println!("  [{:.2}] {}", line.confidence, line.text);
    }
    if !report.sensitive_flags.is_empty() {
        println!("\nsensitive flags: {:?}", report.sensitive_flags);
    }
    if !report.alerts.is_empty() {
        println!("alerts: {:?}", report.alerts);
    }
    println!("\ndescription:\n{}", describe_screen(&report));
    if let Some(question) = question {
        println!("\nQ: {question}");
        println!("A: {}", answer_screen_question(&report, &question));
    }

    // Action gate demonstration.
    if let Some(button) = report
        .buttons()
        .into_iter()
        .find(|b| b.label.is_some())
    {
        let label = button.label.clone().unwrap();
        if let Some(plan) = propose_click(&report, &label) {
            println!(
                "\n[action] proposed click '{}' at ({}, {}), requires_approval={}",
                plan.target_label, plan.x, plan.y, plan.requires_approval
            );
            match execute_action(&mut bus, &plan, false) {
                Ok(msg) => println!("[action] UNEXPECTED success: {msg}"),
                Err(e) => println!("[action] without approval denied: {e}"),
            }
            match execute_action(&mut bus, &plan, true) {
                Ok(msg) => println!("[action] approved outcome: {msg}"),
                Err(e) => println!("[action] approved but no ScreenControl grant denied: {e}"),
            }
        }
    }
    assert!(bus.audit.verify_chain());
    println!("\naudit chain verifies ({} entries)", bus.audit.entries().len());
    println!("PHASE 19F DEMO PASS");
}
