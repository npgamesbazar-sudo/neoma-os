//! Phase 19E demo: analyze an image, or run the simulated camera.
//!
//! Usage:
//!   cargo run --release --offline --example vision_demo -- <image> ["question"]
//!   cargo run --release --offline --example vision_demo -- --sim-camera
//!
//! Uses the real ONNX sidecar if venv + models are present; otherwise
//! the mock backend with a loud warning. Annotated copy is written
//! next to the input as <name>.annotated.ppm when detections exist.

use std::path::PathBuf;

use noema_ai_services::registry::ServiceId;
use noema_ai_services::vision::{
    analyze_scene, answer_visual_question, decode_image_file, describe_scene, detect_motion,
    CameraSession, Image, MockVisionBackend, ObjectTracker, OnnxVisionBackend, SimulatedCamera,
    VisionBackend, VisionTasks,
};
use noema_ai_services::{MessageBus, Permission};

fn backend(base: &PathBuf) -> Box<dyn VisionBackend> {
    if base.join(".venv-speech/bin/python").exists()
        && base.join(".models/vision/detr-resnet50-int8.onnx").exists()
    {
        Box::new(OnnxVisionBackend::new(base))
    } else {
        println!("WARNING: venv/models not found, using MOCK backend (simulated)");
        Box::new(MockVisionBackend)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut backend = backend(&base);
    println!("backend: {} (offline={})", backend.name(), backend.offline());

    if args.get(1).map(|a| a == "--sim-camera").unwrap_or(false) {
        // Permission-gated simulated camera: denied, granted, motion,
        // tracking, revocation stops capture.
        let mut bus = MessageBus::new([0x4E; 32]);
        let mut camera = SimulatedCamera::new(640, 480);
        assert!(CameraSession::start(&mut bus, &camera).is_err());
        println!("[gate] camera denied before grant: OK");
        bus.grant(ServiceId::Camera.code(), Permission::Camera, true, None, 100_000)
            .unwrap();
        let mut session = CameraSession::start(&mut bus, &camera).unwrap();
        println!(
            "[gate] session started: {} (real_hardware={}), indicators={:?}",
            session.source_description,
            session.real_hardware,
            bus.active_indicators()
        );
        let mut previous: Option<Image> = None;
        let mut tracker = ObjectTracker::new();
        for frame_no in 0..5 {
            let frame = session.capture(&mut bus, &mut camera).unwrap();
            if let Some(prev) = &previous {
                let motion = detect_motion(prev, &frame, 0.08);
                println!(
                    "frame {frame_no}: motion {:.2}% changed, bbox {:?}",
                    motion.changed_fraction * 100.0,
                    motion.motion_bbox
                );
                if let Some(bbox) = motion.motion_bbox {
                    let tracks = tracker.update(&[noema_ai_services::vision::Detection {
                        label: "moving-object".into(),
                        confidence: 0.9,
                        bbox,
                    }]);
                    println!(
                        "  tracks: {:?}",
                        tracks
                            .iter()
                            .map(|t| (t.id, t.label.clone(), t.frames_seen))
                            .collect::<Vec<_>>()
                    );
                }
            }
            previous = Some(frame);
        }
        bus.revoke(ServiceId::Camera.code(), Permission::Camera);
        assert!(session.capture(&mut bus, &mut camera).is_err());
        println!("[gate] revocation stopped capture, indicators={:?}", bus.active_indicators());
        assert!(bus.audit.verify_chain());
        println!("PHASE 19E CAMERA DEMO PASS");
        return;
    }

    if args.len() < 2 {
        eprintln!("usage: vision_demo <image> [\"question\"] | --sim-camera");
        std::process::exit(2);
    }
    let path = PathBuf::from(&args[1]);
    let image = decode_image_file(&path).expect("decode image");
    println!("image: {} {}x{}", path.display(), image.width, image.height);
    let started = std::time::Instant::now();
    let report = analyze_scene(backend.as_mut(), &image, VisionTasks::all())
        .expect("analyze scene");
    println!("analyzed in {:.2}s", started.elapsed().as_secs_f32());
    println!("\ndetections:");
    for det in &report.result.detections {
        println!(
            "  {:16} conf {:.2} at {} ({:.2},{:.2} {:.2}x{:.2})",
            det.label,
            det.confidence,
            det.bbox.position_name(),
            det.bbox.x,
            det.bbox.y,
            det.bbox.width,
            det.bbox.height
        );
    }
    println!("classifications: {:?}", report.result.classifications);
    println!("faces: {} (identity not determined)", report.result.faces.len());
    println!("qr: {:?} barcodes: {:?}", report.result.qr_codes, report.result.barcodes);
    println!("ocr: {:?}", report.result.ocr_lines);
    println!("\ndescription:\n{}", describe_scene(&report));
    if let Some(question) = args.get(2) {
        println!("\nQ: {question}");
        println!("A: {}", answer_visual_question(&report, question));
    }
    if !report.result.detections.is_empty() || !report.result.faces.is_empty() {
        let mut annotated = image.clone();
        for det in &report.result.detections {
            annotated.draw_box(&det.bbox, [40, 220, 80], 3);
        }
        for face in &report.result.faces {
            annotated.draw_box(&face.bbox, [240, 180, 40], 3);
        }
        let out = path.with_extension("annotated.ppm");
        std::fs::write(&out, annotated.to_ppm()).expect("write annotated");
        println!("\nannotated: {}", out.display());
    }
    println!("\nPHASE 19E DEMO PASS");
}
