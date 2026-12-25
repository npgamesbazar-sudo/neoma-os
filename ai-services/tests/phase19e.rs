//! Phase 19E integration tests without downloaded models: mock
//! backend scene analysis, simulated camera motion/tracking, and
//! the privacy boundaries. Real-model results (DETR cats, UltraFace
//! portrait, RapidOCR document, QR decode) are verified by the
//! vision_demo example and recorded in docs/DEVELOPMENT_LOG.md.

use noema_ai_services::registry::ServiceId;
use noema_ai_services::vision::{
    analyze_scene, answer_visual_question, decode_image_file, describe_scene, detect_motion,
    identify_face, BoundingBox, CameraSession, Image, MockVisionBackend,
    ObjectTracker, SimulatedCamera, VisionTasks,
};
use noema_ai_services::{MessageBus, Permission};

#[test]
fn mock_scene_analysis_and_qa() {
    let mut image = Image::solid(200, 150, [245, 245, 245]);
    image.fill_rect(20, 40, 60, 60, [30, 30, 160]);
    image.fill_rect(130, 40, 50, 50, [200, 40, 40]);
    let mut backend = MockVisionBackend;
    let report = analyze_scene(&mut backend, &image, VisionTasks::all()).unwrap();
    assert!(!report.result.detections.is_empty());
    let description = describe_scene(&report);
    assert!(description.contains("Detected:"), "{description}");
    assert!(answer_visual_question(&report, "What colors dominate?").contains("white"));
    assert!(answer_visual_question(&report, "Who is in this image?")
        .contains("don't identify"));
}

#[test]
fn simulated_camera_motion_tracking_and_gate() {
    let mut bus = MessageBus::new([0x4E; 32]);
    let mut camera = SimulatedCamera::new(320, 240);
    assert!(CameraSession::start(&mut bus, &camera).is_err());
    bus.grant(ServiceId::Camera.code(), Permission::Camera, true, None, 100_000)
        .unwrap();
    let mut session = CameraSession::start(&mut bus, &camera).unwrap();
    assert!(!session.real_hardware, "simulated source must say so");
    let mut previous: Option<Image> = None;
    let mut tracker = ObjectTracker::new();
    let mut tracked_frames = 0;
    for _ in 0..6 {
        let frame = session.capture(&mut bus, &mut camera).unwrap();
        if let Some(prev) = &previous {
            let motion = detect_motion(prev, &frame, 0.08);
            if let Some(bbox) = motion.motion_bbox {
                let tracks = tracker.update(&[noema_ai_services::vision::Detection {
                    label: "moving-object".into(),
                    confidence: 0.9,
                    bbox,
                }]);
                assert_eq!(tracks.len(), 1);
                tracked_frames = tracks[0].frames_seen;
            }
        }
        previous = Some(frame);
    }
    assert!(tracked_frames >= 4, "object tracked across frames");
    session.stop(&mut bus);
    assert!(bus.active_indicators().is_empty());
    assert!(bus.audit.verify_chain());
}

#[test]
fn face_identity_always_refused_and_bad_files_error() {
    let image = Image::solid(32, 32, [128, 128, 128]);
    let face = BoundingBox {
        x: 0.25,
        y: 0.25,
        width: 0.5,
        height: 0.5,
    };
    assert!(identify_face(&image, &face).is_err());
    let missing = std::path::Path::new("testdata/images/does-not-exist.jpg");
    assert!(decode_image_file(missing).is_err());
}
