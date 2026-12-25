//! Phase 19H integration tests without downloaded models.
//! Real-model results on testdata/video/noema-test.mp4 (synthetic:
//! cats 0-4s, room 4-8s, desktop 8-12s, speech + alarm audio) are
//! verified by the video_demo example and recorded in
//! docs/DEVELOPMENT_LOG.md.

use noema_ai_services::image_intel::{ImageIntelBackend, MockImageIntelBackend};
use noema_ai_services::video::{
    analyze_video, answer_video_question, detect_scenes, probe_video, SampledFrame,
    VideoAnalysisOptions,
};
use noema_ai_services::vision::Image;

#[test]
fn synthetic_frames_scene_ranges() {
    let make = |at: f32, color: [u8; 3]| {
        let mut image = Image::solid(80, 50, color);
        image.fill_rect(10, 10, 25, 18, [color[1], color[2], color[0]]);
        SampledFrame {
            at_seconds: at,
            image,
        }
    };
    let frames = vec![
        make(0.0, [210, 180, 150]),
        make(1.0, [212, 178, 152]),
        make(2.0, [208, 182, 148]),
        make(3.0, [30, 40, 90]),
        make(4.0, [32, 42, 88]),
    ];
    assert_eq!(detect_scenes(&frames, 5.0), vec![(0, 3), (3, 5)]);
}

#[test]
fn real_test_video_probe_and_scenes_with_mock() {
    let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = base.join("testdata/video/noema-test.mp4");
    if !path.exists() {
        // Asset is generated, not committed everywhere; skip cleanly.
        return;
    }
    let probe = probe_video(&path).expect("probe");
    assert_eq!((probe.width, probe.height), (640, 400));
    assert!((probe.duration_seconds - 12.0).abs() < 0.5);
    assert!(probe.has_audio);

    let mut backend = MockImageIntelBackend;
    let report = analyze_video(
        &path,
        &mut backend,
        &VideoAnalysisOptions {
            caption_scenes: false,
            ..Default::default()
        },
    )
    .expect("analyze");
    // Ground truth: 3 scenes, cuts at 4s and 8s (±1s sampling).
    assert_eq!(report.scenes.len(), 3, "{:?}", report.scenes.iter().map(|s| (s.start_seconds, s.end_seconds)).collect::<Vec<_>>());
    assert!((report.scenes[1].start_seconds - 4.0).abs() <= 1.0);
    assert!((report.scenes[2].start_seconds - 8.0).abs() <= 1.0);
    assert!(report.audio.is_some(), "audio timeline fused");
    let answer = answer_video_question(&report, &mut backend, "How many scenes?");
    assert!(answer.contains("3 scenes"), "{answer}");
    // Embedding present per scene even with mock backend.
    assert!(report.scenes.iter().all(|s| !s.embedding.is_empty()));
    let _ = backend.embed_text("cats").unwrap();
}
