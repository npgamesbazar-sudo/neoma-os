//! Phase 19H demo: video intelligence.
//!
//! Usage:
//!   cargo run --release --offline --example video_demo -- <video> ["question"]
//!
//! Analyzes scenes/captions/audio, transcribes speech when the
//! whisper model is present, then answers the question (default:
//! scene search for "cats").

use std::path::PathBuf;

use noema_ai_services::image_intel::{ImageIntelBackend, MockImageIntelBackend, OnnxImageIntelBackend};
use noema_ai_services::speech::{SpeechPipeline, SubprocessBackend};
use noema_ai_services::video::{
    analyze_video, answer_video_question, extract_audio, search_scenes, summarize_video,
    VideoAnalysisOptions,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = PathBuf::from(
        args.get(1)
            .expect("usage: video_demo <video> [question]"),
    );
    let question = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| "When do cats appear?".to_string());

    let mut backend: Box<dyn ImageIntelBackend> =
        if base.join(".models/image/clip-vision-quantized.onnx").exists() {
            Box::new(OnnxImageIntelBackend::new(&base))
        } else {
            println!("WARNING: image models not found, using MOCK backend (simulated)");
            Box::new(MockImageIntelBackend)
        };
    println!("backend: {} (offline={})", backend.name(), backend.offline());

    let started = std::time::Instant::now();
    let mut report = analyze_video(
        &path,
        backend.as_mut(),
        &VideoAnalysisOptions::default(),
    )
    .expect("analyze video");
    println!("video analysis in {:.1}s", started.elapsed().as_secs_f32());

    // Transcribe the audio track when whisper is available.
    let model = if base.join(".models/base-local/model.bin").exists() {
        Some("base")
    } else if base.join(".models/tiny-local/model.bin").exists() {
        Some("tiny")
    } else {
        None
    };
    if report.probe.has_audio {
        if let Some(model) = model {
            match extract_audio(&path) {
                Ok(pcm) => {
                    let mut pipeline = SpeechPipeline::new(Box::new(
                        SubprocessBackend::faster_whisper(&base, model),
                    ));
                    let started = std::time::Instant::now();
                    match pipeline.transcribe(&pcm) {
                        Ok(transcript) => {
                            println!(
                                "transcribed {} segment(s) in {:.1}s",
                                transcript.len(),
                                started.elapsed().as_secs_f32()
                            );
                            report.transcript = transcript;
                        }
                        Err(e) => println!("transcription failed: {e}"),
                    }
                }
                Err(e) => println!("audio extraction failed: {e}"),
            }
        } else {
            println!("no whisper model present; skipping transcription");
        }
    }

    println!("\n{}", summarize_video(&report));
    if let Ok(results) = search_scenes(&report, backend.as_mut(), "cats") {
        println!("scene search \"cats\": {results:?}");
    }
    println!("Q: {question}");
    println!("A: {}", answer_video_question(&report, backend.as_mut(), &question));
    println!("\nPHASE 19H DEMO PASS");
}
