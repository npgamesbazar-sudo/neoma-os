//! Phase 19D demo: analyze an audio file (wav/mp3/flac/ogg/m4a).
//!
//! Usage: cargo run --release --offline --example audio_demo -- \
//!          <file> [--transcribe] ["question"]
//!
//! --transcribe also runs the 19B speech pipeline so summary/Q&A can
//! use the transcript. Without it, analysis is purely acoustic.

use std::path::PathBuf;

use noema_ai_services::audio_intel::{analyze, answer_question, decode_audio_file, summarize};
use noema_ai_services::speech::{SpeechPipeline, SubprocessBackend};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: audio_demo <file> [--transcribe] [\"question\"]");
        std::process::exit(2);
    }
    let path = PathBuf::from(&args[1]);
    let transcribe = args.iter().any(|a| a == "--transcribe");
    let question = args
        .iter()
        .skip(2)
        .find(|a| !a.starts_with("--"))
        .cloned();

    let started = std::time::Instant::now();
    let pcm = decode_audio_file(&path).expect("decode audio");
    println!(
        "decoded {}: {} Hz, {:.1}s, RMS {:.1} dB",
        path.display(),
        pcm.sample_rate,
        pcm.duration_ms() as f32 / 1000.0,
        20.0 * (pcm.rms() + 1e-9).log10()
    );

    let transcript = if transcribe {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let model = if base.join(".models/base-local/model.bin").exists() {
            "base"
        } else {
            "tiny"
        };
        let mut pipeline =
            SpeechPipeline::new(Box::new(SubprocessBackend::faster_whisper(&base, model)));
        match pipeline.transcribe(&pcm) {
            Ok(segments) => segments,
            Err(e) => {
                println!("transcription unavailable: {e}");
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    let report = analyze(&pcm, transcript);
    println!(
        "analyzed in {:.2}s (RTF {:.3})",
        started.elapsed().as_secs_f32(),
        started.elapsed().as_secs_f32() / (pcm.duration_ms() as f32 / 1000.0)
    );
    println!("\ntimeline:");
    for seg in &report.timeline {
        println!(
            "  {:>6.1}s-{:>6.1}s  {:16} conf {:.2}",
            seg.start_ms as f32 / 1000.0,
            seg.end_ms as f32 / 1000.0,
            seg.class.name(),
            seg.mean_confidence
        );
    }
    if !report.events.is_empty() {
        println!("\nevents ({}):", report.events.len());
        for event in report.events.iter().take(15) {
            println!(
                "  {:>6.1}s  {} (strength {:.1})",
                event.at_ms as f32 / 1000.0,
                event.kind,
                event.strength
            );
        }
    }
    if let Some(music) = &report.music {
        println!("\nmusic: {music:?}");
    }
    if let Some(emotion) = &report.emotion {
        println!(
            "\ndelivery: {} (arousal {:.2}, uncertainty {:.2}, pitch median {:?} Hz)",
            emotion.label, emotion.arousal, emotion.uncertainty, emotion.pitch_median_hz
        );
        println!("{}", emotion.disclaimer);
    }
    println!("\nsummary:\n{}", summarize(&report));
    if let Some(question) = question {
        println!("\nQ: {question}");
        println!("A: {}", answer_question(&report, &question));
    }
    println!("\nPHASE 19D DEMO PASS");
}
