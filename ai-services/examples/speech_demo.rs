//! Phase 19B demo: transcribe a WAV file through the full pipeline.
//!
//! Usage: cargo run --offline --example speech_demo -- <file.wav> [en|ne]
//!
//! Uses the real faster-whisper sidecar if the venv + model are
//! present next to the crate; otherwise falls back to the mock
//! backend and says so loudly. The listening session is opened
//! through the 19A bus, so the microphone grant + indicator path is
//! exercised exactly as a live session would be (file source =
//! simulated microphone, labelled as such).

use std::path::PathBuf;

use noema_ai_services::audio::read_wav;
use noema_ai_services::registry::ServiceId;
use noema_ai_services::speech::{
    FileMicSource, Language, ListeningSession, MockBackend, SpeechPipeline, SubprocessBackend,
};
use noema_ai_services::{MessageBus, Permission};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: speech_demo <file.wav> [en|ne]");
        std::process::exit(2);
    }
    let wav_path = &args[1];
    let hint = args.get(2).map(|s| Language::from_code(s));
    let bytes = std::fs::read(wav_path).expect("read wav file");
    let pcm = read_wav(&bytes).expect("parse wav");
    println!(
        "input: {} ({} Hz, {:.1}s)",
        wav_path,
        pcm.sample_rate,
        pcm.duration_ms() as f32 / 1000.0
    );

    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let backend: Box<dyn noema_ai_services::speech::AsrBackend> =
        if base.join(".venv-speech/bin/python").exists() {
            // base >> tiny for Nepali (measured); tiny is the fallback.
            let model = if base.join(".models/base-local/model.bin").exists() {
                "base"
            } else {
                "tiny"
            };
            Box::new(SubprocessBackend::faster_whisper(&base, model))
        } else {
            println!("WARNING: ASR venv not found, using MOCK backend (simulated)");
            Box::new(MockBackend::default())
        };
    println!("backend: {} (offline={})", backend.name(), backend.offline());

    // Permission gate, exactly as a live mic session.
    let mut bus = MessageBus::new([0x4E; 32]);
    let source = FileMicSource::new(pcm.clone(), wav_path.clone());
    assert!(
        ListeningSession::start(&mut bus, &source).is_err(),
        "session must be denied before grant"
    );
    println!("[gate] listening denied before microphone grant: OK");
    bus.grant(
        ServiceId::Listening.code(),
        Permission::Microphone,
        true,
        None,
        100_000,
    )
    .unwrap();
    let mut session = ListeningSession::start(&mut bus, &source).unwrap();
    println!(
        "[gate] session started: {} (real_hardware={}), indicators={:?}",
        session.source_description,
        session.real_hardware,
        bus.active_indicators()
            .iter()
            .map(|p| p.name())
            .collect::<Vec<_>>()
    );

    let mut pipeline = SpeechPipeline::new(backend);
    pipeline.language_hint = hint;
    let started = std::time::Instant::now();
    let segments = pipeline.transcribe(&pcm).expect("transcribe");
    let elapsed = started.elapsed();

    session.stop(&mut bus);
    assert!(bus.active_indicators().is_empty());
    println!("[gate] session stopped, indicator off: OK");
    println!(
        "transcribed in {:.2}s (RTF {:.2})",
        elapsed.as_secs_f32(),
        elapsed.as_secs_f32() / (pcm.duration_ms() as f32 / 1000.0)
    );
    if segments.is_empty() {
        println!("(no speech detected)");
    }
    for seg in &segments {
        println!(
            "[{:>6.2}s-{:>6.2}s] speaker={} lang={} conf={:.2}  {}",
            seg.start_ms as f32 / 1000.0,
            seg.end_ms as f32 / 1000.0,
            seg.speaker.map(|s| s.to_string()).unwrap_or_else(|| "?".into()),
            seg.language.code(),
            seg.confidence,
            seg.text
        );
    }
    assert!(bus.audit.verify_chain());
    println!("audit chain verifies ({} entries)", bus.audit.entries().len());
    println!("PHASE 19B DEMO PASS");
}
