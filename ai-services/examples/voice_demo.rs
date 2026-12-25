//! Phase 19C demo: synthesize speech to a WAV file through the
//! permission-gated voice engine.
//!
//! Usage: cargo run --release --offline --example voice_demo -- \
//!          <en|ne> <output.wav> "<text>" [speed] [pitch_semitones]
//!
//! Uses the real Piper sidecar if venv + voice are present; otherwise
//! the mock backend with a loud warning.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use noema_ai_services::audio::write_wav;
use noema_ai_services::registry::ServiceId;
use noema_ai_services::speech::Language;
use noema_ai_services::voice::{
    MockTtsBackend, PiperBackend, SpeakingSession, SynthesisRequest, VoiceEngine,
};
use noema_ai_services::{MessageBus, Permission};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: voice_demo <en|ne> <output.wav> \"<text>\" [speed] [pitch]");
        std::process::exit(2);
    }
    let language = Language::from_code(&args[1]);
    let out_path = &args[2];
    let text = &args[3];
    let speed: f32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let pitch: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);

    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let backend: Box<dyn noema_ai_services::voice::TtsBackend> =
        if base.join(".venv-speech/bin/python").exists() {
            Box::new(PiperBackend::new(&base))
        } else {
            println!("WARNING: venv not found, using MOCK backend (simulated buzz)");
            Box::new(MockTtsBackend)
        };
    println!("backend: {} (offline={})", backend.name(), backend.offline());

    let mut bus = MessageBus::new([0x4E; 32]);
    assert!(
        SpeakingSession::start(&mut bus).is_err(),
        "speaking must be denied before playback grant"
    );
    println!("[gate] speaking denied before audio-playback grant: OK");
    bus.grant(
        ServiceId::Voice.code(),
        Permission::AudioPlayback,
        false,
        None,
        100_000,
    )
    .unwrap();
    let mut session = SpeakingSession::start(&mut bus).unwrap();

    let mut request = SynthesisRequest::new(text, language);
    request.speed = speed;
    request.pitch_semitones = pitch;
    println!(
        "voice={} lang={} speed={} pitch={} text={:?}",
        request.voice_id,
        language.code(),
        speed,
        pitch,
        text
    );

    let mut engine = VoiceEngine::new(backend);
    let cancel = AtomicBool::new(false);
    let mut chunks = Vec::new();
    let started = std::time::Instant::now();
    let report = engine
        .speak(
            &request,
            &cancel,
            &mut |chunk| {
                chunks.push(chunk);
                Ok(())
            },
            &mut |event| println!("[event] {event:?}"),
        )
        .expect("synthesize");
    let elapsed = started.elapsed();
    session.stop(&mut bus);

    let rate = chunks.first().map(|c| c.sample_rate).unwrap_or(22050);
    let mut samples = Vec::new();
    for chunk in &chunks {
        samples.extend_from_slice(&chunk.resample(rate).samples);
    }
    let pcm = noema_ai_services::audio::PcmBuffer::new(rate, samples);
    std::fs::write(out_path, write_wav(&pcm)).expect("write wav");
    println!(
        "wrote {} ({:.2}s audio at {} Hz, synthesized in {:.2}s, RTF {:.2})",
        out_path,
        pcm.duration_ms() as f32 / 1000.0,
        rate,
        elapsed.as_secs_f32(),
        elapsed.as_secs_f32() / (pcm.duration_ms() as f32 / 1000.0)
    );
    println!("report: {report:?}");
    assert!(bus.audit.verify_chain());
    println!("PHASE 19C DEMO PASS");
}
