//! Phase 19I demo: multimodal reasoning over the test video.
//!
//! Builds one evidence timeline from video scenes + audio timeline
//! + transcript (same clock), then runs cross-modal Q&A, claim
//! verification, consistency checks, intent routing with plan
//! validation, and an LLM-phrased grounded answer.

use std::path::PathBuf;

use noema_ai_services::bus::MessageBus;
use noema_ai_services::image_intel::{ImageIntelBackend, MockImageIntelBackend, OnnxImageIntelBackend};
use noema_ai_services::multimodal::{
    grounded_answer, plan_from_intent, route_intent, validate_plan, LlmBackend,
    MultimodalContext, OnnxLlmBackend,
};
use noema_ai_services::speech::{SpeechPipeline, SubprocessBackend};
use noema_ai_services::video::{analyze_video, extract_audio, VideoAnalysisOptions};

fn main() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = base.join("testdata/video/noema-test.mp4");

    let mut backend: Box<dyn ImageIntelBackend> =
        if base.join(".models/image/clip-vision-quantized.onnx").exists() {
            Box::new(OnnxImageIntelBackend::new(&base))
        } else {
            println!("WARNING: image models missing, MOCK backend (simulated)");
            Box::new(MockImageIntelBackend)
        };
    let mut report = analyze_video(&path, backend.as_mut(), &VideoAnalysisOptions::default())
        .expect("analyze video");
    if base.join(".models/base-local/model.bin").exists() {
        if let Ok(pcm) = extract_audio(&path) {
            let mut pipeline = SpeechPipeline::new(Box::new(
                SubprocessBackend::faster_whisper(&base, "base"),
            ));
            if let Ok(transcript) = pipeline.transcribe(&pcm) {
                report.transcript = transcript;
            }
        }
    }

    let mut context = MultimodalContext::new();
    context.add_video_report(&report);
    println!("=== evidence timeline ===");
    println!("{}", context.summarize());

    println!("=== cross-modal Q&A ===");
    println!(
        "{}",
        grounded_answer(
            &context,
            "What was happening when it said \"offline\"?",
            None
        )
    );
    println!(
        "{}",
        grounded_answer(&context, "Tell me about the cats", None)
    );

    println!("=== claim verification ===");
    for claim in [
        "cats laying on a bed",
        "a helicopter landing on the roof",
        "the speaker says voice is a system capability",
    ] {
        let verdict = context.verify_claim(claim);
        println!(
            "  \"{claim}\" -> {} (best {:.2})",
            verdict.verdict, verdict.best_score
        );
    }

    println!("\n=== consistency ===");
    for note in context.consistency_checks() {
        println!("  {note}");
    }

    println!("\n=== intent routing + plan validation ===");
    let bus = MessageBus::new([0x4E; 32]);
    for request in [
        "Click the Sign In button",
        "Listen to me",
        "Clone my voice",
        "Search my photos for cats",
        "Summarize this video",
        "Install model whisper-large",
        "What's the weather?",
    ] {
        let intent = route_intent(request);
        let plan = plan_from_intent(&intent);
        let statuses = validate_plan(&bus, &plan, false);
        println!(
            "  \"{request}\" -> {:?} via {:?} perms={:?} approval={} plan={:?}",
            intent.kind,
            intent.service,
            intent
                .required_permissions
                .iter()
                .map(|p| p.name())
                .collect::<Vec<_>>(),
            intent.requires_approval,
            statuses
        );
    }

    println!("\n=== LLM-phrased grounded answer (advisory) ===");
    if base.join(".models/llm/smollm2-135m-quantized.onnx").exists() {
        let mut llm = OnnxLlmBackend::new(&base);
        println!("llm: {} (offline={})", llm.name(), llm.offline());
        let started = std::time::Instant::now();
        let answer = grounded_answer(
            &context,
            "What animals appear in the video and when?",
            Some(&mut llm),
        );
        println!("{answer}");
        println!("(generated in {:.1}s)", started.elapsed().as_secs_f32());
    } else {
        println!("LLM model not installed; deterministic answers above stand alone.");
    }
    println!("\nPHASE 19I DEMO PASS");
}
