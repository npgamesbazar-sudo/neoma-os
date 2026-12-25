//! Phase 19C integration tests (mock backend; real Piper voices are
//! verified by the voice_demo example + ASR round-trip, recorded in
//! docs/DEVELOPMENT_LOG.md).

use std::sync::atomic::AtomicBool;

use noema_ai_services::speech::Language;
use noema_ai_services::voice::{
    default_voice, voice_catalogue, MockTtsBackend, SynthesisRequest, VoiceEngine, VoiceStyle,
};

#[test]
fn catalogue_has_english_and_nepali_defaults_with_licenses() {
    let en = default_voice(Language::English).expect("english voice");
    let ne = default_voice(Language::Nepali).expect("nepali voice");
    assert!(en.id.starts_with("en_"));
    assert!(ne.id.starts_with("ne_"));
    for voice in voice_catalogue() {
        assert!(!voice.license.is_empty(), "{} needs a license", voice.id);
        assert_eq!(voice.sample_rate, 22050);
    }
}

#[test]
fn styles_change_delivery() {
    let mut engine = VoiceEngine::new(Box::new(MockTtsBackend));
    let text = "Noema voice style test sentence.";
    let mut neutral = SynthesisRequest::new(text, Language::English);
    neutral.style = VoiceStyle::Neutral;
    let mut calm = neutral.clone();
    calm.style = VoiceStyle::Calm;
    let neutral_audio = engine.synthesize_all(&neutral).unwrap();
    let calm_audio = engine.synthesize_all(&calm).unwrap();
    assert!(
        calm_audio.duration_ms() > neutral_audio.duration_ms(),
        "calm style must be slower: {} vs {}",
        calm_audio.duration_ms(),
        neutral_audio.duration_ms()
    );
}

#[test]
fn nepali_text_streams_by_sentence() {
    let mut engine = VoiceEngine::new(Box::new(MockTtsBackend));
    let request = SynthesisRequest::new(
        "नमस्ते सुश। म नेक्सस हुँ। म नेपाली बोल्न सक्छु।",
        Language::Nepali,
    );
    assert!(request.voice_id.starts_with("ne_"));
    let cancel = AtomicBool::new(false);
    let mut chunks = 0;
    let report = engine
        .speak(
            &request,
            &cancel,
            &mut |_| {
                chunks += 1;
                Ok(())
            },
            &mut |_| {},
        )
        .unwrap();
    assert_eq!(report.sentences_total, 3);
    assert_eq!(report.sentences_spoken, 3);
    assert_eq!(chunks, 5); // 3 sentences + 2 pauses
}
