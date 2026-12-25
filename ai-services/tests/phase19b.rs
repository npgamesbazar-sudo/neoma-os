//! Phase 19B integration tests through the public API.
//! ASR here is the labelled mock backend; real-model verification is
//! the speech_demo example run against recorded speech (see
//! docs/DEVELOPMENT_LOG.md) — unit tests must not depend on a 150 MB
//! model download.

use noema_ai_services::audio::{read_wav, write_wav, PcmBuffer};
use noema_ai_services::speech::{MockBackend, SpeechPipeline};

fn voiced(rate: u32, f0: f32, secs: f32, amp: f32) -> Vec<f32> {
    let n = (rate as f32 * secs) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / rate as f32;
            let mut s = 0.0;
            for h in 1..=8 {
                s += (2.0 * core::f32::consts::PI * f0 * h as f32 * t).sin() / h as f32;
            }
            s * amp
        })
        .collect()
}

#[test]
fn two_speakers_get_different_diarization_labels() {
    let rate = 16000;
    let mut samples = vec![0.001f32; rate as usize / 2];
    samples.extend(voiced(rate, 100.0, 1.5, 0.3)); // speaker A
    samples.extend(vec![0.001f32; rate as usize]); // pause
    samples.extend(voiced(rate, 220.0, 1.5, 0.3)); // speaker B
    samples.extend(vec![0.001f32; rate as usize]);
    samples.extend(voiced(rate, 102.0, 1.5, 0.3)); // speaker A again
    samples.extend(vec![0.001f32; rate as usize / 2]);
    let pcm = PcmBuffer::new(rate, samples);
    let mut pipeline = SpeechPipeline::new(Box::new(MockBackend::default()));
    pipeline.denoise_enabled = false;
    let segs = pipeline.transcribe(&pcm).unwrap();
    assert_eq!(segs.len(), 3, "segments: {segs:?}");
    assert_eq!(segs[0].speaker, Some(0));
    assert_ne!(
        segs[1].speaker, segs[0].speaker,
        "different voice must get a different label: {segs:?}"
    );
    assert_eq!(
        segs[2].speaker, segs[0].speaker,
        "returning voice must reuse its label: {segs:?}"
    );
}

#[test]
fn pipeline_accepts_48k_wav_bytes() {
    // A 48 kHz recording (typical phone/ALSA rate) resamples to 16 kHz
    // inside the pipeline; timestamps stay in original time.
    let rate = 48000;
    let mut samples = vec![0.001f32; rate as usize];
    samples.extend(voiced(rate, 130.0, 1.0, 0.3));
    samples.extend(vec![0.001f32; rate as usize]);
    let wav = write_wav(&PcmBuffer::new(rate, samples));
    let pcm = read_wav(&wav).unwrap();
    let mut pipeline = SpeechPipeline::new(Box::new(MockBackend::default()));
    pipeline.denoise_enabled = false;
    let segs = pipeline.transcribe(&pcm).unwrap();
    assert_eq!(segs.len(), 1);
    assert!(segs[0].start_ms >= 800 && segs[0].start_ms <= 1100, "{segs:?}");
    assert!(segs[0].end_ms <= 3000);
}
