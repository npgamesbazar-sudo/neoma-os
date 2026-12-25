//! Phase 19D integration: format decoding (WAV/MP3/FLAC/OGG/M4A via
//! ffmpeg when present) and end-to-end analysis of a soundscape.
//! Skips gracefully without ffmpeg — and says so in test output via
//! the early return path being exercised only then.

use std::process::Command;

use noema_ai_services::audio::{write_wav, PcmBuffer};
use noema_ai_services::audio_intel::{analyze, decode_audio_file, SoundClass};

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[test]
fn decodes_all_supported_formats() {
    if !ffmpeg_available() {
        eprintln!("ffmpeg not available; format decode test skipped");
        return;
    }
    let rate = 22050u32;
    let samples: Vec<f32> = (0..rate as usize * 2)
        .map(|i| {
            let t = i as f32 / rate as f32;
            0.3 * (2.0 * core::f32::consts::PI * 440.0 * t).sin()
        })
        .collect();
    let dir = noema_ai_services::test_tmp_dir("19d-formats");
    std::fs::create_dir_all(&dir).unwrap();
    let wav_path = dir.join("tone.wav");
    std::fs::write(&wav_path, write_wav(&PcmBuffer::new(rate, samples))).unwrap();

    for (ext, codec_args) in [
        ("mp3", vec!["-codec:a", "libmp3lame", "-b:a", "128k"]),
        ("flac", vec!["-codec:a", "flac"]),
        ("ogg", vec!["-ar", "44100", "-codec:a", "libvorbis", "-b:a", "128k"]),
        ("m4a", vec!["-codec:a", "aac", "-b:a", "128k"]),
    ] {
        let out_path = dir.join(format!("tone.{ext}"));
        let status = Command::new("ffmpeg")
            .args(["-y", "-v", "error", "-i"])
            .arg(&wav_path)
            .args(&codec_args)
            .arg(&out_path)
            .status()
            .unwrap();
        assert!(status.success(), "ffmpeg encode {ext}");
        let decoded = decode_audio_file(&out_path)
            .unwrap_or_else(|e| panic!("decode {ext}: {e}"));
        assert!(
            (decoded.duration_ms() as i64 - 2000).abs() < 250,
            "{ext} duration {}ms",
            decoded.duration_ms()
        );
        assert!(decoded.rms() > 0.05, "{ext} rms {}", decoded.rms());
    }
    // Unsupported format is a clear error, not a panic.
    let bogus = dir.join("tone.xyz");
    std::fs::write(&bogus, b"nope").unwrap();
    assert!(decode_audio_file(&bogus).is_err());
}

#[test]
fn soundscape_report_end_to_end() {
    let rate = 44100u32;
    let mut samples = Vec::new();
    // Music: C major chord arpeggio-ish sustained.
    for _ in 0..4 {
        for freq in [261.63f32, 329.63, 392.0, 523.25] {
            samples.extend((0..rate as usize / 2).map(|i| {
                let t = i as f32 / rate as f32;
                0.15 * (2.0 * core::f32::consts::PI * freq * t).sin()
                    + 0.06 * (2.0 * core::f32::consts::PI * freq * 2.0 * t).sin()
            }));
        }
    }
    // Alarm beeps.
    for _ in 0..3 {
        samples.extend((0..rate as usize / 2).map(|i| {
            let t = i as f32 / rate as f32;
            0.35 * (2.0 * core::f32::consts::PI * 880.0 * t).sin()
        }));
        samples.extend(vec![0.0f32; rate as usize / 2]);
    }
    let pcm = PcmBuffer::new(rate, samples);
    let report = analyze(&pcm, Vec::new());
    assert!(report.duration_ms > 10000);
    assert!(
        report
            .timeline
            .iter()
            .any(|s| matches!(s.class, SoundClass::Music | SoundClass::TonalAlarm)),
        "timeline: {:?}",
        report.timeline
    );
    assert!(!report.events.is_empty(), "onsets detected");
}
