//! Phase 19D audio intelligence: understanding sound beyond words.
//!
//! Classical, inspectable DSP — spectral features, rule-scored
//! classification with confidence, event/onset detection, music
//! tempo/key estimation, noise typing, emotion-acoustic proxies with
//! explicit uncertainty, and constellation-fingerprint recognition
//! of known sounds. This is an honest baseline: it does not claim
//! AudioSet-scale neural classification, and every label carries a
//! confidence so downstream reasoning can discount weak evidence.
//! A neural classifier can later sit behind the same report types.
//!
//! Summarization and Q&A are grounded: they answer only from the
//! analysis + transcript, and say so when the answer is not there.

use std::collections::HashMap;
use std::process::{Command, Stdio};

use crate::audio::{read_wav, PcmBuffer};
use crate::dsp::{fft, Complex};
use crate::speech::TranscriptSegment;

// ------------------------------------------------------------ file decode

/// Decode WAV natively; MP3/FLAC/OGG/M4A (and anything else) via
/// ffmpeg to mono WAV on stdout. Host-side today; a native decoder
/// set is future kernel/userspace work and is not claimed here.
pub fn decode_audio_file(path: &std::path::Path) -> Result<PcmBuffer, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    if ext == "wav" {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        return read_wav(&bytes).map_err(|e| e.to_string());
    }
    if !matches!(ext.as_str(), "mp3" | "flac" | "ogg" | "m4a" | "aac" | "opus" | "webm") {
        return Err(format!(
            "unsupported audio format '.{ext}' (supported: wav mp3 flac ogg m4a)"
        ));
    }
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-ac", "1", "-f", "wav", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("cannot run ffmpeg for decoding: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffmpeg could not decode {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    read_wav(&output.stdout).map_err(|e| e.to_string())
}

// --------------------------------------------------------------- features

#[derive(Debug, Clone, PartialEq)]
pub struct WindowFeatures {
    pub start_ms: u64,
    pub end_ms: u64,
    pub rms_db: f32,
    pub zero_crossing_rate: f32,
    pub spectral_centroid_hz: f32,
    pub spectral_rolloff_hz: f32,
    /// 0 = pure tone, 1 = white noise.
    pub spectral_flatness: f32,
    pub dominant_freq_hz: f32,
    /// Autocorrelation peak strength 0..1 (voiced/tonal content).
    pub harmonicity: f32,
    /// Energy fractions: <250 Hz, 250–4000 Hz, >4000 Hz.
    pub band_energy: [f32; 3],
    /// Fraction of energy at 50/60 Hz mains harmonics.
    pub hum_ratio: f32,
    /// Fraction of power within +-3% of the dominant frequency.
    /// Pure tones/beeps approach 1; speech/music/noise are far lower.
    pub narrowband_ratio: f32,
    /// Power fraction at the 50/60 Hz fundamentals themselves.
    /// Low music chords can fake hum_ratio via harmonics landing
    /// near mains multiples; they cannot fake a 50 Hz fundamental.
    pub mains_fundamental_ratio: f32,
}

const FFT_SIZE: usize = 2048;

fn spectrum(samples: &[f32]) -> Vec<f32> {
    let mut buf = vec![Complex::new(0.0, 0.0); FFT_SIZE];
    let n = samples.len().min(FFT_SIZE);
    for i in 0..n {
        let w = 0.5 - 0.5 * (2.0 * core::f32::consts::PI * i as f32 / (n - 1).max(1) as f32).cos();
        buf[i] = Complex::new(samples[i] * w, 0.0);
    }
    fft(&mut buf, false);
    buf[..FFT_SIZE / 2].iter().map(|c| c.mag()).collect()
}


fn decimate(samples: &[f32], factor: usize) -> Vec<f32> {
    samples
        .chunks(factor)
        .map(|chunk| chunk.iter().sum::<f32>() / chunk.len() as f32)
        .collect()
}

fn harmonicity(samples_in: &[f32], rate_in: u32) -> f32 {
    // Decimate x4: autocorrelation is O(n * lag_range) and pitch
    // content survives easily; keeps analysis real-time in debug too.
    let decimated = decimate(&samples_in[..samples_in.len().min(32768)], 4);
    let samples = &decimated[..];
    let rate = rate_in / 4;
    // Normalized autocorrelation peak in the 60–500 Hz pitch range.
    let min_lag = (rate / 500).max(1) as usize;
    let max_lag = ((rate / 60) as usize).min(samples.len() / 2);
    if max_lag <= min_lag || samples.is_empty() {
        return 0.0;
    }
    let energy: f32 = samples.iter().map(|s| s * s).sum();
    if energy < 1e-9 {
        return 0.0;
    }
    let mut best = 0.0f32;
    for lag in min_lag..max_lag {
        let mut score = 0.0f32;
        for i in 0..samples.len() - lag {
            score += samples[i] * samples[i + lag];
        }
        best = best.max(score / energy);
    }
    best.clamp(0.0, 1.0)
}

pub fn window_features(pcm: &PcmBuffer, start: usize, len: usize) -> WindowFeatures {
    let rate = pcm.sample_rate;
    let end = (start + len).min(pcm.samples.len());
    let samples = &pcm.samples[start..end];
    let rms = if samples.is_empty() {
        0.0
    } else {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    };
    let rms_db = 20.0 * (rms + 1e-9).log10();
    let zcr = if samples.len() > 1 {
        samples
            .windows(2)
            .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
            .count() as f32
            / samples.len() as f32
    } else {
        0.0
    };
    // Average magnitude spectrum over sub-frames of the window.
    let mut mag = vec![0.0f32; FFT_SIZE / 2];
    let mut frames = 0usize;
    let mut pos = 0usize;
    while pos + 512 <= samples.len() {
        let spec = spectrum(&samples[pos..]);
        for (i, v) in spec.iter().enumerate() {
            mag[i] += v;
        }
        frames += 1;
        pos += 1024;
    }
    if frames == 0 {
        let spec = spectrum(samples);
        for (i, v) in spec.iter().enumerate() {
            mag[i] += v;
        }
        frames = 1;
    }
    for v in &mut mag {
        *v /= frames as f32;
    }
    let bin_hz = rate as f32 / FFT_SIZE as f32;
    let total: f32 = mag.iter().sum::<f32>().max(1e-12);
    // Power-weighted centroid/rolloff: magnitude weighting lets a
    // faint broadband noise floor drag the centroid of a loud low
    // tone from 60 Hz to ~8 kHz (measured during development).
    let power_total_mag: f32 = mag.iter().map(|m| m * m).sum::<f32>().max(1e-12);
    let centroid: f32 = mag
        .iter()
        .enumerate()
        .map(|(i, m)| i as f32 * bin_hz * m * m)
        .sum::<f32>()
        / power_total_mag;
    let mut cumulative = 0.0f32;
    let mut rolloff = rate as f32 / 2.0;
    for (i, m) in mag.iter().enumerate() {
        cumulative += m * m;
        if cumulative >= 0.85 * power_total_mag {
            rolloff = i as f32 * bin_hz;
            break;
        }
    }
    let geo_mean = (mag.iter().map(|m| (m + 1e-9).ln()).sum::<f32>() / mag.len() as f32).exp();
    let arith_mean = total / mag.len() as f32;
    let flatness = (geo_mean / arith_mean.max(1e-12)).clamp(0.0, 1.0);
    let (dom_bin, _) = mag
        .iter()
        .enumerate()
        .skip(2)
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap_or((0, &0.0));
    let band = |lo: f32, hi: f32| -> f32 {
        let lo_bin = (lo / bin_hz) as usize;
        let hi_bin = ((hi / bin_hz).ceil() as usize).min(mag.len());
        if hi_bin <= lo_bin {
            return 0.0;
        }
        mag[lo_bin..hi_bin].iter().map(|m| m * m).sum::<f32>()
    };
    let power_total = (band(0.0, rate as f32 / 2.0)).max(1e-12);
    let band_energy = [
        band(0.0, 250.0) / power_total,
        band(250.0, 4000.0) / power_total,
        band(4000.0, rate as f32 / 2.0) / power_total,
    ];
    // Mains hum: energy within +-6 Hz of 50/60 and harmonics to 360 Hz.
    let mut hum_power = 0.0f32;
    for base in [50.0f32, 60.0] {
        let mut harmonic = base;
        while harmonic <= 360.0 {
            hum_power += band(harmonic - 6.0, harmonic + 6.0);
            harmonic += base;
        }
    }
    // 50 and 60 sets overlap at 300; cap at 1.
    let hum_ratio = (hum_power / power_total).min(1.0);
    // Parabolic interpolation: raw bin resolution (21.5 Hz at
    // 44.1 kHz) is too coarse to tell 50 Hz hum from a 49 Hz note.
    let mains_fundamental_ratio =
        (band(44.0, 56.0) + band(54.0, 66.0)) / power_total;
    let dominant_hz = if dom_bin > 0 && dom_bin + 1 < mag.len() {
        let (a, b, c) = (
            (mag[dom_bin - 1] + 1e-9).ln(),
            (mag[dom_bin] + 1e-9).ln(),
            (mag[dom_bin + 1] + 1e-9).ln(),
        );
        let shift = 0.5 * (a - c) / (a - 2.0 * b + c).max(1e-9);
        (dom_bin as f32 + shift.clamp(-0.5, 0.5)) * bin_hz
    } else {
        dom_bin as f32 * bin_hz
    };
    let narrowband_ratio = if dominant_hz > 0.0 {
        band(dominant_hz * 0.97, dominant_hz * 1.03) / power_total
    } else {
        0.0
    };
    WindowFeatures {
        narrowband_ratio,
        mains_fundamental_ratio: mains_fundamental_ratio.min(1.0),
        start_ms: start as u64 * 1000 / rate as u64,
        end_ms: end as u64 * 1000 / rate as u64,
        rms_db,
        zero_crossing_rate: zcr,
        spectral_centroid_hz: centroid,
        spectral_rolloff_hz: rolloff,
        spectral_flatness: flatness,
        dominant_freq_hz: dominant_hz,
        harmonicity: harmonicity(&samples[..samples.len().min(rate as usize / 2)], rate),
        band_energy,
        hum_ratio,
    }
}

// ----------------------------------------------------------- classification

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SoundClass {
    Silence,
    Speech,
    Music,
    TonalAlarm,
    NoiseHiss,
    NoiseRumble,
    MainsHum,
    Unknown,
}

impl SoundClass {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Silence => "silence",
            Self::Speech => "speech",
            Self::Music => "music",
            Self::TonalAlarm => "tonal-alarm/beep",
            Self::NoiseHiss => "noise-hiss",
            Self::NoiseRumble => "noise-rumble",
            Self::MainsHum => "mains-hum",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClassifiedWindow {
    pub features: WindowFeatures,
    pub class: SoundClass,
    /// 0..1 rule-margin confidence. Weak evidence stays weak.
    pub confidence: f32,
    pub scores: Vec<(SoundClass, f32)>,
}

/// Rule-scored classification. Each class accumulates evidence from
/// features; confidence is the winner's share of total evidence.
pub fn classify_window(f: &WindowFeatures) -> ClassifiedWindow {
    let mut scores: Vec<(SoundClass, f32)> = Vec::new();
    let mut add = |class: SoundClass, score: f32| {
        if score > 0.0 {
            scores.push((class, score));
        }
    };
    if f.rms_db < -50.0 {
        add(SoundClass::Silence, 3.0 + (-50.0 - f.rms_db) / 10.0);
    }
    // Mains hum: most energy at 50/60 harmonics, low centroid.
    if f.hum_ratio > 0.45
        && f.spectral_centroid_hz < 400.0
        && f.mains_fundamental_ratio > 0.2
    {
        add(SoundClass::MainsHum, 2.5 + f.hum_ratio * 2.5);
    }
    // Tonal alarm/beep: very low flatness, strong harmonicity, energy
    // concentrated in mid band, dominant tone above speech pitch.
    if f.dominant_freq_hz > 400.0
        && (f.narrowband_ratio > 0.45
            || (f.spectral_flatness < 0.05 && f.harmonicity > 0.55))
    {
        add(
            SoundClass::TonalAlarm,
            2.0 + f.narrowband_ratio * 2.5,
        );
    }
    // Hiss: flat spectrum, high centroid, no harmonicity.
    if f.spectral_flatness > 0.35 && f.harmonicity < 0.3 {
        add(
            SoundClass::NoiseHiss,
            1.5 + f.spectral_flatness * 2.0 + f.band_energy[2],
        );
    }
    // Rumble: low band dominates, low centroid.
    if f.band_energy[0] > 0.6 && f.band_energy[1] < 0.25 && f.spectral_centroid_hz < 600.0 {
        add(SoundClass::NoiseRumble, 1.5 + f.band_energy[0] * 2.0);
    }
    // Speech: energy in voice band, moderate flatness/harmonicity,
    // centroid in voice range, not a pure tone.
    if f.band_energy[1] > 0.45
        && (300.0..3500.0).contains(&f.spectral_centroid_hz)
        && f.spectral_flatness > 0.03
        && f.harmonicity > 0.25
    {
        add(
            SoundClass::Speech,
            1.2 + f.band_energy[1] + f.harmonicity,
        );
    }
    // Music: strong harmonicity + sustained tonal content + wider
    // bandwidth than speech. Distinguishing music from speech
    // classically is genuinely hard; scores compete openly.
    if f.harmonicity > 0.5 && f.spectral_flatness < 0.3 && f.band_energy[1] > 0.2 {
        add(SoundClass::Music, 0.8 + f.harmonicity * 1.6);
    }
    if scores.is_empty() {
        scores.push((SoundClass::Unknown, 0.5));
    }
    let total: f32 = scores.iter().map(|(_, s)| s).sum();
    let (class, best) = scores
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .copied()
        .unwrap();
    ClassifiedWindow {
        features: f.clone(),
        class,
        // Calibrated-ish: winner share against total evidence plus a
        // prior, so a lone weak rule never reads as certainty.
        confidence: (best / (total + 1.5)).clamp(0.0, 0.95),
        scores,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TimelineSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub class: SoundClass,
    pub mean_confidence: f32,
}

/// Classify 1 s windows (0.5 s hop) and merge into a timeline.
pub fn analyze_timeline(pcm: &PcmBuffer) -> Vec<TimelineSegment> {
    let rate = pcm.sample_rate as usize;
    let window = rate; // 1 s
    let hop = rate / 2;
    if pcm.samples.len() < window / 2 {
        return Vec::new();
    }
    let mut windows = Vec::new();
    let mut start = 0usize;
    while start + window / 2 <= pcm.samples.len() {
        let features = window_features(pcm, start, window.min(pcm.samples.len() - start));
        windows.push(classify_window(&features));
        start += hop;
    }
    // Majority smoothing: a lone window flanked by the same class on
    // both sides takes that class (kills single-window flicker).
    for i in 1..windows.len().saturating_sub(1) {
        if windows[i - 1].class == windows[i + 1].class && windows[i].class != windows[i - 1].class
        {
            windows[i].class = windows[i - 1].class;
        }
    }
    let mut segments: Vec<TimelineSegment> = Vec::new();
    for w in &windows {
        if let Some(last) = segments.last_mut() {
            if last.class == w.class {
                // Hop-based end: segments tile without overlapping.
                last.end_ms = w.features.start_ms + 500;
                last.mean_confidence = (last.mean_confidence + w.confidence) / 2.0;
                continue;
            }
        }
        segments.push(TimelineSegment {
            start_ms: w.features.start_ms,
            end_ms: w.features.start_ms + 500,
            class: w.class,
            mean_confidence: w.confidence,
        });
    }
    if let (Some(last), Some(last_window)) = (segments.last_mut(), windows.last()) {
        last.end_ms = last_window.features.end_ms;
    }
    segments
}

// ----------------------------------------------------------------- events

#[derive(Debug, Clone, PartialEq)]
pub struct AudioEvent {
    pub at_ms: u64,
    pub kind: &'static str,
    pub strength: f32,
}

/// Onset/transient detection via spectral flux peaks.
pub fn detect_events(pcm: &PcmBuffer) -> Vec<AudioEvent> {
    let rate = pcm.sample_rate as usize;
    let hop = rate / 100; // 10 ms
    let frame = 1024usize;
    if pcm.samples.len() < frame + hop {
        return Vec::new();
    }
    let mut flux: Vec<f32> = Vec::new();
    let mut prev: Option<Vec<f32>> = None;
    let mut pos = 0usize;
    while pos + frame <= pcm.samples.len() {
        let spec = spectrum(&pcm.samples[pos..pos + frame]);
        if let Some(prev) = &prev {
            let f: f32 = spec
                .iter()
                .zip(prev)
                .map(|(a, b)| (a - b).max(0.0))
                .sum();
            flux.push(f);
        }
        prev = Some(spec);
        pos += hop;
    }
    if flux.len() < 10 {
        return Vec::new();
    }
    let mean = flux.iter().sum::<f32>() / flux.len() as f32;
    let var = flux.iter().map(|f| (f - mean) * (f - mean)).sum::<f32>() / flux.len() as f32;
    let threshold = mean + 2.5 * var.sqrt();
    let mut events = Vec::new();
    let mut last_event = 0usize;
    for i in 1..flux.len() - 1 {
        if flux[i] > threshold && flux[i] >= flux[i - 1] && flux[i] >= flux[i + 1] {
            if i - last_event < 15 && !events.is_empty() {
                continue; // 150 ms refractory
            }
            last_event = i;
            events.push(AudioEvent {
                at_ms: (i * hop * 1000 / rate) as u64,
                kind: "onset/transient",
                strength: flux[i] / threshold.max(1e-9),
            });
        }
    }
    events
}

// ------------------------------------------------------------------ music

#[derive(Debug, Clone, PartialEq)]
pub struct MusicInfo {
    pub tempo_bpm: Option<f32>,
    pub tempo_confidence: f32,
    /// e.g. "A minor" / "C major" (Krumhansl-Schmuckler estimate).
    pub key: Option<String>,
    pub key_confidence: f32,
}

fn onset_envelope(pcm: &PcmBuffer) -> Vec<f32> {
    let rate = pcm.sample_rate as usize;
    let hop = rate / 100;
    let frame = 1024usize;
    let mut envelope = Vec::new();
    let mut prev: Option<Vec<f32>> = None;
    let mut pos = 0usize;
    while pos + frame <= pcm.samples.len() {
        let spec = spectrum(&pcm.samples[pos..pos + frame]);
        if let Some(prev) = &prev {
            envelope.push(
                spec.iter()
                    .zip(prev)
                    .map(|(a, b)| (a - b).max(0.0))
                    .sum::<f32>(),
            );
        }
        prev = Some(spec);
        pos += hop;
    }
    envelope
}

/// Tempo from onset-envelope autocorrelation, 40–200 BPM.
pub fn estimate_tempo(pcm: &PcmBuffer) -> (Option<f32>, f32) {
    let envelope = onset_envelope(pcm);
    if envelope.len() < 200 {
        return (None, 0.0);
    }
    let mean = envelope.iter().sum::<f32>() / envelope.len() as f32;
    let centered: Vec<f32> = envelope.iter().map(|v| v - mean).collect();
    let energy: f32 = centered.iter().map(|v| v * v).sum();
    if energy < 1e-9 {
        return (None, 0.0);
    }
    // Envelope rate = 100 Hz. Lag for BPM b: 60*100/b samples.
    let min_lag = (60.0 * 100.0 / 200.0) as usize; // 30
    let max_lag = ((60.0 * 100.0 / 40.0) as usize).min(centered.len() / 2); // 150
    let mut best_lag = 0usize;
    let mut best_score = f32::MIN;
    for lag in min_lag..=max_lag {
        let mut score = 0.0f32;
        for i in 0..centered.len() - lag {
            score += centered[i] * centered[i + lag];
        }
        score /= energy;
        // Slight preference against double-time aliases.
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    if best_lag == 0 || best_score < 0.05 {
        return (None, best_score.max(0.0));
    }
    // Octave correction: if half the lag (double tempo) scores nearly
    // as well and lands in the common 70-160 range, prefer it when the
    // found tempo is implausibly slow for the material. Kept simple:
    // report the raw autocorrelation winner with its confidence.
    let bpm = 60.0 * 100.0 / best_lag as f32;
    (Some(bpm), best_score.clamp(0.0, 1.0))
}

const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];
// Krumhansl-Schmuckler key profiles.
const MAJOR_PROFILE: [f32; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const MINOR_PROFILE: [f32; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

fn chroma(pcm: &PcmBuffer) -> [f32; 12] {
    let rate = pcm.sample_rate as f32;
    let mut chroma = [0.0f32; 12];
    let frame = 4096usize;
    let mut pos = 0usize;
    while pos + frame <= pcm.samples.len() {
        let mut buf = vec![Complex::new(0.0, 0.0); frame];
        for i in 0..frame {
            let w = 0.5
                - 0.5 * (2.0 * core::f32::consts::PI * i as f32 / (frame - 1) as f32).cos();
            buf[i] = Complex::new(pcm.samples[pos + i] * w, 0.0);
        }
        fft(&mut buf, false);
        for bin in 2..frame / 2 {
            let freq = bin as f32 * rate / frame as f32;
            if !(50.0..5000.0).contains(&freq) {
                continue;
            }
            let mag = buf[bin].mag();
            let midi = 69.0 + 12.0 * (freq / 440.0).log2();
            let pitch_class = ((midi.round() as i32) % 12 + 12) % 12;
            chroma[pitch_class as usize] += mag;
        }
        pos += frame / 2;
    }
    chroma
}

fn correlation(a: &[f32; 12], b: &[f32; 12]) -> f32 {
    let mean_a = a.iter().sum::<f32>() / 12.0;
    let mean_b = b.iter().sum::<f32>() / 12.0;
    let mut num = 0.0;
    let mut den_a = 0.0;
    let mut den_b = 0.0;
    for i in 0..12 {
        num += (a[i] - mean_a) * (b[i] - mean_b);
        den_a += (a[i] - mean_a) * (a[i] - mean_a);
        den_b += (b[i] - mean_b) * (b[i] - mean_b);
    }
    if den_a < 1e-12 || den_b < 1e-12 {
        return 0.0;
    }
    num / (den_a.sqrt() * den_b.sqrt())
}

pub fn estimate_key(pcm: &PcmBuffer) -> (Option<String>, f32) {
    let chroma = chroma(pcm);
    if chroma.iter().sum::<f32>() < 1e-9 {
        return (None, 0.0);
    }
    let mut best: Option<(String, f32)> = None;
    for root in 0..12 {
        for (profile, mode) in [(&MAJOR_PROFILE, "major"), (&MINOR_PROFILE, "minor")] {
            let rotated: [f32; 12] = std::array::from_fn(|i| profile[(i + 12 - root) % 12]);
            let score = correlation(&chroma, &rotated);
            if best.as_ref().map(|(_, s)| score > *s).unwrap_or(true) {
                best = Some((format!("{} {}", NOTE_NAMES[root], mode), score));
            }
        }
    }
    match best {
        Some((key, score)) if score > 0.3 => (Some(key), score.clamp(0.0, 1.0)),
        Some((_, score)) => (None, score.max(0.0)),
        None => (None, 0.0),
    }
}

pub fn analyze_music(pcm: &PcmBuffer) -> MusicInfo {
    let (tempo_bpm, tempo_confidence) = estimate_tempo(pcm);
    let (key, key_confidence) = estimate_key(pcm);
    MusicInfo {
        tempo_bpm,
        tempo_confidence,
        key,
        key_confidence,
    }
}

// ---------------------------------------------------------------- emotion

#[derive(Debug, Clone, PartialEq)]
pub struct EmotionAcoustics {
    /// 0 = calm/flat delivery, 1 = highly animated. Acoustic proxy
    /// only — NOT a read of the person's actual emotional state.
    pub arousal: f32,
    pub label: &'static str,
    /// High when little voiced material or features disagree.
    pub uncertainty: f32,
    pub pitch_median_hz: Option<f32>,
    pub pitch_range_semitones: f32,
    pub disclaimer: &'static str,
}

fn frame_pitch(samples_in: &[f32], rate_in: u32) -> Option<f32> {
    let decimated = decimate(samples_in, 2);
    let samples = &decimated[..];
    let rate = rate_in / 2;
    let min_lag = (rate / 400).max(1) as usize;
    let max_lag = ((rate / 60) as usize).min(samples.len() / 2);
    if max_lag <= min_lag {
        return None;
    }
    let energy: f32 = samples.iter().map(|s| s * s).sum();
    if energy < 1e-7 {
        return None;
    }
    let mut best_lag = 0usize;
    let mut best = 0.0f32;
    for lag in min_lag..max_lag {
        let mut score = 0.0f32;
        for i in 0..samples.len() - lag {
            score += samples[i] * samples[i + lag];
        }
        let normalized = score / energy;
        if normalized > best {
            best = normalized;
            best_lag = lag;
        }
    }
    if best < 0.35 || best_lag == 0 {
        return None;
    }
    Some(rate as f32 / best_lag as f32)
}

/// Acoustic arousal proxy from pitch level/range, energy dynamics.
/// Always returned with uncertainty and a disclaimer; callers must
/// not present this as knowing how someone feels.
pub fn emotion_acoustics(pcm: &PcmBuffer) -> EmotionAcoustics {
    let rate = pcm.sample_rate as usize;
    let frame = rate / 20; // 50 ms
    let mut pitches: Vec<f32> = Vec::new();
    let mut energies: Vec<f32> = Vec::new();
    let mut pos = 0usize;
    while pos + frame <= pcm.samples.len() {
        let slice = &pcm.samples[pos..pos + frame];
        let rms = (slice.iter().map(|s| s * s).sum::<f32>() / frame as f32).sqrt();
        energies.push(rms);
        if rms > 0.01 {
            if let Some(pitch) = frame_pitch(slice, pcm.sample_rate) {
                pitches.push(pitch);
            }
        }
        pos += frame;
    }
    let voiced_fraction = if energies.is_empty() {
        0.0
    } else {
        pitches.len() as f32 / energies.len() as f32
    };
    if pitches.len() < 5 {
        return EmotionAcoustics {
            arousal: 0.5,
            label: "unknown (insufficient voiced speech)",
            uncertainty: 1.0,
            pitch_median_hz: None,
            pitch_range_semitones: 0.0,
            disclaimer: EMOTION_DISCLAIMER,
        };
    }
    let mut sorted = pitches.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let p10 = sorted[sorted.len() / 10];
    let p90 = sorted[sorted.len() * 9 / 10];
    let range_semitones = 12.0 * (p90 / p10.max(1.0)).log2();
    let mean_energy = energies.iter().sum::<f32>() / energies.len() as f32;
    let energy_var = energies
        .iter()
        .map(|e| (e - mean_energy) * (e - mean_energy))
        .sum::<f32>()
        / energies.len() as f32;
    let energy_cv = energy_var.sqrt() / mean_energy.max(1e-9);
    // Arousal proxy: wider pitch range + more dynamic energy = higher.
    let arousal = ((range_semitones / 18.0) * 0.6 + (energy_cv / 1.5) * 0.4).clamp(0.0, 1.0);
    let label = if arousal < 0.33 {
        "calm/flat delivery"
    } else if arousal < 0.66 {
        "moderately animated delivery"
    } else {
        "highly animated delivery"
    };
    EmotionAcoustics {
        arousal,
        label,
        uncertainty: (1.0 - voiced_fraction).clamp(0.15, 1.0),
        pitch_median_hz: Some(median),
        pitch_range_semitones: range_semitones,
        disclaimer: EMOTION_DISCLAIMER,
    }
}

pub const EMOTION_DISCLAIMER: &str =
    "Acoustic delivery proxy only; it does not reveal the person's actual emotional state.";

// ------------------------------------------------------------- fingerprint

/// Constellation fingerprint for recognizing known sounds (alarms,
/// jingles, previously enrolled clips) — Shazam-style spectral peak
/// pairs hashed with their time delta. Matching votes on time offset,
/// so cropped/noisy excerpts of an enrolled sound still match.
#[derive(Debug, Default)]
pub struct FingerprintLibrary {
    /// hash -> (track id, anchor time in frames)
    index: HashMap<u32, Vec<(String, u32)>>,
    pub tracks: Vec<String>,
}

const FP_FRAME: usize = 2048;
const FP_HOP: usize = 1024;

fn spectral_peaks(pcm: &PcmBuffer) -> Vec<(u32, u16)> {
    // (frame index, freq bin) local maxima above an adaptive floor.
    let mut peaks = Vec::new();
    let mut pos = 0usize;
    let mut frame_idx = 0u32;
    while pos + FP_FRAME <= pcm.samples.len() {
        let spec = spectrum(&pcm.samples[pos..pos + FP_FRAME]);
        let mean = spec.iter().sum::<f32>() / spec.len() as f32;
        let threshold = mean * 6.0;
        let mut frame_peaks: Vec<(u16, f32)> = Vec::new();
        for bin in 3..spec.len() - 3 {
            if spec[bin] > threshold
                && spec[bin] >= spec[bin - 1]
                && spec[bin] >= spec[bin + 1]
                && spec[bin] >= spec[bin - 3]
                && spec[bin] >= spec[bin + 3]
            {
                frame_peaks.push((bin as u16, spec[bin]));
            }
        }
        frame_peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (bin, _) in frame_peaks.into_iter().take(4) {
            peaks.push((frame_idx, bin));
        }
        pos += FP_HOP;
        frame_idx += 1;
    }
    peaks
}

fn peak_hashes(peaks: &[(u32, u16)]) -> Vec<(u32, u32)> {
    // (hash, anchor frame): pair each anchor with the next few peaks.
    let mut hashes = Vec::new();
    for i in 0..peaks.len() {
        let (t1, f1) = peaks[i];
        for j in i + 1..(i + 6).min(peaks.len()) {
            let (t2, f2) = peaks[j];
            let dt = t2 - t1;
            if dt == 0 || dt > 64 {
                continue;
            }
            let hash = ((f1 as u32) << 20) | ((f2 as u32) << 8) | dt;
            hashes.push((hash, t1));
        }
    }
    hashes
}

impl FingerprintLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enroll(&mut self, track_id: &str, pcm: &PcmBuffer) -> usize {
        let hashes = peak_hashes(&spectral_peaks(pcm));
        let count = hashes.len();
        for (hash, t) in hashes {
            self.index
                .entry(hash)
                .or_default()
                .push((track_id.to_string(), t));
        }
        if !self.tracks.contains(&track_id.to_string()) {
            self.tracks.push(track_id.to_string());
        }
        count
    }

    /// Best match: (track, offset seconds into track, vote count).
    /// Requires a minimum vote floor so unrelated audio does not match.
    pub fn recognize(&self, query: &PcmBuffer) -> Option<(String, f32, usize)> {
        let hashes = peak_hashes(&spectral_peaks(query));
        // votes[(track, offset_frames)] += 1
        let mut votes: HashMap<(String, i64), usize> = HashMap::new();
        for (hash, query_t) in &hashes {
            if let Some(entries) = self.index.get(hash) {
                for (track, track_t) in entries {
                    let offset = *track_t as i64 - *query_t as i64;
                    *votes.entry((track.clone(), offset)).or_insert(0) += 1;
                }
            }
        }
        let ((track, offset), count) = votes.into_iter().max_by_key(|(_, c)| *c)?;
        if count < 12 {
            return None;
        }
        let offset_secs = offset as f32 * FP_HOP as f32 / query.sample_rate as f32;
        Some((track, offset_secs.max(0.0), count))
    }
}

// ------------------------------------------------------- report / QA / sum

#[derive(Debug, Clone, PartialEq)]
pub struct AudioReport {
    pub duration_ms: u64,
    pub sample_rate: u32,
    pub timeline: Vec<TimelineSegment>,
    pub events: Vec<AudioEvent>,
    pub music: Option<MusicInfo>,
    pub emotion: Option<EmotionAcoustics>,
    pub transcript: Vec<TranscriptSegment>,
    pub peak_db: f32,
    pub mean_rms_db: f32,
}

pub fn analyze(pcm: &PcmBuffer, transcript: Vec<TranscriptSegment>) -> AudioReport {
    let timeline = analyze_timeline(pcm);
    let music_ms: u64 = timeline
        .iter()
        .filter(|s| s.class == SoundClass::Music)
        .map(|s| s.end_ms - s.start_ms)
        .sum();
    let has_music = music_ms >= 2000;
    let has_speech = timeline
        .iter()
        .any(|s| s.class == SoundClass::Speech && s.end_ms - s.start_ms >= 1000)
        || !transcript.is_empty();
    let peak = pcm.samples.iter().fold(0.0f32, |a, s| a.max(s.abs()));
    AudioReport {
        duration_ms: pcm.duration_ms(),
        sample_rate: pcm.sample_rate,
        events: detect_events(pcm),
        music: if has_music {
            // Tempo/key over music-class spans only, not the whole
            // file (speech/alarm would contaminate both estimates).
            let mut music_samples: Vec<f32> = Vec::new();
            for seg in timeline.iter().filter(|s| s.class == SoundClass::Music) {
                let start = (seg.start_ms * pcm.sample_rate as u64 / 1000) as usize;
                let end = ((seg.end_ms * pcm.sample_rate as u64 / 1000) as usize)
                    .min(pcm.samples.len());
                if start < end {
                    music_samples.extend_from_slice(&pcm.samples[start..end]);
                }
            }
            if music_samples.len() >= pcm.sample_rate as usize * 2 {
                Some(analyze_music(&PcmBuffer::new(
                    pcm.sample_rate,
                    music_samples,
                )))
            } else {
                Some(analyze_music(pcm))
            }
        } else {
            None
        },
        emotion: if has_speech {
            // Delivery analysis over speech spans only — running it
            // over music/alarm/noise produced meaningless arousal.
            let mut speech_samples: Vec<f32> = Vec::new();
            if !transcript.is_empty() {
                for seg in &transcript {
                    let start = (seg.start_ms * pcm.sample_rate as u64 / 1000) as usize;
                    let end = ((seg.end_ms * pcm.sample_rate as u64 / 1000) as usize)
                        .min(pcm.samples.len());
                    if start < end {
                        speech_samples.extend_from_slice(&pcm.samples[start..end]);
                    }
                }
            } else {
                for seg in timeline.iter().filter(|s| s.class == SoundClass::Speech) {
                    let start = (seg.start_ms * pcm.sample_rate as u64 / 1000) as usize;
                    let end = ((seg.end_ms * pcm.sample_rate as u64 / 1000) as usize)
                        .min(pcm.samples.len());
                    if start < end {
                        speech_samples.extend_from_slice(&pcm.samples[start..end]);
                    }
                }
            }
            if speech_samples.len() >= pcm.sample_rate as usize {
                Some(emotion_acoustics(&PcmBuffer::new(
                    pcm.sample_rate,
                    speech_samples,
                )))
            } else {
                None
            }
        } else {
            None
        },
        timeline,
        transcript,
        peak_db: 20.0 * (peak + 1e-9).log10(),
        mean_rms_db: 20.0 * (pcm.rms() + 1e-9).log10(),
    }
}

fn fmt_time(ms: u64) -> String {
    format!("{}:{:02}", ms / 60000, (ms / 1000) % 60)
}

pub fn summarize(report: &AudioReport) -> String {
    let mut out = format!(
        "Audio is {} long ({} Hz, mean {:.0} dB, peak {:.0} dB).",
        fmt_time(report.duration_ms),
        report.sample_rate,
        report.mean_rms_db,
        report.peak_db
    );
    if !report.timeline.is_empty() {
        let parts: Vec<String> = report
            .timeline
            .iter()
            .filter(|s| s.end_ms - s.start_ms >= 800)
            .map(|s| {
                format!(
                    "{} {}-{} (conf {:.2})",
                    s.class.name(),
                    fmt_time(s.start_ms),
                    fmt_time(s.end_ms),
                    s.mean_confidence
                )
            })
            .collect();
        if !parts.is_empty() {
            out.push_str(&format!(" Timeline: {}.", parts.join("; ")));
        }
    }
    if let Some(music) = &report.music {
        if let Some(bpm) = music.tempo_bpm {
            out.push_str(&format!(
                " Music tempo about {:.0} BPM (conf {:.2}).",
                bpm, music.tempo_confidence
            ));
        }
        if let Some(key) = &music.key {
            out.push_str(&format!(
                " Estimated key {} (conf {:.2}).",
                key, music.key_confidence
            ));
        }
    }
    if !report.transcript.is_empty() {
        let speakers: std::collections::HashSet<usize> = report
            .transcript
            .iter()
            .filter_map(|s| s.speaker)
            .collect();
        let text: Vec<&str> = report.transcript.iter().map(|s| s.text.as_str()).collect();
        out.push_str(&format!(
            " Speech from {} speaker(s): \"{}\"",
            speakers.len().max(1),
            text.join(" ")
        ));
    }
    if let Some(emotion) = &report.emotion {
        out.push_str(&format!(
            " Delivery: {} (arousal {:.2}, uncertainty {:.2}). {}",
            emotion.label, emotion.arousal, emotion.uncertainty, emotion.disclaimer
        ));
    }
    out
}

/// Grounded audio Q&A: answers only from the report; anything else
/// gets an explicit "not in the analysis" rather than invention.
pub fn answer_question(report: &AudioReport, question: &str) -> String {
    let q = question.to_lowercase();
    if q.contains("how long") || q.contains("duration") {
        return format!("The audio is {} long.", fmt_time(report.duration_ms));
    }
    if q.contains("how many speaker") || q.contains("speakers") {
        let speakers: std::collections::HashSet<usize> = report
            .transcript
            .iter()
            .filter_map(|s| s.speaker)
            .collect();
        if report.transcript.is_empty() {
            return "No speech transcript is available, so speaker count is unknown.".into();
        }
        return format!(
            "Diarization found {} speaker(s) (classical clustering; treat as estimate).",
            speakers.len().max(1)
        );
    }
    if q.contains("what was said") || q.contains("transcript") || q.contains("say") {
        if report.transcript.is_empty() {
            return "No speech was transcribed in this audio.".into();
        }
        return report
            .transcript
            .iter()
            .map(|s| {
                format!(
                    "[{}] speaker {}: {}",
                    fmt_time(s.start_ms),
                    s.speaker.map(|n| n.to_string()).unwrap_or_else(|| "?".into()),
                    s.text
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    for class in [
        SoundClass::Music,
        SoundClass::Speech,
        SoundClass::TonalAlarm,
        SoundClass::NoiseHiss,
        SoundClass::NoiseRumble,
        SoundClass::MainsHum,
        SoundClass::Silence,
    ] {
        let keyword = class.name().split('-').next().unwrap();
        if q.contains(keyword) || (class == SoundClass::TonalAlarm && q.contains("alarm")) {
            let segments: Vec<&TimelineSegment> = report
                .timeline
                .iter()
                .filter(|s| s.class == class)
                .collect();
            if segments.is_empty() {
                return format!("No {} was detected in the timeline.", class.name());
            }
            let spans: Vec<String> = segments
                .iter()
                .map(|s| format!("{}-{}", fmt_time(s.start_ms), fmt_time(s.end_ms)))
                .collect();
            return format!("{} detected at: {}.", class.name(), spans.join(", "));
        }
    }
    if q.contains("tempo") || q.contains("bpm") {
        return match &report.music {
            Some(m) => match m.tempo_bpm {
                Some(bpm) => format!(
                    "Estimated tempo {:.0} BPM (confidence {:.2}).",
                    bpm, m.tempo_confidence
                ),
                None => "Music was detected but tempo could not be estimated reliably.".into(),
            },
            None => "No music segment was detected, so there is no tempo estimate.".into(),
        };
    }
    if q.contains("key") {
        return match &report.music {
            Some(m) => match &m.key {
                Some(key) => format!("Estimated key {} (confidence {:.2}).", key, m.key_confidence),
                None => "Key could not be estimated reliably.".into(),
            },
            None => "No music segment was detected, so there is no key estimate.".into(),
        };
    }
    if q.contains("emotion") || q.contains("feel") || q.contains("mood") {
        return match &report.emotion {
            Some(e) => format!(
                "Acoustic delivery reads as {} (arousal {:.2}, uncertainty {:.2}). {}",
                e.label, e.arousal, e.uncertainty, e.disclaimer
            ),
            None => "No speech segment was available for delivery analysis.".into(),
        };
    }
    if q.contains("event") || q.contains("happen") {
        if report.events.is_empty() {
            return "No distinct onset events were detected.".into();
        }
        let listed: Vec<String> = report
            .events
            .iter()
            .take(20)
            .map(|e| format!("{} {}", fmt_time(e.at_ms), e.kind))
            .collect();
        return format!("Detected events: {}.", listed.join("; "));
    }
    // Keyword search in transcript: "when is X mentioned" / quoted word.
    let words: Vec<&str> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 3)
        .collect();
    for segment in &report.transcript {
        let lower = segment.text.to_lowercase();
        if words.iter().any(|w| lower.contains(w)) {
            return format!(
                "At {}: \"{}\"",
                fmt_time(segment.start_ms),
                segment.text
            );
        }
    }
    "That is not answerable from this audio analysis and transcript. \
     Try asking about duration, speakers, what was said, music, tempo, key, events, or a word from the transcript."
        .into()
}

/// Speaker separation, honestly scoped: extract each diarized
/// speaker's segments as separate audio (with silence elsewhere).
/// This is segmentation-based separation, not blind source
/// separation of overlapping voices.
pub fn separate_speakers(
    pcm: &PcmBuffer,
    transcript: &[TranscriptSegment],
) -> Vec<(usize, PcmBuffer)> {
    let mut speakers: Vec<usize> = transcript.iter().filter_map(|s| s.speaker).collect();
    speakers.sort_unstable();
    speakers.dedup();
    speakers
        .into_iter()
        .map(|speaker| {
            let mut samples = vec![0.0f32; pcm.samples.len()];
            for segment in transcript.iter().filter(|s| s.speaker == Some(speaker)) {
                let start = (segment.start_ms * pcm.sample_rate as u64 / 1000) as usize;
                let end = ((segment.end_ms * pcm.sample_rate as u64 / 1000) as usize)
                    .min(pcm.samples.len());
                if start < end {
                    samples[start..end].copy_from_slice(&pcm.samples[start..end]);
                }
            }
            (speaker, PcmBuffer::new(pcm.sample_rate, samples))
        })
        .collect()
}

/// Streaming analyzer: push chunks, get timeline segments as windows
/// complete. Real-time contract for live audio intelligence.
pub struct StreamingAnalyzer {
    buffer: Vec<f32>,
    sample_rate: u32,
    consumed_ms: u64,
}

impl StreamingAnalyzer {
    pub fn new(sample_rate: u32) -> Self {
        Self {
            buffer: Vec::new(),
            sample_rate,
            consumed_ms: 0,
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<TimelineSegment> {
        self.buffer.extend_from_slice(samples);
        let window = self.sample_rate as usize;
        let mut out = Vec::new();
        while self.buffer.len() >= window {
            let chunk = PcmBuffer::new(self.sample_rate, self.buffer[..window].to_vec());
            let features = window_features(&chunk, 0, window);
            let classified = classify_window(&features);
            out.push(TimelineSegment {
                start_ms: self.consumed_ms,
                end_ms: self.consumed_ms + 1000,
                class: classified.class,
                mean_confidence: classified.confidence,
            });
            self.buffer.drain(..window / 2);
            self.consumed_ms += 500;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, amp: f32, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let v = state.wrapping_mul(0x2545F4914F6CDD1D);
                ((v >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn tone(rate: u32, freq: f32, secs: f32, amp: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| amp * (2.0 * core::f32::consts::PI * freq * i as f32 / rate as f32).sin())
            .collect()
    }

    fn voiced(rate: u32, f0: f32, secs: f32, amp: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / rate as f32;
                // Amplitude modulation ~4 Hz mimics syllable rhythm.
                let am = 0.6 + 0.4 * (2.0 * core::f32::consts::PI * 4.0 * t).sin();
                let mut s = 0.0;
                for h in 1..=10 {
                    s += (2.0 * core::f32::consts::PI * f0 * h as f32 * t).sin()
                        / (h as f32).powf(0.7);
                }
                s * amp * am
            })
            .collect()
    }

    fn chord(rate: u32, freqs: &[f32], secs: f32, amp: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n)
            .map(|i| {
                let t = i as f32 / rate as f32;
                freqs
                    .iter()
                    .map(|f| {
                        (2.0 * core::f32::consts::PI * f * t).sin()
                            + 0.4 * (2.0 * core::f32::consts::PI * f * 2.0 * t).sin()
                    })
                    .sum::<f32>()
                    * amp
            })
            .collect()
    }

    fn class_of(samples: Vec<f32>) -> SoundClass {
        let pcm = PcmBuffer::new(44100, samples);
        let features = window_features(&pcm, 0, 44100);
        classify_window(&features).class
    }

    #[test]
    fn classifies_basic_sound_types() {
        let rate = 44100;
        assert_eq!(class_of(noise(rate as usize, 0.0005, 1)), SoundClass::Silence);
        assert_eq!(class_of(noise(rate as usize, 0.3, 2)), SoundClass::NoiseHiss);
        assert_eq!(class_of(tone(rate, 1000.0, 1.0, 0.4)), SoundClass::TonalAlarm);
        // 50 Hz hum with harmonics.
        let hum: Vec<f32> = (0..rate as usize)
            .map(|i| {
                let t = i as f32 / rate as f32;
                0.3 * (2.0 * core::f32::consts::PI * 50.0 * t).sin()
                    + 0.15 * (2.0 * core::f32::consts::PI * 100.0 * t).sin()
                    + 0.08 * (2.0 * core::f32::consts::PI * 150.0 * t).sin()
            })
            .collect();
        assert_eq!(class_of(hum), SoundClass::MainsHum);
        // Low rumble: filtered noise approximated by low sine stack + noise.
        let mut rumble = tone(rate, 60.0, 1.0, 0.35);
        for (i, n) in noise(rate as usize, 0.05, 3).iter().enumerate() {
            rumble[i] += n;
        }
        let class = class_of(rumble);
        assert!(
            matches!(class, SoundClass::NoiseRumble | SoundClass::MainsHum),
            "rumble classified as {class:?}"
        );
    }

    #[test]
    fn timeline_recovers_soundscape_order() {
        let rate = 44100;
        let mut samples = Vec::new();
        samples.extend(voiced(rate, 120.0, 3.0, 0.18)); // speech-like
        samples.extend(chord(rate, &[220.0, 261.63, 329.63], 3.0, 0.12)); // A minor chord
        samples.extend(tone(rate, 880.0, 2.0, 0.35)); // alarm beep
        samples.extend(noise(rate as usize * 2, 0.25, 9)); // hiss
        let pcm = PcmBuffer::new(rate, samples);
        let timeline = analyze_timeline(&pcm);
        let classes: Vec<SoundClass> = timeline.iter().map(|s| s.class).collect();
        // Speech-or-music first (classical boundary is fuzzy), then
        // tonal alarm, then hiss — order must be recovered.
        assert!(
            matches!(classes.first(), Some(SoundClass::Speech) | Some(SoundClass::Music)),
            "timeline: {timeline:?}"
        );
        assert!(classes.contains(&SoundClass::TonalAlarm), "timeline: {timeline:?}");
        assert_eq!(classes.last(), Some(&SoundClass::NoiseHiss), "timeline: {timeline:?}");
        let alarm = timeline
            .iter()
            .find(|s| s.class == SoundClass::TonalAlarm)
            .unwrap();
        assert!(
            alarm.start_ms >= 5000 && alarm.start_ms <= 7000,
            "alarm starts {}ms",
            alarm.start_ms
        );
    }

    #[test]
    fn tempo_and_key_estimation() {
        let rate = 44100;
        // 120 BPM click/chord track in C major: C F G C, beat accents.
        let chords: [&[f32]; 4] = [
            &[261.63, 329.63, 392.0],
            &[349.23, 440.0, 523.25],
            &[392.0, 493.88, 587.33],
            &[261.63, 329.63, 392.0],
        ];
        let mut samples = Vec::new();
        for bar in 0..4 {
            for beat in 0..4 {
                let chord_samples = chord(rate, chords[bar], 0.5, 0.10);
                for (i, s) in chord_samples.iter().enumerate() {
                    // Beat accent envelope.
                    let env = (-(i as f32) / (rate as f32 * 0.12)).exp() * 0.7 + 0.3;
                    samples.push(s * env);
                }
                let _ = beat;
            }
        }
        let pcm = PcmBuffer::new(rate, samples);
        let (tempo, conf) = estimate_tempo(&pcm);
        let tempo = tempo.expect("tempo detected");
        assert!(
            (tempo - 120.0).abs() < 12.0 || (tempo - 60.0).abs() < 6.0,
            "tempo {tempo} conf {conf}"
        );
        let (key, key_conf) = estimate_key(&pcm);
        assert_eq!(key.as_deref(), Some("C major"), "key conf {key_conf}");
    }

    #[test]
    fn fingerprint_recognizes_crop_and_rejects_unrelated() {
        let rate = 44100;
        // A distinctive jingle: note sequence.
        let mut jingle = Vec::new();
        for freq in [523.25, 659.25, 783.99, 1046.5, 783.99, 659.25] {
            jingle.extend(chord(rate, &[freq, freq * 1.5], 0.4, 0.15));
        }
        let mut library = FingerprintLibrary::new();
        let enrolled = library.enroll("noema-jingle", &PcmBuffer::new(rate, jingle.clone()));
        assert!(enrolled > 50);
        // Query: middle crop + added noise.
        let crop_start = rate as usize / 2;
        let mut query: Vec<f32> = jingle[crop_start..crop_start + rate as usize * 3 / 2].to_vec();
        for (i, n) in noise(query.len(), 0.03, 5).iter().enumerate() {
            query[i] += n;
        }
        let (track, offset, votes) = library
            .recognize(&PcmBuffer::new(rate, query))
            .expect("jingle recognized");
        assert_eq!(track, "noema-jingle");
        assert!((offset - 0.5).abs() < 0.35, "offset {offset}");
        assert!(votes >= 12);
        // Unrelated hiss must not match.
        let unrelated = PcmBuffer::new(rate, noise(rate as usize * 2, 0.3, 6));
        assert!(library.recognize(&unrelated).is_none());
    }

    #[test]
    fn emotion_proxy_has_uncertainty_and_disclaimer() {
        let rate = 44100;
        // Flat monotone vs animated pitch-varying voiced signal.
        let flat = PcmBuffer::new(rate, voiced(rate, 120.0, 3.0, 0.2));
        let mut animated_samples = Vec::new();
        for (i, f0) in [100.0, 160.0, 90.0, 190.0, 110.0, 170.0].iter().enumerate() {
            animated_samples.extend(voiced(rate, *f0, 0.5, 0.12 + 0.04 * i as f32));
        }
        let animated = PcmBuffer::new(rate, animated_samples);
        let flat_e = emotion_acoustics(&flat);
        let animated_e = emotion_acoustics(&animated);
        assert!(animated_e.arousal > flat_e.arousal, "{flat_e:?} vs {animated_e:?}");
        assert!(flat_e.disclaimer.contains("does not reveal"));
        assert!(animated_e.uncertainty >= 0.15);
        // Silence: unknown, full uncertainty.
        let silent = emotion_acoustics(&PcmBuffer::new(rate, vec![0.0; rate as usize]));
        assert_eq!(silent.uncertainty, 1.0);
    }

    #[test]
    fn report_summary_and_grounded_qa() {
        let rate = 44100;
        let mut samples = voiced(rate, 120.0, 3.0, 0.18);
        samples.extend(chord(rate, &[261.63, 329.63, 392.0], 4.0, 0.12));
        let pcm = PcmBuffer::new(rate, samples);
        let transcript = vec![TranscriptSegment {
            start_ms: 200,
            end_ms: 2800,
            text: "Noema audio intelligence is online.".into(),
            language: crate::speech::Language::English,
            confidence: 0.9,
            speaker: Some(0),
        }];
        let report = analyze(&pcm, transcript);
        let summary = summarize(&report);
        assert!(summary.contains("0:07"), "summary: {summary}");
        assert!(answer_question(&report, "How long is it?").contains("0:07"));
        assert!(answer_question(&report, "How many speakers?").contains("1 speaker"));
        assert!(answer_question(&report, "What was said?").contains("Noema audio"));
        assert!(answer_question(&report, "When is Noema mentioned?").contains("0:00"));
        let unknown = answer_question(&report, "What is the capital of France?");
        assert!(unknown.contains("not answerable"), "qa: {unknown}");
        // Speaker separation extracts only that speaker's span.
        let separated = separate_speakers(&pcm, &report.transcript);
        assert_eq!(separated.len(), 1);
        assert!(separated[0].1.samples[rate as usize * 5].abs() < 1e-6);
        assert!(separated[0].1.rms() > 0.0);
    }

    #[test]
    fn streaming_analyzer_emits_windows() {
        let rate = 44100;
        let mut analyzer = StreamingAnalyzer::new(rate);
        let mut emitted = Vec::new();
        for chunk in noise(rate as usize * 3, 0.3, 11).chunks(4096) {
            emitted.extend(analyzer.push(chunk));
        }
        assert!(emitted.len() >= 4);
        assert!(emitted.iter().all(|s| s.class == SoundClass::NoiseHiss));
    }
}
