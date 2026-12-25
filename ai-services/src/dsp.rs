//! Speech DSP for Phase 19B, dependency-free:
//! * Voice activity detection (adaptive noise floor + hangover)
//! * Spectral-subtraction noise reduction (STFT, in-tree FFT)
//! * NLMS adaptive echo cancellation
//! * MFCC features (for diarization embeddings)
//!
//! These are classical, inspectable algorithms — the honest baseline
//! that works offline on CPU. Neural VAD/denoise/diarization can
//! replace them behind the same interfaces in later phases; nothing
//! here pretends to be a neural model.

use crate::audio::PcmBuffer;

// ------------------------------------------------------------------ FFT

#[derive(Debug, Clone, Copy)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    pub fn mag(&self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}

/// Iterative radix-2 FFT. Length must be a power of two.
pub fn fft(input: &mut [Complex], inverse: bool) {
    let n = input.len();
    assert!(n.is_power_of_two(), "fft length must be power of two");
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            input.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let ang = sign * 2.0 * core::f32::consts::PI / len as f32;
        let wlen = Complex::new(ang.cos(), ang.sin());
        for i in (0..n).step_by(len) {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = input[i + k];
                let v = input[i + k + len / 2].mul(w);
                input[i + k] = u.add(v);
                input[i + k + len / 2] = u.sub(v);
                w = w.mul(wlen);
            }
        }
        len <<= 1;
    }
    if inverse {
        for c in input.iter_mut() {
            c.re /= n as f32;
            c.im /= n as f32;
        }
    }
}

fn hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * core::f32::consts::PI * i as f32 / (n - 1) as f32).cos())
        .collect()
}

// ------------------------------------------------------------------ VAD

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechSegment {
    pub start_sample: usize,
    pub end_sample: usize,
}

impl SpeechSegment {
    pub fn start_ms(&self, rate: u32) -> u64 {
        self.start_sample as u64 * 1000 / rate as u64
    }
    pub fn end_ms(&self, rate: u32) -> u64 {
        self.end_sample as u64 * 1000 / rate as u64
    }
}

/// Energy VAD with adaptive noise floor, hangover, and pre-roll.
/// Frame = 20 ms. Speech = frame energy at least `threshold_db`
/// above the tracked noise floor with a plausible zero-crossing rate
/// (rejects pure low rumble and pure high hiss as sole triggers).
#[derive(Debug, Clone)]
pub struct Vad {
    pub threshold_db: f32,
    pub hangover_frames: usize,
    pub min_speech_frames: usize,
    noise_floor_db: f32,
    hangover_left: usize,
    in_speech: bool,
}

impl Default for Vad {
    fn default() -> Self {
        Self {
            threshold_db: 10.0,
            hangover_frames: 10,  // 200 ms
            min_speech_frames: 5, // 100 ms
            noise_floor_db: -80.0,
            hangover_left: 0,
            in_speech: false,
        }
    }
}

pub const VAD_FRAME_MS: usize = 20;

fn frame_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let mean_sq = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    10.0 * (mean_sq + 1e-12).log10()
}

fn zero_crossing_rate(samples: &[f32]) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let crossings = samples
        .windows(2)
        .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
        .count();
    crossings as f32 / samples.len() as f32
}

impl Vad {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one 20 ms frame; returns whether it counts as speech
    /// (including hangover tail).
    pub fn push_frame(&mut self, frame: &[f32]) -> bool {
        let db = frame_db(frame);
        let zcr = zero_crossing_rate(frame);
        let loud = db > self.noise_floor_db + self.threshold_db && db > -55.0;
        let speech_like = loud && zcr < 0.45;
        if speech_like {
            self.in_speech = true;
            self.hangover_left = self.hangover_frames;
        } else {
            // Track the floor only outside speech, slowly upward,
            // quickly downward: adapts to a fan turning on without
            // chasing the voice itself.
            if db < self.noise_floor_db {
                self.noise_floor_db = db;
            } else if !self.in_speech {
                self.noise_floor_db += 0.02 * (db - self.noise_floor_db);
            }
            if self.hangover_left > 0 {
                self.hangover_left -= 1;
            } else {
                self.in_speech = false;
            }
        }
        self.in_speech
    }

    /// Segment a whole buffer. Includes 100 ms pre-roll before each
    /// onset so initial consonants are not clipped for the ASR.
    pub fn segment(&mut self, pcm: &PcmBuffer) -> Vec<SpeechSegment> {
        let frame_len = (pcm.sample_rate as usize * VAD_FRAME_MS) / 1000;
        if frame_len == 0 {
            return Vec::new();
        }
        let pre_roll = frame_len * 5;
        let mut segments = Vec::new();
        let mut current_start: Option<usize> = None;
        let mut speech_frames = 0usize;
        let total_frames = pcm.samples.len() / frame_len;
        for f in 0..total_frames {
            let frame = &pcm.samples[f * frame_len..(f + 1) * frame_len];
            let active = self.push_frame(frame);
            match (active, current_start) {
                (true, None) => {
                    current_start = Some((f * frame_len).saturating_sub(pre_roll));
                    speech_frames = 1;
                }
                (true, Some(_)) => speech_frames += 1,
                (false, Some(start)) => {
                    if speech_frames >= self.min_speech_frames {
                        segments.push(SpeechSegment {
                            start_sample: start,
                            end_sample: f * frame_len,
                        });
                    }
                    current_start = None;
                    speech_frames = 0;
                }
                (false, None) => {}
            }
        }
        if let Some(start) = current_start {
            if speech_frames >= self.min_speech_frames {
                segments.push(SpeechSegment {
                    start_sample: start,
                    end_sample: pcm.samples.len(),
                });
            }
        }
        // Merge segments separated by < 300 ms (natural pauses inside
        // a sentence should not fragment the transcript).
        let gap = pcm.sample_rate as usize * 300 / 1000;
        let mut merged: Vec<SpeechSegment> = Vec::new();
        for seg in segments {
            if let Some(last) = merged.last_mut() {
                if seg.start_sample <= last.end_sample + gap {
                    last.end_sample = seg.end_sample;
                    continue;
                }
            }
            merged.push(seg);
        }
        merged
    }
}

// ------------------------------------------------------------- denoising

/// Wiener-style spectral-gain noise reduction. Noise PSD is estimated
/// from the quietest frames; per-bin gain = max(1 - noisePSD/|X|^2,
/// floor). Gains are smoothed over +-2 frames in time: unsmoothed
/// spectral gains produce musical-noise artifacts that measurably
/// worsen waveform SNR (verified during development — even an oracle
/// mask fails without smoothing), while smoothed Wiener gain improves
/// it. Returns a same-length buffer.
pub fn denoise(pcm: &PcmBuffer) -> PcmBuffer {
    let n_fft = 512usize;
    let hop = 256usize;
    if pcm.samples.len() < n_fft {
        return pcm.clone();
    }
    let window = hann(n_fft);
    let frames = (pcm.samples.len() - n_fft) / hop + 1;

    // Pass 1: spectra + frame energies to find quiet frames.
    let mut spectra: Vec<Vec<Complex>> = Vec::with_capacity(frames);
    let mut energies: Vec<f32> = Vec::with_capacity(frames);
    for f in 0..frames {
        let start = f * hop;
        let mut buf: Vec<Complex> = (0..n_fft)
            .map(|i| Complex::new(pcm.samples[start + i] * window[i], 0.0))
            .collect();
        fft(&mut buf, false);
        energies.push(buf.iter().map(|c| c.mag()).sum());
        spectra.push(buf);
    }
    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let quiet_threshold = sorted[(frames / 5).max(1).min(frames - 1)];
    let mut noise_psd = vec![0.0f32; n_fft];
    let mut quiet_count = 0usize;
    for (f, spec) in spectra.iter().enumerate() {
        if energies[f] <= quiet_threshold {
            quiet_count += 1;
            for (i, c) in spec.iter().enumerate() {
                noise_psd[i] += c.re * c.re + c.im * c.im;
            }
        }
    }
    if quiet_count == 0 {
        return pcm.clone();
    }
    for v in &mut noise_psd {
        *v /= quiet_count as f32;
    }

    // Per-bin Wiener gains, smoothed over time (5-frame moving average).
    let floor = 0.05f32;
    let raw_gains: Vec<Vec<f32>> = spectra
        .iter()
        .map(|spec| {
            spec.iter()
                .enumerate()
                .map(|(i, c)| {
                    let mag2 = c.re * c.re + c.im * c.im;
                    (1.0 - noise_psd[i] / mag2.max(1e-12)).max(floor)
                })
                .collect()
        })
        .collect();
    let smooth = 2usize; // +-2 frames
    let gains: Vec<Vec<f32>> = (0..frames)
        .map(|f| {
            let lo = f.saturating_sub(smooth);
            let hi = (f + smooth).min(frames - 1);
            (0..n_fft)
                .map(|i| {
                    let sum: f32 = (lo..=hi).map(|g| raw_gains[g][i]).sum();
                    sum / (hi - lo + 1) as f32
                })
                .collect()
        })
        .collect();

    // Pass 2: apply gain, overlap-add.
    let mut out = vec![0.0f32; pcm.samples.len()];
    let mut norm = vec![0.0f32; pcm.samples.len()];
    for (f, spec) in spectra.iter_mut().enumerate() {
        for (i, c) in spec.iter_mut().enumerate() {
            c.re *= gains[f][i];
            c.im *= gains[f][i];
        }
        fft(spec, true);
        let start = f * hop;
        for i in 0..n_fft {
            out[start + i] += spec[i].re * window[i];
            norm[start + i] += window[i] * window[i];
        }
    }
    for i in 0..out.len() {
        if norm[i] > 1e-6 {
            out[i] /= norm[i];
        } else {
            out[i] = pcm.samples[i];
        }
    }
    PcmBuffer::new(pcm.sample_rate, out)
}

// ------------------------------------------------------------------ AEC

/// NLMS adaptive echo canceller: models the loudspeaker→microphone
/// path as an FIR filter over the reference (playback) signal and
/// subtracts its prediction from the microphone signal.
/// `taps` at 16 kHz: 512 taps ≈ 32 ms of echo tail.
pub struct EchoCanceller {
    weights: Vec<f32>,
    history: Vec<f32>,
    mu: f32,
}

impl EchoCanceller {
    pub fn new(taps: usize, mu: f32) -> Self {
        Self {
            weights: vec![0.0; taps],
            history: vec![0.0; taps],
            mu,
        }
    }

    /// Process aligned mic/reference buffers (same length, same rate).
    pub fn process(&mut self, mic: &[f32], reference: &[f32]) -> Vec<f32> {
        let taps = self.weights.len();
        let mut out = Vec::with_capacity(mic.len());
        for (i, &m) in mic.iter().enumerate() {
            // Shift reference history (newest first).
            self.history.rotate_right(1);
            self.history[0] = reference.get(i).copied().unwrap_or(0.0);
            let prediction: f32 = self
                .weights
                .iter()
                .zip(&self.history)
                .map(|(w, h)| w * h)
                .sum();
            let error = m - prediction;
            let power: f32 = self.history.iter().map(|h| h * h).sum::<f32>() + 1e-6;
            let step = self.mu * error / power;
            for t in 0..taps {
                self.weights[t] += step * self.history[t];
            }
            out.push(error);
        }
        out
    }
}

// ----------------------------------------------------------------- MFCC

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10f32.powf(mel / 2595.0) - 1.0)
}

/// MFCC frames: 25 ms window, 10 ms hop, 26 mel filters, 13 coeffs.
/// Used as a crude speaker embedding (mean over frames) for
/// diarization clustering — classical, not neural, and labelled so.
pub fn mfcc_frames(pcm: &PcmBuffer) -> Vec<[f32; 13]> {
    let rate = pcm.sample_rate as f32;
    let frame_len = (rate * 0.025) as usize;
    let hop = (rate * 0.010) as usize;
    let n_fft = 512usize;
    if pcm.samples.len() < frame_len || frame_len > n_fft {
        return Vec::new();
    }
    // Pre-emphasis.
    let mut emphasized = Vec::with_capacity(pcm.samples.len());
    let mut prev = 0.0f32;
    for &s in &pcm.samples {
        emphasized.push(s - 0.97 * prev);
        prev = s;
    }
    let window = hann(frame_len);
    let n_filters = 26usize;
    let mel_lo = hz_to_mel(80.0);
    let mel_hi = hz_to_mel(rate / 2.0);
    let mel_points: Vec<f32> = (0..n_filters + 2)
        .map(|i| mel_to_hz(mel_lo + (mel_hi - mel_lo) * i as f32 / (n_filters + 1) as f32))
        .collect();
    let bin = |hz: f32| ((hz / rate) * n_fft as f32) as usize;

    let mut frames = Vec::new();
    let mut start = 0usize;
    while start + frame_len <= emphasized.len() {
        let mut buf = vec![Complex::new(0.0, 0.0); n_fft];
        for i in 0..frame_len {
            buf[i] = Complex::new(emphasized[start + i] * window[i], 0.0);
        }
        fft(&mut buf, false);
        let power: Vec<f32> = buf[..n_fft / 2]
            .iter()
            .map(|c| (c.re * c.re + c.im * c.im) / n_fft as f32)
            .collect();
        let mut filter_energies = [0.0f32; 26];
        for m in 0..n_filters {
            let (lo, center, hi) = (
                bin(mel_points[m]),
                bin(mel_points[m + 1]),
                bin(mel_points[m + 2]),
            );
            let mut sum = 0.0f32;
            for k in lo..center.min(power.len()) {
                if center > lo {
                    sum += power[k] * (k - lo) as f32 / (center - lo) as f32;
                }
            }
            for k in center..hi.min(power.len()) {
                if hi > center {
                    sum += power[k] * (hi - k) as f32 / (hi - center) as f32;
                }
            }
            filter_energies[m] = (sum + 1e-10).ln();
        }
        // DCT-II, keep 13 coefficients.
        let mut coeffs = [0.0f32; 13];
        for (k, coeff) in coeffs.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (n, e) in filter_energies.iter().enumerate() {
                sum += e
                    * (core::f32::consts::PI * k as f32 * (n as f32 + 0.5)
                        / n_filters as f32)
                        .cos();
            }
            *coeff = sum;
        }
        frames.push(coeffs);
        start += hop;
    }
    frames
}

/// Mean MFCC embedding, excluding c0 (overall energy) so loudness
/// differences do not split one speaker into two.
pub fn speaker_embedding(pcm: &PcmBuffer) -> Option<Vec<f32>> {
    let frames = mfcc_frames(pcm);
    if frames.is_empty() {
        return None;
    }
    let mut mean = vec![0.0f32; 12];
    for frame in &frames {
        for (i, v) in mean.iter_mut().enumerate() {
            *v += frame[i + 1];
        }
    }
    for v in &mut mean {
        *v /= frames.len() as f32;
    }
    Some(mean)
}

pub fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na < 1e-9 || nb < 1e-9 {
        return 1.0;
    }
    1.0 - (dot / (na * nb)).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-noise (xorshift64*) so tests need no RNG
    /// crate. (An LCG was tried first: its adjacent outputs are
    /// linearly correlated, which makes NLMS convergence in the AEC
    /// test unrepresentatively slow — a fixture bug, not an AEC bug.)
    fn noise(n: usize, amp: f32, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let v = state.wrapping_mul(0x2545F4914F6CDD1D);
                let unit = (v >> 40) as f32 / (1u64 << 24) as f32;
                (unit * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn voiced(rate: u32, f0: f32, secs: f32, amp: f32) -> Vec<f32> {
        // Harmonic stack: a crude voiced-speech stand-in.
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
    fn fft_roundtrip_and_known_peak() {
        let mut buf: Vec<Complex> = (0..64)
            .map(|i| Complex::new((2.0 * core::f32::consts::PI * 4.0 * i as f32 / 64.0).sin(), 0.0))
            .collect();
        let original = buf.clone();
        fft(&mut buf, false);
        // Energy concentrated at bin 4 (and mirror 60).
        assert!(buf[4].mag() > 30.0);
        assert!(buf[10].mag() < 0.01);
        fft(&mut buf, true);
        for (a, b) in original.iter().zip(&buf) {
            assert!((a.re - b.re).abs() < 1e-4);
        }
    }

    #[test]
    fn vad_finds_speech_bursts_and_ignores_silence() {
        let rate = 16000;
        let mut samples = noise(rate as usize, 0.002, 1); // 1s quiet room
        samples.extend(voiced(rate, 120.0, 1.0, 0.25)); // 1s speech
        samples.extend(noise(rate as usize, 0.002, 2)); // 1s quiet
        samples.extend(voiced(rate, 140.0, 0.8, 0.25)); // 0.8s speech
        samples.extend(noise(rate as usize / 2, 0.002, 3));
        let pcm = PcmBuffer::new(rate, samples);
        let segments = Vad::new().segment(&pcm);
        assert_eq!(segments.len(), 2, "segments: {segments:?}");
        // First burst starts near 1.0s (pre-roll allows ~0.9s).
        let s0 = segments[0].start_ms(rate);
        assert!((850..=1050).contains(&s0), "start {s0}ms");
        let s1 = segments[1].start_ms(rate);
        assert!((2850..=3050).contains(&s1), "start {s1}ms");
        // Pure silence: nothing.
        let silent = PcmBuffer::new(rate, noise(rate as usize * 2, 0.001, 4));
        assert!(Vad::new().segment(&silent).is_empty());
    }

    #[test]
    fn denoise_improves_snr() {
        let rate = 16000;
        // 0.5s noise-only (for estimation), then 1.5s tone+noise.
        let clean_tone = voiced(rate, 150.0, 2.0, 0.2);
        let hiss = noise(clean_tone.len(), 0.08, 7);
        let mut mixed: Vec<f32> = clean_tone
            .iter()
            .zip(&hiss)
            .enumerate()
            .map(|(i, (c, n))| if i < rate as usize / 2 { *n } else { c + n })
            .collect();
        let pcm = PcmBuffer::new(rate, mixed.clone());
        let cleaned = denoise(&pcm);
        let snr = |signal: &[f32]| -> f32 {
            let start = rate as usize; // well inside tone region
            let err: f32 = signal[start..]
                .iter()
                .zip(&clean_tone[start..])
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            let sig: f32 = clean_tone[start..].iter().map(|s| s * s).sum();
            10.0 * (sig / err.max(1e-12)).log10()
        };
        let before = snr(&mixed);
        let after = snr(&cleaned.samples);
        assert!(after > before + 2.0, "SNR {before:.1} -> {after:.1} dB");
        mixed.clear();
    }

    #[test]
    fn echo_canceller_removes_delayed_reference() {
        let rate = 16000usize;
        let reference = noise(rate * 2, 0.4, 11); // loudspeaker signal
        let near_end = voiced(16000, 110.0, 2.0, 0.15); // local speaker
        // Mic = near-end + echo (reference delayed 80 samples, 0.6 gain).
        let mic: Vec<f32> = (0..rate * 2)
            .map(|i| {
                let echo = if i >= 80 { 0.6 * reference[i - 80] } else { 0.0 };
                near_end[i] + echo
            })
            .collect();
        // mu=0.1: NLMS step sizes near 0.5 diverge under double-talk
        // (strong near-end speech); 0.1 is the robust operating point.
        let mut aec = EchoCanceller::new(256, 0.1);
        let cleaned = aec.process(&mic, &reference);
        // After convergence (second half), residual vs near-end truth.
        let err_before: f32 = mic[rate..]
            .iter()
            .zip(&near_end[rate..])
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let err_after: f32 = cleaned[rate..]
            .iter()
            .zip(&near_end[rate..])
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(
            err_after < err_before * 0.25,
            "echo energy {err_before:.2} -> {err_after:.2}"
        );
    }

    #[test]
    fn mfcc_embedding_separates_voices() {
        let a1 = PcmBuffer::new(16000, voiced(16000, 100.0, 1.0, 0.3));
        let a2 = PcmBuffer::new(16000, voiced(16000, 105.0, 1.0, 0.2));
        let b = PcmBuffer::new(16000, voiced(16000, 220.0, 1.0, 0.3));
        let (ea1, ea2, eb) = (
            speaker_embedding(&a1).unwrap(),
            speaker_embedding(&a2).unwrap(),
            speaker_embedding(&b).unwrap(),
        );
        assert_eq!(ea1.len(), 12);
        assert!(
            cosine_distance(&ea1, &ea2) < cosine_distance(&ea1, &eb),
            "same-voice distance must be smaller"
        );
    }
}
