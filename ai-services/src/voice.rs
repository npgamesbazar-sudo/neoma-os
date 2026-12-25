//! Phase 19C native voice generation.
//!
//! Pipeline: text normalization (numbers, abbreviations) → sentence
//! splitting → per-sentence synthesis (streaming, interruptible
//! between sentences) → pitch shift (resample + WSOLA time-stretch)
//! → pause insertion → audio sink, with voice-activity events.
//!
//! The synthesis model sits behind `TtsBackend`: the real backend is
//! a persistent Piper sidecar (offline ONNX voices, English + Nepali);
//! the mock backend is a labelled buzzer for tests. Speaking through
//! the OS requires an audio-playback grant on the 19A bus, and voice
//! cloning is consent-gated — with no cloning engine integrated,
//! because the available one (XTTS) carries a non-commercial license
//! that does not fit this OS. The gate is real; the absence is honest.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::audio::PcmBuffer;
use crate::bus::{BusError, MessageBus};
use crate::permission::Permission;
use crate::registry::ServiceId;
use crate::speech::Language;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceStyle {
    Neutral,
    /// Slower, slightly lower: explanations, reading aloud.
    Warm,
    /// Faster, slightly higher: alerts, confirmations.
    Bright,
    /// Slowest, soft pauses: accessibility, language learning.
    Calm,
}

impl VoiceStyle {
    /// (speed multiplier, pitch semitones, sentence pause ms)
    fn params(&self) -> (f32, f32, u64) {
        match self {
            Self::Neutral => (1.0, 0.0, 250),
            Self::Warm => (0.92, -1.0, 320),
            Self::Bright => (1.08, 1.0, 180),
            Self::Calm => (0.85, -0.5, 450),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VoiceDescriptor {
    pub id: &'static str,
    pub language: Language,
    pub sample_rate: u32,
    pub speakers: u32,
    pub license: &'static str,
    pub model_file: &'static str,
}

/// Voices integrated in 19C. Checksums are recorded in
/// docs/MODEL_INVENTORY.md; per-voice licenses come from each
/// voice's MODEL_CARD and must be re-verified before redistribution.
pub fn voice_catalogue() -> Vec<VoiceDescriptor> {
    vec![
        VoiceDescriptor {
            id: "en_US-ljspeech-medium",
            language: Language::English,
            sample_rate: 22050,
            speakers: 1,
            license: "public domain dataset (LJ Speech)",
            model_file: ".models/voices/en_US-ljspeech-medium.onnx",
        },
        VoiceDescriptor {
            id: "en_US-lessac-medium",
            language: Language::English,
            sample_rate: 22050,
            speakers: 1,
            license: "Blizzard 2013 LESSAC license (verify before redistribution)",
            model_file: ".models/voices/en_US-lessac-medium.onnx",
        },
        VoiceDescriptor {
            id: "ne_NP-chitwan-medium",
            language: Language::Nepali,
            sample_rate: 22050,
            speakers: 1,
            license: "CC0 dataset (OHF-Voice)",
            model_file: ".models/voices/ne_NP-chitwan-medium.onnx",
        },
        VoiceDescriptor {
            id: "ne_NP-google-medium",
            language: Language::Nepali,
            sample_rate: 22050,
            speakers: 18,
            license: "CC-BY-SA-4.0 dataset (OpenSLR 43)",
            model_file: ".models/voices/ne_NP-google-medium.onnx",
        },
    ]
}

pub fn default_voice(language: Language) -> Option<VoiceDescriptor> {
    voice_catalogue()
        .into_iter()
        .find(|v| v.language == language)
}

#[derive(Debug, Clone, PartialEq)]
pub struct SynthesisRequest {
    pub text: String,
    pub language: Language,
    pub voice_id: String,
    /// 0.5–2.0, 1.0 = natural rate.
    pub speed: f32,
    /// -6..=+6 semitones.
    pub pitch_semitones: f32,
    pub style: VoiceStyle,
}

impl SynthesisRequest {
    pub fn new(text: &str, language: Language) -> Self {
        Self {
            text: text.to_string(),
            language,
            voice_id: default_voice(language)
                .map(|v| v.id.to_string())
                .unwrap_or_default(),
            speed: 1.0,
            pitch_semitones: 0.0,
            style: VoiceStyle::Neutral,
        }
    }
}

// -------------------------------------------------------- text handling

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

fn number_to_words_en(n: u64) -> String {
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let rest = n % 10;
        return if rest == 0 {
            TENS[(n / 10) as usize].to_string()
        } else {
            format!("{}-{}", TENS[(n / 10) as usize], ONES[rest as usize])
        };
    }
    if n < 1000 {
        let rest = n % 100;
        return if rest == 0 {
            format!("{} hundred", ONES[(n / 100) as usize])
        } else {
            format!(
                "{} hundred {}",
                ONES[(n / 100) as usize],
                number_to_words_en(rest)
            )
        };
    }
    if n < 1_000_000 {
        let rest = n % 1000;
        return if rest == 0 {
            format!("{} thousand", number_to_words_en(n / 1000))
        } else {
            format!(
                "{} thousand {}",
                number_to_words_en(n / 1000),
                number_to_words_en(rest)
            )
        };
    }
    // Beyond a million, spell digits rather than guess scale words.
    n.to_string()
        .chars()
        .map(|c| ONES[c as usize - '0' as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

/// Normalize text for synthesis: expand numbers and common
/// abbreviations (English), normalize digits to Devanagari (Nepali,
/// so the phonemizer reads them as Nepali), collapse whitespace.
pub fn normalize_text(text: &str, language: Language) -> String {
    let mut out = String::with_capacity(text.len());
    match language {
        Language::Nepali => {
            for c in text.chars() {
                if c.is_ascii_digit() {
                    out.push(char::from_u32(0x0966 + (c as u32 - '0' as u32)).unwrap());
                } else {
                    out.push(c);
                }
            }
        }
        _ => {
            let abbreviations = [
                ("Dr.", "Doctor"),
                ("Mr.", "Mister"),
                ("Mrs.", "Missus"),
                ("Ms.", "Miss"),
                ("e.g.", "for example"),
                ("i.e.", "that is"),
                ("etc.", "etcetera"),
                ("vs.", "versus"),
            ];
            let mut expanded = text.to_string();
            for (abbr, full) in abbreviations {
                expanded = expanded.replace(abbr, full);
            }
            let mut chars = expanded.chars().peekable();
            while let Some(c) = chars.next() {
                if c.is_ascii_digit() {
                    let mut num = String::new();
                    num.push(c);
                    while let Some(&next) = chars.peek() {
                        if next.is_ascii_digit() {
                            num.push(next);
                            chars.next();
                        } else if next == ',' {
                            // Thousands separator only if a digit
                            // follows; "2026, room" keeps its comma.
                            let mut lookahead = chars.clone();
                            lookahead.next();
                            if lookahead.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                                chars.next();
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    // Decimal part: "3.14" -> "three point one four"
                    let mut spoken = number_to_words_en(num.parse().unwrap_or(0));
                    if chars.peek() == Some(&'.') {
                        let mut lookahead = chars.clone();
                        lookahead.next();
                        if lookahead.peek().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                            chars.next(); // consume '.'
                            spoken.push_str(" point");
                            while let Some(&d) = chars.peek() {
                                if d.is_ascii_digit() {
                                    spoken.push(' ');
                                    spoken.push_str(ONES[d as usize - '0' as usize]);
                                    chars.next();
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                    if chars.peek() == Some(&'%') {
                        chars.next();
                        spoken.push_str(" percent");
                    }
                    out.push_str(&spoken);
                } else {
                    out.push(c);
                }
            }
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Split into sentences for streaming synthesis. Handles '.', '?',
/// '!', Nepali danda '।', and does not split decimals.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        current.push(c);
        if matches!(c, '.' | '?' | '!' | '।') {
            let decimal = c == '.'
                && i > 0
                && chars[i - 1].is_ascii_digit()
                && chars.get(i + 1).map(|n| n.is_ascii_digit()).unwrap_or(false);
            let boundary = chars
                .get(i + 1)
                .map(|n| n.is_whitespace())
                .unwrap_or(true);
            if !decimal && boundary && !current.trim().is_empty() {
                sentences.push(current.trim().to_string());
                current = String::new();
            }
        }
    }
    if !current.trim().is_empty() {
        sentences.push(current.trim().to_string());
    }
    sentences
}

// ------------------------------------------------------------- pitch DSP

/// WSOLA time-stretch: change duration by `factor` (>1 = longer)
/// without changing pitch.
pub fn time_stretch(pcm: &PcmBuffer, factor: f32) -> PcmBuffer {
    if (factor - 1.0).abs() < 0.01 || pcm.samples.len() < 2048 {
        return pcm.clone();
    }
    let window_len = 1024usize;
    let synth_hop = 256usize;
    let analysis_hop = synth_hop as f32 / factor;
    let tolerance = 256usize;
    let window: Vec<f32> = (0..window_len)
        .map(|i| {
            0.5 - 0.5 * (2.0 * core::f32::consts::PI * i as f32 / (window_len - 1) as f32).cos()
        })
        .collect();
    let out_len = (pcm.samples.len() as f32 * factor) as usize + window_len;
    let mut out = vec![0.0f32; out_len];
    let mut norm = vec![0.0f32; out_len];

    let mut synth_pos = 0usize;
    let mut analysis_pos = 0.0f32;
    // Natural continuation reference for correlation search.
    let mut prev_end: Vec<f32> = Vec::new();
    while synth_pos + window_len < out_len {
        let center = analysis_pos as usize;
        let chosen = if prev_end.is_empty() || center == 0 {
            center.min(pcm.samples.len().saturating_sub(window_len))
        } else {
            // Search around center for the segment whose start best
            // continues the previous segment's tail.
            let lo = center.saturating_sub(tolerance);
            let hi = (center + tolerance).min(pcm.samples.len().saturating_sub(window_len));
            let mut best = lo;
            let mut best_score = f32::MIN;
            let overlap = window_len - synth_hop;
            let mut candidate = lo;
            while candidate <= hi {
                let mut score = 0.0f32;
                for i in 0..overlap {
                    score += prev_end[i] * pcm.samples[candidate + i];
                }
                if score > best_score {
                    best_score = score;
                    best = candidate;
                }
                candidate += 8; // coarse search is enough for pitch work
            }
            best
        };
        if chosen + window_len > pcm.samples.len() {
            break;
        }
        for i in 0..window_len {
            out[synth_pos + i] += pcm.samples[chosen + i] * window[i];
            norm[synth_pos + i] += window[i];
        }
        prev_end = pcm.samples[chosen + synth_hop..chosen + window_len].to_vec();
        synth_pos += synth_hop;
        analysis_pos += analysis_hop;
        if analysis_pos as usize + window_len >= pcm.samples.len() {
            break;
        }
    }
    let final_len = (pcm.samples.len() as f32 * factor) as usize;
    let mut samples: Vec<f32> = (0..final_len.min(out_len))
        .map(|i| {
            if norm[i] > 1e-4 {
                out[i] / norm[i]
            } else {
                0.0
            }
        })
        .collect();
    samples.resize(final_len, 0.0);
    PcmBuffer::new(pcm.sample_rate, samples)
}

/// Pitch shift by semitones, preserving duration:
/// resample (pitch + duration change) then WSOLA back to length.
pub fn pitch_shift(pcm: &PcmBuffer, semitones: f32) -> PcmBuffer {
    if semitones.abs() < 0.05 {
        return pcm.clone();
    }
    let ratio = 2f32.powf(semitones / 12.0);
    let shifted_rate = (pcm.sample_rate as f32 * ratio) as u32;
    // Interpreting samples at a higher rate raises pitch; resampling
    // back to the original rate keeps that pitch at shorter duration.
    let relabeled = PcmBuffer::new(shifted_rate, pcm.samples.clone());
    let resampled = relabeled.resample(pcm.sample_rate);
    time_stretch(&resampled, ratio)
}

// ---------------------------------------------------------------- backend

pub trait TtsBackend {
    fn name(&self) -> &str;
    fn offline(&self) -> bool;
    /// Synthesize one sentence. `speed` 1.0 = natural.
    fn synthesize(
        &mut self,
        text: &str,
        voice_id: &str,
        speed: f32,
    ) -> Result<PcmBuffer, String>;
}

/// Simulated backend: a harmonic buzz whose duration tracks text
/// length. Labelled simulated; exists so streaming/interruption/
/// turn-taking logic is testable without a model.
pub struct MockTtsBackend;

impl TtsBackend for MockTtsBackend {
    fn name(&self) -> &str {
        "mock-tts (simulated, no model)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn synthesize(
        &mut self,
        text: &str,
        _voice_id: &str,
        speed: f32,
    ) -> Result<PcmBuffer, String> {
        let rate = 22050u32;
        // ~70 ms per character at natural speed.
        let secs = (text.chars().count() as f32 * 0.07 / speed.max(0.1)).max(0.1);
        let n = (rate as f32 * secs) as usize;
        let samples = (0..n)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let envelope = ((i as f32 / n as f32) * core::f32::consts::PI).sin();
                let mut s = 0.0;
                for h in 1..=6 {
                    s += (2.0 * core::f32::consts::PI * 120.0 * h as f32 * t).sin()
                        / h as f32;
                }
                s * 0.2 * envelope
            })
            .collect();
        Ok(PcmBuffer::new(rate, samples))
    }
}

/// Real backend: persistent Piper sidecar (tools/tts_sidecar.py).
/// Frame in: u32le len + "voice_id\tspeed\n" + text.
/// Frame out: u32le len + u32le sample_rate + i16 PCM samples.
pub struct PiperBackend {
    pub command: Vec<String>,
    child: Option<std::process::Child>,
    stdin: Option<std::process::ChildStdin>,
    stdout: Option<std::process::ChildStdout>,
}

impl PiperBackend {
    pub fn new(base_dir: &std::path::Path) -> Self {
        Self {
            command: vec![
                base_dir
                    .join(".venv-speech/bin/python")
                    .to_string_lossy()
                    .into_owned(),
                base_dir
                    .join("tools/tts_sidecar.py")
                    .to_string_lossy()
                    .into_owned(),
                "--voices-dir".into(),
                base_dir
                    .join(".models/voices")
                    .to_string_lossy()
                    .into_owned(),
            ],
            child: None,
            stdin: None,
            stdout: None,
        }
    }

    fn ensure_started(&mut self) -> Result<(), String> {
        if self.child.is_some() {
            return Ok(());
        }
        let mut child = Command::new(&self.command[0])
            .args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start TTS sidecar {}: {e}", self.command[0]))?;
        self.stdin = child.stdin.take();
        self.stdout = child.stdout.take();
        self.child = Some(child);
        Ok(())
    }
}

impl Drop for PiperBackend {
    fn drop(&mut self) {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
    }
}

impl TtsBackend for PiperBackend {
    fn name(&self) -> &str {
        "piper (local ONNX voices, offline)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn synthesize(
        &mut self,
        text: &str,
        voice_id: &str,
        speed: f32,
    ) -> Result<PcmBuffer, String> {
        self.ensure_started()?;
        let payload = format!("{voice_id}\t{speed:.3}\n{text}");
        let stdin = self.stdin.as_mut().ok_or("tts sidecar stdin unavailable")?;
        stdin
            .write_all(&(payload.len() as u32).to_le_bytes())
            .and_then(|_| stdin.write_all(payload.as_bytes()))
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("writing to TTS sidecar: {e}"))?;
        let stdout = self.stdout.as_mut().ok_or("tts sidecar stdout unavailable")?;
        let mut len_buf = [0u8; 4];
        stdout
            .read_exact(&mut len_buf)
            .map_err(|e| format!("reading TTS sidecar frame: {e}"))?;
        let len = u32::from_le_bytes(len_buf) as usize;
        if len == 0 || len > 64 * 1024 * 1024 {
            return Err(format!("TTS sidecar returned invalid frame length {len}"));
        }
        let mut payload = vec![0u8; len];
        stdout
            .read_exact(&mut payload)
            .map_err(|e| format!("reading TTS audio: {e}"))?;
        if payload.len() < 4 {
            return Err("TTS sidecar frame too short".into());
        }
        let sample_rate = u32::from_le_bytes(payload[0..4].try_into().unwrap());
        if sample_rate == 0 {
            // Sidecar error frame: rest is a UTF-8 message.
            return Err(format!(
                "TTS sidecar error: {}",
                String::from_utf8_lossy(&payload[4..])
            ));
        }
        let samples = payload[4..]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
            .collect();
        Ok(PcmBuffer::new(sample_rate, samples))
    }
}

// ----------------------------------------------------------------- engine

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceEvent {
    SpeakingStarted { sentences: usize },
    SentenceStarted { index: usize, text: String },
    SentenceFinished { index: usize, duration_ms: u64 },
    Interrupted { after_sentence: usize },
    SpeakingFinished { total_ms: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakReport {
    pub sentences_total: usize,
    pub sentences_spoken: usize,
    pub total_audio_ms: u64,
    pub interrupted: bool,
}

pub struct VoiceEngine {
    pub backend: Box<dyn TtsBackend>,
}

impl VoiceEngine {
    pub fn new(backend: Box<dyn TtsBackend>) -> Self {
        Self { backend }
    }

    /// Streaming synthesis: each sentence is synthesized and handed to
    /// `sink` as soon as it is ready (first audio does not wait for
    /// the whole paragraph), with a style pause between sentences.
    /// Setting `cancel` interrupts between sentences — the barge-in
    /// path. Events drive the speaking indicator / activity feedback.
    pub fn speak(
        &mut self,
        request: &SynthesisRequest,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(PcmBuffer) -> Result<(), String>,
        events: &mut dyn FnMut(VoiceEvent),
    ) -> Result<SpeakReport, String> {
        let normalized = normalize_text(&request.text, request.language);
        let sentences = split_sentences(&normalized);
        if sentences.is_empty() {
            return Ok(SpeakReport {
                sentences_total: 0,
                sentences_spoken: 0,
                total_audio_ms: 0,
                interrupted: false,
            });
        }
        let (style_speed, style_pitch, pause_ms) = request.style.params();
        let speed = (request.speed * style_speed).clamp(0.5, 2.0);
        let pitch = (request.pitch_semitones + style_pitch).clamp(-6.0, 6.0);
        events(VoiceEvent::SpeakingStarted {
            sentences: sentences.len(),
        });
        let mut total_ms = 0u64;
        let mut spoken = 0usize;
        for (index, sentence) in sentences.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                events(VoiceEvent::Interrupted {
                    after_sentence: spoken,
                });
                return Ok(SpeakReport {
                    sentences_total: sentences.len(),
                    sentences_spoken: spoken,
                    total_audio_ms: total_ms,
                    interrupted: true,
                });
            }
            events(VoiceEvent::SentenceStarted {
                index,
                text: sentence.clone(),
            });
            let audio = self
                .backend
                .synthesize(sentence, &request.voice_id, speed)?;
            let audio = pitch_shift(&audio, pitch);
            total_ms += audio.duration_ms();
            sink(audio)?;
            spoken += 1;
            events(VoiceEvent::SentenceFinished {
                index,
                duration_ms: total_ms,
            });
            if index + 1 < sentences.len() && pause_ms > 0 {
                // Pause chunk at the voice's rate (22050 default).
                let rate = 22050u32;
                let pause = PcmBuffer::new(
                    rate,
                    vec![0.0; (rate as u64 * pause_ms / 1000) as usize],
                );
                total_ms += pause_ms;
                sink(pause)?;
            }
        }
        events(VoiceEvent::SpeakingFinished { total_ms });
        Ok(SpeakReport {
            sentences_total: sentences.len(),
            sentences_spoken: spoken,
            total_audio_ms: total_ms,
            interrupted: false,
        })
    }

    /// Convenience: synthesize everything into one buffer.
    pub fn synthesize_all(
        &mut self,
        request: &SynthesisRequest,
    ) -> Result<PcmBuffer, String> {
        let cancel = AtomicBool::new(false);
        let mut chunks: Vec<PcmBuffer> = Vec::new();
        self.speak(
            request,
            &cancel,
            &mut |chunk| {
                chunks.push(chunk);
                Ok(())
            },
            &mut |_| {},
        )?;
        let rate = chunks.first().map(|c| c.sample_rate).unwrap_or(22050);
        let mut samples = Vec::new();
        for chunk in chunks {
            let chunk = chunk.resample(rate);
            samples.extend_from_slice(&chunk.samples);
        }
        Ok(PcmBuffer::new(rate, samples))
    }
}

// ------------------------------------------------------- session + turns

/// Speaking through the OS requires an audio-playback grant for the
/// voice service (audited on the bus). Playback is not a sensor, so
/// no recording indicator — but it is never unaudited either.
pub struct SpeakingSession {
    active: bool,
}

impl SpeakingSession {
    pub fn start(bus: &mut MessageBus) -> Result<Self, BusError> {
        if !bus
            .permissions
            .check(ServiceId::Voice.code(), Permission::AudioPlayback)
        {
            bus.audit.record(
                bus.now(),
                ServiceId::Voice.code(),
                "speaking-denied",
                "voice service has no live audio-playback grant",
            );
            return Err(BusError::PermissionDenied {
                subject: ServiceId::Voice.code(),
                permission: Permission::AudioPlayback,
            });
        }
        bus.audit.record(
            bus.now(),
            ServiceId::Voice.code(),
            "speaking-started",
            "voice service speaking session started",
        );
        Ok(Self { active: true })
    }

    pub fn stop(&mut self, bus: &mut MessageBus) {
        if self.active {
            bus.audit.record(
                bus.now(),
                ServiceId::Voice.code(),
                "speaking-stopped",
                "voice service speaking session stopped",
            );
            self.active = false;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnState {
    Idle,
    Listening,
    Speaking,
    /// User barged in; assistant yields the floor.
    Interrupted,
}

/// Conversational turn-taking: who holds the floor, and barge-in.
/// When the user starts speaking while the assistant is speaking,
/// the cancel flag is set (TTS stops at the next sentence boundary)
/// and the floor passes to the user — natural interruption, not
/// talking over each other.
pub struct Conversation {
    pub state: TurnState,
    pub cancel_speech: AtomicBool,
}

impl Default for Conversation {
    fn default() -> Self {
        Self {
            state: TurnState::Idle,
            cancel_speech: AtomicBool::new(false),
        }
    }
}

impl Conversation {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn assistant_starts_speaking(&mut self) {
        self.cancel_speech.store(false, Ordering::SeqCst);
        self.state = TurnState::Speaking;
    }

    pub fn assistant_finished_speaking(&mut self) {
        if self.state == TurnState::Speaking {
            self.state = TurnState::Listening;
        }
    }

    /// VAD heard the user. Returns true if this interrupted speech.
    pub fn user_started_speaking(&mut self) -> bool {
        if self.state == TurnState::Speaking {
            self.cancel_speech.store(true, Ordering::SeqCst);
            self.state = TurnState::Interrupted;
            // Floor passes immediately; Interrupted is observable
            // until the caller acknowledges via user_turn().
            true
        } else {
            self.state = TurnState::Listening;
            false
        }
    }

    pub fn user_turn(&mut self) {
        self.state = TurnState::Listening;
    }

    pub fn end_conversation(&mut self) {
        self.cancel_speech.store(true, Ordering::SeqCst);
        self.state = TurnState::Idle;
    }
}

// ------------------------------------------------------------ clone gate

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CloneDecision {
    /// Consent verified, but no cloning engine is integrated (XTTS
    /// license is non-commercial; a permissive engine is future work).
    ConsentVerifiedEngineUnavailable,
    ConsentRequired,
    ConsentSubjectMismatch,
}

/// Voice cloning requires explicit consent from the person cloned,
/// recorded as a VoiceClone grant naming them. This gate is enforced
/// before any engine question is even asked.
pub fn authorize_voice_clone(
    bus: &MessageBus,
    requesting_service: u16,
    consent_subject: &str,
) -> CloneDecision {
    let grants = bus.permissions.live_grants();
    let mut any_clone_grant = false;
    for grant in grants {
        if grant.subject == requesting_service && grant.permission == Permission::VoiceClone {
            any_clone_grant = true;
            if grant.consent_subject.as_deref() == Some(consent_subject) {
                return CloneDecision::ConsentVerifiedEngineUnavailable;
            }
        }
    }
    if any_clone_grant {
        CloneDecision::ConsentSubjectMismatch
    } else {
        CloneDecision::ConsentRequired
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_numbers_and_abbreviations() {
        assert_eq!(
            normalize_text("Dr. Smith has 42 apples and 3.14 pies, 50% fresh.", Language::English),
            "Doctor Smith has forty-two apples and three point one four pies, fifty percent fresh."
        );
        assert_eq!(
            normalize_text("Year 2026, room 101", Language::English),
            "Year two thousand twenty-six, room one hundred one"
        );
        assert_eq!(
            normalize_text("मेरो नम्बर 123 हो", Language::Nepali),
            "मेरो नम्बर १२३ हो"
        );
    }

    #[test]
    fn sentence_splitting() {
        let s = split_sentences("Hello world. How are you? Pi is 3.14 exactly! नमस्ते। ठीक छ");
        assert_eq!(s.len(), 5);
        assert_eq!(s[2], "Pi is 3.14 exactly!");
        assert_eq!(s[3], "नमस्ते।");
    }

    fn dominant_freq(pcm: &PcmBuffer) -> f32 {
        // Autocorrelation pitch estimate.
        let x = &pcm.samples[pcm.samples.len() / 4..pcm.samples.len() / 2];
        let rate = pcm.sample_rate as f32;
        let mut best_lag = 0usize;
        let mut best = f32::MIN;
        for lag in (rate as usize / 800)..(rate as usize / 60) {
            let mut score = 0.0f32;
            for i in 0..x.len() - lag {
                score += x[i] * x[i + lag];
            }
            if score > best {
                best = score;
                best_lag = lag;
            }
        }
        rate / best_lag as f32
    }

    #[test]
    fn pitch_shift_preserves_duration_and_moves_pitch() {
        let rate = 22050;
        let samples: Vec<f32> = (0..rate as usize)
            .map(|i| {
                let t = i as f32 / rate as f32;
                0.4 * (2.0 * core::f32::consts::PI * 200.0 * t).sin()
                    + 0.2 * (2.0 * core::f32::consts::PI * 400.0 * t).sin()
            })
            .collect();
        let pcm = PcmBuffer::new(rate, samples);
        assert!((dominant_freq(&pcm) - 200.0).abs() < 15.0);
        let up = pitch_shift(&pcm, 12.0);
        assert!(
            (up.duration_ms() as i64 - pcm.duration_ms() as i64).abs() < 60,
            "duration {} vs {}",
            up.duration_ms(),
            pcm.duration_ms()
        );
        let f = dominant_freq(&up);
        assert!((f - 400.0).abs() < 40.0, "shifted freq {f}");
        let down = pitch_shift(&pcm, -12.0);
        let f = dominant_freq(&down);
        assert!((f - 100.0).abs() < 20.0, "down freq {f}");
    }

    #[test]
    fn streaming_speak_and_barge_in_interruption() {
        let mut engine = VoiceEngine::new(Box::new(MockTtsBackend));
        let request = SynthesisRequest::new(
            "First sentence here. Second sentence follows. Third one ends it.",
            Language::English,
        );
        // Full run: 3 sentences + 2 pauses = 5 chunks.
        let cancel = AtomicBool::new(false);
        let mut chunks = 0;
        let mut events = Vec::new();
        let report = engine
            .speak(
                &request,
                &cancel,
                &mut |_| {
                    chunks += 1;
                    Ok(())
                },
                &mut |e| events.push(e),
            )
            .unwrap();
        assert_eq!(report.sentences_spoken, 3);
        assert!(!report.interrupted);
        assert_eq!(chunks, 5);
        assert!(matches!(events[0], VoiceEvent::SpeakingStarted { sentences: 3 }));

        // Barge-in: cancel after first chunk lands.
        let cancel = AtomicBool::new(false);
        let mut conversation = Conversation::new();
        conversation.assistant_starts_speaking();
        let mut first = true;
        let report = engine
            .speak(
                &request,
                &cancel,
                &mut |_| {
                    if first {
                        first = false;
                        // Simulate VAD hearing the user mid-speech.
                        cancel.store(true, Ordering::SeqCst);
                    }
                    Ok(())
                },
                &mut |_| {},
            )
            .unwrap();
        assert!(report.interrupted);
        assert_eq!(report.sentences_spoken, 1);
        assert!(conversation.user_started_speaking());
        assert_eq!(conversation.state, TurnState::Interrupted);
        conversation.user_turn();
        assert_eq!(conversation.state, TurnState::Listening);
    }

    #[test]
    fn speed_changes_duration() {
        let mut engine = VoiceEngine::new(Box::new(MockTtsBackend));
        let mut slow = SynthesisRequest::new("Hello Noema, this is a test.", Language::English);
        slow.speed = 0.5;
        let mut fast = slow.clone();
        fast.speed = 2.0;
        let slow_audio = engine.synthesize_all(&slow).unwrap();
        let fast_audio = engine.synthesize_all(&fast).unwrap();
        assert!(slow_audio.duration_ms() > fast_audio.duration_ms() * 3);
    }

    #[test]
    fn speaking_gate_and_clone_consent_gate() {
        let mut bus = MessageBus::new([9u8; 32]);
        // No playback grant: cannot speak.
        assert!(SpeakingSession::start(&mut bus).is_err());
        bus.grant(
            ServiceId::Voice.code(),
            Permission::AudioPlayback,
            false,
            None,
            1000,
        )
        .unwrap();
        let mut session = SpeakingSession::start(&mut bus).unwrap();
        session.stop(&mut bus);
        assert!(bus.audit.verify_chain());

        // Cloning: no consent -> refused; wrong person -> mismatch;
        // named consent -> verified (engine honestly unavailable).
        assert_eq!(
            authorize_voice_clone(&bus, ServiceId::Voice.code(), "Sush"),
            CloneDecision::ConsentRequired
        );
        bus.grant(
            ServiceId::Voice.code(),
            Permission::VoiceClone,
            true,
            Some("Sush".to_string()),
            1000,
        )
        .unwrap();
        assert_eq!(
            authorize_voice_clone(&bus, ServiceId::Voice.code(), "Someone Else"),
            CloneDecision::ConsentSubjectMismatch
        );
        assert_eq!(
            authorize_voice_clone(&bus, ServiceId::Voice.code(), "Sush"),
            CloneDecision::ConsentVerifiedEngineUnavailable
        );
    }
}
