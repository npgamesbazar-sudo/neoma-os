//! Phase 19B speech recognition service layer.
//!
//! Pipeline: microphone/file source → (AEC) → denoise → VAD
//! segmentation → ASR backend per segment → punctuation restoration →
//! language identification → speaker diarization → transcript
//! segments with confidence, streamed as they complete.
//!
//! The ASR model itself sits behind `AsrBackend`: the real backend is
//! a local faster-whisper sidecar (multilingual Whisper, English +
//! Nepali, fully offline after model download); the mock backend
//! exists for unit tests and is labelled simulated everywhere it
//! appears. Microphone capture is behind `MicSource` and a listening
//! session cannot start without a live microphone grant on the 19A
//! bus — the indicator lights for exactly the session's lifetime.

use std::io::{Read, Write};
use std::process::{Command, Stdio};

use crate::audio::{write_wav, PcmBuffer};
use crate::bus::{BusError, MessageBus};
use crate::dsp::{cosine_distance, denoise, speaker_embedding, Vad};
use crate::permission::Permission;
use crate::registry::ServiceId;

pub const ASR_SAMPLE_RATE: u32 = 16000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    English,
    Nepali,
    Unknown,
}

impl Language {
    pub fn code(&self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Nepali => "ne",
            Self::Unknown => "unknown",
        }
    }
    pub fn from_code(code: &str) -> Self {
        match code {
            "en" => Self::English,
            "ne" => Self::Nepali,
            _ => Self::Unknown,
        }
    }
}

/// Script-based language identification for transcript text:
/// Devanagari-dominant → Nepali, Latin-dominant → English.
/// (Acoustic LID is the backend's job; this cross-checks its output.)
pub fn detect_language_from_text(text: &str) -> Language {
    let mut devanagari = 0usize;
    let mut latin = 0usize;
    for c in text.chars() {
        if ('\u{0900}'..='\u{097F}').contains(&c) {
            devanagari += 1;
        } else if c.is_ascii_alphabetic() {
            latin += 1;
        }
    }
    if devanagari == 0 && latin == 0 {
        Language::Unknown
    } else if devanagari >= latin {
        Language::Nepali
    } else {
        Language::English
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub language: Language,
    /// 0.0–1.0. Backend-reported; never fabricated by the pipeline.
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub language: Language,
    pub confidence: f32,
    /// Diarization label (0, 1, 2… in order of first appearance).
    pub speaker: Option<usize>,
}

/// An ASR engine. Implementations must state honestly whether they
/// run offline and what they are (`name` is shown to the user).
pub trait AsrBackend {
    fn name(&self) -> &str;
    fn offline(&self) -> bool;
    /// Transcribe 16 kHz mono audio. `hint` = expected language, if
    /// the user configured one; None = automatic detection.
    fn transcribe(
        &mut self,
        pcm: &PcmBuffer,
        hint: Option<Language>,
    ) -> Result<Vec<RawSegment>, String>;
}

/// Simulated backend for tests and UI development. Its output is
/// labelled simulated in the text itself so it can never be mistaken
/// for a real transcript.
pub struct MockBackend {
    pub canned_text: String,
}

impl Default for MockBackend {
    fn default() -> Self {
        Self {
            canned_text: "[simulated transcript]".to_string(),
        }
    }
}

impl AsrBackend for MockBackend {
    fn name(&self) -> &str {
        "mock-asr (simulated, no model)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn transcribe(
        &mut self,
        pcm: &PcmBuffer,
        hint: Option<Language>,
    ) -> Result<Vec<RawSegment>, String> {
        Ok(vec![RawSegment {
            start_ms: 0,
            end_ms: pcm.duration_ms(),
            text: self.canned_text.clone(),
            language: hint.unwrap_or(Language::English),
            confidence: 0.5, // arbitrary placeholder; text is labelled simulated
            // (0.0 would be dropped by the pipeline hallucination filter)
        }])
    }
}

/// Real backend: a persistent local Python sidecar
/// (tools/asr_sidecar.py) running faster-whisper. The model loads
/// once and stays resident — reloading per segment pushed real-time
/// factor above 1.0 in testing. Frames: u32le length + 2-byte
/// language code + WAV; replies are JSON lines terminated by
/// {"done": true}. No network at inference time; the model is a
/// local, checksum-recorded file (Phase 19J manages it).
pub struct SubprocessBackend {
    pub command: Vec<String>,
    pub display_name: String,
    child: Option<std::process::Child>,
    stdin: Option<std::process::ChildStdin>,
    stdout: Option<std::io::BufReader<std::process::ChildStdout>>,
}

impl SubprocessBackend {
    /// The in-tree sidecar with the project venv, if present.
    pub fn faster_whisper(base_dir: &std::path::Path, model: &str) -> Self {
        Self {
            command: vec![
                base_dir
                    .join(".venv-speech/bin/python")
                    .to_string_lossy()
                    .into_owned(),
                base_dir
                    .join("tools/asr_sidecar.py")
                    .to_string_lossy()
                    .into_owned(),
                "--model".into(),
                model.into(),
                "--model-dir".into(),
                base_dir.join(".models").to_string_lossy().into_owned(),
            ],
            display_name: format!("faster-whisper/{model} (local, offline)"),
            child: None,
            stdin: None,
            stdout: None,
        }
    }

    fn ensure_started(&mut self) -> Result<(), String> {
        if self.child.is_some() {
            return Ok(());
        }
        if self.command.is_empty() {
            return Err("empty ASR sidecar command".into());
        }
        let mut child = Command::new(&self.command[0])
            .args(&self.command[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start ASR sidecar {}: {e}", self.command[0]))?;
        self.stdin = child.stdin.take();
        self.stdout = child
            .stdout
            .take()
            .map(std::io::BufReader::new);
        self.child = Some(child);
        Ok(())
    }
}

impl Drop for SubprocessBackend {
    fn drop(&mut self) {
        // Closing stdin is the sidecar's clean-exit signal.
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let _ = child.wait();
        }
    }
}

impl AsrBackend for SubprocessBackend {
    fn name(&self) -> &str {
        &self.display_name
    }
    fn offline(&self) -> bool {
        true
    }
    fn transcribe(
        &mut self,
        pcm: &PcmBuffer,
        hint: Option<Language>,
    ) -> Result<Vec<RawSegment>, String> {
        use std::io::BufRead;
        self.ensure_started()?;
        let lang = match hint {
            Some(Language::English) => "en",
            Some(Language::Nepali) => "ne",
            _ => "--",
        };
        let wav = write_wav(pcm);
        let payload_len = (2 + wav.len()) as u32;
        let stdin = self.stdin.as_mut().ok_or("sidecar stdin unavailable")?;
        stdin
            .write_all(&payload_len.to_le_bytes())
            .and_then(|_| stdin.write_all(lang.as_bytes()))
            .and_then(|_| stdin.write_all(&wav))
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("writing frame to ASR sidecar: {e}"))?;
        let stdout = self.stdout.as_mut().ok_or("sidecar stdout unavailable")?;
        let mut lines = String::new();
        loop {
            let mut line = String::new();
            let read = stdout
                .read_line(&mut line)
                .map_err(|e| format!("reading ASR sidecar output: {e}"))?;
            if read == 0 {
                return Err("ASR sidecar exited unexpectedly".into());
            }
            if line.contains("\"done\"") {
                break;
            }
            lines.push_str(&line);
        }
        Ok(parse_sidecar_jsonl(&lines))
    }
}

/// Parse the sidecar's JSON-lines output. A tiny field extractor is
/// enough for our own fixed schema and avoids a JSON dependency;
/// malformed lines are skipped, never guessed at.
pub fn parse_sidecar_jsonl(text: &str) -> Vec<RawSegment> {
    fn number(line: &str, key: &str) -> Option<f64> {
        let at = line.find(&format!("\"{key}\""))? + key.len() + 2;
        let rest = line[at..].trim_start_matches([':', ' ']);
        let end = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
            .unwrap_or(rest.len());
        rest[..end].parse().ok()
    }
    fn string(line: &str, key: &str) -> Option<String> {
        let at = line.find(&format!("\"{key}\""))? + key.len() + 2;
        let rest = line[at..].trim_start_matches([':', ' ']);
        let rest = rest.strip_prefix('"')?;
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => return Some(out),
                '\\' => match chars.next()? {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).collect();
                        let code = u32::from_str_radix(&hex, 16).ok()?;
                        out.push(char::from_u32(code)?);
                    }
                    other => out.push(other),
                },
                c => out.push(c),
            }
        }
        None
    }
    text.lines()
        .filter_map(|line| {
            let text = string(line, "text")?;
            if text.trim().is_empty() {
                return None;
            }
            Some(RawSegment {
                start_ms: (number(line, "start")? * 1000.0) as u64,
                end_ms: (number(line, "end")? * 1000.0) as u64,
                text: text.trim().to_string(),
                language: Language::from_code(&string(line, "language").unwrap_or_default()),
                confidence: number(line, "confidence").unwrap_or(0.0) as f32,
            })
        })
        .collect()
}

/// Rule-based punctuation restoration + capitalization. Whisper-class
/// models already punctuate; this normalizes mock/other backends and
/// guarantees sentence-final punctuation. Nepali text gets the danda
/// (।) when it has no terminal punctuation.
pub fn restore_punctuation(text: &str, language: Language) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len() + 1);
    let mut chars = trimmed.chars();
    if let Some(first) = chars.next() {
        out.extend(first.to_uppercase());
        out.push_str(chars.as_str());
    }
    // A trailing comma/semicolon is not sentence-final punctuation;
    // replace it rather than producing ",.".
    while out.ends_with([',', ';', ':']) {
        out.pop();
    }
    let last = out.chars().last().unwrap();
    if !matches!(last, '.' | '?' | '!' | '।' | '…') {
        let first_word = trimmed
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_lowercase();
        let question_starters = [
            "what", "where", "when", "why", "who", "whom", "whose", "which", "how", "can",
            "could", "would", "should", "is", "are", "do", "does", "did", "will",
        ];
        if language == Language::Nepali {
            out.push('।');
        } else if question_starters.contains(&first_word.as_str()) {
            out.push('?');
        } else {
            out.push('.');
        }
    }
    out
}

/// Assign speaker labels by clustering MFCC embeddings of each
/// segment's audio. Classical clustering with a fixed cosine-distance
/// threshold — honest baseline, not neural diarization. Segments too
/// short to embed keep `None` rather than a guessed speaker.
pub fn diarize(segments: &mut [TranscriptSegment], pcm16k: &PcmBuffer) {
    const THRESHOLD: f32 = 0.35;
    let mut centroids: Vec<Vec<f32>> = Vec::new();
    for seg in segments.iter_mut() {
        if seg.end_ms.saturating_sub(seg.start_ms) < 400 {
            continue;
        }
        let slice = pcm16k.slice_ms(seg.start_ms, seg.end_ms);
        let Some(embedding) = speaker_embedding(&slice) else {
            continue;
        };
        let mut best: Option<(usize, f32)> = None;
        for (i, centroid) in centroids.iter().enumerate() {
            let d = cosine_distance(&embedding, centroid);
            if best.map(|(_, bd)| d < bd).unwrap_or(true) {
                best = Some((i, d));
            }
        }
        match best {
            Some((i, d)) if d < THRESHOLD => {
                seg.speaker = Some(i);
                // Slow centroid adaptation toward this segment.
                for (c, e) in centroids[i].iter_mut().zip(&embedding) {
                    *c = *c * 0.8 + e * 0.2;
                }
            }
            _ => {
                seg.speaker = Some(centroids.len());
                centroids.push(embedding);
            }
        }
    }
}

pub struct SpeechPipeline {
    pub backend: Box<dyn AsrBackend>,
    pub denoise_enabled: bool,
    pub language_hint: Option<Language>,
}

impl SpeechPipeline {
    pub fn new(backend: Box<dyn AsrBackend>) -> Self {
        Self {
            backend,
            denoise_enabled: true,
            language_hint: None,
        }
    }

    /// Full offline transcription of a buffer: resample → denoise →
    /// VAD → per-segment ASR → punctuation/LID → diarization.
    /// Silence yields an empty transcript, never invented words.
    pub fn transcribe(&mut self, input: &PcmBuffer) -> Result<Vec<TranscriptSegment>, String> {
        let pcm = input.resample(ASR_SAMPLE_RATE);
        let pcm = if self.denoise_enabled {
            denoise(&pcm)
        } else {
            pcm
        };
        // Cap ASR chunk length at 20 s: very long VAD segments (music
        // intros, continuous speech) degrade Whisper-class decoding
        // and latency; splitting at fixed bounds is the honest fix
        // until word-level streaming lands.
        let max_chunk = ASR_SAMPLE_RATE as usize * 20;
        let mut speech = Vec::new();
        for seg in Vad::new().segment(&pcm) {
            let mut start = seg.start_sample;
            while seg.end_sample - start > max_chunk {
                speech.push(crate::dsp::SpeechSegment {
                    start_sample: start,
                    end_sample: start + max_chunk,
                });
                start += max_chunk;
            }
            speech.push(crate::dsp::SpeechSegment {
                start_sample: start,
                end_sample: seg.end_sample,
            });
        }
        if speech.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: Vec<TranscriptSegment> = Vec::new();
        for seg in speech {
            let slice = PcmBuffer::new(
                ASR_SAMPLE_RATE,
                pcm.samples[seg.start_sample..seg.end_sample].to_vec(),
            );
            let offset_ms = seg.start_ms(ASR_SAMPLE_RATE);
            for raw in self.backend.transcribe(&slice, self.language_hint)? {
                // Hallucination filter: punctuation-only or near-zero
                // confidence output on non-speech (music, noise) is
                // dropped, never presented as words someone said.
                let has_words = raw.text.chars().any(|c| c.is_alphanumeric());
                if !has_words || raw.confidence < 0.05 {
                    continue;
                }
                // Cross-check backend language with script evidence;
                // Devanagari text is Nepali regardless of a wrong tag.
                let script_lang = detect_language_from_text(&raw.text);
                let language = if script_lang == Language::Nepali {
                    Language::Nepali
                } else if raw.language != Language::Unknown {
                    raw.language
                } else {
                    script_lang
                };
                out.push(TranscriptSegment {
                    start_ms: offset_ms + raw.start_ms,
                    end_ms: (offset_ms + raw.end_ms).min(pcm.duration_ms()),
                    text: restore_punctuation(&raw.text, language),
                    language,
                    confidence: raw.confidence.clamp(0.0, 1.0),
                    speaker: None,
                });
            }
        }
        diarize(&mut out, &pcm);
        Ok(out)
    }
}

// ------------------------------------------------------------ microphone

/// A source of microphone audio. Real hardware arrives through the
/// ALSA source on Linux today and a kernel driver later; file and
/// simulated sources exist for development and are labelled as such.
pub trait MicSource {
    fn describe(&self) -> String;
    fn is_real_hardware(&self) -> bool;
    /// Read up to `max_samples` at 16 kHz mono. Empty = end of stream.
    fn read_chunk(&mut self, max_samples: usize) -> Result<Vec<f32>, String>;
}

/// Plays a WAV file as if it were the microphone (development/tests).
pub struct FileMicSource {
    pcm: PcmBuffer,
    pos: usize,
    pub path_label: String,
}

impl FileMicSource {
    pub fn new(pcm: PcmBuffer, path_label: String) -> Self {
        Self {
            pcm: pcm.resample(ASR_SAMPLE_RATE),
            pos: 0,
            path_label,
        }
    }
}

impl MicSource for FileMicSource {
    fn describe(&self) -> String {
        format!("file source (simulated microphone): {}", self.path_label)
    }
    fn is_real_hardware(&self) -> bool {
        false
    }
    fn read_chunk(&mut self, max_samples: usize) -> Result<Vec<f32>, String> {
        let end = (self.pos + max_samples).min(self.pcm.samples.len());
        let chunk = self.pcm.samples[self.pos..end].to_vec();
        self.pos = end;
        Ok(chunk)
    }
}

/// Real microphone via ALSA `arecord` (Linux). Implemented for real
/// hardware; in this VM there is no /dev/snd, so it is NOT tested
/// here and must not be reported as hardware-verified.
pub struct AlsaMicSource {
    child: Option<std::process::Child>,
    pub device: String,
}

impl AlsaMicSource {
    pub fn new(device: &str) -> Self {
        Self {
            child: None,
            device: device.to_string(),
        }
    }
    fn ensure_started(&mut self) -> Result<(), String> {
        if self.child.is_none() {
            let child = Command::new("arecord")
                .args([
                    "-D", &self.device, "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .map_err(|e| format!("cannot start arecord (ALSA): {e}"))?;
            self.child = Some(child);
        }
        Ok(())
    }
}

impl MicSource for AlsaMicSource {
    fn describe(&self) -> String {
        format!("ALSA microphone {}", self.device)
    }
    fn is_real_hardware(&self) -> bool {
        true
    }
    fn read_chunk(&mut self, max_samples: usize) -> Result<Vec<f32>, String> {
        self.ensure_started()?;
        let stdout = self
            .child
            .as_mut()
            .and_then(|c| c.stdout.as_mut())
            .ok_or("arecord stdout unavailable")?;
        let mut bytes = vec![0u8; max_samples * 2];
        let mut filled = 0;
        while filled < bytes.len() {
            match stdout.read(&mut bytes[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) => return Err(format!("microphone read: {e}")),
            }
        }
        Ok(bytes[..filled - (filled % 2)]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
            .collect())
    }
}

impl Drop for AlsaMicSource {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
        }
    }
}

/// A permission-gated listening session. Construction is the gate:
/// without a live microphone grant for the listening service, this
/// fails and no audio is ever read. The bus indicator is lit for the
/// session's lifetime; `stop` (or revocation, via the bus) ends it.
pub struct ListeningSession {
    pub source_description: String,
    pub real_hardware: bool,
    active: bool,
}

impl ListeningSession {
    pub fn start(bus: &mut MessageBus, source: &dyn MicSource) -> Result<Self, BusError> {
        bus.start_sensor_session(ServiceId::Listening.code(), Permission::Microphone)?;
        Ok(Self {
            source_description: source.describe(),
            real_hardware: source.is_real_hardware(),
            active: true,
        })
    }

    pub fn stop(&mut self, bus: &mut MessageBus) {
        if self.active {
            bus.stop_sensor_session(ServiceId::Listening.code(), Permission::Microphone);
            self.active = false;
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }
}

/// Streaming transcription: feed chunks, receive completed segments
/// as VAD closes them (real-time transcription contract). Partial
/// (in-progress) speech is reported via `pending_ms`, never as
/// guessed text.
pub struct StreamingTranscriber {
    pipeline: SpeechPipeline,
    buffer: Vec<f32>,
    consumed_ms: u64,
}

impl StreamingTranscriber {
    pub fn new(pipeline: SpeechPipeline) -> Self {
        Self {
            pipeline,
            buffer: Vec::new(),
            consumed_ms: 0,
        }
    }

    /// Push 16 kHz mono samples; returns segments completed by this
    /// chunk. Keeps a 1 s tail unprocessed so a segment is only
    /// emitted once following silence confirms it ended.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<TranscriptSegment>, String> {
        self.buffer.extend_from_slice(samples);
        let tail = ASR_SAMPLE_RATE as usize; // 1 s
        if self.buffer.len() <= tail * 2 {
            return Ok(Vec::new());
        }
        let process_len = self.buffer.len() - tail;
        let chunk = PcmBuffer::new(ASR_SAMPLE_RATE, self.buffer[..process_len].to_vec());
        // Only emit if VAD sees speech ending inside the chunk;
        // otherwise keep buffering (long utterance).
        let segments = Vad::new().segment(&chunk);
        let ends_inside = segments
            .last()
            .map(|s| s.end_sample < process_len.saturating_sub(ASR_SAMPLE_RATE as usize / 2))
            .unwrap_or(false);
        if !ends_inside && !segments.is_empty() {
            return Ok(Vec::new());
        }
        self.buffer.drain(..process_len);
        let offset = self.consumed_ms;
        self.consumed_ms += process_len as u64 * 1000 / ASR_SAMPLE_RATE as u64;
        let mut out = self.pipeline.transcribe(&chunk)?;
        for seg in &mut out {
            seg.start_ms += offset;
            seg.end_ms += offset;
        }
        Ok(out)
    }

    pub fn flush(&mut self) -> Result<Vec<TranscriptSegment>, String> {
        if self.buffer.is_empty() {
            return Ok(Vec::new());
        }
        let chunk = PcmBuffer::new(ASR_SAMPLE_RATE, std::mem::take(&mut self.buffer));
        let offset = self.consumed_ms;
        self.consumed_ms += chunk.duration_ms();
        let mut out = self.pipeline.transcribe(&chunk)?;
        for seg in &mut out {
            seg.start_ms += offset;
            seg.end_ms += offset;
        }
        Ok(out)
    }

    pub fn pending_ms(&self) -> u64 {
        self.buffer.len() as u64 * 1000 / ASR_SAMPLE_RATE as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_detection_en_ne() {
        assert_eq!(detect_language_from_text("hello Noema"), Language::English);
        assert_eq!(detect_language_from_text("नमस्ते, तपाईं कस्तो हुनुहुन्छ"), Language::Nepali);
        assert_eq!(detect_language_from_text("12345"), Language::Unknown);
    }

    #[test]
    fn punctuation_restoration() {
        assert_eq!(
            restore_punctuation("what is happening", Language::English),
            "What is happening?"
        );
        assert_eq!(
            restore_punctuation("the camera is on", Language::English),
            "The camera is on."
        );
        assert_eq!(
            restore_punctuation("already done.", Language::English),
            "Already done."
        );
        assert_eq!(
            restore_punctuation("ask not what your country can do for you,", Language::English),
            "Ask not what your country can do for you."
        );
        assert_eq!(
            restore_punctuation("नमस्ते साथी", Language::Nepali),
            "नमस्ते साथी।"
        );
    }

    #[test]
    fn sidecar_jsonl_parsing_including_nepali_unicode() {
        let out = "{\"start\": 0.0, \"end\": 1.5, \"text\": \"Ask not what your country can do for you\", \"language\": \"en\", \"confidence\": 0.93}\n\
                   {\"start\": 2.0, \"end\": 3.0, \"text\": \"\\u0928\\u092e\\u0938\\u094d\\u0924\\u0947\", \"language\": \"ne\", \"confidence\": 0.71}\n\
                   not json at all\n";
        let segs = parse_sidecar_jsonl(out);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].end_ms, 1500);
        assert_eq!(segs[1].language, Language::Nepali);
        assert_eq!(segs[1].text, "नमस्ते");
    }

    #[test]
    fn pipeline_with_mock_backend_and_silence() {
        let rate = 16000;
        let mut samples = vec![0.001f32; rate as usize];
        // Voiced burst 1s.
        for i in 0..rate as usize {
            let t = i as f32 / rate as f32;
            samples.push(0.3 * (2.0 * core::f32::consts::PI * 120.0 * t).sin());
        }
        samples.extend(vec![0.001f32; rate as usize]);
        let pcm = PcmBuffer::new(rate, samples);
        let mut pipeline = SpeechPipeline::new(Box::new(MockBackend::default()));
        pipeline.denoise_enabled = false;
        let segs = pipeline.transcribe(&pcm).unwrap();
        assert_eq!(segs.len(), 1);
        assert!(segs[0].text.contains("simulated"));
        assert!(segs[0].start_ms >= 800 && segs[0].start_ms <= 1100);
        // Silence -> empty, no invented words.
        let silent = PcmBuffer::new(rate, vec![0.0; rate as usize * 2]);
        assert!(pipeline.transcribe(&silent).unwrap().is_empty());
    }

    #[test]
    fn listening_session_requires_microphone_grant() {
        let mut bus = MessageBus::new([5u8; 32]);
        let source = FileMicSource::new(PcmBuffer::new(16000, vec![0.0; 16000]), "test.wav".into());
        // No grant: cannot start, indicator stays off.
        assert!(ListeningSession::start(&mut bus, &source).is_err());
        assert!(bus.active_indicators().is_empty());
        // Unconfirmed grant refused; confirmed grant works.
        assert!(bus
            .grant(ServiceId::Listening.code(), Permission::Microphone, false, None, 1000)
            .is_err());
        bus.grant(ServiceId::Listening.code(), Permission::Microphone, true, None, 1000)
            .unwrap();
        let mut session = ListeningSession::start(&mut bus, &source).unwrap();
        assert_eq!(bus.active_indicators(), vec![Permission::Microphone]);
        assert!(!session.real_hardware);
        session.stop(&mut bus);
        assert!(bus.active_indicators().is_empty());
    }

    #[test]
    fn streaming_emits_completed_segments() {
        let rate = 16000usize;
        let mut samples = vec![0.001f32; rate];
        for i in 0..rate {
            let t = i as f32 / rate as f32;
            samples.push(0.3 * (2.0 * core::f32::consts::PI * 130.0 * t).sin());
        }
        samples.extend(vec![0.001f32; rate * 2]);
        let mut pipeline = SpeechPipeline::new(Box::new(MockBackend::default()));
        pipeline.denoise_enabled = false;
        let mut stream = StreamingTranscriber::new(pipeline);
        let mut emitted = Vec::new();
        for chunk in samples.chunks(4000) {
            emitted.extend(stream.push(chunk).unwrap());
        }
        emitted.extend(stream.flush().unwrap());
        assert_eq!(emitted.len(), 1, "emitted: {emitted:?}");
    }
}
