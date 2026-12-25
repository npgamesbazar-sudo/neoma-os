//! Phase 19I multimodal reasoning: the fusion layer.
//!
//! Every service contributes timestamped, confidence-scored
//! observations to one evidence timeline. Reasoning over it is
//! deterministic and grounded: cross-modal time queries, evidence
//! search with citations, claim verification against observations,
//! consistency checks, and an intent router that maps requests to
//! services + required permissions + approval needs. Plans are
//! validated against live grants before anything executes.
//!
//! A small local LLM (SmolLM2-135M) may *phrase* grounded answers
//! and *suggest* plans, but it is advisory only: the deterministic
//! router/validator is authoritative, LLM output is labelled, and
//! evidence citations always accompany it. This mirrors the Noema
//! lesson — small models propose, deterministic code disposes.

use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::audio_intel::AudioReport;
use crate::bus::MessageBus;
use crate::image_intel::{cosine_similarity, ImageReport};
use crate::permission::Permission;
use crate::registry::ServiceId;
use crate::screen::{describe_screen, ScreenReport};
use crate::speech::TranscriptSegment;
use crate::video::{format_time, VideoReport};
use crate::vision::SceneReport;

// ------------------------------------------------------------------ evidence

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Modality {
    Speech,
    Audio,
    Vision,
    Camera,
    Screen,
    Image,
    Video,
    System,
}

impl Modality {
    pub fn name(self) -> &'static str {
        match self {
            Modality::Speech => "speech",
            Modality::Audio => "audio",
            Modality::Vision => "vision",
            Modality::Camera => "camera",
            Modality::Screen => "screen",
            Modality::Image => "image",
            Modality::Video => "video",
            Modality::System => "system",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub modality: Modality,
    pub start_ms: u64,
    pub end_ms: u64,
    pub summary: String,
    pub confidence: f32,
    /// CLIP embedding when the source provides one (image/video).
    pub embedding: Vec<f32>,
}

impl Observation {
    pub fn citation(&self) -> String {
        format!(
            "[{} {}-{} conf {:.2}]",
            self.modality.name(),
            format_time(self.start_ms as f32 / 1000.0),
            format_time(self.end_ms as f32 / 1000.0),
            self.confidence
        )
    }
    fn overlaps(&self, start_ms: u64, end_ms: u64) -> bool {
        self.start_ms < end_ms && self.end_ms > start_ms
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultimodalContext {
    pub observations: Vec<Observation>,
}

impl MultimodalContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, observation: Observation) {
        self.observations.push(observation);
        self.observations.sort_by_key(|o| o.start_ms);
    }

    pub fn add_transcript(&mut self, transcript: &[TranscriptSegment]) {
        for segment in transcript {
            self.add(Observation {
                modality: Modality::Speech,
                start_ms: segment.start_ms,
                end_ms: segment.end_ms,
                summary: segment.text.clone(),
                confidence: segment.confidence,
                embedding: Vec::new(),
            });
        }
    }

    pub fn add_audio_report(&mut self, report: &AudioReport) {
        for segment in &report.timeline {
            self.add(Observation {
                modality: Modality::Audio,
                start_ms: segment.start_ms,
                end_ms: segment.end_ms,
                summary: format!("sound: {}", segment.class.name()),
                confidence: segment.mean_confidence,
                embedding: Vec::new(),
            });
        }
        // Onset detectors fire in bursts; keep events >=750ms apart
        // so the timeline stays readable.
        let mut last_event_ms: Option<u64> = None;
        for event in &report.events {
            if let Some(last) = last_event_ms {
                if event.at_ms.saturating_sub(last) < 750 {
                    continue;
                }
            }
            last_event_ms = Some(event.at_ms);
            self.add(Observation {
                modality: Modality::Audio,
                start_ms: event.at_ms,
                end_ms: event.at_ms + 250,
                summary: format!("audio event: {}", event.kind),
                confidence: event.strength.clamp(0.0, 1.0),
                embedding: Vec::new(),
            });
        }
    }

    pub fn add_video_report(&mut self, report: &VideoReport) {
        for scene in &report.scenes {
            let mut summary = scene
                .caption
                .clone()
                .unwrap_or_else(|| format!("scene {}", scene.index + 1));
            if let Some((category, probability, _)) = &scene.category {
                summary.push_str(&format!(" (likely {category} {:.0}%)", probability * 100.0));
            }
            self.add(Observation {
                modality: Modality::Video,
                start_ms: (scene.start_seconds * 1000.0) as u64,
                end_ms: (scene.end_seconds * 1000.0) as u64,
                summary,
                confidence: scene
                    .category
                    .as_ref()
                    .map(|(_, p, _)| *p)
                    .unwrap_or(0.5),
                embedding: scene.embedding.clone(),
            });
        }
        if let Some(audio) = &report.audio {
            self.add_audio_report(audio);
        }
        self.add_transcript(&report.transcript);
    }

    pub fn add_screen_report(&mut self, report: &ScreenReport, at_ms: u64) {
        self.add(Observation {
            modality: Modality::Screen,
            start_ms: at_ms,
            end_ms: at_ms + 1000,
            summary: describe_screen(report),
            confidence: 0.8,
            embedding: Vec::new(),
        });
        for alert in &report.alerts {
            self.add(Observation {
                modality: Modality::Screen,
                start_ms: at_ms,
                end_ms: at_ms + 1000,
                summary: format!("screen alert: {alert}"),
                confidence: 0.85,
                embedding: Vec::new(),
            });
        }
    }

    pub fn add_image_report(&mut self, report: &ImageReport, at_ms: u64, embedding: Vec<f32>) {
        let summary = report
            .caption
            .clone()
            .unwrap_or_else(|| "image".to_string());
        self.add(Observation {
            modality: Modality::Image,
            start_ms: at_ms,
            end_ms: at_ms + 1000,
            summary,
            confidence: report
                .zero_shot
                .first()
                .map(|(_, p, _)| *p)
                .unwrap_or(0.5),
            embedding,
        });
    }

    pub fn add_scene_report(&mut self, report: &SceneReport, at_ms: u64) {
        self.add(Observation {
            modality: Modality::Vision,
            start_ms: at_ms,
            end_ms: at_ms + 1000,
            summary: crate::vision::describe_scene(report),
            confidence: 0.75,
            embedding: Vec::new(),
        });
    }

    pub fn modalities_present(&self) -> Vec<Modality> {
        let mut present: Vec<Modality> = Vec::new();
        for observation in &self.observations {
            if !present.contains(&observation.modality) {
                present.push(observation.modality);
            }
        }
        present
    }

    /// Observations overlapping a time window.
    pub fn at_time(&self, at_ms: u64, window_ms: u64) -> Vec<&Observation> {
        let start = at_ms.saturating_sub(window_ms);
        let end = at_ms + window_ms;
        self.observations
            .iter()
            .filter(|o| o.overlaps(start, end))
            .collect()
    }

    /// Cross-modal: find when a phrase was spoken, return what the
    /// other modalities observed at that time.
    pub fn when_said(&self, phrase: &str) -> Option<(u64, u64, Vec<&Observation>)> {
        let needle = phrase.to_lowercase();
        let spoken = self.observations.iter().find(|o| {
            o.modality == Modality::Speech && o.summary.to_lowercase().contains(&needle)
        })?;
        let (start, end) = (spoken.start_ms, spoken.end_ms);
        let others = self
            .observations
            .iter()
            .filter(|o| o.modality != Modality::Speech && o.overlaps(start, end))
            .collect();
        Some((start, end, others))
    }

    /// Evidence search: keyword overlap, boosted by embedding cosine
    /// when a query embedding is supplied.
    pub fn search_evidence(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
    ) -> Vec<(&Observation, f32)> {
        let terms: Vec<String> = query
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() > 2)
            .filter(|t| {
                !matches!(
                    *t,
                    "what" | "when" | "where" | "which" | "does" | "did" | "the" | "and"
                        | "about" | "tell" | "show" | "this" | "that" | "with" | "from"
                )
            })
            .map(|t| t.to_string())
            .collect();
        let mut scored: Vec<(&Observation, f32)> = self
            .observations
            .iter()
            .map(|observation| {
                // Word-boundary matching with light stemming:
                // substring matching made "apparently" match the
                // query term "appear" in Phase 19I testing.
                let words: Vec<String> = observation
                    .summary
                    .to_lowercase()
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_string())
                    .collect();
                let term_matches = |term: &str| {
                    words.iter().any(|word| {
                        word == term
                            || word.strip_suffix('s') == Some(term)
                            || term.strip_suffix('s') == Some(word.as_str())
                    })
                };
                let keyword = if terms.is_empty() {
                    0.0
                } else {
                    terms.iter().filter(|t| term_matches(t)).count() as f32
                        / terms.len() as f32
                };
                let embedding_score = match query_embedding {
                    Some(query) if !observation.embedding.is_empty() => {
                        cosine_similarity(query, &observation.embedding).max(0.0)
                    }
                    _ => 0.0,
                };
                let score = (keyword * 0.7 + embedding_score * 0.6).min(1.0)
                    * (0.5 + 0.5 * observation.confidence);
                (observation, score)
            })
            .filter(|(_, score)| *score > 0.05)
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scored.truncate(top_k);
        scored
    }

    /// Verify a claim against evidence. Verdicts are honest about
    /// absence: no evidence is not evidence of absence.
    pub fn verify_claim(&self, claim: &str) -> ClaimVerdict {
        let evidence = self.search_evidence(claim, None, 5);
        let best = evidence.first().map(|(_, score)| *score).unwrap_or(0.0);
        let verdict = if best >= 0.45 {
            "supported"
        } else if best >= 0.18 {
            "weakly supported"
        } else {
            "no supporting evidence in context (not proof it is false)"
        };
        ClaimVerdict {
            claim: claim.to_string(),
            verdict,
            best_score: best,
            evidence: evidence
                .into_iter()
                .map(|(o, score)| (o.citation(), o.summary.clone(), score))
                .collect(),
        }
    }

    /// Cross-modal consistency notes: places where modalities
    /// disagree or one is suspiciously silent.
    pub fn consistency_checks(&self) -> Vec<String> {
        let mut notes = Vec::new();
        let has_speech_audio = self.observations.iter().any(|o| {
            o.modality == Modality::Audio && o.summary.contains("speech")
        });
        let has_transcript = self
            .observations
            .iter()
            .any(|o| o.modality == Modality::Speech);
        if has_speech_audio && !has_transcript {
            notes.push(
                "audio timeline contains speech but no transcript exists — transcription may have failed or not run"
                    .into(),
            );
        }
        let screen_alert = self.observations.iter().any(|o| {
            o.modality == Modality::Screen && o.summary.contains("alert")
        });
        let audio_alarm = self.observations.iter().any(|o| {
            o.modality == Modality::Audio
                && (o.summary.contains("alarm") || o.summary.contains("tonal"))
        });
        if screen_alert && audio_alarm {
            notes.push(
                "screen alert and tonal audio coincide — likely the same system event"
                    .into(),
            );
        }
        // Caption/category tension inside video observations.
        for observation in &self.observations {
            if observation.modality == Modality::Video
                && observation.summary.contains("likely a screenshot")
                && (observation.summary.contains("cat")
                    || observation.summary.contains("dog"))
            {
                notes.push(format!(
                    "possible caption/category mismatch {}: {}",
                    observation.citation(),
                    observation.summary
                ));
            }
        }
        if notes.is_empty() {
            notes.push("no cross-modal inconsistencies detected".into());
        }
        notes
    }

    pub fn summarize(&self) -> String {
        if self.observations.is_empty() {
            return "No observations in context yet.".into();
        }
        let modalities: Vec<&str> = self
            .modalities_present()
            .iter()
            .map(|m| m.name())
            .collect();
        let mut out = format!(
            "{} observations across {}.\n",
            self.observations.len(),
            modalities.join(", ")
        );
        for observation in &self.observations {
            out.push_str(&format!(
                "  {} {}\n",
                observation.citation(),
                observation.summary
            ));
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClaimVerdict {
    pub claim: String,
    pub verdict: &'static str,
    pub best_score: f32,
    pub evidence: Vec<(String, String, f32)>,
}

// -------------------------------------------------------------- intent router

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntentKind {
    Listen,
    TranscribeFile,
    Speak,
    CloneVoice,
    CameraLook,
    ScreenLook,
    ScreenClick,
    DescribeImage,
    SearchImages,
    AnalyzeVideo,
    AnalyzeAudio,
    Remember,
    Recall,
    InstallModel,
    Chat,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Intent {
    pub kind: IntentKind,
    pub service: ServiceId,
    pub action: &'static str,
    pub required_permissions: Vec<Permission>,
    /// Per-action user approval required before execution.
    pub requires_approval: bool,
    pub confidence: f32,
    pub rationale: String,
}

/// Deterministic intent routing. The LLM may suggest, this decides:
/// permissions and approval needs come from this table, never from
/// model output.
pub fn route_intent(request: &str) -> Intent {
    let q = request.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| q.contains(w));
    let make = |kind, service, action, permissions, approval, confidence, rationale: &str| Intent {
        kind,
        service,
        action,
        required_permissions: permissions,
        requires_approval: approval,
        confidence,
        rationale: rationale.to_string(),
    };
    if has(&["clone"]) && has(&["voice"]) {
        return make(
            IntentKind::CloneVoice,
            ServiceId::Voice,
            "clone-voice",
            vec![Permission::VoiceClone],
            true,
            0.95,
            "voice cloning requires the cloned person's explicit consent",
        );
    }
    if has(&["click", "press the", "tap the"]) {
        return make(
            IntentKind::ScreenClick,
            ServiceId::Screen,
            "propose-click",
            vec![Permission::ScreenCapture, Permission::ScreenControl],
            true,
            0.9,
            "clicks are proposed first; execution needs approval + screen-control grant",
        );
    }
    if has(&["listen", "record my voice", "microphone", "hear me"]) {
        return make(
            IntentKind::Listen,
            ServiceId::Listening,
            "start-listening",
            vec![Permission::Microphone],
            true,
            0.9,
            "microphone activation always needs confirmation + indicator",
        );
    }
    if has(&["transcribe", "speech to text"]) {
        return make(
            IntentKind::TranscribeFile,
            ServiceId::Speech,
            "transcribe",
            vec![Permission::FileRead],
            false,
            0.9,
            "file transcription, offline",
        );
    }
    if has(&["say ", "speak", "read aloud", "read this out"]) {
        return make(
            IntentKind::Speak,
            ServiceId::Voice,
            "synthesize-speech",
            vec![Permission::AudioPlayback],
            false,
            0.85,
            "voice generation to speaker",
        );
    }
    if has(&["camera", "look at me", "what do you see", "watch me"]) {
        return make(
            IntentKind::CameraLook,
            ServiceId::Camera,
            "capture-frame",
            vec![Permission::Camera],
            true,
            0.85,
            "camera activation always needs confirmation + indicator",
        );
    }
    if has(&["screen", "screenshot", "on my display"]) {
        return make(
            IntentKind::ScreenLook,
            ServiceId::Screen,
            "analyze-screen",
            vec![Permission::ScreenCapture],
            true,
            0.85,
            "screen capture is sensitive; single-window scope preferred",
        );
    }
    if has(&["find photos", "search images", "find pictures", "search my photos"]) {
        return make(
            IntentKind::SearchImages,
            ServiceId::Image,
            "search-images",
            vec![Permission::FileRead],
            false,
            0.85,
            "CLIP text-to-image search over local index",
        );
    }
    if has(&["video", "movie", "clip"]) && has(&["analyze", "summarize", "watch", "describe", "when"]) {
        return make(
            IntentKind::AnalyzeVideo,
            ServiceId::Video,
            "analyze-video",
            vec![Permission::FileRead],
            false,
            0.85,
            "scene/caption/audio timeline analysis",
        );
    }
    if has(&["image", "photo", "picture"]) && has(&["describe", "analyze", "what"]) {
        return make(
            IntentKind::DescribeImage,
            ServiceId::Image,
            "analyze-image",
            vec![Permission::FileRead],
            false,
            0.8,
            "caption + zero-shot + alt-text",
        );
    }
    if has(&["audio", "sound", "recording"]) && has(&["analyze", "what", "summarize"]) {
        return make(
            IntentKind::AnalyzeAudio,
            ServiceId::Audio,
            "analyze-audio",
            vec![Permission::FileRead],
            false,
            0.8,
            "sound timeline + events",
        );
    }
    if has(&["remember", "save this", "note that"]) {
        return make(
            IntentKind::Remember,
            ServiceId::AiMemory,
            "store-memory",
            vec![Permission::FileWrite],
            false,
            0.85,
            "explicit user memory write",
        );
    }
    if has(&["recall", "what did i", "do you remember"]) {
        return make(
            IntentKind::Recall,
            ServiceId::AiMemory,
            "recall-memory",
            vec![Permission::FileRead],
            false,
            0.8,
            "memory retrieval with provenance",
        );
    }
    if has(&["install", "download", "add", "fetch"]) && has(&["model"]) {
        return make(
            IntentKind::InstallModel,
            ServiceId::ModelManager,
            "install-model",
            vec![Permission::ModelInstall, Permission::Network],
            true,
            0.9,
            "model installs need license/hash verification + approval",
        );
    }
    if q.trim().is_empty() {
        return make(
            IntentKind::Unknown,
            ServiceId::Multimodal,
            "none",
            vec![],
            false,
            0.0,
            "empty request",
        );
    }
    make(
        IntentKind::Chat,
        ServiceId::Multimodal,
        "answer-from-context",
        vec![],
        false,
        0.5,
        "no service action detected; answer from multimodal context",
    )
}

// --------------------------------------------------------------------- plans

#[derive(Debug, Clone, PartialEq)]
pub struct PlanStep {
    pub service: ServiceId,
    pub action: String,
    pub required_permissions: Vec<Permission>,
    pub requires_approval: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StepStatus {
    Ready,
    BlockedMissingGrant(Permission),
    NeedsUserApproval,
}

pub fn plan_from_intent(intent: &Intent) -> Vec<PlanStep> {
    vec![PlanStep {
        service: intent.service,
        action: intent.action.to_string(),
        required_permissions: intent.required_permissions.clone(),
        requires_approval: intent.requires_approval,
    }]
}

/// Validate a plan against live grants. A step is Ready only when
/// every required permission is currently granted to its service
/// and no per-action approval is outstanding. LLM-suggested plans
/// go through exactly this gate.
pub fn validate_plan(bus: &MessageBus, plan: &[PlanStep], user_approved: bool) -> Vec<StepStatus> {
    plan.iter()
        .map(|step| {
            for permission in &step.required_permissions {
                if !bus.permissions.check(step.service.code(), *permission) {
                    return StepStatus::BlockedMissingGrant(*permission);
                }
            }
            if step.requires_approval && !user_approved {
                return StepStatus::NeedsUserApproval;
            }
            StepStatus::Ready
        })
        .collect()
}

// ----------------------------------------------------------------------- LLM

pub trait LlmBackend {
    fn name(&self) -> &'static str;
    fn offline(&self) -> bool;
    fn generate(&mut self, system: &str, user: &str, max_tokens: usize) -> Result<String, String>;
}

/// Simulated LLM for tests: echoes a template, labelled.
pub struct MockLlmBackend;

impl LlmBackend for MockLlmBackend {
    fn name(&self) -> &'static str {
        "mock LLM (simulated)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn generate(&mut self, _system: &str, user: &str, _max_tokens: usize) -> Result<String, String> {
        let _ = user;
        Ok("Based on the facts, here is the grounded answer (mock LLM).".into())
    }
}

/// Persistent SmolLM2-135M sidecar (tools/llm_sidecar.py).
pub struct OnnxLlmBackend {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
    base: std::path::PathBuf,
}

impl OnnxLlmBackend {
    pub fn new(base: &std::path::Path) -> Self {
        Self {
            child: None,
            stdin: None,
            stdout: None,
            base: base.to_path_buf(),
        }
    }

    fn ensure_started(&mut self) -> Result<(), String> {
        if self.child.is_some() {
            return Ok(());
        }
        let python = self.base.join(".venv-speech/bin/python");
        let script = self.base.join("tools/llm_sidecar.py");
        let mut child = Command::new(&python)
            .arg(&script)
            .arg("--models-dir")
            .arg(self.base.join(".models/llm"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start LLM sidecar {}: {e}", python.display()))?;
        self.stdin = child.stdin.take();
        self.stdout = child.stdout.take();
        self.child = Some(child);
        Ok(())
    }
}

impl LlmBackend for OnnxLlmBackend {
    fn name(&self) -> &'static str {
        "SmolLM2-135M-Instruct quantized ONNX (offline, advisory)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn generate(&mut self, system: &str, user: &str, max_tokens: usize) -> Result<String, String> {
        self.ensure_started()?;
        let payload = format!("{max_tokens}\n{}\n{user}", system.replace('\n', " "));
        let stdin = self.stdin.as_mut().ok_or("LLM sidecar stdin closed")?;
        stdin
            .write_all(&(payload.len() as u32).to_le_bytes())
            .and_then(|_| stdin.write_all(payload.as_bytes()))
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("LLM sidecar write: {e}"))?;
        let stdout = self.stdout.as_mut().ok_or("LLM sidecar stdout closed")?;
        let mut header = [0u8; 4];
        stdout
            .read_exact(&mut header)
            .map_err(|e| format!("LLM sidecar read: {e}"))?;
        let len = u32::from_le_bytes(header) as usize;
        if len > 1024 * 1024 {
            return Err(format!("LLM sidecar frame too large: {len}"));
        }
        let mut body = vec![0u8; len];
        stdout
            .read_exact(&mut body)
            .map_err(|e| format!("LLM sidecar read body: {e}"))?;
        let text = String::from_utf8_lossy(&body);
        for line in text.lines() {
            if let Some(generated) = line.strip_prefix("GEN ") {
                return Ok(generated.to_string());
            }
            if let Some(error) = line.strip_prefix("ERR ") {
                return Err(error.to_string());
            }
        }
        Err("LLM sidecar returned no generation".into())
    }
}

impl Drop for OnnxLlmBackend {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Grounded answer: deterministic evidence first. If an LLM is
/// supplied it may rephrase, but the answer is labelled and the
/// citations are appended regardless — the model cannot invent
/// evidence that is not in the context block it was given.
pub fn grounded_answer(
    context: &MultimodalContext,
    question: &str,
    llm: Option<&mut dyn LlmBackend>,
) -> String {
    let q = question.to_lowercase();
    // Cross-modal "what was on screen / happening when X was said".
    if q.contains("when") && (q.contains("said") || q.contains("say")) {
        if let Some(start) = q.find('"') {
            if let Some(end) = q[start + 1..].find('"') {
                let phrase = &question[start + 1..start + 1 + end];
                if let Some((start_ms, end_ms, others)) = context.when_said(phrase) {
                    let mut out = format!(
                        "\"{phrase}\" was said at {}-{}. At that time:\n",
                        format_time(start_ms as f32 / 1000.0),
                        format_time(end_ms as f32 / 1000.0)
                    );
                    if others.is_empty() {
                        out.push_str("  no other modality observations overlap that moment.\n");
                    }
                    for observation in others {
                        out.push_str(&format!(
                            "  {} {}\n",
                            observation.citation(),
                            observation.summary
                        ));
                    }
                    return out;
                }
                return format!("I have no transcript segment containing \"{phrase}\".");
            }
        }
    }
    if q.contains("summarize") || q.contains("summary") || q.contains("what happened") {
        return context.summarize();
    }
    if q.contains("consisten") || q.contains("disagree") || q.contains("mismatch") {
        return context.consistency_checks().join("\n");
    }
    // General evidence search, optionally LLM-phrased.
    let evidence = context.search_evidence(question, None, 5);
    if evidence.is_empty() {
        return "No observations in context match that question. I won't guess beyond the evidence.".into();
    }
    let citations: Vec<String> = evidence
        .iter()
        .map(|(o, score)| format!("{} {} (match {:.2})", o.citation(), o.summary, score))
        .collect();
    if let Some(llm) = llm {
        let evidence_block = evidence
            .iter()
            .map(|(o, _)| {
                format!(
                    "- At {} ({}): {}",
                    format_time(o.start_ms as f32 / 1000.0),
                    o.modality.name(),
                    o.summary
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let prompt = format!(
            "Facts:\n{evidence_block}\n\nQuestion: {question}\nShort answer using only the facts:"
        );
        if let Ok(phrased) = llm.generate(
            "You are Noema. Answer in one short sentence using only the facts given.",
            &prompt,
            80,
        ) {
            // Guard: small models sometimes parrot the prompt or the
            // evidence block instead of answering. Reject and fall
            // back to the deterministic evidence list.
            let parroted = phrased.contains("Question:")
                || phrased.contains("Facts:")
                || phrased.contains("match 0.")
                || phrased.len() < 8;
            if !parroted {
                return format!(
                    "{phrased}\n\nEvidence:\n{}",
                    citations
                        .iter()
                        .map(|c| format!("  {c}"))
                        .collect::<Vec<_>>()
                        .join("\n")
                );
            }
        }
    }
    format!(
        "Based on the evidence:\n{}",
        citations
            .iter()
            .map(|c| format!("  {c}"))
            .collect::<Vec<_>>()
            .join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::Language;

    fn demo_context() -> MultimodalContext {
        let mut context = MultimodalContext::new();
        context.add_transcript(&[
            TranscriptSegment {
                start_ms: 0,
                end_ms: 4000,
                text: "Hello Sush, I am Noema.".into(),
                language: Language::English,
                confidence: 0.9,
                speaker: Some(0),
            },
            TranscriptSegment {
                start_ms: 8000,
                end_ms: 11000,
                text: "Voice is a system capability.".into(),
                language: Language::English,
                confidence: 0.85,
                speaker: Some(0),
            },
        ]);
        context.add(Observation {
            modality: Modality::Video,
            start_ms: 0,
            end_ms: 4000,
            summary: "two cats are laying on a bed (likely an animal 32%)".into(),
            confidence: 0.32,
            embedding: Vec::new(),
        });
        context.add(Observation {
            modality: Modality::Video,
            start_ms: 8000,
            end_ms: 12000,
            summary: "a computer screen (likely a screenshot 78%)".into(),
            confidence: 0.78,
            embedding: Vec::new(),
        });
        context.add(Observation {
            modality: Modality::Screen,
            start_ms: 9000,
            end_ms: 10000,
            summary: "screen alert: Sign-in failed".into(),
            confidence: 0.85,
            embedding: Vec::new(),
        });
        context
    }

    #[test]
    fn cross_modal_when_said() {
        let context = demo_context();
        let (start, _end, others) = context.when_said("system capability").unwrap();
        assert_eq!(start, 8000);
        assert!(others.iter().any(|o| o.modality == Modality::Video));
        assert!(others.iter().any(|o| o.modality == Modality::Screen));
        let answer = grounded_answer(
            &context,
            "What was on screen when it said \"system capability\"?",
            None,
        );
        assert!(answer.contains("Sign-in failed"), "{answer}");
        assert!(answer.contains("0:08"), "{answer}");
    }

    #[test]
    fn evidence_search_and_claims() {
        let context = demo_context();
        let results = context.search_evidence("cats on a bed", None, 3);
        assert!(!results.is_empty());
        assert!(results[0].0.summary.contains("cats"));
        let verdict = context.verify_claim("cats laying on a bed");
        assert_eq!(verdict.verdict, "supported", "{verdict:?}");
        let verdict = context.verify_claim("a helicopter landing on the roof");
        assert!(verdict.verdict.contains("no supporting evidence"), "{verdict:?}");
        let answer = grounded_answer(&context, "Tell me about the helicopter", None);
        assert!(answer.contains("won't guess") || answer.contains("evidence"), "{answer}");
    }

    #[test]
    fn intent_router_permissions() {
        let intent = route_intent("Click the Sign In button");
        assert_eq!(intent.kind, IntentKind::ScreenClick);
        assert!(intent.requires_approval);
        assert!(intent.required_permissions.contains(&Permission::ScreenControl));

        let intent = route_intent("Clone my friend's voice");
        assert_eq!(intent.kind, IntentKind::CloneVoice);
        assert!(intent.required_permissions.contains(&Permission::VoiceClone));

        let intent = route_intent("Listen to me and transcribe");
        assert_eq!(intent.kind, IntentKind::Listen);
        assert!(intent.required_permissions.contains(&Permission::Microphone));

        let intent = route_intent("What's the weather like in Kathmandu?");
        assert_eq!(intent.kind, IntentKind::Chat);
        assert!(intent.required_permissions.is_empty());

        let intent = route_intent("Install model whisper-large");
        assert_eq!(intent.kind, IntentKind::InstallModel);
        assert!(intent.requires_approval);
    }

    #[test]
    fn plan_validation_against_grants() {
        let mut bus = MessageBus::new([0x4E; 32]);
        let intent = route_intent("Click the Sign In button");
        let plan = plan_from_intent(&intent);
        // No grants: blocked on first missing permission.
        let statuses = validate_plan(&bus, &plan, true);
        assert!(matches!(statuses[0], StepStatus::BlockedMissingGrant(_)));
        // Grant both (sensitive: confirmed), but no approval yet.
        for permission in [Permission::ScreenCapture, Permission::ScreenControl] {
            bus.grant(ServiceId::Screen.code(), permission, true, None, 100_000)
                .unwrap();
        }
        let statuses = validate_plan(&bus, &plan, false);
        assert_eq!(statuses[0], StepStatus::NeedsUserApproval);
        let statuses = validate_plan(&bus, &plan, true);
        assert_eq!(statuses[0], StepStatus::Ready);
        // Revocation immediately re-blocks.
        bus.revoke(ServiceId::Screen.code(), Permission::ScreenControl);
        let statuses = validate_plan(&bus, &plan, true);
        assert_eq!(
            statuses[0],
            StepStatus::BlockedMissingGrant(Permission::ScreenControl)
        );
    }

    #[test]
    fn consistency_and_summary() {
        let mut context = MultimodalContext::new();
        context.add(Observation {
            modality: Modality::Audio,
            start_ms: 0,
            end_ms: 5000,
            summary: "sound: speech".into(),
            confidence: 0.8,
            embedding: Vec::new(),
        });
        let notes = context.consistency_checks();
        assert!(notes[0].contains("no transcript"), "{notes:?}");
        let summary = context.summarize();
        assert!(summary.contains("1 observations across audio"), "{summary}");
        let mut llm = MockLlmBackend;
        let answer = grounded_answer(&demo_context(), "cats bed", Some(&mut llm));
        assert!(answer.contains("Evidence:"), "{answer}");
        assert!(answer.contains("[video"), "{answer}");
    }
}
