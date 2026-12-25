//! Phase 19H video intelligence.
//!
//! Probe -> sample frames (host ffmpeg decode, interim) -> scene-cut
//! detection (color histogram + perceptual hash) -> per-scene
//! keyframe caption + CLIP embedding/category (19G) + motion and
//! camera-pan analysis -> audio timeline (19D) and transcript (19B)
//! fused onto the same clock -> grounded summary, scene search by
//! text, and Q&A. Object tracking reuses the 19E IoU tracker over
//! per-frame detections when a vision backend is supplied.
//!
//! Scene captions/categories are model guesses with scores; cut
//! times are accurate to the sampling interval, stated in reports.

use std::io::Read;
use std::process::{Command, Stdio};

use crate::audio::PcmBuffer;
use crate::audio_intel::{self, AudioReport};
use crate::image_intel::{
    cosine_similarity, dhash, hamming_distance, ImageIntelBackend, DEFAULT_CATEGORIES,
};
use crate::speech::TranscriptSegment;
use crate::vision::{edge_map, Detection, Image, ObjectTracker, TrackedObject};

// -------------------------------------------------------------------- probe

#[derive(Debug, Clone, PartialEq, Default)]
pub struct VideoProbe {
    pub duration_seconds: f32,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub video_codec: String,
    pub has_audio: bool,
    pub audio_codec: Option<String>,
}

pub fn probe_video(path: &std::path::Path) -> Result<VideoProbe, String> {
    let output = Command::new("ffprobe")
        .args([
            "-v", "error",
            "-show_entries", "format=duration",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate",
            "-of", "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("ffprobe unavailable: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(parse_probe(&String::from_utf8_lossy(&output.stdout)))
}

pub fn parse_probe(text: &str) -> VideoProbe {
    let mut probe = VideoProbe::default();
    let mut current_is_video = false;
    // ffprobe emits codec_name before codec_type within a stream
    // block, so buffer the name until the type arrives.
    let mut pending_codec: Option<String> = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key {
            "codec_type" => {
                current_is_video = value == "video";
                let current_is_audio = value == "audio";
                if current_is_audio {
                    probe.has_audio = true;
                }
                if let Some(codec) = pending_codec.take() {
                    if current_is_video {
                        probe.video_codec = codec;
                    } else if current_is_audio {
                        probe.audio_codec = Some(codec);
                    }
                }
            }
            "codec_name" => {
                pending_codec = Some(value.to_string());
            }
            "width" if current_is_video => probe.width = value.parse().unwrap_or(0),
            "height" if current_is_video => probe.height = value.parse().unwrap_or(0),
            "r_frame_rate" if current_is_video => {
                if let Some((num, den)) = value.split_once('/') {
                    let den: f32 = den.parse().unwrap_or(1.0);
                    if den > 0.0 {
                        probe.fps = num.parse::<f32>().unwrap_or(0.0) / den;
                    }
                }
            }
            "duration" => probe.duration_seconds = value.parse().unwrap_or(0.0),
            _ => {}
        }
    }
    probe
}

// -------------------------------------------------------------- frame sample

#[derive(Debug, Clone, PartialEq)]
pub struct SampledFrame {
    pub at_seconds: f32,
    pub image: Image,
}

/// Decode sampled frames as raw RGB via host ffmpeg (interim host
/// codec; native demux/decode is kernel-userspace future work).
/// Frames are scaled to `sample_width` for analysis speed.
pub fn sample_frames(
    path: &std::path::Path,
    probe: &VideoProbe,
    fps: f32,
    sample_width: u32,
    max_frames: usize,
) -> Result<Vec<SampledFrame>, String> {
    if probe.width == 0 || probe.height == 0 {
        return Err("video probe has no dimensions".into());
    }
    let sample_height =
        ((probe.height as f32 * sample_width as f32 / probe.width as f32) / 2.0).round() as u32 * 2;
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &format!("fps={fps},scale={sample_width}:{sample_height}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("ffmpeg unavailable: {e}"))?;
    let frame_bytes = (sample_width * sample_height * 3) as usize;
    let mut stdout = child.stdout.take().ok_or("ffmpeg stdout closed")?;
    let mut frames = Vec::new();
    let mut buffer = vec![0u8; frame_bytes];
    loop {
        if frames.len() >= max_frames {
            break;
        }
        match stdout.read_exact(&mut buffer) {
            Ok(()) => {
                let at_seconds = frames.len() as f32 / fps;
                frames.push(SampledFrame {
                    at_seconds,
                    image: Image::new(sample_width, sample_height, buffer.clone())?,
                });
            }
            Err(_) => break,
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    if frames.is_empty() {
        return Err("no frames decoded from video".into());
    }
    Ok(frames)
}

/// Extract one frame at native resolution (for keyframe captioning).
pub fn extract_frame_at(
    path: &std::path::Path,
    at_seconds: f32,
) -> Result<Image, String> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", &format!("{at_seconds:.2}"), "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"])
        .output()
        .map_err(|e| format!("ffmpeg unavailable: {e}"))?;
    if !output.status.success() || output.stdout.is_empty() {
        return Err("frame extraction failed".into());
    }
    crate::vision::decode_ppm(&output.stdout)
}

pub fn extract_audio(path: &std::path::Path) -> Result<PcmBuffer, String> {
    let temp = crate::test_tmp_dir("video-audio").join(format!(
        "audio-{}.wav",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "16000"])
        .arg(&temp)
        .status()
        .map_err(|e| format!("ffmpeg unavailable: {e}"))?;
    if !status.success() {
        return Err("audio extraction failed (no audio track?)".into());
    }
    let pcm = audio_intel::decode_audio_file(&temp);
    let _ = std::fs::remove_file(&temp);
    pcm
}

// ------------------------------------------------------------ scene analysis

fn color_histogram(image: &Image) -> [f32; 64] {
    let mut histogram = [0.0f32; 64];
    for pixel in image.pixels.chunks_exact(3) {
        let bin = ((pixel[0] >> 6) as usize) * 16
            + ((pixel[1] >> 6) as usize) * 4
            + (pixel[2] >> 6) as usize;
        histogram[bin] += 1.0;
    }
    let total = (image.width * image.height) as f32;
    for value in &mut histogram {
        *value /= total.max(1.0);
    }
    histogram
}

/// 0 = identical distribution, 1 = disjoint.
pub fn histogram_distance(a: &Image, b: &Image) -> f32 {
    let (ha, hb) = (color_histogram(a), color_histogram(b));
    ha.iter()
        .zip(hb.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / 2.0
}

/// Scene-cut score between consecutive sampled frames.
pub fn cut_score(previous: &Image, current: &Image) -> f32 {
    let histogram = histogram_distance(previous, current);
    let hash = hamming_distance(dhash(previous), dhash(current)) as f32 / 64.0;
    (histogram * 0.65 + hash * 0.35).clamp(0.0, 1.0)
}

pub const CUT_THRESHOLD: f32 = 0.42;

#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub index: usize,
    pub start_seconds: f32,
    pub end_seconds: f32,
    /// Frame indices (into sampled frames) belonging to this scene.
    pub frame_range: (usize, usize),
    pub keyframe_at_seconds: f32,
    pub caption: Option<String>,
    pub category: Option<(String, f32, f32)>,
    pub embedding: Vec<f32>,
    /// Mean absolute frame-to-frame change inside the scene, 0..1.
    pub motion_level: f32,
    /// Dominant camera pan estimate: ("static"|"left"|"right"|"up"|"down", strength)
    pub camera_motion: (&'static str, f32),
}

pub fn detect_scenes(frames: &[SampledFrame], duration_seconds: f32) -> Vec<(usize, usize)> {
    if frames.is_empty() {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut start = 0usize;
    for i in 1..frames.len() {
        if cut_score(&frames[i - 1].image, &frames[i].image) > CUT_THRESHOLD {
            ranges.push((start, i));
            start = i;
        }
    }
    ranges.push((start, frames.len()));
    let _ = duration_seconds;
    ranges
}

fn motion_level(frames: &[SampledFrame], range: (usize, usize)) -> f32 {
    if range.1 - range.0 < 2 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for i in range.0 + 1..range.1 {
        let a = frames[i - 1].image.grayscale();
        let b = frames[i].image.grayscale();
        let diff: f32 = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / a.len().max(1) as f32;
        total += diff;
    }
    total / (range.1 - range.0 - 1) as f32
}

/// Estimate global camera pan by exhaustive small-shift search on
/// downscaled grayscale (phase correlation's honest little sibling).
pub fn estimate_camera_motion(
    previous: &Image,
    current: &Image,
) -> (&'static str, f32) {
    let a = previous.resize(80, 50).grayscale();
    let b = current.resize(80, 50).grayscale();
    let (w, h) = (80i32, 50i32);
    let sad = |dx: i32, dy: i32| -> f32 {
        let (mut sum, mut count) = (0.0f32, 0usize);
        for y in 10..h - 10 {
            for x in 10..w - 10 {
                let sx = x + dx;
                let sy = y + dy;
                if (0..w).contains(&sx) && (0..h).contains(&sy) {
                    sum += (a[(y * w + x) as usize] - b[(sy * w + sx) as usize]).abs();
                    count += 1;
                }
            }
        }
        sum / count.max(1) as f32
    };
    let base = sad(0, 0);
    let (mut best, mut best_shift) = (base, (0, 0));
    for dy in -6..=6 {
        for dx in -6..=6 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let score = sad(dx, dy);
            if score < best {
                best = score;
                best_shift = (dx, dy);
            }
        }
    }
    // Require a real improvement and a real shift, else static.
    if best_shift == (0, 0) || base - best < 0.004 || base < 0.01 {
        return ("static", base);
    }
    let (dx, dy) = best_shift;
    // Content moving right in frame = camera panning left.
    let direction = if dx.abs() >= dy.abs() {
        if dx > 0 { "left" } else { "right" }
    } else if dy > 0 {
        "up"
    } else {
        "down"
    };
    (direction, base - best)
}

fn sharpest_frame(frames: &[SampledFrame], range: (usize, usize)) -> usize {
    (range.0..range.1)
        .max_by(|&a, &b| {
            let energy = |i: usize| edge_map(&frames[i].image).iter().sum::<f32>();
            energy(a).partial_cmp(&energy(b)).unwrap()
        })
        .unwrap_or(range.0)
}

// ------------------------------------------------------------------- report

#[derive(Debug, Clone, PartialEq)]
pub struct VideoReport {
    pub probe: VideoProbe,
    pub sample_fps: f32,
    pub scenes: Vec<Scene>,
    pub audio: Option<AudioReport>,
    pub transcript: Vec<TranscriptSegment>,
}

pub struct VideoAnalysisOptions {
    pub sample_fps: f32,
    pub max_frames: usize,
    pub caption_scenes: bool,
    pub analyze_audio: bool,
}

impl Default for VideoAnalysisOptions {
    fn default() -> Self {
        Self {
            sample_fps: 1.0,
            max_frames: 600,
            caption_scenes: true,
            analyze_audio: true,
        }
    }
}

pub fn analyze_video(
    path: &std::path::Path,
    image_backend: &mut dyn ImageIntelBackend,
    options: &VideoAnalysisOptions,
) -> Result<VideoReport, String> {
    let probe = probe_video(path)?;
    let frames = sample_frames(path, &probe, options.sample_fps, 320, options.max_frames)?;
    let ranges = detect_scenes(&frames, probe.duration_seconds);
    let mut scenes = Vec::new();
    for (index, range) in ranges.iter().enumerate() {
        let start_seconds = frames[range.0].at_seconds;
        let end_seconds = if range.1 < frames.len() {
            frames[range.1].at_seconds
        } else {
            probe.duration_seconds.max(frames[range.1 - 1].at_seconds)
        };
        let keyframe_index = sharpest_frame(&frames, *range);
        let keyframe_at = frames[keyframe_index].at_seconds;
        // Native-res keyframe for caption quality; sampled frame as
        // fallback (extraction can fail at stream edges).
        let keyframe = extract_frame_at(path, keyframe_at)
            .unwrap_or_else(|_| frames[keyframe_index].image.clone());
        let caption = if options.caption_scenes {
            image_backend.caption(&keyframe).ok()
        } else {
            None
        };
        let zero_shot = image_backend
            .zero_shot(&keyframe, DEFAULT_CATEGORIES)
            .unwrap_or_default();
        let embedding = image_backend
            .embed_image(&keyframe)
            .unwrap_or_default();
        let camera_motion = if range.1 - range.0 >= 2 {
            estimate_camera_motion(
                &frames[range.0].image,
                &frames[range.1 - 1].image,
            )
        } else {
            ("static", 0.0)
        };
        scenes.push(Scene {
            index,
            start_seconds,
            end_seconds,
            frame_range: *range,
            keyframe_at_seconds: keyframe_at,
            caption,
            category: zero_shot.into_iter().next(),
            embedding,
            motion_level: motion_level(&frames, *range),
            camera_motion,
        });
    }
    let audio = if options.analyze_audio && probe.has_audio {
        extract_audio(path)
            .ok()
            .map(|pcm| audio_intel::analyze(&pcm, Vec::new()))
    } else {
        None
    };
    Ok(VideoReport {
        probe,
        sample_fps: options.sample_fps,
        scenes,
        audio,
        transcript: Vec::new(),
    })
}

pub fn format_time(seconds: f32) -> String {
    let total = seconds.max(0.0) as u32;
    format!("{}:{:02}", total / 60, total % 60)
}

pub fn summarize_video(report: &VideoReport) -> String {
    let mut out = format!(
        "Video: {:.0}s, {}x{} {}, {} scene{} (cut accuracy ±{:.1}s at {:.1} fps sampling).\n",
        report.probe.duration_seconds,
        report.probe.width,
        report.probe.height,
        report.probe.video_codec,
        report.scenes.len(),
        if report.scenes.len() == 1 { "" } else { "s" },
        1.0 / report.sample_fps.max(0.1),
        report.sample_fps
    );
    for scene in &report.scenes {
        out.push_str(&format!(
            "  [{}-{}] {}",
            format_time(scene.start_seconds),
            format_time(scene.end_seconds),
            scene.caption.as_deref().unwrap_or("(no caption)")
        ));
        if let Some((category, probability, _)) = &scene.category {
            out.push_str(&format!(" — likely {category} ({:.0}%)", probability * 100.0));
        }
        out.push_str(&format!(
            "; motion {:.2}, camera {}",
            scene.motion_level, scene.camera_motion.0
        ));
        let speech: Vec<&str> = report
            .transcript
            .iter()
            .filter(|seg| {
                (seg.start_ms as f32 / 1000.0) < scene.end_seconds
                    && (seg.end_ms as f32 / 1000.0) > scene.start_seconds
            })
            .map(|seg| seg.text.as_str())
            .collect();
        if !speech.is_empty() {
            out.push_str(&format!("; speech: \"{}\"", speech.join(" ")));
        }
        out.push('\n');
    }
    if let Some(audio) = &report.audio {
        out.push_str(&format!("Audio: {}\n", audio_intel::summarize(audio)));
    }
    out
}

/// Rank scenes against a text query by CLIP embedding.
pub fn search_scenes(
    report: &VideoReport,
    backend: &mut dyn ImageIntelBackend,
    query: &str,
) -> Result<Vec<(usize, f32)>, String> {
    let query_embedding = backend.embed_text(query)?;
    let mut scored: Vec<(usize, f32)> = report
        .scenes
        .iter()
        .map(|scene| {
            (
                scene.index,
                cosine_similarity(&query_embedding, &scene.embedding),
            )
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    Ok(scored)
}

pub fn answer_video_question(
    report: &VideoReport,
    backend: &mut dyn ImageIntelBackend,
    question: &str,
) -> String {
    let q = question.to_lowercase();
    if q.contains("how many scene") {
        return format!(
            "{} scene{} detected (cuts accurate to ±{:.1}s).",
            report.scenes.len(),
            if report.scenes.len() == 1 { "" } else { "s" },
            1.0 / report.sample_fps.max(0.1)
        );
    }
    if q.contains("how long") || q.contains("duration") {
        return format!(
            "The video is {:.1} seconds, {}x{} {}.",
            report.probe.duration_seconds,
            report.probe.width,
            report.probe.height,
            report.probe.video_codec
        );
    }
    if q.contains("transcript") || q.contains("said") || q.contains("speech") {
        if report.transcript.is_empty() {
            return "No transcript available (not transcribed, or no speech detected)."
                .into();
        }
        return report
            .transcript
            .iter()
            .map(|seg| {
                format!(
                    "[{}] {}",
                    format_time(seg.start_ms as f32 / 1000.0),
                    seg.text
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    // "when does X appear / find X" -> scene search over the noun phrase.
    if q.contains("when") || q.contains("find") || q.contains("where") {
        let query = q
            .replace("when does", "")
            .replace("when is", "")
            .replace("when", "")
            .replace("find", "")
            .replace("where is", "")
            .replace("appear", "")
            .replace('?', "")
            .trim()
            .to_string();
        if !query.is_empty() {
            if let Ok(results) = search_scenes(report, backend, &query) {
                if let Some((scene_index, score)) = results.first() {
                    let scene = &report.scenes[*scene_index];
                    return format!(
                        "Best match for \"{query}\": scene {} at {}-{} (similarity {:.3}){}.",
                        scene.index + 1,
                        format_time(scene.start_seconds),
                        format_time(scene.end_seconds),
                        score,
                        scene
                            .caption
                            .as_ref()
                            .map(|c| format!(" — {c}"))
                            .unwrap_or_default()
                    );
                }
            }
        }
    }
    if q.contains("summary") || q.contains("summarize") || q.contains("what happens")
        || q.contains("describe")
    {
        return summarize_video(report);
    }
    "I can answer: how many scenes, how long, transcript/speech, when something appears (scene search), or summarize the video.".into()
}

/// Track detections across sampled frames (19E tracker). Caller
/// supplies per-frame detections from any vision backend.
pub fn track_across_frames(
    per_frame_detections: &[Vec<Detection>],
) -> Vec<TrackedObject> {
    let mut tracker = ObjectTracker::new();
    let mut last = Vec::new();
    for detections in per_frame_detections {
        last = tracker.update(detections);
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_intel::MockImageIntelBackend;

    fn frame(at: f32, color: [u8; 3]) -> SampledFrame {
        let mut image = Image::solid(64, 40, color);
        image.fill_rect(8, 8, 20, 14, [color[2], color[0], color[1]]);
        SampledFrame {
            at_seconds: at,
            image,
        }
    }

    #[test]
    fn probe_parsing() {
        let text = "codec_name=h264\ncodec_type=video\nwidth=640\nheight=400\nr_frame_rate=25/1\ncodec_name=aac\ncodec_type=audio\nr_frame_rate=0/0\nduration=12.000000\n";
        let probe = parse_probe(text);
        assert_eq!(probe.width, 640);
        assert_eq!(probe.fps, 25.0);
        assert!(probe.has_audio);
        assert_eq!(probe.audio_codec.as_deref(), Some("aac"));
        assert_eq!(probe.duration_seconds, 12.0);
    }

    #[test]
    fn scene_cut_detection() {
        let frames = vec![
            frame(0.0, [200, 60, 60]),
            frame(1.0, [205, 62, 58]),
            frame(2.0, [198, 58, 62]),
            frame(3.0, [40, 60, 210]),
            frame(4.0, [42, 58, 205]),
            frame(5.0, [60, 200, 80]),
        ];
        assert!(cut_score(&frames[0].image, &frames[1].image) < CUT_THRESHOLD);
        assert!(cut_score(&frames[2].image, &frames[3].image) > CUT_THRESHOLD);
        let ranges = detect_scenes(&frames, 6.0);
        assert_eq!(ranges, vec![(0, 3), (3, 5), (5, 6)]);
    }

    #[test]
    fn camera_pan_estimation() {
        // Textured scene, shifted right by 4px at 80-wide scale:
        // content moves right => camera panned left.
        let mut base = Image::solid(160, 100, [30, 30, 30]);
        for i in 0..12 {
            base.fill_rect(i * 13 % 140, i * 7 % 80, 12, 9, [220, 200, 60]);
        }
        let mut shifted = Image::solid(160, 100, [30, 30, 30]);
        for y in 0..100 {
            for x in 8..160 {
                shifted.set_pixel(x, y, base.pixel(x - 8, y));
            }
        }
        let (direction, strength) = estimate_camera_motion(&base, &shifted);
        assert_eq!(direction, "left", "strength {strength}");
        let (still, _) = estimate_camera_motion(&base, &base);
        assert_eq!(still, "static");
    }

    #[test]
    fn summary_and_qa_with_mock() {
        let mut backend = MockImageIntelBackend;
        let frames = vec![frame(0.0, [200, 60, 60]), frame(1.0, [40, 60, 210])];
        let ranges = detect_scenes(&frames, 2.0);
        let mut scenes = Vec::new();
        for (index, range) in ranges.iter().enumerate() {
            scenes.push(Scene {
                index,
                start_seconds: frames[range.0].at_seconds,
                end_seconds: frames[range.0].at_seconds + 1.0,
                frame_range: *range,
                keyframe_at_seconds: frames[range.0].at_seconds,
                caption: Some(format!("scene {}", index + 1)),
                category: Some(("an indoor scene".into(), 0.5, 0.2)),
                embedding: backend.embed_image(&frames[range.0].image).unwrap(),
                motion_level: 0.0,
                camera_motion: ("static", 0.0),
            });
        }
        let report = VideoReport {
            probe: VideoProbe {
                duration_seconds: 2.0,
                width: 640,
                height: 400,
                fps: 25.0,
                video_codec: "h264".into(),
                has_audio: false,
                audio_codec: None,
            },
            sample_fps: 1.0,
            scenes,
            audio: None,
            transcript: Vec::new(),
        };
        let summary = summarize_video(&report);
        assert!(summary.contains("2 scenes"), "{summary}");
        assert!(answer_video_question(&report, &mut backend, "How many scenes?")
            .contains("2 scenes"));
        assert!(answer_video_question(&report, &mut backend, "How long is it?")
            .contains("2.0 seconds"));
        assert!(answer_video_question(&report, &mut backend, "What was said?")
            .contains("No transcript"));
        assert_eq!(format_time(75.0), "1:15");
    }

    #[test]
    fn tracking_across_frames() {
        use crate::vision::BoundingBox;
        let detection = |x: f32| Detection {
            label: "cat".into(),
            confidence: 0.9,
            bbox: BoundingBox {
                x,
                y: 0.3,
                width: 0.2,
                height: 0.2,
            },
        };
        let frames = vec![
            vec![detection(0.1)],
            vec![detection(0.13)],
            vec![detection(0.16)],
        ];
        let tracks = track_across_frames(&frames);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].frames_seen, 3);
    }
}
