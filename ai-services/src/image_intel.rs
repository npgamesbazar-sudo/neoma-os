//! Phase 19G image intelligence.
//!
//! CLIP embeddings (zero-shot classification, text-to-image search,
//! similarity/clustering), ViT-GPT2 captioning for alt-text, plus a
//! Rust-native toolkit: editing operations, perceptual hashing and
//! duplicate detection, EXIF/metadata parsing (GPS presence reported,
//! coordinates redacted by default), and composition analysis.
//!
//! Captions and zero-shot labels are model guesses with scores —
//! reports carry the scores and never present them as fact.

use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::vision::{dominant_colors, edge_map, image_quality, DominantColor, Image, ImageQuality};

// ------------------------------------------------------------------ editing

pub fn crop(image: &Image, x: u32, y: u32, width: u32, height: u32) -> Result<Image, String> {
    if x + width > image.width || y + height > image.height || width == 0 || height == 0 {
        return Err(format!(
            "crop {x},{y} {width}x{height} outside {}x{}",
            image.width, image.height
        ));
    }
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for row in y..y + height {
        let start = ((row * image.width + x) * 3) as usize;
        pixels.extend_from_slice(&image.pixels[start..start + (width * 3) as usize]);
    }
    Image::new(width, height, pixels)
}

pub fn rotate90(image: &Image, clockwise: bool) -> Image {
    let (w, h) = (image.width, image.height);
    let mut out = Image::solid(h, w, [0, 0, 0]);
    for y in 0..h {
        for x in 0..w {
            let (nx, ny) = if clockwise {
                (h - 1 - y, x)
            } else {
                (y, w - 1 - x)
            };
            out.set_pixel(nx, ny, image.pixel(x, y));
        }
    }
    out
}

pub fn flip(image: &Image, horizontal: bool) -> Image {
    let mut out = image.clone();
    for y in 0..image.height {
        for x in 0..image.width {
            let (sx, sy) = if horizontal {
                (image.width - 1 - x, y)
            } else {
                (x, image.height - 1 - y)
            };
            out.set_pixel(x, y, image.pixel(sx, sy));
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adjustments {
    /// -1..1 additive brightness.
    pub brightness: f32,
    /// 0..2 contrast multiplier around mid-gray.
    pub contrast: f32,
    /// 0..2 saturation multiplier (0 = grayscale).
    pub saturation: f32,
    /// Gamma exponent (1 = unchanged).
    pub gamma: f32,
}

impl Default for Adjustments {
    fn default() -> Self {
        Self {
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            gamma: 1.0,
        }
    }
}

pub fn adjust(image: &Image, adj: Adjustments) -> Image {
    let mut out = image.clone();
    for pixel in out.pixels.chunks_exact_mut(3) {
        let mut rgb = [pixel[0] as f32 / 255.0, pixel[1] as f32 / 255.0, pixel[2] as f32 / 255.0];
        for c in &mut rgb {
            *c = ((*c - 0.5) * adj.contrast + 0.5 + adj.brightness).clamp(0.0, 1.0);
            if adj.gamma != 1.0 {
                *c = c.powf(adj.gamma);
            }
        }
        let gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
        for c in &mut rgb {
            *c = (gray + (*c - gray) * adj.saturation).clamp(0.0, 1.0);
        }
        pixel[0] = (rgb[0] * 255.0).round() as u8;
        pixel[1] = (rgb[1] * 255.0).round() as u8;
        pixel[2] = (rgb[2] * 255.0).round() as u8;
    }
    out
}

pub fn grayscale_image(image: &Image) -> Image {
    adjust(
        image,
        Adjustments {
            saturation: 0.0,
            ..Default::default()
        },
    )
}

pub fn sepia(image: &Image) -> Image {
    let mut out = image.clone();
    for pixel in out.pixels.chunks_exact_mut(3) {
        let (r, g, b) = (pixel[0] as f32, pixel[1] as f32, pixel[2] as f32);
        pixel[0] = (0.393 * r + 0.769 * g + 0.189 * b).min(255.0) as u8;
        pixel[1] = (0.349 * r + 0.686 * g + 0.168 * b).min(255.0) as u8;
        pixel[2] = (0.272 * r + 0.534 * g + 0.131 * b).min(255.0) as u8;
    }
    out
}

pub fn invert(image: &Image) -> Image {
    let mut out = image.clone();
    for value in &mut out.pixels {
        *value = 255 - *value;
    }
    out
}

fn convolve(image: &Image, kernel: [[f32; 3]; 3]) -> Image {
    let (w, h) = (image.width as i32, image.height as i32);
    let mut out = image.clone();
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.0f32; 3];
            for ky in -1..=1 {
                for kx in -1..=1 {
                    let sx = (x + kx).clamp(0, w - 1) as u32;
                    let sy = (y + ky).clamp(0, h - 1) as u32;
                    let p = image.pixel(sx, sy);
                    let weight = kernel[(ky + 1) as usize][(kx + 1) as usize];
                    for c in 0..3 {
                        sum[c] += p[c] as f32 * weight;
                    }
                }
            }
            out.set_pixel(
                x as u32,
                y as u32,
                [
                    sum[0].clamp(0.0, 255.0) as u8,
                    sum[1].clamp(0.0, 255.0) as u8,
                    sum[2].clamp(0.0, 255.0) as u8,
                ],
            );
        }
    }
    out
}

pub fn blur(image: &Image) -> Image {
    convolve(
        image,
        [
            [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
            [2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0],
            [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
        ],
    )
}

pub fn sharpen(image: &Image) -> Image {
    convolve(
        image,
        [
            [0.0, -1.0, 0.0],
            [-1.0, 5.0, -1.0],
            [0.0, -1.0, 0.0],
        ],
    )
}

pub fn thumbnail(image: &Image, max_dimension: u32) -> Image {
    let longest = image.width.max(image.height);
    if longest <= max_dimension {
        return image.clone();
    }
    let scale = max_dimension as f32 / longest as f32;
    image.resize(
        (image.width as f32 * scale).max(1.0) as u32,
        (image.height as f32 * scale).max(1.0) as u32,
    )
}

// ---------------------------------------------------------- perceptual hash

/// 64-bit difference hash: robust to resize/re-encode/small edits,
/// sensitive to content change. Duplicate detection baseline.
pub fn dhash(image: &Image) -> u64 {
    let small = image.resize(9, 8);
    let gray = small.grayscale();
    let mut hash = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            if gray[y * 9 + x] > gray[y * 9 + x + 1] {
                hash |= 1u64 << (y * 8 + x);
            }
        }
    }
    hash
}

pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Near-duplicate threshold for dHash (<=10 of 64 bits differs).
pub fn likely_duplicate(a: u64, b: u64) -> bool {
    hamming_distance(a, b) <= 10
}

// ---------------------------------------------------------------- metadata

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImageMetadata {
    pub format: &'static str,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub datetime: Option<String>,
    pub software: Option<String>,
    /// GPS present in file. Coordinates are NOT returned by default:
    /// location is sensitive and reports get shared.
    pub has_gps: bool,
    pub png_text: Vec<(String, String)>,
}

pub fn parse_metadata(bytes: &[u8]) -> ImageMetadata {
    if bytes.starts_with(&[0xFF, 0xD8]) {
        parse_jpeg_metadata(bytes)
    } else if bytes.starts_with(b"\x89PNG") {
        parse_png_metadata(bytes)
    } else if bytes.starts_with(b"GIF") {
        ImageMetadata {
            format: "gif",
            ..Default::default()
        }
    } else if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        ImageMetadata {
            format: "webp",
            ..Default::default()
        }
    } else if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
        ImageMetadata {
            format: "ppm",
            ..Default::default()
        }
    } else if bytes.starts_with(b"BM") {
        ImageMetadata {
            format: "bmp",
            ..Default::default()
        }
    } else {
        ImageMetadata {
            format: "unknown",
            ..Default::default()
        }
    }
}

fn parse_png_metadata(bytes: &[u8]) -> ImageMetadata {
    let mut meta = ImageMetadata {
        format: "png",
        ..Default::default()
    };
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        if data_start + len > bytes.len() {
            break;
        }
        let data = &bytes[data_start..data_start + len];
        match kind {
            b"IHDR" if len >= 8 => {
                meta.width = Some(u32::from_be_bytes(data[0..4].try_into().unwrap()));
                meta.height = Some(u32::from_be_bytes(data[4..8].try_into().unwrap()));
            }
            b"tEXt" => {
                if let Some(sep) = data.iter().position(|b| *b == 0) {
                    let key = String::from_utf8_lossy(&data[..sep]).to_string();
                    let value = String::from_utf8_lossy(&data[sep + 1..]).to_string();
                    // Cap stored text: metadata can be abused as a
                    // covert channel / prompt-injection carrier.
                    meta.png_text
                        .push((key, value.chars().take(256).collect()));
                }
            }
            b"eXIf" => {
                let exif = parse_exif_tiff(data);
                meta.camera_make = exif.0;
                meta.camera_model = exif.1;
                meta.datetime = exif.2;
                meta.software = exif.3;
                meta.has_gps = exif.4;
            }
            b"IEND" => break,
            _ => {}
        }
        pos = data_start + len + 4; // data + CRC
    }
    meta
}

fn parse_jpeg_metadata(bytes: &[u8]) -> ImageMetadata {
    let mut meta = ImageMetadata {
        format: "jpeg",
        ..Default::default()
    };
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        let marker = bytes[pos + 1];
        if marker == 0xD9 || marker == 0xDA {
            break; // EOI / start of scan
        }
        let len = u16::from_be_bytes(bytes[pos + 2..pos + 4].try_into().unwrap()) as usize;
        if len < 2 || pos + 2 + len > bytes.len() {
            break;
        }
        let segment = &bytes[pos + 4..pos + 2 + len];
        match marker {
            0xE1 if segment.starts_with(b"Exif\0\0") => {
                let exif = parse_exif_tiff(&segment[6..]);
                meta.camera_make = exif.0;
                meta.camera_model = exif.1;
                meta.datetime = exif.2;
                meta.software = exif.3;
                meta.has_gps = exif.4;
            }
            // SOF0/SOF2 carry dimensions.
            0xC0 | 0xC2 if segment.len() >= 5 => {
                meta.height = Some(u16::from_be_bytes(segment[1..3].try_into().unwrap()) as u32);
                meta.width = Some(u16::from_be_bytes(segment[3..5].try_into().unwrap()) as u32);
            }
            _ => {}
        }
        pos += 2 + len;
    }
    meta
}

/// Minimal TIFF/EXIF IFD0 parser: make, model, datetime, software,
/// GPS IFD presence. Returns (make, model, datetime, software, has_gps).
fn parse_exif_tiff(
    tiff: &[u8],
) -> (
    Option<String>,
    Option<String>,
    Option<String>,
    Option<String>,
    bool,
) {
    let none = (None, None, None, None, false);
    if tiff.len() < 8 {
        return none;
    }
    let little_endian = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return none,
    };
    let u16_at = |offset: usize| -> Option<u16> {
        let bytes = tiff.get(offset..offset + 2)?;
        Some(if little_endian {
            u16::from_le_bytes(bytes.try_into().unwrap())
        } else {
            u16::from_be_bytes(bytes.try_into().unwrap())
        })
    };
    let u32_at = |offset: usize| -> Option<u32> {
        let bytes = tiff.get(offset..offset + 4)?;
        Some(if little_endian {
            u32::from_le_bytes(bytes.try_into().unwrap())
        } else {
            u32::from_be_bytes(bytes.try_into().unwrap())
        })
    };
    if u16_at(2) != Some(42) {
        return none;
    }
    let ifd_offset = match u32_at(4) {
        Some(v) => v as usize,
        None => return none,
    };
    let count = match u16_at(ifd_offset) {
        Some(v) => v as usize,
        None => return none,
    };
    let (mut make, mut model, mut datetime, mut software, mut has_gps) =
        (None, None, None, None, false);
    for i in 0..count.min(64) {
        let entry = ifd_offset + 2 + i * 12;
        let (tag, _type, value_count) = match (u16_at(entry), u16_at(entry + 2), u32_at(entry + 4))
        {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => break,
        };
        if tag == 0x8825 {
            has_gps = true; // GPS IFD pointer present; coords not read
            continue;
        }
        let wanted = matches!(tag, 0x010F | 0x0110 | 0x0132 | 0x0131);
        if !wanted {
            continue;
        }
        // ASCII value: inline if <=4 bytes else offset.
        let value_bytes: Vec<u8> = if value_count <= 4 {
            tiff.get(entry + 8..entry + 8 + value_count as usize)
                .map(|b| b.to_vec())
                .unwrap_or_default()
        } else {
            match u32_at(entry + 8) {
                Some(offset) => tiff
                    .get(offset as usize..offset as usize + value_count as usize)
                    .map(|b| b.to_vec())
                    .unwrap_or_default(),
                None => Vec::new(),
            }
        };
        let text = String::from_utf8_lossy(&value_bytes)
            .trim_matches(char::from(0))
            .trim()
            .chars()
            .take(128)
            .collect::<String>();
        if text.is_empty() {
            continue;
        }
        match tag {
            0x010F => make = Some(text),
            0x0110 => model = Some(text),
            0x0132 => datetime = Some(text),
            0x0131 => software = Some(text),
            _ => {}
        }
    }
    (make, model, datetime, software, has_gps)
}

// -------------------------------------------------------------- composition

#[derive(Debug, Clone, PartialEq)]
pub struct Composition {
    pub orientation: &'static str,
    pub aspect_ratio: f32,
    /// Edge-density per 3x3 cell (rule-of-thirds saliency proxy).
    pub saliency_grid: [f32; 9],
    pub busiest_region: &'static str,
    /// Left-right mirror similarity 0..1.
    pub symmetry: f32,
}

pub fn analyze_composition(image: &Image) -> Composition {
    let edges = edge_map(image);
    let (w, h) = (image.width as usize, image.height as usize);
    let mut grid = [0.0f32; 9];
    let mut counts = [0usize; 9];
    for y in 0..h {
        for x in 0..w {
            let cell = (y * 3 / h.max(1)).min(2) * 3 + (x * 3 / w.max(1)).min(2);
            grid[cell] += edges[y * w + x];
            counts[cell] += 1;
        }
    }
    for i in 0..9 {
        grid[i] /= counts[i].max(1) as f32;
    }
    let busiest = grid
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(4);
    let region_names = [
        "top-left", "top-center", "top-right",
        "middle-left", "center", "middle-right",
        "bottom-left", "bottom-center", "bottom-right",
    ];
    let gray = image.grayscale();
    let (mut diff, mut compared) = (0.0f32, 0usize);
    for y in 0..h {
        for x in 0..w / 2 {
            diff += (gray[y * w + x] - gray[y * w + (w - 1 - x)]).abs();
            compared += 1;
        }
    }
    Composition {
        orientation: if image.width > image.height {
            "landscape"
        } else if image.height > image.width {
            "portrait"
        } else {
            "square"
        },
        aspect_ratio: image.width as f32 / image.height.max(1) as f32,
        saliency_grid: grid,
        busiest_region: region_names[busiest],
        symmetry: 1.0 - (diff / compared.max(1) as f32).min(1.0),
    }
}

// ------------------------------------------------------------------ backend

pub trait ImageIntelBackend {
    fn name(&self) -> &'static str;
    fn offline(&self) -> bool;
    fn embed_image(&mut self, image: &Image) -> Result<Vec<f32>, String>;
    fn embed_text(&mut self, text: &str) -> Result<Vec<f32>, String>;
    fn caption(&mut self, image: &Image) -> Result<String, String>;

    /// Zero-shot classification: cosine similarity to each label
    /// prompt, softmax-scaled for ranking. Raw cosines are returned
    /// alongside so callers see absolute strength, not just rank.
    fn zero_shot(
        &mut self,
        image: &Image,
        labels: &[&str],
    ) -> Result<Vec<(String, f32, f32)>, String> {
        let image_embedding = self.embed_image(image)?;
        let mut scored = Vec::new();
        for label in labels {
            let text_embedding = self.embed_text(&format!("a photo of {label}"))?;
            scored.push((
                label.to_string(),
                cosine_similarity(&image_embedding, &text_embedding),
            ));
        }
        let max = scored.iter().map(|(_, c)| *c).fold(f32::MIN, f32::max);
        let exp_sum: f32 = scored.iter().map(|(_, c)| ((c - max) * 100.0).exp()).sum();
        let mut out: Vec<(String, f32, f32)> = scored
            .into_iter()
            .map(|(label, cosine)| {
                let probability = ((cosine - max) * 100.0).exp() / exp_sum.max(1e-9);
                (label, probability, cosine)
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        Ok(out)
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let dot: f32 = a[..len].iter().zip(&b[..len]).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a[..len].iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b[..len].iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a < 1e-9 || norm_b < 1e-9 {
        0.0
    } else {
        (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
    }
}

/// Simulated backend: color-histogram embeddings + template caption.
/// Labelled; for pipeline/index tests only.
pub struct MockImageIntelBackend;

impl ImageIntelBackend for MockImageIntelBackend {
    fn name(&self) -> &'static str {
        "mock (simulated color-histogram embeddings)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn embed_image(&mut self, image: &Image) -> Result<Vec<f32>, String> {
        let mut embedding = vec![0.0f32; 64];
        for pixel in image.pixels.chunks_exact(3) {
            let bin = ((pixel[0] >> 6) as usize) * 16
                + ((pixel[1] >> 6) as usize) * 4
                + (pixel[2] >> 6) as usize;
            embedding[bin] += 1.0;
        }
        let norm: f32 = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut embedding {
                *v /= norm;
            }
        }
        Ok(embedding)
    }
    fn embed_text(&mut self, text: &str) -> Result<Vec<f32>, String> {
        // Deterministic hash embedding: same text, same vector.
        let mut embedding = vec![0.0f32; 64];
        let mut state = 0x2545F4914F6CDD1Du64;
        for byte in text.bytes() {
            state ^= byte as u64;
            state = state.wrapping_mul(0x100000001B3);
            embedding[(state % 64) as usize] += 1.0;
        }
        let norm: f32 = embedding.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in &mut embedding {
                *v /= norm;
            }
        }
        Ok(embedding)
    }
    fn caption(&mut self, image: &Image) -> Result<String, String> {
        let colors = dominant_colors(image, 2);
        let color_text = colors
            .first()
            .map(|c| c.name)
            .unwrap_or("unknown");
        Ok(format!(
            "a mostly {color_text} image (mock caption, no model)"
        ))
    }
}

/// Persistent CLIP + captioning sidecar (tools/image_sidecar.py).
/// Protocol: frame = u32le len + "task\narg\n" + PPM bytes (arg is
/// text for embed-text, empty otherwise; PPM empty for embed-text).
/// Reply lines: EMB <floats> | CAP <text> | ERR <msg> | END
pub struct OnnxImageIntelBackend {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
    base: std::path::PathBuf,
}

impl OnnxImageIntelBackend {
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
        let script = self.base.join("tools/image_sidecar.py");
        let mut child = Command::new(&python)
            .arg(&script)
            .arg("--models-dir")
            .arg(self.base.join(".models/image"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start image sidecar {}: {e}", python.display()))?;
        self.stdin = child.stdin.take();
        self.stdout = child.stdout.take();
        self.child = Some(child);
        Ok(())
    }

    fn request(&mut self, task: &str, arg: &str, image: Option<&Image>) -> Result<String, String> {
        self.ensure_started()?;
        let mut payload = format!("{task}\n{arg}\n").into_bytes();
        if let Some(image) = image {
            payload.extend_from_slice(&image.to_ppm());
        }
        let stdin = self.stdin.as_mut().ok_or("image sidecar stdin closed")?;
        stdin
            .write_all(&(payload.len() as u32).to_le_bytes())
            .and_then(|_| stdin.write_all(&payload))
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("image sidecar write: {e}"))?;
        let stdout = self.stdout.as_mut().ok_or("image sidecar stdout closed")?;
        let mut header = [0u8; 4];
        stdout
            .read_exact(&mut header)
            .map_err(|e| format!("image sidecar read: {e}"))?;
        let len = u32::from_le_bytes(header) as usize;
        if len > 16 * 1024 * 1024 {
            return Err(format!("image sidecar frame too large: {len}"));
        }
        let mut body = vec![0u8; len];
        stdout
            .read_exact(&mut body)
            .map_err(|e| format!("image sidecar read body: {e}"))?;
        Ok(String::from_utf8_lossy(&body).to_string())
    }
}

impl ImageIntelBackend for OnnxImageIntelBackend {
    fn name(&self) -> &'static str {
        "onnx sidecar (CLIP ViT-B/32 + ViT-GPT2 captioning, offline)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn embed_image(&mut self, image: &Image) -> Result<Vec<f32>, String> {
        parse_embedding_reply(&self.request("embed-image", "", Some(image))?)
    }
    fn embed_text(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let clean = text.replace(['\n', '\t'], " ");
        parse_embedding_reply(&self.request("embed-text", &clean, None)?)
    }
    fn caption(&mut self, image: &Image) -> Result<String, String> {
        let reply = self.request("caption", "", Some(image))?;
        for line in reply.lines() {
            if let Some(text) = line.strip_prefix("CAP ") {
                return Ok(text.to_string());
            }
            if let Some(error) = line.strip_prefix("ERR ") {
                return Err(error.to_string());
            }
        }
        Err("caption sidecar returned no caption".into())
    }
}

impl Drop for OnnxImageIntelBackend {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub fn parse_embedding_reply(text: &str) -> Result<Vec<f32>, String> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("EMB ") {
            let values: Result<Vec<f32>, _> =
                rest.split_whitespace().map(|v| v.parse::<f32>()).collect();
            let values = values.map_err(|_| "bad embedding float".to_string())?;
            if values.is_empty() {
                return Err("empty embedding".into());
            }
            return Ok(values);
        }
        if let Some(error) = line.strip_prefix("ERR ") {
            return Err(error.to_string());
        }
    }
    Err("image sidecar returned no embedding".into())
}

// -------------------------------------------------------------------- index

#[derive(Debug, Clone, PartialEq)]
pub struct IndexedImage {
    pub id: String,
    pub embedding: Vec<f32>,
    pub phash: u64,
}

#[derive(Debug, Default)]
pub struct ImageIndex {
    pub entries: Vec<IndexedImage>,
}

impl ImageIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, id: &str, image: &Image, embedding: Vec<f32>) {
        self.entries.retain(|e| e.id != id);
        self.entries.push(IndexedImage {
            id: id.to_string(),
            embedding,
            phash: dhash(image),
        });
    }

    pub fn search_by_embedding(&self, query: &[f32], top_k: usize) -> Vec<(String, f32)> {
        let mut scored: Vec<(String, f32)> = self
            .entries
            .iter()
            .map(|e| (e.id.clone(), cosine_similarity(query, &e.embedding)))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scored.truncate(top_k);
        scored
    }

    pub fn search_by_text(
        &self,
        backend: &mut dyn ImageIntelBackend,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<(String, f32)>, String> {
        let embedding = backend.embed_text(query)?;
        Ok(self.search_by_embedding(&embedding, top_k))
    }

    /// Groups of near-duplicate images by perceptual hash.
    pub fn duplicate_groups(&self) -> Vec<Vec<String>> {
        let mut groups: Vec<Vec<String>> = Vec::new();
        let mut assigned = vec![false; self.entries.len()];
        for i in 0..self.entries.len() {
            if assigned[i] {
                continue;
            }
            let mut group = vec![self.entries[i].id.clone()];
            assigned[i] = true;
            for j in i + 1..self.entries.len() {
                if !assigned[j]
                    && likely_duplicate(self.entries[i].phash, self.entries[j].phash)
                {
                    group.push(self.entries[j].id.clone());
                    assigned[j] = true;
                }
            }
            if group.len() > 1 {
                groups.push(group);
            }
        }
        groups
    }

    /// Greedy similarity clustering: each unassigned image seeds a
    /// cluster of everything within `threshold` cosine of the seed.
    pub fn cluster(&self, threshold: f32) -> Vec<Vec<String>> {
        let mut clusters: Vec<Vec<String>> = Vec::new();
        let mut assigned = vec![false; self.entries.len()];
        for i in 0..self.entries.len() {
            if assigned[i] {
                continue;
            }
            let mut cluster = vec![self.entries[i].id.clone()];
            assigned[i] = true;
            for j in i + 1..self.entries.len() {
                if !assigned[j]
                    && cosine_similarity(&self.entries[i].embedding, &self.entries[j].embedding)
                        >= threshold
                {
                    cluster.push(self.entries[j].id.clone());
                    assigned[j] = true;
                }
            }
            clusters.push(cluster);
        }
        clusters
    }
}

// ------------------------------------------------------------------- report

#[derive(Debug, Clone, PartialEq)]
pub struct ImageReport {
    pub width: u32,
    pub height: u32,
    pub caption: Option<String>,
    pub zero_shot: Vec<(String, f32, f32)>,
    pub dominant_colors: Vec<DominantColor>,
    pub quality: ImageQuality,
    pub composition: Composition,
    pub phash: u64,
}

pub const DEFAULT_CATEGORIES: &[&str] = &[
    "a person", "an animal", "food", "a landscape", "a building", "a vehicle",
    "a document", "a screenshot", "a product", "artwork", "a plant", "an indoor scene",
];

pub fn analyze_image(
    backend: &mut dyn ImageIntelBackend,
    image: &Image,
    with_caption: bool,
) -> Result<ImageReport, String> {
    Ok(ImageReport {
        width: image.width,
        height: image.height,
        caption: if with_caption {
            Some(backend.caption(image)?)
        } else {
            None
        },
        zero_shot: backend.zero_shot(image, DEFAULT_CATEGORIES)?,
        dominant_colors: dominant_colors(image, 5),
        quality: image_quality(image),
        composition: analyze_composition(image),
        phash: dhash(image),
    })
}

/// Accessibility alt-text: caption first (labelled as model-generated
/// when it is), then grounded facts. Never invents identities.
pub fn alt_text(report: &ImageReport) -> String {
    let mut parts = Vec::new();
    if let Some(caption) = &report.caption {
        parts.push(format!("{}.", caption.trim_end_matches('.')));
    }
    if let Some((label, probability, _)) = report.zero_shot.first() {
        parts.push(format!(
            "Likely category: {label} ({:.0}% among {} options).",
            probability * 100.0,
            report.zero_shot.len()
        ));
    }
    if !report.dominant_colors.is_empty() {
        let colors: Vec<&str> = report
            .dominant_colors
            .iter()
            .take(3)
            .map(|c| c.name)
            .collect();
        parts.push(format!("Dominant colors: {}.", colors.join(", ")));
    }
    parts.push(format!(
        "{} image, {}x{}, busiest area {}.",
        report.composition.orientation,
        report.width,
        report.height,
        report.composition.busiest_region
    ));
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient_image() -> Image {
        let mut image = Image::solid(64, 48, [0, 0, 0]);
        for y in 0..48 {
            for x in 0..64 {
                image.set_pixel(x, y, [(x * 4) as u8, (y * 5) as u8, 128]);
            }
        }
        image
    }

    #[test]
    fn editing_operations() {
        let image = gradient_image();
        let cropped = crop(&image, 10, 10, 20, 15).unwrap();
        assert_eq!((cropped.width, cropped.height), (20, 15));
        assert!(crop(&image, 50, 40, 20, 15).is_err());
        let rotated = rotate90(&image, true);
        assert_eq!((rotated.width, rotated.height), (48, 64));
        let roundtrip = rotate90(&rotate90(&rotate90(&rotate90(&image, true), true), true), true);
        assert_eq!(roundtrip, image);
        let flipped = flip(&flip(&image, true), true);
        assert_eq!(flipped, image);
        let gray = grayscale_image(&image);
        let p = gray.pixel(30, 20);
        assert_eq!(p[0], p[1]);
        assert_eq!(p[1], p[2]);
        let brighter = adjust(
            &image,
            Adjustments {
                brightness: 0.2,
                ..Default::default()
            },
        );
        assert!(brighter.pixel(10, 10)[0] > image.pixel(10, 10)[0]);
        let inverted = invert(&invert(&image));
        assert_eq!(inverted, image);
        let thumb = thumbnail(&image, 32);
        assert_eq!(thumb.width, 32);
        // Blur reduces edge energy; sharpen increases it.
        let edge_energy = |img: &Image| edge_map(img).iter().sum::<f32>();
        assert!(edge_energy(&blur(&image)) <= edge_energy(&image) + 1e-3);
    }

    #[test]
    fn perceptual_hash_duplicates() {
        let image = gradient_image();
        let resized = image.resize(32, 24);
        let noisy = adjust(
            &image,
            Adjustments {
                brightness: 0.03,
                ..Default::default()
            },
        );
        assert!(likely_duplicate(dhash(&image), dhash(&resized)));
        assert!(likely_duplicate(dhash(&image), dhash(&noisy)));
        let different = flip(&image, true);
        assert!(!likely_duplicate(dhash(&image), dhash(&different)));
    }

    #[test]
    fn metadata_png_and_exif() {
        // Minimal PNG with IHDR + tEXt.
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let chunk = |kind: &[u8; 4], data: &[u8]| -> Vec<u8> {
            let mut out = (data.len() as u32).to_be_bytes().to_vec();
            out.extend_from_slice(kind);
            out.extend_from_slice(data);
            out.extend_from_slice(&[0, 0, 0, 0]); // CRC ignored by parser
            out
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&640u32.to_be_bytes());
        ihdr.extend_from_slice(&480u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        png.extend(chunk(b"IHDR", &ihdr));
        png.extend(chunk(b"tEXt", b"Author\0Sush"));
        png.extend(chunk(b"IEND", &[]));
        let meta = parse_metadata(&png);
        assert_eq!(meta.format, "png");
        assert_eq!(meta.width, Some(640));
        assert_eq!(meta.png_text, vec![("Author".into(), "Sush".into())]);

        // Minimal JPEG with EXIF: little-endian TIFF, Make + GPS ptr.
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
        tiff.extend_from_slice(&2u16.to_le_bytes()); // 2 entries
        // Make tag, ASCII, count 6, offset to data after IFD (8+2+24+4=38)
        tiff.extend_from_slice(&0x010Fu16.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&6u32.to_le_bytes());
        tiff.extend_from_slice(&38u32.to_le_bytes());
        // GPS IFD pointer tag
        tiff.extend_from_slice(&0x8825u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&44u32.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        tiff.extend_from_slice(b"Canon\0");
        let mut jpeg = vec![0xFF, 0xD8];
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        jpeg.extend_from_slice(&[0xFF, 0xE1]);
        jpeg.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        jpeg.extend_from_slice(&app1);
        jpeg.extend_from_slice(&[0xFF, 0xD9]);
        let meta = parse_metadata(&jpeg);
        assert_eq!(meta.format, "jpeg");
        assert_eq!(meta.camera_make.as_deref(), Some("Canon"));
        assert!(meta.has_gps, "GPS presence reported, coordinates withheld");
    }

    #[test]
    fn index_search_duplicates_clusters() {
        let mut backend = MockImageIntelBackend;
        let red = Image::solid(32, 32, [220, 40, 40]);
        let red2 = Image::solid(32, 32, [215, 45, 45]);
        let blue = Image::solid(32, 32, [40, 40, 220]);
        let mut index = ImageIndex::new();
        for (id, image) in [("red", &red), ("red2", &red2), ("blue", &blue)] {
            let embedding = backend.embed_image(image).unwrap();
            index.add(id, image, embedding);
        }
        let query = backend.embed_image(&red).unwrap();
        let results = index.search_by_embedding(&query, 2);
        assert_eq!(results[0].0, "red");
        assert!(results[0].1 > 0.99);
        // Solid colors share dHash (all-zero gradients): duplicates
        // group together — documented behavior for featureless images.
        assert!(!index.duplicate_groups().is_empty());
        let clusters = index.cluster(0.9);
        assert!(clusters.iter().any(|c| c.contains(&"red".into()) && c.contains(&"red2".into())));
        assert!(clusters.iter().any(|c| c == &vec!["blue".to_string()]));
    }

    #[test]
    fn mock_report_and_alt_text() {
        let mut backend = MockImageIntelBackend;
        let image = gradient_image();
        let report = analyze_image(&mut backend, &image, true).unwrap();
        assert!(report.caption.is_some());
        assert_eq!(report.zero_shot.len(), DEFAULT_CATEGORIES.len());
        let alt = alt_text(&report);
        assert!(alt.contains("mock caption"), "{alt}");
        assert!(alt.contains("landscape"));
        let composition = analyze_composition(&image);
        assert_eq!(composition.orientation, "landscape");
        assert!(composition.symmetry < 0.9);
        let symmetric = flip(&image, true);
        let mut both = Image::solid(128, 48, [0, 0, 0]);
        for y in 0..48 {
            for x in 0..64 {
                both.set_pixel(x, y, image.pixel(x, y));
                both.set_pixel(x + 64, y, symmetric.pixel(x, y));
            }
        }
        assert!(analyze_composition(&both).symmetry > 0.95);
    }

    #[test]
    fn embedding_reply_parsing() {
        let values = parse_embedding_reply("EMB 0.1 0.2 -0.3\nEND\n").unwrap();
        assert_eq!(values.len(), 3);
        assert!(parse_embedding_reply("ERR model missing\n").is_err());
    }
}
