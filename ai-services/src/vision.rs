//! Phase 19E camera and computer vision.
//!
//! Rust vision core (decode, ops, color/quality analysis, motion,
//! tracking, scene reporting) plus a neural backend trait served by
//! a persistent ONNX sidecar: DETR object detection, MobileNetV2
//! classification, UltraFace face *detection*, OpenCV QR/barcode,
//! RapidOCR text recognition.
//!
//! Privacy boundaries, enforced in code:
//! * Camera sessions require a live camera grant and light the
//!   recording indicator for the whole session (19A machinery).
//! * Face identity recognition is refused by design — the API
//!   returns counts and boxes only, and `identify_face` is an error.
//! * Frames are processed locally; nothing is stored by default.

use std::io::{Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::permission::Permission;
use crate::registry::ServiceId;
use crate::MessageBus;

// ------------------------------------------------------------------ image

#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// RGB8, row-major.
    pub pixels: Vec<u8>,
}

impl Image {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, String> {
        if pixels.len() != (width * height * 3) as usize {
            return Err(format!(
                "pixel buffer {} bytes does not match {width}x{height} RGB",
                pixels.len()
            ));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn solid(width: u32, height: u32, rgb: [u8; 3]) -> Self {
        let mut pixels = Vec::with_capacity((width * height * 3) as usize);
        for _ in 0..width * height {
            pixels.extend_from_slice(&rgb);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let i = ((y * self.width + x) * 3) as usize;
        [self.pixels[i], self.pixels[i + 1], self.pixels[i + 2]]
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, rgb: [u8; 3]) {
        if x < self.width && y < self.height {
            let i = ((y * self.width + x) * 3) as usize;
            self.pixels[i..i + 3].copy_from_slice(&rgb);
        }
    }

    pub fn fill_rect(&mut self, x: u32, y: u32, w: u32, h: u32, rgb: [u8; 3]) {
        for yy in y..(y + h).min(self.height) {
            for xx in x..(x + w).min(self.width) {
                self.set_pixel(xx, yy, rgb);
            }
        }
    }

    pub fn to_ppm(&self) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend_from_slice(&self.pixels);
        out
    }

    pub fn grayscale(&self) -> Vec<f32> {
        self.pixels
            .chunks_exact(3)
            .map(|p| (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32) / 255.0)
            .collect()
    }

    pub fn resize(&self, new_width: u32, new_height: u32) -> Image {
        // Area-averaging for large downscales: bilinear point
        // sampling aliases badly (it made unrelated screenshots
        // collide under perceptual hash in Phase 19G testing).
        if new_width * 2 < self.width || new_height * 2 < self.height {
            let mut pixels = vec![0u8; (new_width * new_height * 3) as usize];
            for y in 0..new_height {
                let y0 = y * self.height / new_height;
                let y1 = ((y + 1) * self.height / new_height).max(y0 + 1);
                for x in 0..new_width {
                    let x0 = x * self.width / new_width;
                    let x1 = ((x + 1) * self.width / new_width).max(x0 + 1);
                    let mut sum = [0u64; 3];
                    let mut count = 0u64;
                    for sy in y0..y1.min(self.height) {
                        for sx in x0..x1.min(self.width) {
                            let p = self.pixel(sx, sy);
                            for c in 0..3 {
                                sum[c] += p[c] as u64;
                            }
                            count += 1;
                        }
                    }
                    let i = ((y * new_width + x) * 3) as usize;
                    for c in 0..3 {
                        pixels[i + c] = (sum[c] / count.max(1)) as u8;
                    }
                }
            }
            return Image {
                width: new_width,
                height: new_height,
                pixels,
            };
        }
        let mut pixels = vec![0u8; (new_width * new_height * 3) as usize];
        for y in 0..new_height {
            let src_y = y as f32 * self.height as f32 / new_height as f32;
            let y0 = (src_y.floor() as u32).min(self.height - 1);
            let y1 = (y0 + 1).min(self.height - 1);
            let fy = src_y - y0 as f32;
            for x in 0..new_width {
                let src_x = x as f32 * self.width as f32 / new_width as f32;
                let x0 = (src_x.floor() as u32).min(self.width - 1);
                let x1 = (x0 + 1).min(self.width - 1);
                let fx = src_x - x0 as f32;
                for c in 0..3 {
                    let p = |xx: u32, yy: u32| {
                        self.pixels[((yy * self.width + xx) * 3) as usize + c] as f32
                    };
                    let value = p(x0, y0) * (1.0 - fx) * (1.0 - fy)
                        + p(x1, y0) * fx * (1.0 - fy)
                        + p(x0, y1) * (1.0 - fx) * fy
                        + p(x1, y1) * fx * fy;
                    pixels[((y * new_width + x) * 3) as usize + c] = value.round() as u8;
                }
            }
        }
        Image {
            width: new_width,
            height: new_height,
            pixels,
        }
    }

    /// Draw a rectangle outline (for annotating detections).
    pub fn draw_box(&mut self, bbox: &BoundingBox, rgb: [u8; 3], thickness: u32) {
        let x = (bbox.x * self.width as f32) as u32;
        let y = (bbox.y * self.height as f32) as u32;
        let w = (bbox.width * self.width as f32) as u32;
        let h = (bbox.height * self.height as f32) as u32;
        for t in 0..thickness {
            for xx in x..(x + w).min(self.width) {
                self.set_pixel(xx, y + t, rgb);
                if y + h > t {
                    self.set_pixel(xx, y + h - 1 - t, rgb);
                }
            }
            for yy in y..(y + h).min(self.height) {
                self.set_pixel(x + t, yy, rgb);
                if x + w > t {
                    self.set_pixel(x + w - 1 - t, yy, rgb);
                }
            }
        }
    }
}

/// Decode PPM (P6/P3) and BMP natively; JPEG/PNG/WebP/etc via ffmpeg
/// host-side to PPM. Native compressed decoders are future userspace
/// work and are not claimed here.
pub fn decode_image_file(path: &std::path::Path) -> Result<Image, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    decode_image_bytes(&bytes).or_else(|native_err| {
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-f", "image2pipe", "-vcodec", "ppm", "-"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| format!("cannot run ffmpeg for decoding: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "could not decode {} ({native_err}); ffmpeg: {}",
                path.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        decode_ppm(&output.stdout)
    })
}

pub fn decode_image_bytes(bytes: &[u8]) -> Result<Image, String> {
    if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
        decode_ppm(bytes)
    } else if bytes.starts_with(b"BM") {
        decode_bmp(bytes)
    } else {
        Err("unsupported native format (ppm/bmp); use decode_image_file".into())
    }
}

pub fn decode_ppm(bytes: &[u8]) -> Result<Image, String> {
    let text_head = String::from_utf8_lossy(&bytes[..bytes.len().min(256)]);
    let mut tokens = Vec::new();
    let mut idx = 0usize;
    // Parse header tokens, skipping comments.
    while tokens.len() < 4 {
        while idx < bytes.len() && (bytes[idx] as char).is_whitespace() {
            idx += 1;
        }
        if idx < bytes.len() && bytes[idx] == b'#' {
            while idx < bytes.len() && bytes[idx] != b'\n' {
                idx += 1;
            }
            continue;
        }
        let start = idx;
        while idx < bytes.len() && !(bytes[idx] as char).is_whitespace() {
            idx += 1;
        }
        if start == idx {
            return Err(format!("truncated PPM header: {text_head}"));
        }
        tokens.push(String::from_utf8_lossy(&bytes[start..idx]).to_string());
    }
    let width: u32 = tokens[1].parse().map_err(|_| "bad PPM width")?;
    let height: u32 = tokens[2].parse().map_err(|_| "bad PPM height")?;
    let max_value: u32 = tokens[3].parse().map_err(|_| "bad PPM max value")?;
    if max_value == 0 || max_value > 255 {
        return Err(format!("unsupported PPM max value {max_value}"));
    }
    idx += 1; // single whitespace after max value
    let count = (width * height * 3) as usize;
    if tokens[0] == "P6" {
        if bytes.len() < idx + count {
            return Err("truncated PPM pixel data".into());
        }
        let mut pixels = bytes[idx..idx + count].to_vec();
        if max_value != 255 {
            for p in &mut pixels {
                *p = (*p as u32 * 255 / max_value) as u8;
            }
        }
        Image::new(width, height, pixels)
    } else if tokens[0] == "P3" {
        let rest = String::from_utf8_lossy(&bytes[idx..]);
        let pixels: Result<Vec<u8>, _> = rest
            .split_whitespace()
            .take(count)
            .map(|t| {
                t.parse::<u32>()
                    .map(|v| (v * 255 / max_value) as u8)
                    .map_err(|_| "bad P3 sample".to_string())
            })
            .collect();
        let pixels = pixels?;
        if pixels.len() != count {
            return Err("truncated P3 pixel data".into());
        }
        Image::new(width, height, pixels)
    } else {
        Err(format!("unsupported PPM variant {}", tokens[0]))
    }
}

fn decode_bmp(bytes: &[u8]) -> Result<Image, String> {
    if bytes.len() < 54 {
        return Err("truncated BMP".into());
    }
    let data_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let height_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    if width <= 0 || height_raw == 0 || !matches!(bpp, 24 | 32) {
        return Err(format!("unsupported BMP {width}x{height_raw} {bpp}bpp"));
    }
    let height = height_raw.unsigned_abs();
    let top_down = height_raw < 0;
    let bytes_per_pixel = (bpp / 8) as usize;
    let row_stride = ((width as usize * bytes_per_pixel) + 3) & !3;
    let mut pixels = vec![0u8; (width as u32 * height * 3) as usize];
    for row in 0..height as usize {
        let src_row = if top_down { row } else { height as usize - 1 - row };
        let src = data_offset + src_row * row_stride;
        for col in 0..width as usize {
            let i = src + col * bytes_per_pixel;
            if i + 2 >= bytes.len() {
                return Err("truncated BMP pixel data".into());
            }
            let o = (row * width as usize + col) * 3;
            pixels[o] = bytes[i + 2]; // BGR -> RGB
            pixels[o + 1] = bytes[i + 1];
            pixels[o + 2] = bytes[i];
        }
    }
    Image::new(width as u32, height, pixels)
}

// ------------------------------------------------------------- image ops

/// Sobel edge magnitude, normalized 0..1.
pub fn edge_map(image: &Image) -> Vec<f32> {
    let gray = image.grayscale();
    let (w, h) = (image.width as usize, image.height as usize);
    let mut out = vec![0.0f32; w * h];
    if w < 3 || h < 3 {
        return out;
    }
    let at = |x: usize, y: usize| gray[y * w + x];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let gx = -at(x - 1, y - 1) - 2.0 * at(x - 1, y) - at(x - 1, y + 1)
                + at(x + 1, y - 1)
                + 2.0 * at(x + 1, y)
                + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1)
                + 2.0 * at(x, y + 1)
                + at(x + 1, y + 1);
            out[y * w + x] = (gx * gx + gy * gy).sqrt().min(1.0);
        }
    }
    out
}

/// Otsu threshold on grayscale 0..1.
pub fn otsu_threshold(gray: &[f32]) -> f32 {
    let mut hist = [0u32; 256];
    for v in gray {
        hist[(v.clamp(0.0, 1.0) * 255.0) as usize] += 1;
    }
    let total = gray.len() as f32;
    let sum: f32 = hist
        .iter()
        .enumerate()
        .map(|(i, c)| i as f32 * *c as f32)
        .sum();
    let (mut sum_bg, mut weight_bg, mut best_var, mut best) = (0.0f32, 0.0f32, 0.0f32, 0.5f32);
    for (i, count) in hist.iter().enumerate() {
        weight_bg += *count as f32;
        if weight_bg == 0.0 {
            continue;
        }
        let weight_fg = total - weight_bg;
        if weight_fg == 0.0 {
            break;
        }
        sum_bg += i as f32 * *count as f32;
        let mean_bg = sum_bg / weight_bg;
        let mean_fg = (sum - sum_bg) / weight_fg;
        let between = weight_bg * weight_fg * (mean_bg - mean_fg) * (mean_bg - mean_fg);
        if between > best_var {
            best_var = between;
            best = i as f32 / 255.0;
        }
    }
    best
}

#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    pub bbox: BoundingBox,
    pub area_fraction: f32,
    pub mean_color: [u8; 3],
}

/// Connected components of a binary mask (4-connectivity, iterative).
pub fn connected_components(
    mask: &[bool],
    image: &Image,
    min_area_fraction: f32,
) -> Vec<Component> {
    let (w, h) = (image.width as usize, image.height as usize);
    let mut labels = vec![0u32; w * h];
    let mut components = Vec::new();
    let mut next_label = 1u32;
    for start in 0..w * h {
        if !mask[start] || labels[start] != 0 {
            continue;
        }
        let label = next_label;
        next_label += 1;
        let mut stack = vec![start];
        labels[start] = label;
        let (mut min_x, mut min_y) = (w, h);
        let (mut max_x, mut max_y) = (0usize, 0usize);
        let mut area = 0usize;
        let mut color_sum = [0u64; 3];
        while let Some(idx) = stack.pop() {
            let (x, y) = (idx % w, idx / w);
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
            area += 1;
            let p = image.pixel(x as u32, y as u32);
            for c in 0..3 {
                color_sum[c] += p[c] as u64;
            }
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < w && ny < h {
                    let nidx = ny * w + nx;
                    if mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = label;
                        stack.push(nidx);
                    }
                }
            }
        }
        let area_fraction = area as f32 / (w * h) as f32;
        if area_fraction >= min_area_fraction {
            components.push(Component {
                bbox: BoundingBox {
                    x: min_x as f32 / w as f32,
                    y: min_y as f32 / h as f32,
                    width: (max_x - min_x + 1) as f32 / w as f32,
                    height: (max_y - min_y + 1) as f32 / h as f32,
                },
                area_fraction,
                mean_color: [
                    (color_sum[0] / area as u64) as u8,
                    (color_sum[1] / area as u64) as u8,
                    (color_sum[2] / area as u64) as u8,
                ],
            });
        }
    }
    components.sort_by(|a, b| b.area_fraction.partial_cmp(&a.area_fraction).unwrap());
    components
}

// ------------------------------------------------------------ color/quality

pub fn color_name(rgb: [u8; 3]) -> &'static str {
    let [r, g, b] = rgb.map(|v| v as i32);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    if max < 40 {
        return "black";
    }
    if min > 200 {
        return "white";
    }
    if max - min < 25 {
        return if max > 160 { "light gray" } else { "gray" };
    }
    // Hue sectors.
    let hue = if max == r {
        60.0 * ((g - b) as f32 / (max - min) as f32)
    } else if max == g {
        60.0 * (2.0 + (b - r) as f32 / (max - min) as f32)
    } else {
        60.0 * (4.0 + (r - g) as f32 / (max - min) as f32)
    };
    let hue = (hue + 360.0) % 360.0;
    match hue {
        h if h < 15.0 || h >= 345.0 => "red",
        h if h < 45.0 => {
            if max < 150 {
                "brown"
            } else {
                "orange"
            }
        }
        h if h < 70.0 => "yellow",
        h if h < 160.0 => "green",
        h if h < 200.0 => "cyan",
        h if h < 260.0 => "blue",
        h if h < 320.0 => "purple",
        _ => "pink",
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DominantColor {
    pub rgb: [u8; 3],
    pub name: &'static str,
    pub fraction: f32,
}

/// Dominant colors via k-means (deterministic seeding from quantiles).
pub fn dominant_colors(image: &Image, k: usize) -> Vec<DominantColor> {
    let small = if image.width > 128 || image.height > 128 {
        let scale = 128.0 / image.width.max(image.height) as f32;
        image.resize(
            (image.width as f32 * scale).max(1.0) as u32,
            (image.height as f32 * scale).max(1.0) as u32,
        )
    } else {
        image.clone()
    };
    let points: Vec<[f32; 3]> = small
        .pixels
        .chunks_exact(3)
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    if points.is_empty() || k == 0 {
        return Vec::new();
    }
    let mut centers: Vec<[f32; 3]> = (0..k)
        .map(|i| points[(i * points.len() / k).min(points.len() - 1)])
        .collect();
    let mut assignments = vec![0usize; points.len()];
    for _ in 0..24 {
        for (i, point) in points.iter().enumerate() {
            assignments[i] = centers
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    let dist = |c: &[f32; 3]| {
                        (point[0] - c[0]).powi(2)
                            + (point[1] - c[1]).powi(2)
                            + (point[2] - c[2]).powi(2)
                    };
                    dist(a.1).partial_cmp(&dist(b.1)).unwrap()
                })
                .map(|(idx, _)| idx)
                .unwrap();
        }
        for (ci, center) in centers.iter_mut().enumerate() {
            let members: Vec<&[f32; 3]> = points
                .iter()
                .zip(&assignments)
                .filter(|(_, a)| **a == ci)
                .map(|(p, _)| p)
                .collect();
            if !members.is_empty() {
                for c in 0..3 {
                    center[c] = members.iter().map(|p| p[c]).sum::<f32>() / members.len() as f32;
                }
            }
        }
    }
    let mut colors: Vec<DominantColor> = centers
        .iter()
        .enumerate()
        .map(|(ci, center)| {
            let count = assignments.iter().filter(|a| **a == ci).count();
            let rgb = [
                center[0].round() as u8,
                center[1].round() as u8,
                center[2].round() as u8,
            ];
            DominantColor {
                rgb,
                name: color_name(rgb),
                fraction: count as f32 / points.len() as f32,
            }
        })
        .filter(|c| c.fraction > 0.01)
        .collect();
    colors.sort_by(|a, b| b.fraction.partial_cmp(&a.fraction).unwrap());
    colors
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImageQuality {
    /// Mean luminance 0..1.
    pub brightness: f32,
    /// Luminance standard deviation.
    pub contrast: f32,
    /// Laplacian variance (higher = sharper).
    pub sharpness: f32,
    pub assessment: &'static str,
}

pub fn image_quality(image: &Image) -> ImageQuality {
    let gray = image.grayscale();
    let mean = gray.iter().sum::<f32>() / gray.len().max(1) as f32;
    let variance = gray.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>()
        / gray.len().max(1) as f32;
    let (w, h) = (image.width as usize, image.height as usize);
    let mut laplacian = Vec::new();
    if w > 2 && h > 2 {
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let i = y * w + x;
                laplacian.push(4.0 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - w] - gray[i + w]);
            }
        }
    }
    let lap_mean = laplacian.iter().sum::<f32>() / laplacian.len().max(1) as f32;
    let sharpness = laplacian
        .iter()
        .map(|v| (v - lap_mean) * (v - lap_mean))
        .sum::<f32>()
        / laplacian.len().max(1) as f32;
    let assessment = if mean < 0.12 {
        "very dark"
    } else if mean > 0.9 {
        "overexposed"
    } else if sharpness < 0.0005 {
        "soft/blurry or featureless"
    } else if variance.sqrt() < 0.05 {
        "low contrast"
    } else {
        "usable"
    };
    ImageQuality {
        brightness: mean,
        contrast: variance.sqrt(),
        sharpness,
        assessment,
    }
}

// ------------------------------------------------------------ motion/track

#[derive(Debug, Clone, PartialEq)]
pub struct MotionReport {
    pub changed_fraction: f32,
    pub motion_bbox: Option<BoundingBox>,
    pub mean_delta: f32,
}

/// Frame-difference motion detection (same dimensions required).
pub fn detect_motion(previous: &Image, current: &Image, threshold: f32) -> MotionReport {
    if previous.width != current.width || previous.height != current.height {
        return MotionReport {
            changed_fraction: 0.0,
            motion_bbox: None,
            mean_delta: 0.0,
        };
    }
    let (w, h) = (current.width as usize, current.height as usize);
    let prev_gray = previous.grayscale();
    let curr_gray = current.grayscale();
    let (mut changed, mut delta_sum) = (0usize, 0.0f32);
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let delta = (curr_gray[y * w + x] - prev_gray[y * w + x]).abs();
            delta_sum += delta;
            if delta > threshold {
                changed += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    MotionReport {
        changed_fraction: changed as f32 / (w * h) as f32,
        motion_bbox: if changed > 0 {
            Some(BoundingBox {
                x: min_x as f32 / w as f32,
                y: min_y as f32 / h as f32,
                width: (max_x - min_x + 1) as f32 / w as f32,
                height: (max_y - min_y + 1) as f32 / h as f32,
            })
        } else {
            None
        },
        mean_delta: delta_sum / (w * h) as f32,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrackedObject {
    pub id: u64,
    pub label: String,
    pub bbox: BoundingBox,
    pub frames_seen: u64,
    pub missed_frames: u64,
}

/// Simple centroid/IoU tracker across detection frames.
#[derive(Debug, Default)]
pub struct ObjectTracker {
    pub tracks: Vec<TrackedObject>,
    next_id: u64,
}

impl ObjectTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedObject> {
        let mut matched = vec![false; self.tracks.len()];
        for detection in detections {
            // Best same-label track by IoU, else nearest centroid.
            let mut best: Option<(usize, f32)> = None;
            for (i, track) in self.tracks.iter().enumerate() {
                if matched[i] || track.label != detection.label {
                    continue;
                }
                let score = track.bbox.iou(&detection.bbox);
                if score > 0.1 && best.map(|(_, s)| score > s).unwrap_or(true) {
                    best = Some((i, score));
                }
            }
            if let Some((i, _)) = best {
                matched[i] = true;
                self.tracks[i].bbox = detection.bbox.clone();
                self.tracks[i].frames_seen += 1;
                self.tracks[i].missed_frames = 0;
            } else {
                self.next_id += 1;
                self.tracks.push(TrackedObject {
                    id: self.next_id,
                    label: detection.label.clone(),
                    bbox: detection.bbox.clone(),
                    frames_seen: 1,
                    missed_frames: 0,
                });
                matched.push(true);
            }
        }
        for (i, track) in self.tracks.iter_mut().enumerate() {
            if !matched.get(i).copied().unwrap_or(false) {
                track.missed_frames += 1;
            }
        }
        self.tracks.retain(|t| t.missed_frames <= 5);
        self.tracks.clone()
    }
}

// ------------------------------------------------------------- detections

#[derive(Debug, Clone, PartialEq)]
pub struct BoundingBox {
    /// Normalized 0..1 coordinates.
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl BoundingBox {
    pub fn center(&self) -> (f32, f32) {
        (self.x + self.width / 2.0, self.y + self.height / 2.0)
    }
    pub fn area(&self) -> f32 {
        self.width * self.height
    }
    pub fn iou(&self, other: &BoundingBox) -> f32 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.width).min(other.x + other.width);
        let y2 = (self.y + self.height).min(other.y + other.height);
        if x2 <= x1 || y2 <= y1 {
            return 0.0;
        }
        let intersection = (x2 - x1) * (y2 - y1);
        intersection / (self.area() + other.area() - intersection).max(1e-9)
    }
    pub fn position_name(&self) -> &'static str {
        let (cx, cy) = self.center();
        let horizontal = if cx < 0.36 {
            "left"
        } else if cx > 0.64 {
            "right"
        } else {
            "center"
        };
        let vertical = if cy < 0.36 {
            "top"
        } else if cy > 0.64 {
            "bottom"
        } else {
            ""
        };
        match (vertical, horizontal) {
            ("", "center") => "center",
            ("", h) => h,
            (v, "center") => v,
            ("top", "left") => "top-left",
            ("top", "right") => "top-right",
            ("bottom", "left") => "bottom-left",
            ("bottom", "right") => "bottom-right",
            _ => "center",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub label: String,
    pub confidence: f32,
    pub bbox: BoundingBox,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    pub text: String,
    pub confidence: f32,
    /// Normalized box when the backend provides one.
    pub bbox: Option<BoundingBox>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct VisionResult {
    pub detections: Vec<Detection>,
    pub classifications: Vec<(String, f32)>,
    /// Face boxes + confidence. No identity, ever.
    pub faces: Vec<Detection>,
    pub qr_codes: Vec<String>,
    pub barcodes: Vec<String>,
    pub ocr_lines: Vec<OcrLine>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionTasks {
    pub detect: bool,
    pub classify: bool,
    pub faces: bool,
    pub codes: bool,
    pub ocr: bool,
}

impl VisionTasks {
    pub fn all() -> Self {
        Self {
            detect: true,
            classify: true,
            faces: true,
            codes: true,
            ocr: true,
        }
    }
    fn flags(&self) -> String {
        let mut parts = Vec::new();
        if self.detect {
            parts.push("detect");
        }
        if self.classify {
            parts.push("classify");
        }
        if self.faces {
            parts.push("faces");
        }
        if self.codes {
            parts.push("codes");
        }
        if self.ocr {
            parts.push("ocr");
        }
        parts.join(",")
    }
}

pub trait VisionBackend {
    fn name(&self) -> &'static str;
    fn offline(&self) -> bool;
    fn analyze(&mut self, image: &Image, tasks: VisionTasks) -> Result<VisionResult, String>;
}

/// Simulated backend for pipeline tests. Labelled; never presented
/// as real vision.
pub struct MockVisionBackend;

impl VisionBackend for MockVisionBackend {
    fn name(&self) -> &'static str {
        "mock (simulated, no models)"
    }
    fn offline(&self) -> bool {
        true
    }
    fn analyze(&mut self, image: &Image, _tasks: VisionTasks) -> Result<VisionResult, String> {
        // Classical stand-in: largest non-background component.
        let gray = image.grayscale();
        let threshold = otsu_threshold(&gray);
        let mask: Vec<bool> = gray.iter().map(|v| *v < threshold).collect();
        let components = connected_components(&mask, image, 0.01);
        Ok(VisionResult {
            detections: components
                .into_iter()
                .take(5)
                .map(|c| Detection {
                    label: format!("{} region (mock)", color_name(c.mean_color)),
                    confidence: 0.5,
                    bbox: c.bbox,
                })
                .collect(),
            ..Default::default()
        })
    }
}

/// Persistent ONNX sidecar backend (tools/vision_sidecar.py).
/// Protocol: frame = u32le len + "flags\n" + PPM bytes;
/// reply = u32le len + lines:
///   DET label\tconf\tx\ty\tw\th | CLS label\tconf |
///   FACE conf\tx\ty\tw\th | QR text | BAR text |
///   OCR conf\ttext | ERR message | END
pub struct OnnxVisionBackend {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
    base: std::path::PathBuf,
}

impl OnnxVisionBackend {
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
        let script = self.base.join("tools/vision_sidecar.py");
        let mut child = Command::new(&python)
            .arg(&script)
            .arg("--models-dir")
            .arg(self.base.join(".models/vision"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("cannot start vision sidecar {}: {e}", python.display()))?;
        self.stdin = child.stdin.take();
        self.stdout = child.stdout.take();
        self.child = Some(child);
        Ok(())
    }
}

impl VisionBackend for OnnxVisionBackend {
    fn name(&self) -> &'static str {
        "onnx sidecar (DETR + MobileNetV2 + UltraFace + OpenCV + RapidOCR, offline)"
    }
    fn offline(&self) -> bool {
        true
    }

    fn analyze(&mut self, image: &Image, tasks: VisionTasks) -> Result<VisionResult, String> {
        self.ensure_started()?;
        let mut payload = format!("{}\n", tasks.flags()).into_bytes();
        payload.extend_from_slice(&image.to_ppm());
        let stdin = self.stdin.as_mut().ok_or("vision sidecar stdin closed")?;
        stdin
            .write_all(&(payload.len() as u32).to_le_bytes())
            .and_then(|_| stdin.write_all(&payload))
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("vision sidecar write: {e}"))?;
        let stdout = self.stdout.as_mut().ok_or("vision sidecar stdout closed")?;
        let mut header = [0u8; 4];
        stdout
            .read_exact(&mut header)
            .map_err(|e| format!("vision sidecar read: {e}"))?;
        let len = u32::from_le_bytes(header) as usize;
        if len > 16 * 1024 * 1024 {
            return Err(format!("vision sidecar frame too large: {len}"));
        }
        let mut body = vec![0u8; len];
        stdout
            .read_exact(&mut body)
            .map_err(|e| format!("vision sidecar read body: {e}"))?;
        parse_vision_reply(&String::from_utf8_lossy(&body))
    }
}

impl Drop for OnnxVisionBackend {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub fn parse_vision_reply(text: &str) -> Result<VisionResult, String> {
    let mut result = VisionResult::default();
    for line in text.lines() {
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("");
        let fields: Vec<&str> = rest.split('\t').collect();
        let parse_box = |f: &[&str], offset: usize| -> Option<BoundingBox> {
            Some(BoundingBox {
                x: f.get(offset)?.parse().ok()?,
                y: f.get(offset + 1)?.parse().ok()?,
                width: f.get(offset + 2)?.parse().ok()?,
                height: f.get(offset + 3)?.parse().ok()?,
            })
        };
        match kind {
            "DET" if fields.len() >= 6 => result.detections.push(Detection {
                label: fields[0].to_string(),
                confidence: fields[1].parse().unwrap_or(0.0),
                bbox: parse_box(&fields, 2).ok_or("bad DET box")?,
            }),
            "CLS" if fields.len() >= 2 => result
                .classifications
                .push((fields[0].to_string(), fields[1].parse().unwrap_or(0.0))),
            "FACE" if fields.len() >= 5 => result.faces.push(Detection {
                label: "face".into(),
                confidence: fields[0].parse().unwrap_or(0.0),
                bbox: parse_box(&fields, 1).ok_or("bad FACE box")?,
            }),
            "QR" => result.qr_codes.push(rest.to_string()),
            "BAR" => result.barcodes.push(rest.to_string()),
            "OCR" if fields.len() >= 6 => result.ocr_lines.push(OcrLine {
                confidence: fields[0].parse().unwrap_or(0.0),
                bbox: parse_box(&fields, 1),
                text: fields[5..].join("\t"),
            }),
            "OCR" if fields.len() >= 2 => result.ocr_lines.push(OcrLine {
                confidence: fields[0].parse().unwrap_or(0.0),
                bbox: None,
                text: fields[1].to_string(),
            }),
            "ERR" => return Err(rest.to_string()),
            "END" | "" => {}
            _ => {}
        }
    }
    Ok(result)
}

/// Face identity recognition is refused by design. Detection (count
/// and location) supports framing/privacy features; naming who a
/// person is from their face is not a Noema capability.
pub fn identify_face(_image: &Image, _face: &BoundingBox) -> Result<String, String> {
    Err(
        "face identity recognition is disabled by design in Noema: \
         faces are detected for count/location only, never identified"
            .into(),
    )
}

// ---------------------------------------------------------- scene report

#[derive(Debug, Clone, PartialEq)]
pub struct SceneReport {
    pub width: u32,
    pub height: u32,
    pub result: VisionResult,
    pub dominant_colors: Vec<DominantColor>,
    pub quality: ImageQuality,
}

pub fn analyze_scene(
    backend: &mut dyn VisionBackend,
    image: &Image,
    tasks: VisionTasks,
) -> Result<SceneReport, String> {
    Ok(SceneReport {
        width: image.width,
        height: image.height,
        result: backend.analyze(image, tasks)?,
        dominant_colors: dominant_colors(image, 5),
        quality: image_quality(image),
    })
}

/// Grounded scene description: only what detectors/analysis found,
/// with confidences. No invented objects or identities.
pub fn describe_scene(report: &SceneReport) -> String {
    let mut parts = Vec::new();
    if !report.result.detections.is_empty() {
        let mut counts: Vec<(String, usize, f32)> = Vec::new();
        for det in &report.result.detections {
            if let Some(entry) = counts.iter_mut().find(|(label, _, _)| *label == det.label) {
                entry.1 += 1;
                entry.2 = entry.2.max(det.confidence);
            } else {
                counts.push((det.label.clone(), 1, det.confidence));
            }
        }
        let listed: Vec<String> = counts
            .iter()
            .map(|(label, count, conf)| {
                if *count > 1 {
                    format!("{count} x {label} (best conf {conf:.2})")
                } else {
                    let position = report
                        .result
                        .detections
                        .iter()
                        .find(|d| &d.label == label)
                        .map(|d| d.bbox.position_name())
                        .unwrap_or("center");
                    format!("a {label} at {position} (conf {conf:.2})")
                }
            })
            .collect();
        parts.push(format!("Detected: {}.", listed.join("; ")));
    } else {
        parts.push("No objects detected above threshold.".into());
    }
    if let Some((label, conf)) = report.result.classifications.first() {
        parts.push(format!(
            "Overall image classification: {label} (conf {conf:.2})."
        ));
    }
    if !report.result.faces.is_empty() {
        parts.push(format!(
            "{} face(s) present (identity not determined, by design).",
            report.result.faces.len()
        ));
    }
    if !report.result.ocr_lines.is_empty() {
        let text: Vec<&str> = report
            .result
            .ocr_lines
            .iter()
            .map(|line| line.text.as_str())
            .collect();
        parts.push(format!("Visible text: \"{}\".", text.join(" / ")));
    }
    for qr in &report.result.qr_codes {
        parts.push(format!("QR code content: {qr}"));
    }
    for bar in &report.result.barcodes {
        parts.push(format!("Barcode: {bar}"));
    }
    if !report.dominant_colors.is_empty() {
        let colors: Vec<String> = report
            .dominant_colors
            .iter()
            .take(3)
            .map(|c| format!("{} {:.0}%", c.name, c.fraction * 100.0))
            .collect();
        parts.push(format!("Dominant colors: {}.", colors.join(", ")));
    }
    parts.push(format!(
        "Image {}x{}, quality: {} (brightness {:.2}, contrast {:.2}).",
        report.width, report.height, report.quality.assessment,
        report.quality.brightness, report.quality.contrast
    ));
    parts.join(" ")
}

/// Grounded visual Q&A over the scene report.
pub fn answer_visual_question(report: &SceneReport, question: &str) -> String {
    let q = question.to_lowercase();
    if q.contains("who") {
        return "I don't identify people from faces. I can only report how many faces are present and where.".into();
    }
    if q.contains("how many face") || q.contains("faces") {
        return format!(
            "{} face(s) detected (identity not determined, by design).",
            report.result.faces.len()
        );
    }
    if q.contains("text") || q.contains("read") || q.contains("say") {
        if report.result.ocr_lines.is_empty() {
            return "No readable text was found by OCR.".into();
        }
        return report
            .result
            .ocr_lines
            .iter()
            .map(|line| format!("\"{}\" (conf {:.2})", line.text, line.confidence))
            .collect::<Vec<_>>()
            .join("\n");
    }
    if q.contains("qr") || q.contains("barcode") || q.contains("code") {
        let mut codes: Vec<String> = report
            .result
            .qr_codes
            .iter()
            .map(|c| format!("QR: {c}"))
            .collect();
        codes.extend(
            report
                .result
                .barcodes
                .iter()
                .map(|c| format!("Barcode: {c}")),
        );
        if codes.is_empty() {
            return "No QR code or barcode was detected.".into();
        }
        return codes.join("\n");
    }
    if q.contains("color") || q.contains("colour") {
        let colors: Vec<String> = report
            .dominant_colors
            .iter()
            .map(|c| format!("{} {:.0}%", c.name, c.fraction * 100.0))
            .collect();
        return format!("Dominant colors: {}.", colors.join(", "));
    }
    if q.contains("how many") {
        // "how many cats" etc: match a detected label in the question.
        for det in &report.result.detections {
            if q.contains(&det.label.to_lowercase()) {
                let count = report
                    .result
                    .detections
                    .iter()
                    .filter(|d| d.label == det.label)
                    .count();
                return format!("{count} x {} detected.", det.label);
            }
        }
        return format!(
            "{} object(s) detected in total.",
            report.result.detections.len()
        );
    }
    if q.contains("where") {
        for det in &report.result.detections {
            if q.contains(&det.label.to_lowercase()) {
                return format!(
                    "The {} is at {} (conf {:.2}).",
                    det.label,
                    det.bbox.position_name(),
                    det.confidence
                );
            }
        }
        return "That object was not detected, so I can't say where it is.".into();
    }
    if q.contains("what") || q.contains("describe") || q.contains("see") {
        return describe_scene(report);
    }
    "That is not answerable from this scene analysis. Try asking what is visible, \
     how many of something, where an object is, what text says, or dominant colors."
        .into()
}

// ----------------------------------------------------------------- camera

pub trait CameraSource {
    fn describe(&self) -> String;
    fn real_hardware(&self) -> bool;
    fn next_frame(&mut self) -> Result<Image, String>;
}

/// Simulated camera: animated test scene (moving shapes on a
/// gradient). Always labelled simulated; for pipeline/tracking tests.
pub struct SimulatedCamera {
    pub width: u32,
    pub height: u32,
    frame: u64,
}

impl SimulatedCamera {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            frame: 0,
        }
    }
}

impl CameraSource for SimulatedCamera {
    fn describe(&self) -> String {
        "simulated camera (animated test scene)".into()
    }
    fn real_hardware(&self) -> bool {
        false
    }
    fn next_frame(&mut self) -> Result<Image, String> {
        let mut image = Image::solid(self.width, self.height, [30, 40, 70]);
        // Sky gradient + ground.
        for y in 0..self.height {
            let shade = (y * 120 / self.height.max(1)) as u8;
            image.fill_rect(0, y, self.width, 1, [30 + shade / 2, 50 + shade / 2, 90]);
        }
        image.fill_rect(0, self.height * 3 / 4, self.width, self.height / 4, [40, 90, 40]);
        // Moving "object" (bright square) and a static house shape.
        let object_x = ((self.frame * 7) % (self.width.saturating_sub(60)).max(1) as u64) as u32;
        image.fill_rect(object_x, self.height / 2, 48, 48, [255, 220, 40]);
        image.fill_rect(self.width * 2 / 3, self.height / 3, 90, 90, [220, 200, 160]);
        self.frame += 1;
        Ok(image)
    }
}

/// Real camera via ffmpeg V4L2 single-frame grabs. Implemented for
/// Linux hardware; untested in this VM (no /dev/video* device).
pub struct V4l2Camera {
    pub device: String,
}

impl CameraSource for V4l2Camera {
    fn describe(&self) -> String {
        format!("V4L2 camera {}", self.device)
    }
    fn real_hardware(&self) -> bool {
        true
    }
    fn next_frame(&mut self) -> Result<Image, String> {
        let output = Command::new("ffmpeg")
            .args([
                "-v", "error", "-f", "v4l2", "-i", &self.device,
                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| format!("cannot run ffmpeg for camera: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "camera {} grab failed: {}",
                self.device,
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        decode_ppm(&output.stdout)
    }
}

/// Permission-gated camera session. Cannot start without a live
/// camera grant for the camera engine; the recording indicator is
/// lit for the whole session and revocation ends it immediately.
pub struct CameraSession {
    pub source_description: String,
    pub real_hardware: bool,
    active: bool,
}

impl CameraSession {
    pub fn start(
        bus: &mut MessageBus,
        source: &dyn CameraSource,
    ) -> Result<Self, String> {
        // start_sensor_session enforces the live-grant rule, lights
        // the indicator, and audits both denial and start.
        bus.start_sensor_session(ServiceId::Camera.code(), Permission::Camera)
            .map_err(|e| format!("camera access denied: {e:?}"))?;
        bus.audit.record(
            bus.now(),
            ServiceId::Camera.code(),
            "camera.start",
            &format!(
                "source={} real_hardware={}",
                source.describe(),
                source.real_hardware()
            ),
        );
        Ok(Self {
            source_description: source.describe(),
            real_hardware: source.real_hardware(),
            active: true,
        })
    }

    pub fn capture(
        &mut self,
        bus: &mut MessageBus,
        source: &mut dyn CameraSource,
    ) -> Result<Image, String> {
        if !self.active {
            return Err("camera session is not active".into());
        }
        // Re-check the grant on every capture: revocation mid-session
        // must stop frames immediately.
        if !bus
            .permissions
            .check(ServiceId::Camera.code(), Permission::Camera)
        {
            self.stop(bus);
            return Err("camera grant revoked mid-session; capture stopped".into());
        }
        source.next_frame()
    }

    pub fn stop(&mut self, bus: &mut MessageBus) {
        if self.active {
            bus.stop_sensor_session(ServiceId::Camera.code(), Permission::Camera);
            self.active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_roundtrip_and_bmp_decode() {
        let mut image = Image::solid(4, 3, [10, 20, 30]);
        image.set_pixel(1, 1, [200, 100, 50]);
        let decoded = decode_ppm(&image.to_ppm()).unwrap();
        assert_eq!(decoded, image);
        // Minimal 24bpp BMP 2x1 red,green (bottom-up).
        let mut bmp = vec![0u8; 54 + 8];
        bmp[0] = b'B';
        bmp[1] = b'M';
        bmp[10] = 54;
        bmp[18] = 2; // width
        bmp[22] = 1; // height
        bmp[28] = 24; // bpp
        bmp[54..57].copy_from_slice(&[0, 0, 255]); // red in BGR
        bmp[57..60].copy_from_slice(&[0, 255, 0]); // green
        let decoded = decode_image_bytes(&bmp).unwrap();
        assert_eq!(decoded.pixel(0, 0), [255, 0, 0]);
        assert_eq!(decoded.pixel(1, 0), [0, 255, 0]);
    }

    #[test]
    fn ops_edges_otsu_components_colors() {
        // White background, black square, red square.
        let mut image = Image::solid(100, 100, [255, 255, 255]);
        image.fill_rect(10, 10, 30, 30, [0, 0, 0]);
        image.fill_rect(60, 60, 30, 30, [220, 30, 30]);
        let gray = image.grayscale();
        let threshold = otsu_threshold(&gray);
        assert!(threshold > 0.0 && threshold < 1.0);
        let mask: Vec<bool> = gray.iter().map(|v| *v < 0.5).collect();
        let components = connected_components(&mask, &image, 0.01);
        assert_eq!(components.len(), 2, "components: {components:?}");
        let edges = edge_map(&image);
        assert!(edges.iter().any(|e| *e > 0.5));
        let colors = dominant_colors(&image, 3);
        assert_eq!(colors[0].name, "white");
        assert!(colors.iter().any(|c| c.name == "red"));
        assert_eq!(color_name([200, 30, 30]), "red");
        assert_eq!(color_name([30, 30, 200]), "blue");
        assert_eq!(color_name([240, 240, 240]), "white");
    }

    #[test]
    fn motion_and_tracking() {
        let mut camera = SimulatedCamera::new(320, 240);
        let frame1 = camera.next_frame().unwrap();
        let frame2 = camera.next_frame().unwrap();
        let motion = detect_motion(&frame1, &frame2, 0.1);
        assert!(motion.changed_fraction > 0.0);
        assert!(motion.motion_bbox.is_some());
        let still = detect_motion(&frame1, &frame1, 0.1);
        assert_eq!(still.changed_fraction, 0.0);

        let mut tracker = ObjectTracker::new();
        let det = |x: f32| Detection {
            label: "cat".into(),
            confidence: 0.9,
            bbox: BoundingBox {
                x,
                y: 0.2,
                width: 0.2,
                height: 0.2,
            },
        };
        let tracks = tracker.update(&[det(0.1)]);
        assert_eq!(tracks.len(), 1);
        let id = tracks[0].id;
        let tracks = tracker.update(&[det(0.13)]);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].id, id, "same object keeps track id");
        assert_eq!(tracks[0].frames_seen, 2);
        let tracks = tracker.update(&[det(0.13), det(0.7)]);
        assert_eq!(tracks.len(), 2, "new object gets new track");
    }

    #[test]
    fn reply_parsing_and_identity_refusal() {
        let reply = "DET cat\t0.93\t0.10\t0.20\t0.30\t0.40\n\
                     DET cat\t0.88\t0.55\t0.25\t0.30\t0.35\n\
                     CLS tabby\t0.41\n\
                     FACE 0.99\t0.40\t0.10\t0.20\t0.25\n\
                     QR NOEMA-OS\n\
                     OCR 0.95\tHELLO NOEMA\n\
                     END\n";
        let result = parse_vision_reply(reply).unwrap();
        assert_eq!(result.detections.len(), 2);
        assert_eq!(result.faces.len(), 1);
        assert_eq!(result.qr_codes, vec!["NOEMA-OS"]);
        assert_eq!(result.ocr_lines[0].text, "HELLO NOEMA");
        assert!(parse_vision_reply("ERR model missing\n").is_err());

        let image = Image::solid(10, 10, [0, 0, 0]);
        let err = identify_face(
            &image,
            &BoundingBox {
                x: 0.0,
                y: 0.0,
                width: 0.5,
                height: 0.5,
            },
        )
        .unwrap_err();
        assert!(err.contains("disabled by design"));
    }

    #[test]
    fn scene_description_and_qa_are_grounded() {
        let image = Image::solid(64, 64, [240, 240, 240]);
        let report = SceneReport {
            width: 64,
            height: 64,
            result: VisionResult {
                detections: vec![
                    Detection {
                        label: "cat".into(),
                        confidence: 0.93,
                        bbox: BoundingBox {
                            x: 0.05,
                            y: 0.4,
                            width: 0.3,
                            height: 0.4,
                        },
                    },
                    Detection {
                        label: "cat".into(),
                        confidence: 0.88,
                        bbox: BoundingBox {
                            x: 0.6,
                            y: 0.4,
                            width: 0.3,
                            height: 0.4,
                        },
                    },
                ],
                faces: vec![Detection {
                    label: "face".into(),
                    confidence: 0.99,
                    bbox: BoundingBox {
                        x: 0.4,
                        y: 0.1,
                        width: 0.2,
                        height: 0.25,
                    },
                }],
                ..Default::default()
            },
            dominant_colors: dominant_colors(&image, 2),
            quality: image_quality(&image),
        };
        let description = describe_scene(&report);
        assert!(description.contains("2 x cat"), "{description}");
        assert!(description.contains("identity not determined"));
        assert_eq!(answer_visual_question(&report, "How many cats?"), "2 x cat detected.");
        assert!(answer_visual_question(&report, "Who is this?").contains("don't identify"));
        assert!(answer_visual_question(&report, "Where is the dog?").contains("not detected"));
        assert!(answer_visual_question(&report, "What text is there?").contains("No readable text"));
    }

    #[test]
    fn camera_session_gate_and_revocation() {
        let mut bus = MessageBus::new([0x4E; 32]);
        let mut camera = SimulatedCamera::new(160, 120);
        // Denied before grant.
        assert!(CameraSession::start(&mut bus, &camera).is_err());
        // Unconfirmed sensitive grant refused by permission engine.
        assert!(bus
            .grant(ServiceId::Camera.code(), Permission::Camera, false, None, 100_000)
            .is_err());
        bus.grant(ServiceId::Camera.code(), Permission::Camera, true, None, 100_000)
            .unwrap();
        let mut session = CameraSession::start(&mut bus, &camera).unwrap();
        assert!(!session.real_hardware);
        assert_eq!(bus.active_indicators(), vec![Permission::Camera]);
        let frame = session.capture(&mut bus, &mut camera).unwrap();
        assert_eq!((frame.width, frame.height), (160, 120));
        // Revocation mid-session stops capture and kills indicator.
        bus.revoke(ServiceId::Camera.code(), Permission::Camera);
        assert!(session.capture(&mut bus, &mut camera).is_err());
        assert!(bus.active_indicators().is_empty());
        assert!(bus.audit.verify_chain());
    }
}
