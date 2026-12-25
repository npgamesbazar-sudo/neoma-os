//! Phase 19F screen understanding.
//!
//! Classical UI analysis fused with OCR: edge-component element
//! detection (windows, buttons, text fields, checkboxes, toggles,
//! icons, taskbar, dialogs), OCR label attachment, layout/reading
//! order, grounded description and Q&A, sensitive-content redaction,
//! and an action-proposal gate.
//!
//! Privacy boundaries, enforced in code:
//! * Capture sessions require a live screen grant + indicator.
//!   A single-window grant does NOT authorize full-screen capture.
//! * Sensitive text found by OCR (emails, card numbers, password
//!   fields) is redacted in reports by default.
//! * Noema may *propose* a click (element + coordinates), but
//!   execution requires a ScreenControl grant AND explicit per-action
//!   user approval, and is audit-logged. No silent input injection.

use std::process::{Command, Stdio};

use crate::permission::Permission;
use crate::registry::ServiceId;
use crate::vision::{
    analyze_scene, color_name, connected_components, decode_image_file, decode_ppm,
    dominant_colors, edge_map, image_quality, BoundingBox, DominantColor, Image, ImageQuality,
    OcrLine, VisionBackend, VisionTasks,
};
use crate::MessageBus;

// --------------------------------------------------------------- elements

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementKind {
    Window,
    Dialog,
    Button,
    TextField,
    Checkbox,
    Toggle,
    Icon,
    Taskbar,
    TopBar,
    Sidebar,
    Region,
}

impl ElementKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Window => "window",
            Self::Dialog => "dialog",
            Self::Button => "button",
            Self::TextField => "text field",
            Self::Checkbox => "checkbox",
            Self::Toggle => "toggle",
            Self::Icon => "icon",
            Self::Taskbar => "taskbar",
            Self::TopBar => "top bar",
            Self::Sidebar => "sidebar",
            Self::Region => "region",
        }
    }
    pub fn clickable(&self) -> bool {
        matches!(
            self,
            Self::Button | Self::Checkbox | Self::Toggle | Self::Icon | Self::TextField
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UiElement {
    pub kind: ElementKind,
    pub bbox: BoundingBox,
    /// OCR text inside the element (button label, window title...).
    pub label: Option<String>,
    pub fill_color: [u8; 3],
    pub confidence: f32,
}

fn dilate(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let mut out = vec![false; mask.len()];
    for y in 0..height {
        for x in 0..width {
            if mask[y * width + x] {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0 && ny >= 0 && (nx as usize) < width && (ny as usize) < height {
                            out[ny as usize * width + nx as usize] = true;
                        }
                    }
                }
            }
        }
    }
    out
}

fn mean_fill(image: &Image, bbox: &BoundingBox) -> [u8; 3] {
    let x0 = ((bbox.x + bbox.width * 0.25) * image.width as f32) as u32;
    let x1 = ((bbox.x + bbox.width * 0.75) * image.width as f32) as u32;
    let y0 = ((bbox.y + bbox.height * 0.25) * image.height as f32) as u32;
    let y1 = ((bbox.y + bbox.height * 0.75) * image.height as f32) as u32;
    let (mut sum, mut count) = ([0u64; 3], 0u64);
    let step_x = ((x1.saturating_sub(x0)) / 16).max(1);
    let step_y = ((y1.saturating_sub(y0)) / 16).max(1);
    let mut y = y0;
    while y < y1.min(image.height) {
        let mut x = x0;
        while x < x1.min(image.width) {
            let p = image.pixel(x, y);
            for c in 0..3 {
                sum[c] += p[c] as u64;
            }
            count += 1;
            x += step_x;
        }
        y += step_y;
    }
    if count == 0 {
        return [0, 0, 0];
    }
    [
        (sum[0] / count) as u8,
        (sum[1] / count) as u8,
        (sum[2] / count) as u8,
    ]
}

fn brightness(rgb: [u8; 3]) -> f32 {
    (0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32) / 255.0
}

fn saturation(rgb: [u8; 3]) -> f32 {
    let max = *rgb.iter().max().unwrap() as f32;
    let min = *rgb.iter().min().unwrap() as f32;
    if max == 0.0 {
        0.0
    } else {
        (max - min) / max
    }
}

fn contains(outer: &BoundingBox, inner: &BoundingBox) -> bool {
    let (cx, cy) = inner.center();
    cx >= outer.x && cx <= outer.x + outer.width && cy >= outer.y && cy <= outer.y + outer.height
}

/// Detect UI elements from edge components + geometry heuristics,
/// then fuse OCR labels. Classical baseline: it finds bordered
/// elements well and says "region" when unsure, rather than
/// inventing a widget type.
pub fn detect_elements(image: &Image, ocr_lines: &[OcrLine]) -> Vec<UiElement> {
    let (w, h) = (image.width as usize, image.height as usize);
    let edges = edge_map(image);
    let mut mask: Vec<bool> = edges.iter().map(|e| *e > 0.22).collect();
    mask = dilate(&mask, w, h);
    mask = dilate(&mask, w, h);
    let components = connected_components(&mask, image, 0.00015);
    let mut candidates: Vec<BoundingBox> = components
        .into_iter()
        .map(|c| c.bbox)
        .filter(|b| b.width >= 0.014 && b.height >= 0.014 && b.area() < 0.98)
        .collect();
    // Dedupe near-identical boxes, keep the larger.
    candidates.sort_by(|a, b| b.area().partial_cmp(&a.area()).unwrap());
    let mut boxes: Vec<BoundingBox> = Vec::new();
    for candidate in candidates {
        if boxes.iter().any(|b| b.iou(&candidate) > 0.82) {
            continue;
        }
        boxes.push(candidate);
        if boxes.len() >= 90 {
            break;
        }
    }

    let ocr_inside = |bbox: &BoundingBox| -> Vec<&OcrLine> {
        ocr_lines
            .iter()
            .filter(|line| line.bbox.as_ref().map(|b| contains(bbox, b)).unwrap_or(false))
            .collect()
    };

    let mut elements: Vec<UiElement> = boxes
        .iter()
        .map(|bbox| {
            let fill = mean_fill(image, bbox);
            let inside = ocr_inside(bbox);
            // Pixel aspect: normalized aspect distorts shapes on
            // non-square screens (a square icon reads 1.6:1).
            let aspect = (bbox.width * image.width as f32)
                / (bbox.height * image.height as f32).max(1e-6);
            let (kind, confidence) = classify_element(bbox, aspect, fill, &inside);
            let label = element_label(kind, bbox, &inside);
            UiElement {
                kind,
                bbox: bbox.clone(),
                label,
                fill_color: fill,
                confidence,
            }
        })
        .collect();

    // Second pass: a centered window-sized element containing
    // buttons is a dialog; a tall narrow left region is a sidebar.
    let button_boxes: Vec<BoundingBox> = elements
        .iter()
        .filter(|e| e.kind == ElementKind::Button)
        .map(|e| e.bbox.clone())
        .collect();
    for element in &mut elements {
        let (cx, cy) = element.bbox.center();
        // Dialog needs textual evidence (alert/confirm/sign-in
        // language) — a centered window with buttons is just a
        // window, as the simulated-desktop test demonstrated.
        let dialog_text = ocr_inside(&element.bbox).iter().any(|line| {
            let lower = line.text.to_lowercase();
            [
                "error", "failed", "confirm", "delete", "sign in", "password",
                "are you sure", "warning", "cancel", "ok",
            ]
            .iter()
            .any(|keyword| lower.contains(keyword))
        });
        if element.kind == ElementKind::Window
            && element.bbox.area() < 0.55
            && (0.3..=0.7).contains(&cx)
            && (0.25..=0.75).contains(&cy)
            && button_boxes.iter().any(|b| contains(&element.bbox, b))
            && dialog_text
        {
            element.kind = ElementKind::Dialog;
            element.confidence = 0.75;
        }
        if element.kind == ElementKind::Region
            && element.bbox.x < 0.03
            && element.bbox.width < 0.28
            && element.bbox.height > 0.55
        {
            element.kind = ElementKind::Sidebar;
            element.confidence = 0.7;
        }
    }
    // Explicit taskbar/top-bar strip detection: edge components of a
    // full-width bar merge with its buttons and rarely form a clean
    // box, so check strip uniformity/color-break directly.
    for (kind, strip_y0, strip_y1, above_y0, above_y1) in [
        (ElementKind::Taskbar, 0.925f32, 1.0f32, 0.865f32, 0.925f32),
        (ElementKind::TopBar, 0.0f32, 0.055f32, 0.055f32, 0.115f32),
    ] {
        if elements.iter().any(|e| e.kind == kind) {
            continue;
        }
        let strip = BoundingBox {
            x: 0.0,
            y: strip_y0,
            width: 1.0,
            height: strip_y1 - strip_y0,
        };
        let neighbor = BoundingBox {
            x: 0.0,
            y: above_y0,
            width: 1.0,
            height: above_y1 - above_y0,
        };
        let strip_color = mean_fill(image, &strip);
        let neighbor_color = mean_fill(image, &neighbor);
        let color_break = (0..3)
            .map(|c| (strip_color[c] as f32 - neighbor_color[c] as f32).abs())
            .sum::<f32>()
            / 3.0;
        if color_break > 22.0 {
            elements.push(UiElement {
                kind,
                bbox: strip,
                label: None,
                fill_color: strip_color,
                confidence: 0.8,
            });
        }
    }
    // Text-glyph clusters masquerade as small buttons/icons: a real
    // button's box is substantially larger than its label text.
    elements.retain(|e| {
        if !matches!(
            e.kind,
            ElementKind::Button | ElementKind::Icon | ElementKind::Checkbox | ElementKind::Toggle
        ) {
            return true;
        }
        // Saturated fill = a real colored button, not glyph cluster.
        saturation(e.fill_color) > 0.35
            || !ocr_lines.iter().any(|line| {
                line.bbox.as_ref().map(|text_box| {
                    e.bbox.iou(text_box) > 0.32 && e.bbox.area() < text_box.area() * 2.4
                }).unwrap_or(false)
            })
    });
    // Drop generic regions that contain nothing and have no label:
    // they are usually text-glyph clusters or decoration.
    elements.retain(|e| {
        e.kind != ElementKind::Region
            || e.label.is_some()
            || e.bbox.area() > 0.03
    });
    elements.sort_by(|a, b| b.bbox.area().partial_cmp(&a.bbox.area()).unwrap());
    elements
}

fn classify_element(
    bbox: &BoundingBox,
    aspect: f32,
    fill: [u8; 3],
    ocr_inside: &[&OcrLine],
) -> (ElementKind, f32) {
    let area = bbox.area();
    if bbox.width > 0.85 && bbox.height < 0.13 {
        if bbox.y > 0.8 {
            return (ElementKind::Taskbar, 0.9);
        }
        if bbox.y < 0.08 {
            return (ElementKind::TopBar, 0.9);
        }
    }
    if area > 0.065 && bbox.width > 0.22 && bbox.height > 0.17 {
        return (ElementKind::Window, 0.8);
    }
    let has_short_text = ocr_inside
        .iter()
        .any(|line| line.text.split_whitespace().count() <= 4);
    if (0.025..=0.105).contains(&bbox.height)
        && (0.03..=0.32).contains(&bbox.width)
        && aspect > 1.6
        && (has_short_text || saturation(fill) > 0.35)
        && !(bbox.width > 0.15 && brightness(fill) > 0.87 && aspect > 4.0)
    {
        return (ElementKind::Button, if has_short_text { 0.85 } else { 0.6 });
    }
    if (0.03..=0.09).contains(&bbox.height)
        && bbox.width > 0.14
        && aspect > 4.0
        && brightness(fill) > 0.8
    {
        return (ElementKind::TextField, 0.75);
    }
    if bbox.width < 0.04 && bbox.height < 0.055 && (0.55..=1.6).contains(&aspect) {
        // Checkbox vs icon: checkboxes are smaller and usually light.
        if bbox.width < 0.028 && brightness(fill) > 0.45 {
            return (ElementKind::Checkbox, 0.65);
        }
        return (ElementKind::Icon, 0.6);
    }
    if (0.03..=0.09).contains(&bbox.width)
        && (0.018..=0.055).contains(&bbox.height)
        && aspect > 1.6
        && saturation(fill) > 0.3
    {
        return (ElementKind::Toggle, 0.65);
    }
    if (0.02..=0.1).contains(&bbox.width)
        && (0.03..=0.13).contains(&bbox.height)
        && (0.55..=1.6).contains(&aspect)
    {
        return (ElementKind::Icon, 0.55);
    }
    (ElementKind::Region, 0.4)
}

fn element_label(
    kind: ElementKind,
    bbox: &BoundingBox,
    ocr_inside: &[&OcrLine],
) -> Option<String> {
    if ocr_inside.is_empty() {
        return None;
    }
    match kind {
        ElementKind::Window | ElementKind::Dialog => {
            // Title = topmost OCR line inside, if near the top edge.
            let mut lines: Vec<&&OcrLine> = ocr_inside.iter().collect();
            lines.sort_by(|a, b| {
                a.bbox
                    .as_ref()
                    .map(|b| b.y)
                    .unwrap_or(1.0)
                    .partial_cmp(&b.bbox.as_ref().map(|b| b.y).unwrap_or(1.0))
                    .unwrap()
            });
            let first = lines.first()?;
            let top = first.bbox.as_ref().map(|b| b.y).unwrap_or(1.0);
            if top < bbox.y + bbox.height * 0.12 {
                Some(first.text.clone())
            } else {
                None
            }
        }
        ElementKind::Button | ElementKind::TextField => {
            let texts: Vec<&str> = ocr_inside.iter().map(|l| l.text.as_str()).collect();
            Some(texts.join(" "))
        }
        _ => None,
    }
}

// ------------------------------------------------------- sensitive content

#[derive(Debug, Clone, PartialEq)]
pub struct SensitiveFlag {
    pub kind: &'static str,
    pub detail: String,
}

/// Redact sensitive OCR text in place; returns what was found.
/// Reports must never echo passwords, card numbers, or emails back
/// by default — the screen may be shared, logged, or summarized.
pub fn redact_sensitive(lines: &mut [OcrLine]) -> Vec<SensitiveFlag> {
    let mut flags = Vec::new();
    for line in lines.iter_mut() {
        let text = line.text.clone();
        // Email addresses.
        if text.contains('@') {
            let redacted: Vec<String> = text
                .split_whitespace()
                .map(|word| {
                    if word.contains('@') && word.contains('.') {
                        flags.push(SensitiveFlag {
                            kind: "email",
                            detail: "email address redacted from screen report".into(),
                        });
                        "[email redacted]".to_string()
                    } else {
                        word.to_string()
                    }
                })
                .collect();
            line.text = redacted.join(" ");
        }
        // Long digit sequences (card/account numbers) anywhere in
        // the line, allowing internal spaces/dashes. The whole-line
        // check this replaced leaked "Card 4111 ... expires soon"
        // (found by the Phase 19N audit).
        line.text = redact_digit_sequences(&line.text, &mut flags);
        // Password dots.
        if line.text.chars().filter(|c| *c == '•' || *c == '*').count() >= 4 {
            flags.push(SensitiveFlag {
                kind: "password-field",
                detail: "password field content present (masked on screen)".into(),
            });
            line.text = "[password field]".into();
        }
    }
    flags
}

/// Replace every maximal digit/space/dash sequence containing at
/// least 12 digits with "[number redacted]", preserving the rest
/// of the line. Short numbers (dates, prices, counts) survive.
fn redact_digit_sequences(text: &str, flags: &mut Vec<SensitiveFlag>) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            let mut digits = 0usize;
            let mut last_digit = i;
            while i < chars.len()
                && (chars[i].is_ascii_digit() || chars[i] == ' ' || chars[i] == '-')
            {
                if chars[i].is_ascii_digit() {
                    digits += 1;
                    last_digit = i;
                }
                i += 1;
            }
            if digits >= 12 {
                flags.push(SensitiveFlag {
                    kind: "card-or-account-number",
                    detail: format!("{digits}-digit number redacted"),
                });
                out.push_str("[number redacted]");
                // Preserve trailing separators after the last digit.
                for ch in &chars[last_digit + 1..i] {
                    out.push(*ch);
                }
            } else {
                for ch in &chars[start..i] {
                    out.push(*ch);
                }
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

// ------------------------------------------------------------ screen report

#[derive(Debug, Clone, PartialEq)]
pub struct ScreenReport {
    pub width: u32,
    pub height: u32,
    pub elements: Vec<UiElement>,
    /// OCR lines in reading order, sensitive content redacted.
    pub text_lines: Vec<OcrLine>,
    pub sensitive_flags: Vec<SensitiveFlag>,
    /// Error/warning keywords found on screen.
    pub alerts: Vec<String>,
    pub dominant_colors: Vec<DominantColor>,
    pub quality: ImageQuality,
}

impl ScreenReport {
    pub fn windows(&self) -> Vec<&UiElement> {
        self.elements
            .iter()
            .filter(|e| matches!(e.kind, ElementKind::Window | ElementKind::Dialog))
            .collect()
    }
    pub fn buttons(&self) -> Vec<&UiElement> {
        self.elements
            .iter()
            .filter(|e| e.kind == ElementKind::Button)
            .collect()
    }
    pub fn clickable(&self) -> Vec<&UiElement> {
        self.elements.iter().filter(|e| e.kind.clickable()).collect()
    }
    /// Largest window/dialog is the best guess for the active surface.
    pub fn active_window(&self) -> Option<&UiElement> {
        self.windows().into_iter().max_by(|a, b| {
            a.bbox
                .area()
                .partial_cmp(&b.bbox.area())
                .unwrap()
        })
    }
}

pub fn reading_order(mut lines: Vec<OcrLine>) -> Vec<OcrLine> {
    lines.sort_by(|a, b| {
        let (ay, ax) = a
            .bbox
            .as_ref()
            .map(|b| (b.y, b.x))
            .unwrap_or((1.0, 0.0));
        let (by, bx) = b
            .bbox
            .as_ref()
            .map(|b| (b.y, b.x))
            .unwrap_or((1.0, 0.0));
        // Group into rows: lines within 1.5% height share a row.
        let row_a = (ay / 0.025) as i32;
        let row_b = (by / 0.025) as i32;
        row_a.cmp(&row_b).then(ax.partial_cmp(&bx).unwrap())
    });
    lines
}

pub fn analyze_screen(
    backend: &mut dyn VisionBackend,
    image: &Image,
) -> Result<ScreenReport, String> {
    let tasks = VisionTasks {
        detect: false,
        classify: false,
        faces: false,
        codes: true,
        ocr: true,
    };
    let result = backend.analyze(image, tasks)?;
    let mut text_lines = reading_order(result.ocr_lines);
    let sensitive_flags = redact_sensitive(&mut text_lines);
    let elements = detect_elements(image, &text_lines);
    let alert_keywords = [
        "error", "failed", "failure", "warning", "denied", "incorrect", "invalid",
        "crash", "not responding", "permission required",
    ];
    let mut alerts = Vec::new();
    for line in &text_lines {
        let lower = line.text.to_lowercase();
        for keyword in alert_keywords {
            if lower.contains(keyword) {
                alerts.push(line.text.clone());
                break;
            }
        }
    }
    let _ = analyze_scene; // (vision scene analysis remains available)
    Ok(ScreenReport {
        width: image.width,
        height: image.height,
        elements,
        text_lines,
        sensitive_flags,
        alerts,
        dominant_colors: dominant_colors(image, 4),
        quality: image_quality(image),
    })
}

pub fn describe_screen(report: &ScreenReport) -> String {
    let mut parts = Vec::new();
    let windows = report.windows();
    if windows.is_empty() {
        parts.push("No window-like regions detected.".into());
    } else {
        let listed: Vec<String> = windows
            .iter()
            .map(|w| match &w.label {
                Some(title) => format!("{} \"{}\"", w.kind.name(), title),
                None => format!("an untitled {}", w.kind.name()),
            })
            .collect();
        parts.push(format!("On screen: {}.", listed.join("; ")));
    }
    if report.elements.iter().any(|e| e.kind == ElementKind::Taskbar) {
        parts.push("A taskbar is present at the bottom.".into());
    }
    if report.elements.iter().any(|e| e.kind == ElementKind::Sidebar) {
        parts.push("A sidebar is present on the left.".into());
    }
    let buttons = report.buttons();
    if !buttons.is_empty() {
        let labels: Vec<String> = buttons
            .iter()
            .map(|b| {
                b.label
                    .clone()
                    .unwrap_or_else(|| format!("unlabeled {} button", color_name(b.fill_color)))
            })
            .collect();
        parts.push(format!("Buttons: {}.", labels.join(", ")));
    }
    if !report.alerts.is_empty() {
        parts.push(format!("Possible alert text: \"{}\".", report.alerts.join("\" / \"")));
    }
    if !report.sensitive_flags.is_empty() {
        let kinds: Vec<&str> = report.sensitive_flags.iter().map(|f| f.kind).collect();
        parts.push(format!(
            "Sensitive content detected and redacted: {}.",
            kinds.join(", ")
        ));
    }
    if !report.text_lines.is_empty() {
        let text: Vec<&str> = report
            .text_lines
            .iter()
            .take(12)
            .map(|l| l.text.as_str())
            .collect();
        parts.push(format!("Visible text: {}", text.join(" / ")));
    }
    parts.join(" ")
}

pub fn answer_screen_question(report: &ScreenReport, question: &str) -> String {
    let q = question.to_lowercase();
    if q.contains("password") && (q.contains("what") || q.contains("read") || q.contains("show")) {
        return "I won't read out password content. A password field is present and its content stays masked.".into();
    }
    if q.contains("error") || q.contains("alert") || q.contains("wrong") || q.contains("problem") {
        if report.alerts.is_empty() {
            return "No error or warning text was detected on screen.".into();
        }
        return format!("Possible alert: \"{}\"", report.alerts.join("\" / \""));
    }
    if q.contains("click") || q.contains("button") {
        let buttons = report.buttons();
        if buttons.is_empty() {
            return "No buttons were detected.".into();
        }
        let listed: Vec<String> = buttons
            .iter()
            .map(|b| {
                let (cx, cy) = b.bbox.center();
                format!(
                    "\"{}\" at ({:.0}, {:.0})",
                    b.label.clone().unwrap_or_else(|| "unlabeled".into()),
                    cx * report.width as f32,
                    cy * report.height as f32
                )
            })
            .collect();
        return format!(
            "Clickable buttons: {}. I can propose a click, but executing it needs your approval.",
            listed.join("; ")
        );
    }
    if q.contains("where") {
        // Find element or text matching the question's content words.
        for element in &report.elements {
            if let Some(label) = &element.label {
                if q.contains(&label.to_lowercase()) {
                    let (cx, cy) = element.bbox.center();
                    return format!(
                        "\"{}\" ({}) is at {} of the screen, center ({:.0}, {:.0}).",
                        label,
                        element.kind.name(),
                        element.bbox.position_name(),
                        cx * report.width as f32,
                        cy * report.height as f32
                    );
                }
            }
        }
        for line in &report.text_lines {
            let words: Vec<&str> = q
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| w.len() > 3)
                .collect();
            if words
                .iter()
                .any(|w| line.text.to_lowercase().contains(w))
            {
                if let Some(bbox) = &line.bbox {
                    let (cx, cy) = bbox.center();
                    return format!(
                        "Text \"{}\" is at {} of the screen, center ({:.0}, {:.0}).",
                        line.text,
                        bbox.position_name(),
                        cx * report.width as f32,
                        cy * report.height as f32
                    );
                }
            }
        }
        return "That was not found on screen.".into();
    }
    if q.contains("read") || q.contains("text") {
        if report.text_lines.is_empty() {
            return "No readable text was found by OCR.".into();
        }
        return report
            .text_lines
            .iter()
            .map(|l| l.text.clone())
            .collect::<Vec<_>>()
            .join("\n");
    }
    if q.contains("window") || q.contains("app") || q.contains("open") {
        let windows = report.windows();
        if windows.is_empty() {
            return "No windows were detected.".into();
        }
        let listed: Vec<String> = windows
            .iter()
            .map(|w| {
                w.label
                    .clone()
                    .unwrap_or_else(|| format!("untitled {}", w.kind.name()))
            })
            .collect();
        return format!("Open windows: {}.", listed.join("; "));
    }
    if q.contains("what") || q.contains("describe") || q.contains("see") || q.contains("screen") {
        return describe_screen(report);
    }
    "That is not answerable from this screen analysis. Try asking what's on screen, \
     what buttons exist, where something is, or to read the text."
        .into()
}

// ------------------------------------------------------------ action gate

#[derive(Debug, Clone, PartialEq)]
pub struct ActionPlan {
    pub action: &'static str,
    pub target_label: String,
    pub element_kind: ElementKind,
    /// Pixel coordinates of the proposed click.
    pub x: u32,
    pub y: u32,
    pub requires_approval: bool,
}

/// Propose (never execute) a click on a labelled element.
pub fn propose_click(report: &ScreenReport, target: &str) -> Option<ActionPlan> {
    let target_lower = target.to_lowercase();
    let element = report
        .elements
        .iter()
        .filter(|e| e.kind.clickable())
        .find(|e| {
            e.label
                .as_ref()
                .map(|label| label.to_lowercase().contains(&target_lower))
                .unwrap_or(false)
        })?;
    let (cx, cy) = element.bbox.center();
    Some(ActionPlan {
        action: "click",
        target_label: element.label.clone().unwrap_or_default(),
        element_kind: element.kind,
        x: (cx * report.width as f32) as u32,
        y: (cy * report.height as f32) as u32,
        requires_approval: true,
    })
}

/// Execute a proposed action. Requires BOTH a live ScreenControl
/// grant AND explicit per-action user approval. In this VM there is
/// no input-injection backend, so even an approved action returns a
/// clear "approved but no execution backend" result rather than
/// pretending the click happened. Every path is audit-logged.
pub fn execute_action(
    bus: &mut MessageBus,
    plan: &ActionPlan,
    user_approved: bool,
) -> Result<String, String> {
    let actor = ServiceId::Screen.code();
    if !user_approved {
        bus.audit.record(
            bus.now(),
            actor,
            "screen-action-denied",
            &format!("click '{}' without user approval", plan.target_label),
        );
        return Err(format!(
            "click on '{}' requires explicit user approval; not executed",
            plan.target_label
        ));
    }
    if !bus
        .permissions
        .check(actor, Permission::ScreenControl)
    {
        bus.audit.record(
            bus.now(),
            actor,
            "screen-action-denied",
            &format!("click '{}' without screen-control grant", plan.target_label),
        );
        return Err(
            "screen control is not granted; enable it in permissions to allow approved actions"
                .into(),
        );
    }
    bus.audit.record(
        bus.now(),
        actor,
        "screen-action-approved",
        &format!(
            "user approved click '{}' at ({}, {})",
            plan.target_label, plan.x, plan.y
        ),
    );
    Ok(format!(
        "approved: click '{}' at ({}, {}). No input-injection backend exists in this \
         environment yet, so the click was recorded but not physically performed.",
        plan.target_label, plan.x, plan.y
    ))
}

// --------------------------------------------------------- capture session

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureScope {
    FullScreen,
    SingleWindow,
}

impl CaptureScope {
    pub fn permission(&self) -> Permission {
        match self {
            Self::FullScreen => Permission::ScreenCapture,
            Self::SingleWindow => Permission::ScreenWindow,
        }
    }
}

pub trait ScreenSource {
    fn describe(&self) -> String;
    fn real_hardware(&self) -> bool;
    fn capture(&mut self) -> Result<Image, String>;
}

/// Simulated desktop: drawn UI geometry (wallpaper, window, buttons,
/// taskbar). Labelled simulated; for pipeline/element tests.
pub struct SimulatedDesktop {
    pub width: u32,
    pub height: u32,
    frame: u64,
}

impl SimulatedDesktop {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            frame: 0,
        }
    }
}

impl ScreenSource for SimulatedDesktop {
    fn describe(&self) -> String {
        "simulated desktop (drawn UI geometry)".into()
    }
    fn real_hardware(&self) -> bool {
        false
    }
    fn capture(&mut self) -> Result<Image, String> {
        let (w, h) = (self.width, self.height);
        let mut image = Image::solid(w, h, [28, 48, 92]);
        // Window with title bar and border.
        let (wx, wy, ww, wh) = (w / 6, h / 8, w * 3 / 5, h * 3 / 5);
        image.fill_rect(wx, wy, ww, wh, [245, 246, 248]);
        image.fill_rect(wx, wy, ww, 36, [52, 58, 72]);
        image.fill_rect(wx, wy, ww, 2, [90, 90, 100]);
        image.fill_rect(wx, wy + wh - 2, ww, 2, [90, 90, 100]);
        image.fill_rect(wx, wy, 2, wh, [90, 90, 100]);
        image.fill_rect(wx + ww - 2, wy, 2, wh, [90, 90, 100]);
        // Text lines (gray bars) and two buttons.
        for i in 0..4 {
            image.fill_rect(wx + 32, wy + 70 + i * 34, ww * 2 / 3, 12, [170, 175, 185]);
        }
        let button_y = wy + wh - 70;
        image.fill_rect(wx + 32, button_y, 150, 44, [46, 160, 90]);
        image.fill_rect(wx + 202, button_y, 150, 44, [225, 228, 235]);
        // Taskbar.
        image.fill_rect(0, h - 48, w, 48, [18, 22, 34]);
        image.fill_rect(14, h - 40, 110, 32, [46, 120, 220]);
        // Moving highlight so frame diffs see change.
        let hx = ((self.frame * 11) % (w.saturating_sub(40)).max(1) as u64) as u32;
        image.fill_rect(hx, 12, 36, 36, [240, 200, 70]);
        self.frame += 1;
        Ok(image)
    }
}

/// Screenshot from an image file (for analysis of saved captures).
pub struct FileScreenSource {
    pub path: std::path::PathBuf,
}

impl ScreenSource for FileScreenSource {
    fn describe(&self) -> String {
        format!("screenshot file {}", self.path.display())
    }
    fn real_hardware(&self) -> bool {
        false
    }
    fn capture(&mut self) -> Result<Image, String> {
        decode_image_file(&self.path)
    }
}

/// Real host capture: X11 via ffmpeg x11grab, Wayland via grim.
/// Implemented for Linux desktops; untested in this VM (no display).
pub struct HostScreenSource;

impl ScreenSource for HostScreenSource {
    fn describe(&self) -> String {
        "host display capture (x11grab/grim)".into()
    }
    fn real_hardware(&self) -> bool {
        true
    }
    fn capture(&mut self) -> Result<Image, String> {
        if std::env::var_os("WAYLAND_DISPLAY").is_some() {
            let output = Command::new("grim")
                .arg("-t")
                .arg("ppm")
                .arg("-")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output()
                .map_err(|e| format!("cannot run grim for Wayland capture: {e}"))?;
            if !output.status.success() {
                return Err(format!(
                    "grim capture failed: {}",
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
            return decode_ppm(&output.stdout);
        }
        let display = std::env::var("DISPLAY")
            .map_err(|_| "no DISPLAY or WAYLAND_DISPLAY: no host screen to capture".to_string())?;
        let output = Command::new("ffmpeg")
            .args([
                "-v", "error", "-f", "x11grab", "-i", &display,
                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .map_err(|e| format!("cannot run ffmpeg for screen capture: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "x11grab capture failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        decode_ppm(&output.stdout)
    }
}

/// Permission-gated screen capture session. Scope matters: a
/// single-window grant cannot start a full-screen session.
pub struct ScreenSession {
    pub scope: CaptureScope,
    pub source_description: String,
    pub real_hardware: bool,
    active: bool,
}

impl ScreenSession {
    pub fn start(
        bus: &mut MessageBus,
        scope: CaptureScope,
        source: &dyn ScreenSource,
    ) -> Result<Self, String> {
        bus.start_sensor_session(ServiceId::Screen.code(), scope.permission())
            .map_err(|e| {
                format!(
                    "screen capture denied for scope {:?}: {e:?} \
                     (a window grant does not authorize full-screen capture)",
                    scope
                )
            })?;
        bus.audit.record(
            bus.now(),
            ServiceId::Screen.code(),
            "screen.start",
            &format!(
                "scope={:?} source={} real_hardware={}",
                scope,
                source.describe(),
                source.real_hardware()
            ),
        );
        Ok(Self {
            scope,
            source_description: source.describe(),
            real_hardware: source.real_hardware(),
            active: true,
        })
    }

    pub fn capture(
        &mut self,
        bus: &mut MessageBus,
        source: &mut dyn ScreenSource,
    ) -> Result<Image, String> {
        if !self.active {
            return Err("screen session is not active".into());
        }
        if !bus
            .permissions
            .check(ServiceId::Screen.code(), self.scope.permission())
        {
            self.stop(bus);
            return Err("screen grant revoked mid-session; capture stopped".into());
        }
        source.capture()
    }

    pub fn stop(&mut self, bus: &mut MessageBus) {
        if self.active {
            bus.stop_sensor_session(ServiceId::Screen.code(), self.scope.permission());
            self.active = false;
        }
    }
}

/// Screen change detection between two captures.
pub fn screen_changed(previous: &Image, current: &Image) -> (bool, f32) {
    let motion = crate::vision::detect_motion(previous, current, 0.06);
    (motion.changed_fraction > 0.0002, motion.changed_fraction)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::MockVisionBackend;

    #[test]
    fn element_detection_on_drawn_desktop() {
        let mut desktop = SimulatedDesktop::new(1280, 800);
        let frame = desktop.capture().unwrap();
        let elements = detect_elements(&frame, &[]);
        let kinds: Vec<ElementKind> = elements.iter().map(|e| e.kind).collect();
        assert!(kinds.contains(&ElementKind::Window), "elements: {elements:?}");
        assert!(kinds.contains(&ElementKind::Taskbar), "elements: {elements:?}");
        assert!(kinds.contains(&ElementKind::Button), "elements: {elements:?}");
    }

    #[test]
    fn sensitive_redaction() {
        let mut lines = vec![
            OcrLine {
                text: "Email sush@example.com now".into(),
                confidence: 0.95,
                bbox: None,
            },
            OcrLine {
                text: "4111 1111 1111 1111".into(),
                confidence: 0.95,
                bbox: None,
            },
            OcrLine {
                text: "••••••••".into(),
                confidence: 0.9,
                bbox: None,
            },
            OcrLine {
                text: "Welcome back".into(),
                confidence: 0.95,
                bbox: None,
            },
        ];
        let flags = redact_sensitive(&mut lines);
        assert_eq!(flags.len(), 3);
        assert!(!lines[0].text.contains("sush@example.com"));
        assert_eq!(lines[1].text, "[number redacted]");
        assert_eq!(lines[2].text, "[password field]");
        assert_eq!(lines[3].text, "Welcome back");
    }

    #[test]
    fn session_scope_and_action_gate() {
        let mut bus = MessageBus::new([0x4E; 32]);
        let mut desktop = SimulatedDesktop::new(1280, 800);
        // No grant: denied.
        assert!(ScreenSession::start(&mut bus, CaptureScope::FullScreen, &desktop).is_err());
        // Window grant does NOT authorize full-screen.
        bus.grant(
            ServiceId::Screen.code(),
            Permission::ScreenWindow,
            true,
            None,
            100_000,
        )
        .unwrap();
        assert!(ScreenSession::start(&mut bus, CaptureScope::FullScreen, &desktop).is_err());
        let mut session =
            ScreenSession::start(&mut bus, CaptureScope::SingleWindow, &desktop).unwrap();
        assert_eq!(bus.active_indicators(), vec![Permission::ScreenWindow]);
        let frame = session.capture(&mut bus, &mut desktop).unwrap();
        assert_eq!((frame.width, frame.height), (1280, 800));
        session.stop(&mut bus);
        assert!(bus.active_indicators().is_empty());

        // Action gate: approval + ScreenControl grant both required.
        let report = ScreenReport {
            width: 1280,
            height: 800,
            elements: vec![UiElement {
                kind: ElementKind::Button,
                bbox: BoundingBox {
                    x: 0.4,
                    y: 0.8,
                    width: 0.15,
                    height: 0.06,
                },
                label: Some("Sign In".into()),
                fill_color: [46, 120, 220],
                confidence: 0.9,
            }],
            text_lines: vec![],
            sensitive_flags: vec![],
            alerts: vec![],
            dominant_colors: vec![],
            quality: image_quality(&frame),
        };
        let plan = propose_click(&report, "Sign In").expect("plan");
        assert!(plan.requires_approval);
        assert!(execute_action(&mut bus, &plan, false).is_err(), "no approval");
        assert!(execute_action(&mut bus, &plan, true).is_err(), "no grant");
        // ScreenControl is sensitive: unconfirmed grant refused.
        assert!(bus
            .grant(
                ServiceId::Screen.code(),
                Permission::ScreenControl,
                false,
                None,
                100_000
            )
            .is_err());
        bus.grant(
            ServiceId::Screen.code(),
            Permission::ScreenControl,
            true,
            None,
            100_000,
        )
        .unwrap();
        let outcome = execute_action(&mut bus, &plan, true).unwrap();
        assert!(outcome.contains("not physically performed"), "{outcome}");
        assert!(bus.audit.verify_chain());
    }

    #[test]
    fn describe_and_qa_with_mock_backend() {
        let mut desktop = SimulatedDesktop::new(1280, 800);
        let frame = desktop.capture().unwrap();
        let mut backend = MockVisionBackend;
        let report = analyze_screen(&mut backend, &frame).unwrap();
        let description = describe_screen(&report);
        assert!(description.contains("window"), "{description}");
        assert!(answer_screen_question(&report, "What buttons can I click?")
            .contains("approval"));
        assert!(answer_screen_question(&report, "What is my password?")
            .contains("won't read out"));
        assert!(answer_screen_question(&report, "Is there an error?")
            .contains("No error"));
        // Change detection.
        let frame2 = desktop.capture().unwrap();
        let (changed, fraction) = screen_changed(&frame, &frame2);
        assert!(changed && fraction > 0.0);
        let (changed, _) = screen_changed(&frame, &frame);
        assert!(!changed);
    }
}
