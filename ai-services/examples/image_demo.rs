//! Phase 19G demo: image intelligence.
//!
//! Usage:
//!   cargo run --release --offline --example image_demo -- <image>
//!   cargo run --release --offline --example image_demo -- --search "two cats on a couch"
//!
//! --search indexes the bundled test images + screenshots with CLIP
//! embeddings, ranks them against the text query, and reports
//! duplicate groups and similarity clusters.

use std::path::PathBuf;

use noema_ai_services::image_intel::{
    alt_text, analyze_image, parse_metadata, ImageIndex, ImageIntelBackend,
    MockImageIntelBackend, OnnxImageIntelBackend,
};
use noema_ai_services::vision::decode_image_file;

fn backend(base: &PathBuf) -> Box<dyn ImageIntelBackend> {
    if base.join(".venv-speech/bin/python").exists()
        && base.join(".models/image/clip-vision-quantized.onnx").exists()
    {
        Box::new(OnnxImageIntelBackend::new(base))
    } else {
        println!("WARNING: venv/models not found, using MOCK backend (simulated)");
        Box::new(MockImageIntelBackend)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut backend = backend(&base);
    println!("backend: {} (offline={})", backend.name(), backend.offline());

    if args.get(1).map(|a| a == "--search").unwrap_or(false) {
        let query = args.get(2).map(|s| s.as_str()).unwrap_or("a cat");
        let mut paths: Vec<PathBuf> = Vec::new();
        for dir in ["testdata/images", "testdata/screens"] {
            if let Ok(entries) = std::fs::read_dir(base.join(dir)) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let name = path.file_name().unwrap().to_string_lossy().to_string();
                    if (name.ends_with(".jpg") || name.ends_with(".png"))
                        && !name.contains("annotated")
                    {
                        paths.push(path);
                    }
                }
            }
        }
        paths.sort();
        let started = std::time::Instant::now();
        let mut index = ImageIndex::new();
        for path in &paths {
            let image = decode_image_file(path).expect("decode");
            let embedding = backend.embed_image(&image).expect("embed");
            let id = path
                .strip_prefix(&base)
                .unwrap_or(path)
                .display()
                .to_string();
            println!("indexed {id} ({}x{})", image.width, image.height);
            index.add(&id, &image, embedding);
        }
        println!(
            "indexed {} images in {:.1}s",
            index.entries.len(),
            started.elapsed().as_secs_f32()
        );
        let results = index
            .search_by_text(backend.as_mut(), query, 5)
            .expect("search");
        println!("\nsearch: \"{query}\"");
        for (id, score) in &results {
            println!("  {score:.3}  {id}");
        }
        println!("\nduplicate groups: {:?}", index.duplicate_groups());
        println!("clusters (cosine >= 0.75):");
        for cluster in index.cluster(0.75) {
            println!("  {cluster:?}");
        }
        println!("\nPHASE 19G SEARCH DEMO PASS");
        return;
    }

    let path = PathBuf::from(
        args.get(1)
            .expect("usage: image_demo <image> | --search \"query\""),
    );
    let bytes = std::fs::read(&path).expect("read image file");
    let metadata = parse_metadata(&bytes);
    println!(
        "metadata: format={} {}x{} make={:?} model={:?} datetime={:?} gps_present={} (coordinates withheld)",
        metadata.format,
        metadata.width.map(|w| w.to_string()).unwrap_or_else(|| "?".into()),
        metadata.height.map(|h| h.to_string()).unwrap_or_else(|| "?".into()),
        metadata.camera_make,
        metadata.camera_model,
        metadata.datetime,
        metadata.has_gps
    );
    let image = decode_image_file(&path).expect("decode image");
    let started = std::time::Instant::now();
    let report = analyze_image(backend.as_mut(), &image, true).expect("analyze image");
    println!("analyzed in {:.1}s", started.elapsed().as_secs_f32());
    println!("\ncaption: {}", report.caption.as_deref().unwrap_or("-"));
    println!("zero-shot categories (probability / raw cosine):");
    for (label, probability, cosine) in report.zero_shot.iter().take(5) {
        println!("  {label:20} {probability:.3}  cos {cosine:.3}");
    }
    println!(
        "colors: {:?}",
        report
            .dominant_colors
            .iter()
            .map(|c| (c.name, format!("{:.0}%", c.fraction * 100.0)))
            .collect::<Vec<_>>()
    );
    println!(
        "composition: {} aspect {:.2} busiest {} symmetry {:.2}",
        report.composition.orientation,
        report.composition.aspect_ratio,
        report.composition.busiest_region,
        report.composition.symmetry
    );
    println!("quality: {} (brightness {:.2})", report.quality.assessment, report.quality.brightness);
    println!("perceptual hash: {:016x}", report.phash);
    println!("\nalt text:\n{}", alt_text(&report));
    println!("\nPHASE 19G DEMO PASS");
}
