//! Phase 19G integration tests without downloaded models.
//! Real CLIP/caption results are verified by the image_demo example
//! and recorded in docs/DEVELOPMENT_LOG.md.

use noema_ai_services::image_intel::{
    adjust, alt_text, analyze_image, crop, dhash, likely_duplicate, parse_metadata, rotate90,
    Adjustments, ImageIndex, ImageIntelBackend, MockImageIntelBackend,
};
use noema_ai_services::vision::Image;

#[test]
fn edit_then_hash_still_recognizes_duplicate() {
    let mut image = Image::solid(96, 72, [200, 200, 200]);
    image.fill_rect(10, 10, 40, 30, [40, 40, 180]);
    image.fill_rect(60, 40, 25, 25, [220, 60, 60]);
    let edited = adjust(
        &image,
        Adjustments {
            brightness: 0.04,
            contrast: 1.05,
            ..Default::default()
        },
    );
    assert!(likely_duplicate(dhash(&image), dhash(&edited)));
    let rotated = rotate90(&image, true);
    assert_eq!((rotated.width, rotated.height), (72, 96));
    let cropped = crop(&image, 0, 0, 48, 72).unwrap();
    assert_eq!(cropped.width, 48);
}

#[test]
fn index_organizes_by_similarity() {
    let mut backend = MockImageIntelBackend;
    let mut index = ImageIndex::new();
    let scenes: Vec<(&str, [u8; 3])> = vec![
        ("sunset1", [235, 120, 50]),
        ("sunset2", [230, 125, 55]),
        ("ocean", [40, 90, 200]),
        ("forest", [40, 140, 60]),
    ];
    for (id, color) in scenes {
        let image = Image::solid(48, 48, color);
        let embedding = backend.embed_image(&image).unwrap();
        index.add(id, &image, embedding);
    }
    let query = backend
        .embed_image(&Image::solid(48, 48, [238, 118, 48]))
        .unwrap();
    let results = index.search_by_embedding(&query, 2);
    assert!(results[0].0.starts_with("sunset"), "{results:?}");
    let clusters = index.cluster(0.95);
    assert!(
        clusters
            .iter()
            .any(|c| c.contains(&"sunset1".into()) && c.contains(&"sunset2".into())),
        "{clusters:?}"
    );
}

#[test]
fn report_alt_text_and_metadata_safety() {
    let mut backend = MockImageIntelBackend;
    let mut image = Image::solid(120, 80, [240, 240, 235]);
    image.fill_rect(30, 20, 60, 40, [60, 120, 200]);
    let report = analyze_image(&mut backend, &image, true).unwrap();
    let alt = alt_text(&report);
    assert!(alt.contains("Likely category"), "{alt}");
    // Unknown bytes parse safely.
    let meta = parse_metadata(b"not an image at all");
    assert_eq!(meta.format, "unknown");
    assert!(!meta.has_gps);
}
