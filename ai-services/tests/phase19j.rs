//! Phase 19J integration tests. Real catalogue verification over
//! .models is run by model_demo and recorded in DEVELOPMENT_LOG.

use noema_ai_services::bus::MessageBus;
use noema_ai_services::model_manager::{builtin_catalogue, detect_hardware, ModelManager};
use noema_ai_services::registry::{ModelStatus, ModelType};

#[test]
fn catalogue_covers_all_phases() {
    let catalogue = builtin_catalogue();
    let ids: Vec<&str> = catalogue.iter().map(|p| p.id.as_str()).collect();
    for expected in [
        "whisper-base",       // 19B
        "piper-ne-chitwan",   // 19C
        "detr-resnet50",      // 19E
        "clip-vit-b32",       // 19G
        "vit-gpt2-caption",   // 19G
        "smollm2-135m",       // 19I
    ] {
        assert!(ids.contains(&expected), "missing {expected}");
    }
    // No anonymous weights, ever.
    assert!(catalogue.iter().all(|p| !p.license.is_empty()));
    assert!(catalogue
        .iter()
        .all(|p| p.files.iter().all(|f| f.sha256_hex.len() == 64)));
}

#[test]
fn scan_empty_root_reports_all_missing() {
    let root = noema_ai_services::test_tmp_dir("mm-empty");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let mut manager = ModelManager::new(&root);
    manager.scan(true);
    let report = manager.storage_report();
    assert_eq!(report.installed_packages, 0);
    assert_eq!(report.missing_packages, 15);
    assert_eq!(report.present_bytes, 0);
    // Nothing to recommend from an empty store.
    let hardware = detect_hardware();
    assert!(manager
        .recommend(ModelType::SpeechRecognition, Some("en"), &hardware)
        .is_none());
    assert!(manager
        .states
        .iter()
        .all(|s| s.status == ModelStatus::Available));
    let _ = std::fs::remove_dir_all(&root);
    let _ = MessageBus::new([0; 32]);
}
