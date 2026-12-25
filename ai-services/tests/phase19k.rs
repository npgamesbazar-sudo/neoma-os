//! Phase 19K integration tests: governance + own-trained artifacts.

use noema_ai_services::model_manager::LicenseClass;
use noema_ai_services::training::{
    export_package, BpeTokenizer, DatasetCard, ExperimentRecord, NGramModel,
};

fn card() -> DatasetCard {
    DatasetCard {
        name: "own-docs".into(),
        source: "Noema project documentation (own work)".into(),
        license: "MIT".into(),
        license_class: LicenseClass::Permissive,
        consent_basis: "own work".into(),
        languages: vec!["en".into(), "ne".into()],
        contains_personal_data: false,
        allowed_uses: vec!["training".into()],
    }
}

#[test]
fn train_export_verify_roundtrip() {
    let corpus = "noema is an offline operating system. \
                  noema listens only with permission. \
                  noema speaks english and nepali. \
                  permission gates protect the user. \
                  offline models run on the device."
        .repeat(40);
    let tokenizer = BpeTokenizer::train(&corpus, 384, 50_000);
    let tokens = tokenizer.encode(&corpus);
    let model = NGramModel::train(&tokens, 3, tokenizer.vocab_size());
    assert!(model.perplexity(&tokens, 0.1) < 20.0);

    let dir = noema_ai_services::test_tmp_dir("19k");
    std::fs::create_dir_all(&dir).unwrap();
    let artifact = dir.join("model.txt");
    model.save(&artifact).unwrap();
    let record = ExperimentRecord {
        name: "test-exp".into(),
        dataset: card(),
        corpus_sha256: "0".repeat(64),
        config: "trigram".into(),
        seed: 1,
        metrics: vec![("val_perplexity".into(), model.perplexity(&tokens, 0.1))],
        artifact_path: artifact.clone(),
        artifact_sha256: noema_ai_services::model_manager::hash_file(&artifact).unwrap(),
    };
    assert!(record.verify_artifact().unwrap());
    let package = export_package(
        "noema-test-lm",
        "v1",
        "Test LM",
        &card(),
        "own/model.txt",
        &artifact,
        vec!["en".into()],
        "test",
    )
    .unwrap();
    assert_eq!(package.license, "MIT");
    assert_eq!(package.files[0].sha256_hex.len(), 64);
    // Tampered artifact fails verification.
    std::fs::write(&artifact, "tampered").unwrap();
    assert!(!record.verify_artifact().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn share_alike_dataset_exports_share_alike_package() {
    let mut share_alike = card();
    share_alike.license = "CC-BY-SA-4.0".into();
    share_alike.license_class = LicenseClass::ShareAlike;
    let dir = noema_ai_services::test_tmp_dir("19k-sa");
    std::fs::create_dir_all(&dir).unwrap();
    let artifact = dir.join("m.txt");
    std::fs::write(&artifact, "weights").unwrap();
    let package = export_package(
        "sa-model",
        "v1",
        "SA",
        &share_alike,
        "own/m.txt",
        &artifact,
        vec![],
        "",
    )
    .unwrap();
    // License inheritance: no laundering share-alike into permissive.
    assert_eq!(package.license_class, LicenseClass::ShareAlike);
    assert!(package.license_class.needs_acknowledgement());
    let _ = std::fs::remove_dir_all(&dir);
}
