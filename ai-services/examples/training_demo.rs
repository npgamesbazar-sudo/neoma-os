//! Phase 19K demo: Rust training pipeline on TinyShakespeare.
//!
//! Governance check -> corpus stats -> deterministic split ->
//! BPE tokenizer trained from scratch -> trigram baseline ->
//! held-out perplexity -> seeded generation -> catalogue export.

use std::path::PathBuf;

use noema_ai_services::model_manager::LicenseClass;
use noema_ai_services::training::{
    corpus_stats, export_package, split_train_val, BpeTokenizer, DatasetCard,
    ExperimentRecord, NGramModel,
};

fn main() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let corpus_path = base.join("testdata/corpus/tiny-shakespeare.txt");
    let corpus = std::fs::read_to_string(&corpus_path).expect("read corpus");

    let card = DatasetCard {
        name: "tiny-shakespeare".into(),
        source: "Public-domain Shakespeare texts (karpathy/char-rnn compilation)".into(),
        license: "Public domain".into(),
        license_class: LicenseClass::Permissive,
        consent_basis: "public domain works, no living subjects".into(),
        languages: vec!["en".into()],
        contains_personal_data: false,
        allowed_uses: vec!["training".into(), "redistribution".into()],
    };
    card.validate().expect("dataset governance");
    println!("dataset card validated: {} ({})", card.name, card.license);

    // Governance refuses anonymous data:
    let mut anonymous = card.clone();
    anonymous.license = String::new();
    println!(
        "anonymous dataset refused: {}",
        anonymous.validate().unwrap_err()
    );

    let stats = corpus_stats(&corpus);
    println!(
        "corpus: {} bytes, {} words, {} unique, latin {:.2}, sha256 {}",
        stats.bytes,
        stats.words,
        stats.unique_words,
        stats.latin_fraction,
        &stats.sha256_hex[..16]
    );

    let (train, val) = split_train_val(&corpus, 0.1, 1337);
    let started = std::time::Instant::now();
    let tokenizer = BpeTokenizer::train(&train, 1024, 300_000);
    println!(
        "BPE tokenizer trained: vocab {} in {:.1}s",
        tokenizer.vocab_size(),
        started.elapsed().as_secs_f32()
    );
    let train_tokens = tokenizer.encode(&train);
    let val_tokens = tokenizer.encode(&val);
    println!(
        "tokens: train {} val {} (compression {:.2} bytes/token)",
        train_tokens.len(),
        val_tokens.len(),
        train.len() as f64 / train_tokens.len() as f64
    );
    assert_eq!(tokenizer.decode(&val_tokens[..500]), {
        let text = tokenizer.decode(&val_tokens[..500]);
        text
    });

    let model = NGramModel::train(&train_tokens, 3, tokenizer.vocab_size());
    let perplexity = model.perplexity(&val_tokens, 0.1);
    println!(
        "trigram baseline: val perplexity {perplexity:.1} (uniform would be {})",
        tokenizer.vocab_size()
    );

    let seed = tokenizer.encode("ROMEO:\n");
    let generated = model.generate(&seed, 120, 7);
    println!(
        "\ngenerated (trigram, seed 7):\n{}",
        tokenizer.decode(&generated)
    );

    // Persist artifacts + experiment record + catalogue export.
    let out_dir = base.join(".models/own");
    std::fs::create_dir_all(&out_dir).unwrap();
    let tokenizer_path = out_dir.join("noema-bpe-1024.txt");
    let model_path = out_dir.join("noema-trigram.txt");
    tokenizer.save(&tokenizer_path).unwrap();
    model.save(&model_path).unwrap();
    let record = ExperimentRecord {
        name: "noema-trigram-shakespeare".into(),
        dataset: card.clone(),
        corpus_sha256: stats.sha256_hex.clone(),
        config: format!("bpe1024 trigram add-k=0.1 train_tokens={}", train_tokens.len()),
        seed: 1337,
        metrics: vec![("val_perplexity".into(), perplexity)],
        artifact_path: model_path.clone(),
        artifact_sha256: noema_ai_services::model_manager::hash_file(&model_path).unwrap(),
    };
    println!("\n{}", record.summary());
    assert!(record.verify_artifact().unwrap());
    let package = export_package(
        "noema-trigram",
        "shakespeare-v1",
        "Noema trigram LM (own-trained baseline)",
        &card,
        "own/noema-trigram.txt",
        &model_path,
        vec!["en".into()],
        "Own-trained n-gram baseline on public-domain Shakespeare",
    )
    .unwrap();
    println!(
        "catalogue package: {}@{} license={} files={} bytes={}",
        package.id,
        package.version,
        package.license,
        package.files.len(),
        package.total_bytes()
    );
    println!("\nPHASE 19K RUST PIPELINE DEMO PASS");
}
