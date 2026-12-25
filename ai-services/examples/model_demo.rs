//! Phase 19J demo: scan + verify every integrated model.
//!
//! Usage: cargo run --release --offline --example model_demo
//! Stream-hashes all catalogue files under .models (takes a while
//! for ~1.9 GB), reports storage, license warnings, hardware fit
//! on this machine and on a 1 GiB profile, and recommendations.

use std::path::PathBuf;

use noema_ai_services::model_manager::{detect_hardware, ModelManager};
use noema_ai_services::registry::{HardwareProfile, ModelStatus, ModelType};

fn main() {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut manager = ModelManager::new(&base.join(".models"));
    manager.load_state();

    let started = std::time::Instant::now();
    manager.scan(true);
    println!(
        "scanned + sha256-verified catalogue in {:.1}s\n",
        started.elapsed().as_secs_f32()
    );
    for state in &manager.states {
        println!(
            "  {:22} {:10} {:>7.1} MiB  {:28} {}",
            state.package.id,
            format!("{:?}", state.status),
            state.present_bytes as f64 / 1_048_576.0,
            state.package.license,
            if state.verified { "verified" } else { &state.detail }
        );
    }
    let report = manager.storage_report();
    println!(
        "\nstorage: {:.2} GiB present of {:.2} GiB catalogue; {} installed, {} quarantined, {} missing",
        report.present_bytes as f64 / 1_073_741_824.0,
        report.total_catalogue_bytes as f64 / 1_073_741_824.0,
        report.installed_packages,
        report.quarantined_packages,
        report.missing_packages
    );

    println!("\nlicense warnings:");
    for warning in manager.license_warnings() {
        println!("  {warning}");
    }

    let hardware = detect_hardware();
    println!(
        "\nthis machine: {} MiB RAM, {} cores, gpu={:?}, npu={}",
        hardware.ram_mib, hardware.cpu_cores, hardware.gpu, hardware.npu_present
    );
    let tiny_machine = HardwareProfile {
        ram_mib: 1024,
        cpu_cores: 2,
        gpu: None,
        vram_mib: 0,
        npu_present: false,
    };
    for (label, profile) in [("this machine", &hardware), ("1 GiB machine", &tiny_machine)] {
        println!("fit on {label}:");
        for (id, placement) in manager.fit_report(profile) {
            println!("  {id:22} {placement:?}");
        }
    }

    println!("\nrecommendations (this machine):");
    for (task, model_type, language) in [
        ("ASR English", ModelType::SpeechRecognition, Some("en")),
        ("ASR Nepali", ModelType::SpeechRecognition, Some("ne")),
        ("TTS Nepali", ModelType::TextToSpeech, Some("ne")),
        ("embeddings", ModelType::Embedding, None),
        ("language model", ModelType::Language, Some("en")),
    ] {
        match manager.recommend(model_type, language, &hardware) {
            Some(state) => println!(
                "  {task:16} -> {} ({})",
                state.package.display_name, state.package.notes
            ),
            None => println!("  {task:16} -> none installed/fitting"),
        }
    }
    assert!(manager
        .states
        .iter()
        .all(|s| s.status != ModelStatus::Quarantined));
    println!("\nPHASE 19J DEMO PASS");
}
