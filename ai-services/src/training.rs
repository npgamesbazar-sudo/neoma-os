//! Phase 19K independent model training pipeline.
//!
//! Noema's own models, trained under governance: every dataset
//! needs a card (source, license, consent basis, personal-data
//! flag) and the pipeline refuses unlicensed or unprovenanced
//! data. In-tree Rust components: corpus statistics, deterministic
//! train/val split, byte-level BPE tokenizer training, an n-gram
//! language-model baseline with perplexity evaluation, experiment
//! records with artifact hashes, and export into the 19J model
//! catalogue format so trained models pass the same verification
//! gates as downloaded ones. The tiny-GPT trainer lives in
//! tools/train_tiny_gpt.py (PyTorch CPU) and exports ONNX.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::model_manager::{LicenseClass, ModelFile, ModelPackage};
use crate::registry::{Modality, ModelType, ServiceId};
use crate::sha256::to_hex;

// ------------------------------------------------------------- governance

#[derive(Debug, Clone, PartialEq)]
pub struct DatasetCard {
    pub name: String,
    pub source: String,
    pub license: String,
    pub license_class: LicenseClass,
    /// Why we may use this data: public domain, own work, explicit
    /// consent of subjects, license grant, etc.
    pub consent_basis: String,
    pub languages: Vec<String>,
    pub contains_personal_data: bool,
    pub allowed_uses: Vec<String>,
}

impl DatasetCard {
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("dataset card: name required".into());
        }
        if self.source.trim().is_empty() {
            return Err(format!(
                "dataset {}: provenance (source) required — no anonymous data",
                self.name
            ));
        }
        if self.license.trim().is_empty() || self.license_class == LicenseClass::Unknown {
            return Err(format!(
                "dataset {}: stated license required — 'found online' is not a license",
                self.name
            ));
        }
        if self.consent_basis.trim().is_empty() {
            return Err(format!(
                "dataset {}: consent basis required",
                self.name
            ));
        }
        if self.contains_personal_data
            && !self.consent_basis.to_lowercase().contains("consent")
        {
            return Err(format!(
                "dataset {}: contains personal data but consent basis does not state consent",
                self.name
            ));
        }
        if !self
            .allowed_uses
            .iter()
            .any(|u| u.to_lowercase().contains("train"))
        {
            return Err(format!(
                "dataset {}: allowed_uses must include training",
                self.name
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CorpusStats {
    pub bytes: usize,
    pub chars: usize,
    pub words: usize,
    pub unique_words: usize,
    pub lines: usize,
    pub latin_fraction: f32,
    pub devanagari_fraction: f32,
    pub sha256_hex: String,
}

pub fn corpus_stats(text: &str) -> CorpusStats {
    let mut unique = std::collections::HashSet::new();
    let mut words = 0usize;
    for word in text.split_whitespace() {
        words += 1;
        unique.insert(word.to_lowercase());
    }
    let (mut latin, mut devanagari, mut letters) = (0usize, 0usize, 0usize);
    for ch in text.chars() {
        if ch.is_alphabetic() {
            letters += 1;
            if ('\u{0900}'..='\u{097F}').contains(&ch) {
                devanagari += 1;
            } else if ch.is_ascii() {
                latin += 1;
            }
        }
    }
    CorpusStats {
        bytes: text.len(),
        chars: text.chars().count(),
        words,
        unique_words: unique.len(),
        lines: text.lines().count(),
        latin_fraction: latin as f32 / letters.max(1) as f32,
        devanagari_fraction: devanagari as f32 / letters.max(1) as f32,
        sha256_hex: to_hex(&crate::sha256::sha256(text.as_bytes())),
    }
}

/// Deterministic line-level train/val split (seeded LCG shuffle).
pub fn split_train_val(text: &str, val_fraction: f32, seed: u64) -> (String, String) {
    let mut lines: Vec<String> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.to_string())
        .collect();
    // Single-paragraph corpora have no lines to split: fall back to
    // fixed-size character segments so val is never empty.
    if lines.len() < 20 {
        lines = text
            .chars()
            .collect::<Vec<_>>()
            .chunks(200)
            .map(|chunk| chunk.iter().collect::<String>())
            .filter(|chunk| !chunk.trim().is_empty())
            .collect();
    }
    let mut state = seed.max(1);
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    for i in (1..lines.len()).rev() {
        let j = next() % (i + 1);
        lines.swap(i, j);
    }
    let val_count = (lines.len() as f32 * val_fraction.clamp(0.0, 0.9)) as usize;
    let val_count = val_count.max(1).min(lines.len().saturating_sub(1));
    let (val, train) = lines.split_at(val_count);
    (train.join("\n"), val.join("\n"))
}

// ------------------------------------------------------------ BPE tokenizer

/// Byte-level BPE trained from scratch. Initial vocab = 256 bytes;
/// merges learned by pair frequency. Encode/decode round-trips any
/// UTF-8 (including Devanagari) exactly.
#[derive(Debug, Clone, PartialEq)]
pub struct BpeTokenizer {
    /// merges[i] = (left, right) producing token id 256 + i.
    pub merges: Vec<(u32, u32)>,
    /// token id -> byte sequence
    pub vocab: Vec<Vec<u8>>,
}

impl BpeTokenizer {
    pub fn train(text: &str, target_vocab_size: usize, max_train_bytes: usize) -> Self {
        let bytes = text.as_bytes();
        let sample = &bytes[..bytes.len().min(max_train_bytes)];
        let mut tokens: Vec<u32> = sample.iter().map(|b| *b as u32).collect();
        let mut merges: Vec<(u32, u32)> = Vec::new();
        while 256 + merges.len() < target_vocab_size {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for pair in tokens.windows(2) {
                *pair_counts.entry((pair[0], pair[1])).or_insert(0) += 1;
            }
            // Deterministic tie-break (smallest pair wins) so
            // training is reproducible across runs/processes;
            // HashMap iteration order must not decide merges.
            let best = pair_counts.iter().max_by(|a, b| {
                a.1.cmp(b.1).then_with(|| b.0.cmp(a.0))
            });
            let Some((&(left, right), &count)) = best else {
                break;
            };
            if count < 2 {
                break;
            }
            let new_id = 256 + merges.len() as u32;
            merges.push((left, right));
            let mut merged = Vec::with_capacity(tokens.len());
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == left && tokens[i + 1] == right {
                    merged.push(new_id);
                    i += 2;
                } else {
                    merged.push(tokens[i]);
                    i += 1;
                }
            }
            tokens = merged;
        }
        Self::from_merges(merges)
    }

    pub fn from_merges(merges: Vec<(u32, u32)>) -> Self {
        let mut vocab: Vec<Vec<u8>> = (0..256).map(|b| vec![b as u8]).collect();
        for &(left, right) in &merges {
            let mut bytes = vocab[left as usize].clone();
            bytes.extend_from_slice(&vocab[right as usize]);
            vocab.push(bytes);
        }
        Self { merges, vocab }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        // Apply merges in learned rank order.
        for (rank, &(left, right)) in self.merges.iter().enumerate() {
            let new_id = 256 + rank as u32;
            let mut merged = Vec::with_capacity(tokens.len());
            let mut i = 0;
            let mut changed = false;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == left && tokens[i + 1] == right {
                    merged.push(new_id);
                    i += 2;
                    changed = true;
                } else {
                    merged.push(tokens[i]);
                    i += 1;
                }
            }
            tokens = merged;
            if !changed {
                continue;
            }
        }
        tokens
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for token in tokens {
            if let Some(piece) = self.vocab.get(*token as usize) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut text = String::from("# noema-bpe v1\n");
        for (left, right) in &self.merges {
            text.push_str(&format!("{left} {right}\n"));
        }
        std::fs::write(path, text).map_err(|e| format!("write tokenizer: {e}"))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("read tokenizer {}: {e}", path.display()))?;
        let mut merges = Vec::new();
        for line in text.lines() {
            if line.starts_with('#') || line.trim().is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let left: u32 = parts
                .next()
                .and_then(|p| p.parse().ok())
                .ok_or("bad tokenizer merge line")?;
            let right: u32 = parts
                .next()
                .and_then(|p| p.parse().ok())
                .ok_or("bad tokenizer merge line")?;
            merges.push((left, right));
        }
        Ok(Self::from_merges(merges))
    }
}

// -------------------------------------------------------------- n-gram model

/// Token n-gram LM baseline (order = context length + 1) with
/// add-k smoothing. The honest baseline every fancier model must
/// beat on perplexity before anyone claims progress.
#[derive(Debug, Clone, PartialEq)]
pub struct NGramModel {
    pub order: usize,
    pub vocab_size: usize,
    pub counts: HashMap<Vec<u32>, HashMap<u32, u32>>,
    pub context_totals: HashMap<Vec<u32>, u32>,
    pub trained_tokens: usize,
}

impl NGramModel {
    pub fn train(tokens: &[u32], order: usize, vocab_size: usize) -> Self {
        let mut model = Self {
            order: order.max(2),
            vocab_size,
            counts: HashMap::new(),
            context_totals: HashMap::new(),
            trained_tokens: tokens.len(),
        };
        // Store counts for every context length 0..order-1 so
        // probability can back off trigram -> bigram -> unigram.
        // Plain add-k over the full vocab swamps sparse counts
        // (measured: val perplexity 260 vs uniform 384).
        for context_len in 0..model.order {
            if tokens.len() <= context_len {
                continue;
            }
            for window in tokens.windows(context_len + 1) {
                let context = window[..context_len].to_vec();
                let next = window[context_len];
                *model
                    .counts
                    .entry(context.clone())
                    .or_default()
                    .entry(next)
                    .or_insert(0) += 1;
                *model.context_totals.entry(context).or_insert(0) += 1;
            }
        }
        model
    }

    fn probability(&self, context: &[u32], next: u32, smoothing_k: f64) -> f64 {
        // Interpolated backoff: p = (count + alpha * p_lower) /
        // (total + alpha), alpha scaled by smoothing_k.
        let alpha = smoothing_k * 100.0;
        if context.is_empty() {
            let count = self
                .counts
                .get(context)
                .and_then(|map| map.get(&next))
                .copied()
                .unwrap_or(0) as f64;
            let total = self.context_totals.get(context).copied().unwrap_or(0) as f64;
            return (count + smoothing_k)
                / (total + smoothing_k * self.vocab_size as f64);
        }
        let count = self
            .counts
            .get(context)
            .and_then(|map| map.get(&next))
            .copied()
            .unwrap_or(0) as f64;
        let total = self.context_totals.get(context).copied().unwrap_or(0) as f64;
        let lower = self.probability(&context[1..], next, smoothing_k);
        (count + alpha * lower) / (total + alpha)
    }

    /// Perplexity on held-out tokens; lower is better. Uniform
    /// guessing gives exactly vocab_size.
    pub fn perplexity(&self, tokens: &[u32], smoothing_k: f64) -> f64 {
        let context_len = self.order - 1;
        if tokens.len() <= context_len {
            return f64::INFINITY;
        }
        let mut log_prob_sum = 0.0f64;
        let mut count = 0usize;
        for window in tokens.windows(self.order) {
            let p = self.probability(&window[..context_len], window[context_len], smoothing_k);
            log_prob_sum += p.ln();
            count += 1;
        }
        (-log_prob_sum / count as f64).exp()
    }

    pub fn generate(&self, seed_tokens: &[u32], max_tokens: usize, seed: u64) -> Vec<u32> {
        let context_len = self.order - 1;
        let mut out: Vec<u32> = seed_tokens.to_vec();
        let mut state = seed.max(1);
        let mut next_random = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64) / (1u64 << 31) as f64
        };
        for _ in 0..max_tokens {
            let context_len = context_len.min(out.len());
            // Back off to shorter contexts when the full context
            // was never seen in training.
            let mut distribution = None;
            for len in (0..=context_len).rev() {
                let context = out[out.len() - len..].to_vec();
                if let Some(found) = self.counts.get(&context) {
                    if !found.is_empty() {
                        distribution = Some(found);
                        break;
                    }
                }
            }
            let Some(distribution) = distribution else {
                break;
            };
            let total: u32 = distribution.values().sum();
            let mut pick = next_random() * total as f64;
            let mut chosen = None;
            // Deterministic iteration order for reproducible seeds.
            let mut entries: Vec<(&u32, &u32)> = distribution.iter().collect();
            entries.sort_by_key(|(token, _)| **token);
            for (token, count) in entries {
                pick -= *count as f64;
                if pick <= 0.0 {
                    chosen = Some(*token);
                    break;
                }
            }
            match chosen {
                Some(token) => out.push(token),
                None => break,
            }
        }
        out
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut text = format!(
            "# noema-ngram v1 order={} vocab={} trained_tokens={}\n",
            self.order, self.vocab_size, self.trained_tokens
        );
        let mut contexts: Vec<&Vec<u32>> = self.counts.keys().collect();
        contexts.sort();
        for context in contexts {
            let mut entries: Vec<(&u32, &u32)> = self.counts[context].iter().collect();
            entries.sort_by_key(|(token, _)| **token);
            for (next, count) in entries {
                let context_text = if context.is_empty() {
                    "-".to_string()
                } else {
                    context
                        .iter()
                        .map(|t| t.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                };
                text.push_str(&format!("{context_text} {next} {count}\n"));
            }
        }
        std::fs::write(path, text).map_err(|e| format!("write ngram model: {e}"))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("read ngram model {}: {e}", path.display()))?;
        let mut order = 3usize;
        let mut vocab_size = 0usize;
        let mut trained_tokens = 0usize;
        let mut counts: HashMap<Vec<u32>, HashMap<u32, u32>> = HashMap::new();
        let mut context_totals: HashMap<Vec<u32>, u32> = HashMap::new();
        for line in text.lines() {
            if let Some(header) = line.strip_prefix("# noema-ngram v1 ") {
                for part in header.split_whitespace() {
                    if let Some(value) = part.strip_prefix("order=") {
                        order = value.parse().unwrap_or(3);
                    } else if let Some(value) = part.strip_prefix("vocab=") {
                        vocab_size = value.parse().unwrap_or(0);
                    } else if let Some(value) = part.strip_prefix("trained_tokens=") {
                        trained_tokens = value.parse().unwrap_or(0);
                    }
                }
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() != 3 {
                continue;
            }
            let context: Vec<u32> = if parts[0] == "-" {
                Vec::new()
            } else {
                parts[0]
                    .split(',')
                    .filter_map(|p| p.parse().ok())
                    .collect()
            };
            let next: u32 = parts[1].parse().map_err(|_| "bad ngram line")?;
            let count: u32 = parts[2].parse().map_err(|_| "bad ngram line")?;
            *counts.entry(context.clone()).or_default().entry(next).or_insert(0) += count;
            *context_totals.entry(context).or_insert(0) += count;
        }
        Ok(Self {
            order,
            vocab_size,
            counts,
            context_totals,
            trained_tokens,
        })
    }
}

// --------------------------------------------------------------- experiments

#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentRecord {
    pub name: String,
    pub dataset: DatasetCard,
    pub corpus_sha256: String,
    pub config: String,
    pub seed: u64,
    pub metrics: Vec<(String, f64)>,
    pub artifact_path: PathBuf,
    pub artifact_sha256: String,
}

impl ExperimentRecord {
    pub fn verify_artifact(&self) -> Result<bool, String> {
        let digest = crate::model_manager::hash_file(&self.artifact_path)?;
        Ok(digest == self.artifact_sha256)
    }

    pub fn summary(&self) -> String {
        let metrics = self
            .metrics
            .iter()
            .map(|(name, value)| format!("{name}={value:.3}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "experiment {} | dataset {} ({}) | config {} | seed {} | {} | artifact {} sha256:{}",
            self.name,
            self.dataset.name,
            self.dataset.license,
            self.config,
            self.seed,
            metrics,
            self.artifact_path.display(),
            &self.artifact_sha256[..12.min(self.artifact_sha256.len())]
        )
    }
}

/// Export a trained artifact as a 19J catalogue package. License is
/// inherited from the dataset card — training on share-alike data
/// does not produce a permissively-licensed model by magic.
pub fn export_package(
    id: &str,
    version: &str,
    display_name: &str,
    dataset: &DatasetCard,
    artifact_relative_path: &str,
    artifact_path: &Path,
    languages: Vec<String>,
    notes: &str,
) -> Result<ModelPackage, String> {
    dataset.validate()?;
    let size = std::fs::metadata(artifact_path)
        .map_err(|e| format!("artifact {}: {e}", artifact_path.display()))?
        .len();
    Ok(ModelPackage {
        id: id.into(),
        version: version.into(),
        display_name: display_name.into(),
        service: ServiceId::Multimodal,
        model_type: ModelType::Language,
        inputs: vec![Modality::Text],
        outputs: vec![Modality::Text],
        files: vec![ModelFile {
            relative_path: artifact_relative_path.into(),
            sha256_hex: crate::model_manager::hash_file(artifact_path)?,
            size_bytes: size,
        }],
        license: dataset.license.clone(),
        license_class: dataset.license_class,
        min_ram_mib: 256,
        languages,
        quality_tier: 1,
        notes: notes.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card() -> DatasetCard {
        DatasetCard {
            name: "tiny-shakespeare".into(),
            source: "Project Gutenberg / public domain Shakespeare texts".into(),
            license: "Public domain".into(),
            license_class: LicenseClass::Permissive,
            consent_basis: "public domain works, no living subjects".into(),
            languages: vec!["en".into()],
            contains_personal_data: false,
            allowed_uses: vec!["training".into(), "redistribution".into()],
        }
    }

    #[test]
    fn governance_refuses_anonymous_data() {
        assert!(card().validate().is_ok());
        let mut bad = card();
        bad.license = String::new();
        assert!(bad.validate().is_err());
        let mut bad = card();
        bad.source = String::new();
        assert!(bad.validate().is_err());
        let mut bad = card();
        bad.contains_personal_data = true;
        bad.consent_basis = "scraped from the web".into();
        assert!(bad.validate().is_err());
        let mut bad = card();
        bad.allowed_uses = vec!["research only".into()];
        assert!(bad.validate().is_err());
    }

    #[test]
    fn bpe_roundtrip_and_compression() {
        let corpus = "the quick brown fox jumps over the lazy dog. \
                      the dog was not amused. the fox ran away. \
                      नमस्ते संसार, यो नेपाली पाठ हो। नमस्ते फेरि।"
            .repeat(20);
        let tokenizer = BpeTokenizer::train(&corpus, 384, 100_000);
        assert!(tokenizer.vocab_size() > 256);
        let encoded = tokenizer.encode(&corpus);
        assert_eq!(tokenizer.decode(&encoded), corpus);
        // Compression: fewer tokens than bytes.
        assert!(encoded.len() < corpus.len(), "{} vs {}", encoded.len(), corpus.len());
        // Unseen text still round-trips byte-exactly.
        let unseen = "Zebra! क्विक ब्राउन फक्स 12345";
        assert_eq!(tokenizer.decode(&tokenizer.encode(unseen)), unseen);
        // Save/load preserves merges.
        let path = crate::test_tmp_dir("bpe").join("tokenizer.txt");
        tokenizer.save(&path).unwrap();
        let loaded = BpeTokenizer::load(&path).unwrap();
        assert_eq!(loaded.merges, tokenizer.merges);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn ngram_baseline_beats_uniform() {
        let corpus = "to be or not to be that is the question \
                      whether tis nobler in the mind to suffer \
                      the slings and arrows of outrageous fortune \
                      or to take arms against a sea of troubles"
            .repeat(30);
        let (train, val) = split_train_val(&corpus, 0.2, 42);
        assert!(!train.is_empty() && !val.is_empty());
        // Deterministic split.
        assert_eq!(split_train_val(&corpus, 0.2, 42), (train.clone(), val.clone()));
        let tokenizer = BpeTokenizer::train(&train, 384, 100_000);
        let train_tokens = tokenizer.encode(&train);
        let val_tokens = tokenizer.encode(&val);
        let model = NGramModel::train(&train_tokens, 3, tokenizer.vocab_size());
        let perplexity = model.perplexity(&val_tokens, 0.1);
        assert!(perplexity.is_finite());
        assert!(
            perplexity < tokenizer.vocab_size() as f64 / 3.0,
            "perplexity {perplexity} vs uniform {}",
            tokenizer.vocab_size()
        );
        // Deterministic generation.
        let seed = tokenizer.encode("to be or");
        let a = model.generate(&seed, 20, 7);
        let b = model.generate(&seed, 20, 7);
        assert_eq!(a, b);
        assert!(a.len() > seed.len());
        // Save/load.
        let path = crate::test_tmp_dir("ngram").join("model.txt");
        model.save(&path).unwrap();
        let loaded = NGramModel::load(&path).unwrap();
        assert_eq!(loaded.counts, model.counts);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corpus_stats_scripts() {
        let stats = corpus_stats("hello world\nनमस्ते संसार\nhello again");
        assert_eq!(stats.words, 6);
        assert!(stats.devanagari_fraction > 0.3);
        assert!(stats.latin_fraction > 0.3);
        assert_eq!(stats.sha256_hex.len(), 64);
    }
}
