//! Autonomous Voice Hunter Waterfall Engine & Character Asset Vault.
//!
//! Turns a single natural-language cover request (e.g. `"让弦卷心唱《Idol》"` or
//! `"Have Kokoro sing Idol"`) into an executable 3-tier waterfall plan:
//! - **L1 (Instant Vault / Community Model Hit)**: Matches local studio RVC v2 `.pth` + `.index`,
//!   `.safetensors`, or `.vvoice` assets in `CharacterAssetVault` & `{data_dir}/models/`, and
//!   optionally queries public HuggingFace RVC repositories when `allow_online_lookup` is enabled.
//! - **L2 (Fast Zero-Shot Audition)**: When no trained model exists yet but a clean 15–30 s
//!   reference clip is available, routes immediately to zero-shot preview (recommending Seed-VC
//!   for studio fidelity and transparently warning if falling back to `.vvoice` HNM preview).
//! - **L3 (Autonomous Public Sourcing → Purity Clustering → Studio Training → Vault Caching)**:
//!   Builds a complete, reproducible sourcing + `veora curate` speaker-clustering + RVC v2
//!   TITAN-48k training pipeline plan so the newly forged voice auto-promotes to L1 for all
//!   future requests.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use chrono::Utc;
use sha2::{Digest, Sha256};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use veora_dsp::{
    apply_auto_vocal_rider_in_place, apply_vocal_deharsh_in_place, apply_vocal_expression_in_place,
    apply_vocal_formant_shift_in_place, apply_vocal_intonation_tuner_with_guide_in_place,
    apply_vocal_space_fx_in_place, apply_vocal_warmth_exciter_in_place,
    configure_mix_rack_expression, decode_audio_file, detect_backing_key_and_tuning,
    estimate_tempo_bpm, export_master_audio_file, export_wav, extract_f0_yin_fft,
    generate_studio_harmony_stem_with_scale, inspect_vocal_quality,
    normalize_master_lufs_true_peak, recommend_formant_shift_semitones,
    remix_vocal_with_backing_file, render_master_offline, resample_buffer, segment_vocal_phrases,
    separate_stems_dsp, AudioBuffer, BackingKeyAnalysis, CurationConfig, DelaySyncMode,
    ExportBitDepth, LoudnessPreset, MasterExportRequest, MasteringQcReport, MixRackParams,
    StudioHarmonyMode, StudioHarmonyReport, StudioMixProfile, VocalBackingRemixRequest,
    VocalDeharshReport, VocalExpressionParams, VocalExpressionReport, VocalFormantReport,
    VocalIntonationReport, VocalQualityReport, VocalRiderReport, VocalSpaceFxParams,
    VocalSpaceFxReport, VocalWarmthReport, WavBitDepth, INTERNAL_SAMPLE_RATE,
};

use crate::dataset::{
    curate_dataset_files_with_node, DatasetCurationOutcome,
};
use crate::neural_bridge::{
    poll_neural_train, probe_neural_node, register_trained_voice_to_vault, request_neural_convert,
    request_neural_separate, submit_neural_train, FallbackPolicy, NeuralConvertRequest,
    NeuralEngineKind, NeuralNodeConfig, NeuralSeparateRequest, NeuralTrainJobStatus,
    NeuralTrainRequest, TrainJobState,
};
use crate::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Lightweight pure-Rust ~62 KB HNM preview capsule (not studio RVC v2).
    PreviewVvoice = 1,
    /// Native safetensors checkpoint.
    Safetensors = 2,
    /// Full studio-grade RVC v2 `.pth` (+ optional `.index`) checkpoint.
    StudioRvcV2 = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HuntTier {
    L1LocalVaultHit,
    L1CommunityModelHit,
    L2ZeroShotAudition,
    L3AutonomousSourcingAndTrain,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverIntent {
    pub raw_prompt: String,
    pub character_query: String,
    pub song_query: String,
    pub transpose_hint: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocalRangeProfile {
    /// 5th-percentile voiced MIDI note (comfortable lower range).
    pub low_midi: f32,
    /// Median voiced MIDI note (tessitura center for smart transpose recommendation).
    pub median_midi: f32,
    /// 95th-percentile voiced MIDI note (comfortable upper range).
    pub high_midi: f32,
    /// Human-readable vocal range tag, e.g. `"G3–E5 (Mezzo)"`.
    pub range_label: String,
    /// Tessitura class (`"bass"`, `"baritone"`, `"tenor"`, `"alto"`, `"mezzo"`, `"soprano"`).
    pub tessitura_class: String,
    /// Fraction of analyzed frames with valid voiced F0 (`0.0..=1.0`).
    pub voiced_ratio: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterAssetCard {
    pub asset_id: String,
    pub character_name: String,
    pub aliases: Vec<String>,
    pub model_tier: ModelTier,
    pub model_path: String,
    pub index_path: Option<String>,
    pub sample_preview_path: Option<String>,
    pub source_origin: String,
    pub created_at: String,
    #[serde(default)]
    pub vocal_range: Option<VocalRangeProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisterAssetInput {
    pub character_name: String,
    pub aliases: Vec<String>,
    pub model_tier: ModelTier,
    pub model_path: String,
    pub index_path: Option<String>,
    pub sample_preview_path: Option<String>,
    pub source_origin: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct UpdateAssetInput {
    pub character_name: Option<String>,
    pub aliases: Option<Vec<String>>,
    pub model_path: Option<String>,
    /// `Some("")` clears `index_path` to `None`; `Some(non_empty)` updates it; `None` leaves unchanged.
    pub index_path: Option<String>,
    #[serde(default)]
    pub vocal_range: Option<VocalRangeProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultAssetHealthItem {
    pub asset_id: String,
    pub character_name: String,
    pub model_tier: ModelTier,
    pub model_path: String,
    pub model_exists: bool,
    pub model_size_bytes: u64,
    pub model_sha256: Option<String>,
    pub index_path: Option<String>,
    pub index_exists: Option<bool>,
    pub healthy: bool,
    pub issues: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VaultHealthReport {
    pub total_assets: usize,
    pub healthy_assets: usize,
    pub broken_assets: usize,
    pub items: Vec<VaultAssetHealthItem>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CharacterAssetVault {
    pub version: u32,
    pub assets: Vec<CharacterAssetCard>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelCandidate {
    pub character_name: String,
    pub model_tier: ModelTier,
    pub model_path: String,
    pub index_path: Option<String>,
    pub match_score: f32,
    pub from_vault: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityModelCandidate {
    pub repo_id: String,
    pub source: String,
    pub url: String,
    pub downloads: u64,
    pub likes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourcingQuerySpec {
    pub channel: String,
    pub query: String,
    pub target_minutes: u32,
    pub suggested_command: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceHuntRequest {
    pub prompt: String,
    /// Optional explicit override for character name (bypasses prompt extraction).
    pub character_override: Option<String>,
    /// Optional explicit override for song title.
    pub song_override: Option<String>,
    /// Optional 15-30s dry reference vocal clip enabling L2 zero-shot audition when L1 misses.
    pub reference_clip_path: Option<String>,
    /// Query public HuggingFace model index live (requires network & `curl`).
    pub allow_online_lookup: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceHuntPlan {
    pub intent: CoverIntent,
    pub selected_tier: HuntTier,
    pub local_candidates: Vec<LocalModelCandidate>,
    pub community_candidates: Vec<CommunityModelCandidate>,
    pub sourcing_plan: Vec<SourcingQuerySpec>,
    pub execution_steps: Vec<String>,
    pub warnings: Vec<String>,
}

fn clean_title_fragment(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches(|c: char| {
        matches!(
            c,
            '《' | '》' | '「' | '」' | '『' | '』' | '"' | '\'' | '“' | '”' | '。' | '!' | '！' | ',' | '，'
        )
    });
    trimmed.trim().to_string()
}

fn extract_transpose_hint(prompt: &str) -> Option<i32> {
    let lower = prompt.to_ascii_lowercase();
    for (prefix, sign) in [("升", 1), ("降", -1), ("+", 1), ("-", -1)] {
        if let Some(idx) = lower.find(prefix) {
            let rest = &lower[idx + prefix.len()..];
            let digits: String = rest
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_digit())
                .collect();
            if !digits.is_empty() {
                if let Ok(val) = digits.parse::<i32>() {
                    if (1..=12).contains(&val) {
                        let tail = rest.trim_start()[digits.len()..].trim_start();
                        if tail.starts_with("半音")
                            || tail.starts_with("个半音")
                            || tail.starts_with("st")
                            || tail.starts_with("semitone")
                            || tail.starts_with("key")
                            || tail.starts_with("调")
                        {
                            return Some(sign * val);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Parse a Chinese or English single-sentence cover prompt into `(character, song, transpose)`.
pub fn parse_cover_intent(prompt: &str) -> CoverIntent {
    let raw = prompt.trim();
    let transpose_hint = extract_transpose_hint(raw);

    // Strip common leading imperatives.
    let mut body = raw.to_string();
    for lead in [
        "请帮我让",
        "帮我让",
        "我要让",
        "我想让",
        "请让",
        "让",
        "请用",
        "帮我用",
        "用",
        "please have ",
        "have ",
        "let ",
        "make ",
    ] {
        let lower_body = body.to_ascii_lowercase();
        if lower_body.starts_with(lead) {
            body = body[lead.len()..].trim().to_string();
            break;
        }
    }

    // Try Chinese / English action pivots splitting character and song.
    // Note: avoid splitting "来唱" ahead of "唱" so names ending in "来" (e.g. "初音未来唱...") stay intact.
    let pivots = [
        "去翻唱",
        "翻唱一首",
        "翻唱",
        "唱一首",
        "演唱",
        "唱",
        " sing ",
        " cover ",
        " perform ",
    ];

    for pivot in pivots {
        let lower_body = body.to_ascii_lowercase();
        if let Some(pos) = lower_body.find(pivot) {
            let left = clean_title_fragment(&body[..pos]);
            let right_raw = &body[pos + pivot.len()..];
            // Strip trailing transpose clause from song name if present.
            let right = clean_title_fragment(
                right_raw
                    .split(['，', ',', '（', '('])
                    .next()
                    .unwrap_or(right_raw),
            );
            if !left.is_empty() && !right.is_empty() {
                return CoverIntent {
                    raw_prompt: raw.to_string(),
                    character_query: left,
                    song_query: right,
                    transpose_hint,
                };
            }
        }
    }

    // Fallback for "Cover <Song> as/by <Character>".
    let lower_raw = raw.to_ascii_lowercase();
    if let Some(rest) = lower_raw.strip_prefix("cover ") {
        let orig_rest = &raw[raw.len() - rest.len()..];
        for sep in [" as ", " by ", " with "] {
            if let Some(pos) = orig_rest.to_ascii_lowercase().find(sep) {
                let song = clean_title_fragment(&orig_rest[..pos]);
                let character = clean_title_fragment(&orig_rest[pos + sep.len()..]);
                if !character.is_empty() && !song.is_empty() {
                    return CoverIntent {
                        raw_prompt: raw.to_string(),
                        character_query: character,
                        song_query: song,
                        transpose_hint,
                    };
                }
            }
        }
    }

    // Whitespace fallback: first token as character, remainder as song.
    let mut parts = body.split_whitespace();
    let first = parts.next().map(clean_title_fragment).unwrap_or_default();
    let rest = clean_title_fragment(&parts.collect::<Vec<_>>().join(" "));
    CoverIntent {
        raw_prompt: raw.to_string(),
        character_query: first,
        song_query: rest,
        transpose_hint,
    }
}

/// Built-in cross-lingual alias table for well-known vocal characters so Chinese prompts match
/// English/romaji model filenames cleanly.
fn expand_character_aliases(query: &str) -> Vec<String> {
    let q = query.trim().to_ascii_lowercase();
    let mut tokens = vec![q.clone()];
    let alias_groups: &[&[&str]] = &[
        &["弦卷心", "kokoro", "kkr", "tsurumaki", "卷心"],
        &["伊藤美来", "itou", "ito", "itou_miku", "itou miku"],
        &["初音未来", "初音", "hatsune", "hatsune_miku", "hatsune miku"],
        &["洛天依", "luotianyi", "tianyi", "lty"],
        &["星街彗星", "suisei", "hoshimachi"],
        &["东海帝王", "teio", "tokai"],
        &["芙宁娜", "furina"],
        &["胡桃", "hutao"],
        &["知更鸟", "robin"],
        &["雷电将军", "raiden", "shogun"],
    ];
    for group in alias_groups {
        if group.iter().any(|&a| q.contains(a) || a.contains(q.as_str())) {
            for &a in *group {
                tokens.push(a.to_string());
            }
        }
    }
    // Also split ASCII/underscore words.
    for part in q.split(|c: char| !c.is_alphanumeric() && !c.is_alphabetic()) {
        if part.len() >= 2 {
            tokens.push(part.to_string());
        }
    }
    let mut dedup = HashSet::new();
    tokens.retain(|t| !t.is_empty() && dedup.insert(t.clone()));
    tokens
}

fn score_name_match(query_tokens: &[String], candidate_text: &str) -> f32 {
    let lower = candidate_text.to_ascii_lowercase();
    let mut best = 0.0_f32;
    for tok in query_tokens {
        if tok.is_empty() {
            continue;
        }
        if lower == *tok {
            best = best.max(1.0);
        } else if lower.contains(tok.as_str()) {
            let ratio = (tok.len() as f32 / lower.len().max(1) as f32).clamp(0.15, 1.0);
            let mut s = 0.65 + 0.30 * ratio;
            if lower.contains("studio") || lower.contains("titan") {
                s = (s + 0.08).min(0.99);
            }
            best = best.max(s);
        }
    }
    best
}

fn midi_to_note_name(midi: f32) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    if !midi.is_finite() || midi <= 0.0 {
        return "--".to_string();
    }
    let rounded = midi.round() as i32;
    let name = NAMES[rounded.rem_euclid(12) as usize];
    let octave = rounded.div_euclid(12) - 1;
    format!("{name}{octave}")
}

fn classify_tessitura(median_midi: f32) -> (&'static str, &'static str) {
    if median_midi < 48.0 {
        ("bass", "Bass")
    } else if median_midi < 54.0 {
        ("baritone", "Baritone")
    } else if median_midi < 60.0 {
        ("tenor", "Tenor")
    } else if median_midi < 64.0 {
        ("alto", "Alto")
    } else if median_midi < 69.0 {
        ("mezzo", "Mezzo")
    } else {
        ("soprano", "Soprano")
    }
}

/// Analyze a vocal buffer's comfortable pitch range (5th/50th/95th percentile voiced MIDI) and
/// tessitura classification using fast 20 ms-hop YIN-FFT pitch tracking.
pub fn analyze_vocal_range_buffer(buffer: &AudioBuffer) -> Option<VocalRangeProfile> {
    let frames = buffer.num_frames();
    let sr = buffer.sample_rate.max(1);
    if frames == 0 || buffer.num_channels() == 0 {
        return None;
    }
    // Cap analysis to first 90 seconds so range tagging completes in < 50 ms even on long files.
    let max_frames = frames.min((sr as usize).saturating_mul(90));
    let mut mono = Vec::with_capacity(max_frames);
    let ch_count = buffer.num_channels() as f32;
    for i in 0..max_frames {
        let mut sum = 0.0_f32;
        for ch in &buffer.channels {
            let s = ch[i];
            if s.is_finite() {
                sum += s;
            }
        }
        mono.push(sum / ch_count);
    }

    let hop = ((sr as usize) / 50).max(160);
    let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
    if track.f0_hz.is_empty() {
        return None;
    }

    let mut voiced_midi: Vec<f32> = track
        .f0_hz
        .iter()
        .filter_map(|&hz| {
            if hz.is_finite() && (55.0..=1400.0).contains(&hz) {
                let m = 69.0 + 12.0 * (hz / 440.0).log2();
                if m.is_finite() {
                    return Some(m);
                }
            }
            None
        })
        .collect();
    if voiced_midi.len() < 4 {
        return None;
    }
    voiced_midi.sort_by(|a, b| a.total_cmp(b));
    let n = voiced_midi.len();
    let low_midi = voiced_midi[(n * 5 / 100).min(n - 1)];
    let median_midi = voiced_midi[n / 2];
    let high_midi = voiced_midi[(n * 95 / 100).min(n - 1)];
    let (tess_key, tess_disp) = classify_tessitura(median_midi);
    let range_label = format!(
        "{}–{} ({})",
        midi_to_note_name(low_midi),
        midi_to_note_name(high_midi),
        tess_disp
    );

    Some(VocalRangeProfile {
        low_midi,
        median_midi,
        high_midi,
        range_label,
        tessitura_class: tess_key.to_string(),
        voiced_ratio: n as f32 / track.f0_hz.len() as f32,
    })
}

/// Decode an audio file and extract its [`VocalRangeProfile`] for CharacterAssetVault auto-tagging.
pub fn analyze_vocal_range_file(path: &Path) -> Result<Option<VocalRangeProfile>, CoreError> {
    let buf = decode_audio_file(path)?;
    Ok(analyze_vocal_range_buffer(&buf))
}

/// Recommend a clamped integer transpose shift (`-12..=12` semitones) aligning a song vocal's
/// median MIDI pitch to a target character asset's tessitura median MIDI.
pub fn recommend_transpose_semitones(song_median_midi: f32, character_median_midi: f32) -> i32 {
    if !song_median_midi.is_finite()
        || !character_median_midi.is_finite()
        || song_median_midi <= 0.0
        || character_median_midi <= 0.0
    {
        return 0;
    }
    (character_median_midi - song_median_midi)
        .round()
        .clamp(-12.0, 12.0) as i32
}

impl CharacterAssetVault {
    pub fn vault_path(data_dir: &Path) -> PathBuf {
        data_dir.join("character_assets.json")
    }

    pub fn load(data_dir: &Path) -> Result<Self, CoreError> {
        let p = Self::vault_path(data_dir);
        if !p.is_file() {
            return Ok(Self {
                version: 1,
                assets: Vec::new(),
            });
        }
        let text = fs::read_to_string(&p)?;
        let vault: Self = serde_json::from_str(&text)?;
        Ok(vault)
    }

    pub fn save(&self, data_dir: &Path) -> Result<PathBuf, CoreError> {
        fs::create_dir_all(data_dir)?;
        let p = Self::vault_path(data_dir);
        let tmp = data_dir.join(format!(
            ".character_assets.tmp.{}.{}",
            std::process::id(),
            Uuid::new_v4().simple()
        ));
        let bytes = serde_json::to_vec_pretty(self)?;
        if let Err(e) = fs::write(&tmp, bytes) {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        if let Err(e) = fs::rename(&tmp, &p) {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(p)
    }

    /// Upsert a character asset card (by `model_path`) so trained or imported models auto-promote to L1.
    pub fn register_asset(&mut self, input: RegisterAssetInput) -> CharacterAssetCard {
        let auto_range = input
            .sample_preview_path
            .as_deref()
            .filter(|p| Path::new(p).is_file())
            .and_then(|p| analyze_vocal_range_file(Path::new(p)).ok().flatten());
        if let Some(existing) = self
            .assets
            .iter_mut()
            .find(|a| a.model_path == input.model_path)
        {
            existing.character_name = input.character_name;
            existing.aliases = input.aliases;
            existing.model_tier = input.model_tier;
            existing.index_path = input.index_path;
            if input.sample_preview_path.is_some() {
                existing.sample_preview_path = input.sample_preview_path;
            }
            if auto_range.is_some() {
                existing.vocal_range = auto_range;
            }
            existing.source_origin = input.source_origin;
            return existing.clone();
        }
        let card = CharacterAssetCard {
            asset_id: Uuid::new_v4().to_string(),
            character_name: input.character_name,
            aliases: input.aliases,
            model_tier: input.model_tier,
            model_path: input.model_path,
            index_path: input.index_path,
            sample_preview_path: input.sample_preview_path,
            source_origin: input.source_origin,
            created_at: Utc::now().to_rfc3339(),
            vocal_range: auto_range,
        };
        self.assets.push(card.clone());
        card
    }

    /// Analyze a reference dry vocal clip and auto-tag an existing Vault asset's vocal range profile.
    pub fn auto_tag_asset_range(
        &mut self,
        asset_id: &str,
        reference_audio_path: &Path,
    ) -> Result<CharacterAssetCard, CoreError> {
        if !reference_audio_path.is_file() {
            return Err(CoreError::Other(format!(
                "reference vocal audio file not found: '{}'",
                reference_audio_path.display()
            )));
        }
        let profile = analyze_vocal_range_file(reference_audio_path)?.ok_or_else(|| {
            CoreError::Other(format!(
                "could not detect sufficient voiced pitch frames in '{}'",
                reference_audio_path.display()
            ))
        })?;
        let card = self
            .assets
            .iter_mut()
            .find(|a| a.asset_id == asset_id)
            .ok_or_else(|| CoreError::Other(format!("vault asset not found: {asset_id}")))?;
        card.vocal_range = Some(profile);
        if card.sample_preview_path.is_none() {
            card.sample_preview_path = Some(reference_audio_path.to_string_lossy().into_owned());
        }
        Ok(card.clone())
    }

    /// Update metadata (character name, aliases, model/index path) for an existing Vault asset.
    pub fn update_asset(
        &mut self,
        asset_id: &str,
        input: UpdateAssetInput,
    ) -> Option<CharacterAssetCard> {
        let card = self.assets.iter_mut().find(|a| a.asset_id == asset_id)?;
        if let Some(name) = input.character_name {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                card.character_name = trimmed.to_string();
            }
        }
        if let Some(aliases) = input.aliases {
            let mut seen = HashSet::new();
            card.aliases = aliases
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty() && seen.insert(s.to_ascii_lowercase()))
                .collect();
        }
        if let Some(model_path) = input.model_path {
            let trimmed = model_path.trim();
            if !trimmed.is_empty() {
                card.model_path = trimmed.to_string();
            }
        }
        if let Some(index_path) = input.index_path {
            let trimmed = index_path.trim();
            card.index_path = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(range) = input.vocal_range {
            card.vocal_range = Some(range);
        }
        Some(card.clone())
    }

    /// Remove an asset entry from the Vault registry without touching or deleting model files on disk.
    pub fn remove_asset(&mut self, asset_id: &str) -> Option<CharacterAssetCard> {
        let pos = self.assets.iter().position(|a| a.asset_id == asset_id)?;
        Some(self.assets.remove(pos))
    }

    /// Inspect every registered asset's local `.pth`/`.index`/`.vvoice` path integrity, file size,
    /// and optional streaming SHA-256 fingerprint (64 KiB fixed stack buffer).
    pub fn inspect_health(&self, compute_sha256: bool) -> VaultHealthReport {
        let mut items = Vec::with_capacity(self.assets.len());
        let mut healthy_assets = 0usize;
        for card in &self.assets {
            let model_p = Path::new(&card.model_path);
            let mut issues = Vec::new();
            let (model_exists, model_size_bytes) = match fs::metadata(model_p) {
                Ok(meta) if meta.is_file() => (true, meta.len()),
                _ => {
                    issues.push(format!("模型文件缺失或不可读: {}", card.model_path));
                    (false, 0)
                }
            };
            if model_exists && model_size_bytes == 0 {
                issues.push("模型文件为空 (0 bytes)".to_string());
            }
            let model_sha256 = if compute_sha256 && model_exists {
                match compute_file_sha256_hex(model_p) {
                    Ok(h) => Some(h),
                    Err(e) => {
                        issues.push(format!("SHA-256 校验失败: {e}"));
                        None
                    }
                }
            } else {
                None
            };
            let index_exists = card.index_path.as_ref().map(|idx| {
                let ok = Path::new(idx).is_file();
                if !ok {
                    issues.push(format!("FAISS .index 文件缺失: {idx}"));
                }
                ok
            });
            let healthy = model_exists
                && model_size_bytes > 0
                && index_exists.unwrap_or(true)
                && issues.is_empty();
            if healthy {
                healthy_assets += 1;
            }
            items.push(VaultAssetHealthItem {
                asset_id: card.asset_id.clone(),
                character_name: card.character_name.clone(),
                model_tier: card.model_tier,
                model_path: card.model_path.clone(),
                model_exists,
                model_size_bytes,
                model_sha256,
                index_path: card.index_path.clone(),
                index_exists,
                healthy,
                issues,
            });
        }
        let total_assets = items.len();
        VaultHealthReport {
            total_assets,
            healthy_assets,
            broken_assets: total_assets.saturating_sub(healthy_assets),
            items,
        }
    }
}

fn compute_file_sha256_hex(path: &Path) -> Result<String, CoreError> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn scan_models_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 || !dir.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for ent in entries.flatten() {
        let p = ent.path();
        if p.is_dir() {
            // Skip base/pretrain/separator system folders when hunting character voices.
            let skip = p.file_name().and_then(|n| n.to_str()).is_some_and(|name| {
                matches!(name, "base" | "pretrain" | "separator")
            });
            if !skip {
                scan_models_recursive(&p, depth - 1, out);
            }
        } else if p.is_file() {
            out.push(p);
        }
    }
}

fn find_matching_index(model_file: &Path) -> Option<String> {
    let parent = model_file.parent()?;
    let stem = model_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let entries = fs::read_dir(parent).ok()?;
    let mut fallback_idx = None;
    for ent in entries.flatten() {
        let p = ent.path();
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("index"))
        {
            let idx_name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !stem.is_empty() && idx_name.contains(&stem) {
                return Some(p.to_string_lossy().into_owned());
            }
            if fallback_idx.is_none() {
                fallback_idx = Some(p.to_string_lossy().into_owned());
            }
        }
    }
    fallback_idx
}

fn query_huggingface_rvc_models(character_query: &str) -> Result<Vec<CommunityModelCandidate>, String> {
    let search = format!("{} rvc", character_query.trim());
    let output = Command::new("curl")
        .args([
            "-sSL",
            "--max-time",
            "8",
            "--get",
            "https://huggingface.co/api/models",
            "--data-urlencode",
            &format!("search={search}"),
            "--data-urlencode",
            "limit=5",
            "--data-urlencode",
            "sort=downloads",
            "--data-urlencode",
            "direction=-1",
        ])
        .output()
        .map_err(|e| format!("failed to execute curl for HuggingFace lookup: {e}"))?;

    if !output.status.success() {
        return Err(format!("HuggingFace API returned exit {}", output.status));
    }
    let val: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("invalid HuggingFace JSON: {e}"))?;
    let Some(arr) = val.as_array() else {
        return Ok(Vec::new());
    };
    let mut results = Vec::new();
    for item in arr {
        let Some(repo_id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        results.push(CommunityModelCandidate {
            repo_id: repo_id.to_string(),
            source: "huggingface".to_string(),
            url: format!("https://huggingface.co/{repo_id}"),
            downloads,
            likes,
        });
    }
    Ok(results)
}

/// Execute the 3-tier Voice Hunter Waterfall (L1 Vault/Community -> L2 Zero-Shot -> L3 Sourcing+Curate+Train).
pub fn hunt_voice_waterfall(
    req: &VoiceHuntRequest,
    data_dir: &Path,
) -> Result<VoiceHuntPlan, CoreError> {
    let mut intent = parse_cover_intent(&req.prompt);
    if let Some(ref c) = req.character_override {
        if !c.trim().is_empty() {
            intent.character_query = c.trim().to_string();
        }
    }
    if let Some(ref s) = req.song_override {
        if !s.trim().is_empty() {
            intent.song_query = s.trim().to_string();
        }
    }

    let query_tokens = expand_character_aliases(&intent.character_query);
    let mut local_candidates: Vec<LocalModelCandidate> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();

    // 1. Check registered CharacterAssetVault cards first.
    let vault = CharacterAssetVault::load(data_dir)?;
    for card in &vault.assets {
        if !Path::new(&card.model_path).is_file() {
            continue;
        }
        let mut best_score = score_name_match(&query_tokens, &card.character_name);
        for alias in &card.aliases {
            best_score = best_score.max(score_name_match(&query_tokens, alias));
        }
        if best_score >= 0.65 && seen_paths.insert(card.model_path.clone()) {
            local_candidates.push(LocalModelCandidate {
                character_name: card.character_name.clone(),
                model_tier: card.model_tier,
                model_path: card.model_path.clone(),
                index_path: card.index_path.clone(),
                match_score: best_score,
                from_vault: true,
            });
        }
    }

    // 2. Scan `{data_dir}/models/` recursively for local `.pth`, `.safetensors`, `.vvoice`.
    let models_dir = data_dir.join("models");
    let mut files = Vec::new();
    scan_models_recursive(&models_dir, 3, &mut files);
    for path in files {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let tier = match ext.as_str() {
            "pth" => ModelTier::StudioRvcV2,
            "safetensors" => ModelTier::Safetensors,
            "vvoice" => ModelTier::PreviewVvoice,
            _ => continue,
        };
        let path_str = path.to_string_lossy().into_owned();
        if seen_paths.contains(&path_str) {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("voice")
            .to_string();
        let parent_name = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let combined = format!("{parent_name} {stem}");
        let score = score_name_match(&query_tokens, &combined);
        if score >= 0.65 {
            seen_paths.insert(path_str.clone());
            let index_path = if tier == ModelTier::StudioRvcV2 {
                find_matching_index(&path)
            } else {
                None
            };
            local_candidates.push(LocalModelCandidate {
                character_name: stem,
                model_tier: tier,
                model_path: path_str,
                index_path,
                match_score: score,
                from_vault: false,
            });
        }
    }

    // Rank highest fidelity tier first (StudioRvcV2 > Safetensors > PreviewVvoice), then score.
    local_candidates.sort_by(|a, b| {
        b.model_tier
            .cmp(&a.model_tier)
            .then_with(|| b.match_score.total_cmp(&a.match_score))
            .then_with(|| a.model_path.cmp(&b.model_path))
    });

    let mut community_candidates = Vec::new();
    let mut warnings = Vec::new();

    if local_candidates.is_empty() && req.allow_online_lookup && !intent.character_query.is_empty() {
        match query_huggingface_rvc_models(&intent.character_query) {
            Ok(found) => community_candidates = found,
            Err(e) => warnings.push(format!("L1 online community lookup skipped: {e}")),
        }
    }

    // Build L3 sourcing plan (always populated when no Studio RVC v2 hit exists).
    let has_studio_local = local_candidates
        .iter()
        .any(|c| c.model_tier == ModelTier::StudioRvcV2);

    let safe_char = intent
        .character_query
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>();
    let safe_char = if safe_char.is_empty() {
        "target_voice".to_string()
    } else {
        safe_char
    };

    let sourcing_plan = if has_studio_local {
        Vec::new()
    } else {
        vec![
            SourcingQuerySpec {
                channel: "public_character_solo".to_string(),
                query: format!("{} 角色歌 纯人声 OR solo vocal", intent.character_query),
                target_minutes: 15,
                suggested_command: format!(
                    "yt-dlp -x --audio-format wav -o './raw_{safe_char}/%(id)s.%(ext)s' 'ytsearch5:{} solo vocal'",
                    intent.character_query
                ),
            },
            SourcingQuerySpec {
                channel: "public_voice_lines".to_string(),
                query: format!("{} voice lines OR 语音合集 clean", intent.character_query),
                target_minutes: 10,
                suggested_command: format!(
                    "veora curate --input ./raw_{safe_char} --name {safe_char} --output-dir ./curated_{safe_char} --separate --dereverb"
                ),
            },
        ]
    };

    // Determine waterfall tier & concrete execution steps.
    let (selected_tier, execution_steps) = if let Some(top) = local_candidates.first() {
        if top.model_tier == ModelTier::PreviewVvoice {
            warnings.push(
                "Only a lightweight .vvoice preview capsule was found locally; run L3 dataset curation + RVC v2 TITAN-48k training for studio-grade vocal cloning."
                    .to_string(),
            );
        }
        let steps = vec![
            format!(
                "L1 Hit: use local {:?} model '{}'{}",
                top.model_tier,
                top.model_path,
                top.index_path
                    .as_deref()
                    .map(|idx| format!(" (index: {idx})"))
                    .unwrap_or_default()
            ),
            format!(
                "Run studio cover production for song '{}'{}",
                intent.song_query,
                intent
                    .transpose_hint
                    .map(|t| format!(" with transpose {:+} st", t))
                    .unwrap_or_default()
            ),
            "Run `veora inspect-qc` on the converted vocal stem and apply `veora patch` to any flagged cracks.".to_string(),
        ];
        (HuntTier::L1LocalVaultHit, steps)
    } else if let Some(top_comm) = community_candidates.first() {
        let steps = vec![
            format!(
                "L1 Community Hit: download RVC v2 checkpoint from {} ({} downloads)",
                top_comm.url, top_comm.downloads
            ),
            format!(
                "Register downloaded checkpoint into CharacterAssetVault for '{}' so future requests hit L1 locally.",
                intent.character_query
            ),
            format!("Produce cover for '{}' and run `veora inspect-qc`.", intent.song_query),
        ];
        (HuntTier::L1CommunityModelHit, steps)
    } else if let Some(ref clip) = req.reference_clip_path.as_deref().filter(|s| !s.trim().is_empty()) {
        warnings.push(
            "L2 Zero-Shot Audition active: use Seed-VC for faithful zero-shot singing preview while L3 curates and trains a permanent RVC v2 TITAN-48k checkpoint in background."
                .to_string(),
        );
        let steps = vec![
            format!(
                "L2 Fast Audition: run zero-shot cover of '{}' using 15-30s reference clip '{}'",
                intent.song_query, clip
            ),
            format!(
                "L3 Background Upgrade: gather 10-25 min public solo audio for '{}', run `veora curate` speaker-purity clustering, train RVC v2 TITAN-48k, and register in CharacterAssetVault.",
                intent.character_query
            ),
        ];
        (HuntTier::L2ZeroShotAudition, steps)
    } else {
        warnings.push(
            "No local or community model matched yet; L3 autonomous sourcing + speaker-purity curation + RVC v2 TITAN-48k training is required before studio cover rendering."
                .to_string(),
        );
        let steps = vec![
            format!(
                "L3.1 Gather 10-25 min clean public solo vocals / voice lines for '{}'",
                intent.character_query
            ),
            format!(
                "L3.2 Purify with `veora curate --input ./raw_{safe_char} --name {safe_char} --output-dir ./curated_{safe_char} --separate --dereverb` to remove narrators/backing singers"
            ),
            format!(
                "L3.3 Train RVC v2 TITAN-48k checkpoint on `./curated_{safe_char}/slices` and register into CharacterAssetVault (auto-promotes future '{}' requests to L1)",
                intent.character_query
            ),
            format!(
                "L3.4 Render cover of '{}' and run `veora inspect-qc` for localized crack review.",
                intent.song_query
            ),
        ];
        (HuntTier::L3AutonomousSourcingAndTrain, steps)
    };

    Ok(VoiceHuntPlan {
        intent,
        selected_tier,
        local_candidates,
        community_candidates,
        sourcing_plan,
        execution_steps,
        warnings,
    })
}


#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutonomousStageStatus {
    Completed,
    Skipped,
    Degraded,
    Blocked,
    PendingExternalAction,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousStepReport {
    pub stage: String,
    pub status: AutonomousStageStatus,
    pub detail: String,
    pub elapsed_ms: u64,
}

fn default_true() -> bool {
    true
}

fn default_max_model_mb() -> u64 {
    256
}

fn default_download_timeout_secs() -> u64 {
    180
}

/// Request to securely stream-download a community RVC v2 `.pth` (+ optional `.index`) model
/// from HuggingFace into `{data_dir}/models/community/` and auto-register it to `CharacterAssetVault`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityDownloadRequest {
    pub repo_id: String,
    pub character_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Optional base URL override (defaults to `"https://huggingface.co"`).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Hard per-file download cap in MiB (clamped `1..=1024`, default `256` MiB).
    #[serde(default = "default_max_model_mb")]
    pub max_file_size_mb: u64,
    /// Per-request timeout in seconds (clamped `5..=600`, default `180` s).
    #[serde(default = "default_download_timeout_secs")]
    pub timeout_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommunityDownloadOutcome {
    pub repo_id: String,
    pub model_path: String,
    pub model_sha256: String,
    pub model_bytes: u64,
    pub index_path: Option<String>,
    pub index_sha256: Option<String>,
    pub index_bytes: u64,
    pub registered_asset: CharacterAssetCard,
    pub warnings: Vec<String>,
}

/// Strictly validate a HuggingFace `owner/repo` identifier against path traversal & injection.
pub fn validate_hf_repo_id(raw: &str) -> Result<String, CoreError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(CoreError::Other(
            "Invalid HuggingFace repo_id: must be 1..=128 ASCII characters in 'owner/repo' format"
                .to_string(),
        ));
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() != 2 {
        return Err(CoreError::Other(format!(
            "Invalid HuggingFace repo_id '{trimmed}': expected exact 'owner/repo' format"
        )));
    }
    for seg in &parts {
        if seg.is_empty()
            || *seg == "."
            || *seg == ".."
            || seg.contains("..")
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            return Err(CoreError::Other(format!(
                "Invalid HuggingFace repo_id segment '{seg}' in '{trimmed}'"
            )));
        }
    }
    Ok(format!("{}/{}", parts[0], parts[1]))
}

fn validate_hf_sibling_path(rfilename: &str) -> Option<String> {
    let s = rfilename.trim();
    if s.is_empty()
        || s.len() > 240
        || s.starts_with('/')
        || s.starts_with('\\')
        || s.contains('\\')
        || s.contains("..")
        || s.chars().any(|c| c.is_control())
    {
        return None;
    }
    for seg in s.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return None;
        }
    }
    Some(s.to_string())
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

struct PartFileGuard(Option<PathBuf>);

impl Drop for PartFileGuard {
    fn drop(&mut self) {
        if let Some(ref p) = self.0 {
            let _ = fs::remove_file(p);
        }
    }
}

fn is_exact_loopback_http(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    for prefix in ["http://127.0.0.1", "http://localhost", "http://[::1]"] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if rest.is_empty() || rest.starts_with(':') || rest.starts_with('/') {
                return true;
            }
        }
    }
    false
}

fn is_safe_community_base_url(base_url: &str) -> bool {
    base_url.starts_with("https://") || is_exact_loopback_http(base_url)
}

fn stream_download_with_sha256(
    url: &str,
    dest_path: &Path,
    max_bytes: u64,
    timeout_secs: u64,
) -> Result<(u64, String), CoreError> {
    use std::io::{Read, Write};
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let part_path = dest_path.with_extension(format!(
        "{}.part.{}",
        dest_path.extension().and_then(|e| e.to_str()).unwrap_or("bin"),
        Uuid::new_v4()
    ));
    let mut part_guard = PartFileGuard(Some(part_path.clone()));
    let proto = if is_exact_loopback_http(url) {
        "=http,https"
    } else {
        "=https"
    };

    let mut child = Command::new("curl")
        .arg("--fail")
        .arg("--silent")
        .arg("--show-error")
        .arg("--location")
        .arg("--proto")
        .arg(proto)
        .arg("--proto-redir")
        .arg(proto)
        .arg("--max-time")
        .arg(timeout_secs.to_string())
        .arg("--max-filesize")
        .arg(max_bytes.to_string())
        .arg("--output")
        .arg("-")
        .arg("--")
        .arg(url)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| CoreError::Other(format!("Failed to launch curl for '{url}': {e}")))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| CoreError::Other("curl stdout pipe unavailable".to_string()))?;
    let mut out_file = fs::File::create(&part_path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    let mut total: u64 = 0;

    loop {
        let n = stdout.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            let _ = child.kill();
            let _ = child.wait();
            drop(out_file);
            return Err(CoreError::Other(format!(
                "Community model download exceeded hard size limit of {} bytes for '{url}'",
                max_bytes
            )));
        }
        out_file.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
    }
    out_file.flush()?;
    drop(out_file);

    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CoreError::Other(format!(
            "curl download failed for '{url}' ({}): {}",
            output.status,
            stderr.trim()
        )));
    }
    if total == 0 {
        return Err(CoreError::Other(format!(
            "Downloaded file from '{url}' is empty (0 bytes)"
        )));
    }

    let digest = hex_encode_lower(&hasher.finalize());
    fs::rename(&part_path, dest_path)?;
    part_guard.0 = None;
    Ok((total, digest))
}

/// Download a community RVC v2 checkpoint (`.pth` + optional `.index`) from HuggingFace with
/// strict `owner/repo` validation, sibling path traversal rejection, streaming SHA-256 verification,
/// hard size cap, and automatic `CharacterAssetVault` L1 promotion.
pub fn download_community_rvc_model(
    req: &CommunityDownloadRequest,
    data_dir: &Path,
) -> Result<CommunityDownloadOutcome, CoreError> {
    let repo_id = validate_hf_repo_id(&req.repo_id)?;
    let base_url = req
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("https://huggingface.co")
        .trim_end_matches('/');
    if !is_safe_community_base_url(base_url) {
        return Err(CoreError::Other(format!(
            "Refusing insecure community download base_url '{base_url}' (must be https:// or exact loopback)"
        )));
    }

    let max_mb = req.max_file_size_mb.clamp(1, 1024);
    let max_bytes = max_mb.saturating_mul(1024 * 1024);
    let timeout_secs = req.timeout_secs.clamp(5, 600);
    let proto = if is_exact_loopback_http(base_url) {
        "=http,https"
    } else {
        "=https"
    };

    // 1. Fetch model repo manifest JSON (bounded 1 MiB)
    let api_url = format!("{base_url}/api/models/{repo_id}");
    let meta_out = Command::new("curl")
        .arg("--fail")
        .arg("--silent")
        .arg("--show-error")
        .arg("--location")
        .arg("--proto")
        .arg(proto)
        .arg("--proto-redir")
        .arg(proto)
        .arg("--max-time")
        .arg(timeout_secs.min(30).to_string())
        .arg("--max-filesize")
        .arg("1048576")
        .arg("--")
        .arg(&api_url)
        .output()
        .map_err(|e| CoreError::Other(format!("Failed to query HuggingFace API '{api_url}': {e}")))?;
    if !meta_out.status.success() {
        return Err(CoreError::Other(format!(
            "HuggingFace metadata lookup failed for '{repo_id}': {}",
            String::from_utf8_lossy(&meta_out.stderr).trim()
        )));
    }
    let meta_json: serde_json::Value = serde_json::from_slice(&meta_out.stdout)
        .map_err(|e| CoreError::Other(format!("Invalid HuggingFace metadata JSON for '{repo_id}': {e}")))?;

    let mut pth_candidates: Vec<String> = Vec::new();
    let mut index_candidates: Vec<String> = Vec::new();
    if let Some(siblings) = meta_json.get("siblings").and_then(|v| v.as_array()) {
        for item in siblings {
            if let Some(raw_name) = item.get("rfilename").and_then(|v| v.as_str()) {
                if let Some(safe) = validate_hf_sibling_path(raw_name) {
                    let lower = safe.to_ascii_lowercase();
                    if lower.ends_with(".pth") {
                        pth_candidates.push(safe);
                    } else if lower.ends_with(".index") {
                        index_candidates.push(safe);
                    }
                }
            }
        }
    }

    // Prefer inference checkpoint `.pth` over raw discriminator/generator training snapshots (`D_*.pth` / `G_*.pth`).
    pth_candidates.sort_by_key(|p| {
        let base = Path::new(p)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_train_snap = base.starts_with("g_") || base.starts_with("d_");
        (is_train_snap, p.len())
    });
    let chosen_pth = pth_candidates.first().cloned().ok_or_else(|| {
        CoreError::Other(format!(
            "Community repo '{repo_id}' contains no safe .pth RVC v2 checkpoint"
        ))
    })?;
    let chosen_index = index_candidates.first().cloned();

    let repo_slug = repo_id.replace('/', "__");
    let dest_dir = data_dir.join("models").join("community").join(&repo_slug);
    fs::create_dir_all(&dest_dir)?;

    let pth_filename = Path::new(&chosen_pth)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.pth");
    let pth_dest = dest_dir.join(pth_filename);
    let pth_url = format!("{base_url}/{repo_id}/resolve/main/{chosen_pth}");
    let (model_bytes, model_sha256) =
        stream_download_with_sha256(&pth_url, &pth_dest, max_bytes, timeout_secs)?;

    let mut warnings = Vec::new();
    let (index_path, index_sha256, index_bytes) = if let Some(idx_rel) = chosen_index {
        let idx_filename = Path::new(&idx_rel)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("added.index");
        let idx_dest = dest_dir.join(idx_filename);
        let idx_url = format!("{base_url}/{repo_id}/resolve/main/{idx_rel}");
        match stream_download_with_sha256(&idx_url, &idx_dest, max_bytes, timeout_secs) {
            Ok((b, sha)) => (Some(idx_dest.to_string_lossy().into_owned()), Some(sha), b),
            Err(e) => {
                warnings.push(format!(
                    "Optional FAISS .index download failed ({e}); proceeding with .pth checkpoint only."
                ));
                (None, None, 0)
            }
        }
    } else {
        (None, None, 0)
    };

    let char_name = if req.character_name.trim().is_empty() {
        repo_id.split('/').nth(1).unwrap_or("CommunityVoice").to_string()
    } else {
        req.character_name.trim().to_string()
    };
    let mut aliases = req.aliases.clone();
    if aliases.is_empty() {
        aliases = expand_character_aliases(&char_name);
    }
    let short_sha = &model_sha256[..12.min(model_sha256.len())];
    let mut vault = CharacterAssetVault::load(data_dir)?;
    let card = vault.register_asset(RegisterAssetInput {
        character_name: char_name,
        aliases,
        model_tier: ModelTier::StudioRvcV2,
        model_path: pth_dest.to_string_lossy().into_owned(),
        index_path: index_path.clone(),
        sample_preview_path: None,
        source_origin: format!("huggingface:{repo_id} (sha256:{short_sha})"),
    });
    vault.save(data_dir)?;

    Ok(CommunityDownloadOutcome {
        repo_id,
        model_path: pth_dest.to_string_lossy().into_owned(),
        model_sha256,
        model_bytes,
        index_path,
        index_sha256,
        index_bytes,
        registered_asset: card,
        warnings,
    })
}

fn default_max_items_per_query() -> u32 {
    2
}

fn default_max_total_files() -> usize {
    6
}

fn default_target_duration_secs() -> f32 {
    900.0
}

fn default_max_single_item_secs() -> u32 {
    600
}

fn default_max_disk_mb() -> u64 {
    256
}

fn default_per_query_timeout_secs() -> u64 {
    120
}

/// Resource-bounded configuration for L3 public vocal/character-song audio sourcing via `yt-dlp`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublicSourcingConfig {
    /// Explicit executable path/name (falls back to `VEORA_YTDLP_BIN` env var or `"yt-dlp"`).
    #[serde(default)]
    pub ytdlp_bin: Option<String>,
    /// Maximum items fetched per search query (clamped 1..=5, default 2).
    #[serde(default = "default_max_items_per_query")]
    pub max_items_per_query: u32,
    /// Hard cap on total downloaded audio files across all queries (clamped 1..=12, default 6).
    #[serde(default = "default_max_total_files")]
    pub max_total_files: usize,
    /// Hard cumulative audio duration budget in seconds (clamped 10..=3600, default 900 s = 15 min).
    #[serde(default = "default_target_duration_secs")]
    pub target_duration_secs: f32,
    /// Max single-video duration filter passed to `yt-dlp --match-filter` (clamped 30..=1800, default 600 s).
    #[serde(default = "default_max_single_item_secs")]
    pub max_single_item_secs: u32,
    /// Hard disk quota in MiB for the sourcing directory (clamped 5..=2048, default 256 MiB).
    #[serde(default = "default_max_disk_mb")]
    pub max_disk_mb: u64,
    /// Per-query subprocess timeout in seconds (clamped 5..=600, default 120 s).
    #[serde(default = "default_per_query_timeout_secs")]
    pub per_query_timeout_secs: u64,
}

impl Default for PublicSourcingConfig {
    fn default() -> Self {
        Self {
            ytdlp_bin: None,
            max_items_per_query: default_max_items_per_query(),
            max_total_files: default_max_total_files(),
            target_duration_secs: default_target_duration_secs(),
            max_single_item_secs: default_max_single_item_secs(),
            max_disk_mb: default_max_disk_mb(),
            per_query_timeout_secs: default_per_query_timeout_secs(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublicSourcingOutcome {
    pub output_dir: String,
    pub ytdlp_binary: String,
    pub queries_attempted: usize,
    pub downloaded_files: Vec<String>,
    pub total_duration_sec: f32,
    pub total_bytes: u64,
    pub stopped_reason: String,
    pub warnings: Vec<String>,
}

fn sanitize_sourcing_query(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .trim()
        .trim_start_matches('-')
        .trim()
        .to_string();
    cleaned.chars().take(160).collect()
}

fn is_supported_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "wav" | "flac" | "mp3" | "ogg" | "m4a" | "opus"
            )
        })
        .unwrap_or(false)
}

fn probe_audio_duration_secs(path: &Path) -> f32 {
    // Fast-path RIFF/WAVE header inspection reading only the first 4 KiB (zero full-file RAM copy).
    if let Ok(mut file) = fs::File::open(path) {
        use std::io::Read;
        let mut header = [0u8; 4096];
        let n = file.read(&mut header).unwrap_or(0);
        let bytes = &header[..n];
        if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            let mut pos = 12usize;
            let mut byte_rate = 0u32;
            let mut data_size = 0u32;
            while pos + 8 <= bytes.len() {
                let id = &bytes[pos..pos + 4];
                let size = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]);
                let payload_start = pos + 8;
                if id == b"fmt " && payload_start + 12 <= bytes.len() {
                    byte_rate = u32::from_le_bytes([
                        bytes[payload_start + 8],
                        bytes[payload_start + 9],
                        bytes[payload_start + 10],
                        bytes[payload_start + 11],
                    ]);
                } else if id == b"data" {
                    data_size = size;
                    break;
                }
                let advance = (size as usize).saturating_add(size as usize & 1);
                pos = payload_start.saturating_add(advance);
            }
            if byte_rate > 0 && data_size > 0 {
                return data_size as f32 / byte_rate as f32;
            }
        }
    }
    decode_audio_file(path)
        .map(|b| b.duration_seconds() as f32)
        .unwrap_or(0.0)
}

fn scan_sourced_audio_dir(dir: &Path) -> (Vec<String>, f32, u64) {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| p.is_file() && is_supported_audio_file(p))
        .collect();
    files.sort();
    let mut total_dur = 0.0_f32;
    let mut total_bytes = 0_u64;
    let mut paths = Vec::with_capacity(files.len());
    for p in files {
        if let Ok(meta) = fs::metadata(&p) {
            total_bytes = total_bytes.saturating_add(meta.len());
        }
        total_dur += probe_audio_duration_secs(&p);
        paths.push(p.to_string_lossy().into_owned());
    }
    (paths, total_dur, total_bytes)
}

/// Execute L3 public audio sourcing using `yt-dlp` with strict shell-free argv isolation,
/// per-query timeout, and hard duration / file-count / disk-quota budgets.
pub fn download_public_sourcing_audio(
    sourcing_plan: &[SourcingQuerySpec],
    output_dir: &Path,
    cfg: &PublicSourcingConfig,
) -> Result<PublicSourcingOutcome, CoreError> {
    if sourcing_plan.is_empty() {
        return Err(CoreError::Other(
            "L3 sourcing plan is empty; cannot download public audio".to_string(),
        ));
    }
    fs::create_dir_all(output_dir)?;

    let ytdlp_bin = cfg
        .ytdlp_bin
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            std::env::var("VEORA_YTDLP_BIN")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "yt-dlp".to_string());

    let max_items = cfg.max_items_per_query.clamp(1, 5);
    let max_total_files = cfg.max_total_files.clamp(1, 12);
    let target_dur = if cfg.target_duration_secs.is_finite() {
        cfg.target_duration_secs.clamp(10.0, 3600.0)
    } else {
        default_target_duration_secs()
    };
    let max_single_secs = cfg.max_single_item_secs.clamp(30, 1800);
    let max_disk_mb = cfg.max_disk_mb.clamp(5, 2048);
    let max_disk_bytes = max_disk_mb.saturating_mul(1024 * 1024);
    let timeout = Duration::from_secs(cfg.per_query_timeout_secs.clamp(5, 600));

    let mut warnings: Vec<String> = Vec::new();
    let mut queries_attempted: usize = 0;
    let mut stopped_reason = "all_queries_exhausted".to_string();

    for (idx, spec) in sourcing_plan.iter().enumerate() {
        let (existing_files, existing_dur, existing_bytes) = scan_sourced_audio_dir(output_dir);
        if existing_dur >= target_dur {
            stopped_reason = "duration_budget_reached".to_string();
            break;
        }
        if existing_files.len() >= max_total_files {
            stopped_reason = "file_count_budget_reached".to_string();
            break;
        }
        if existing_bytes >= max_disk_bytes {
            stopped_reason = "disk_quota_reached".to_string();
            break;
        }

        let clean_query = sanitize_sourcing_query(&spec.query);
        if clean_query.is_empty() {
            warnings.push(format!("Skipped empty/invalid sourcing query at index {idx}."));
            continue;
        }
        queries_attempted += 1;

        let remaining_slots = max_total_files.saturating_sub(existing_files.len()) as u32;
        let query_items = max_items.min(remaining_slots.max(1));
        let out_template = output_dir
            .join(format!("q{:02}_%(autonumber)02d_%(id)s.%(ext)s", idx + 1))
            .to_string_lossy()
            .into_owned();
        let search_expr = format!("ytsearch{query_items}:{clean_query}");
        let match_filter = format!("duration <= {max_single_secs} & !is_live");
        let max_filesize = format!("{max_disk_mb}M");

        let mut cmd = Command::new(&ytdlp_bin);
        cmd.arg("--no-playlist")
            .arg("--ignore-errors")
            .arg("--no-warnings")
            .arg("--extract-audio")
            .arg("--audio-format")
            .arg("wav")
            .arg("--audio-quality")
            .arg("0")
            .arg("--match-filter")
            .arg(&match_filter)
            .arg("--max-filesize")
            .arg(&max_filesize)
            .arg("--output")
            .arg(&out_template)
            .arg("--")
            .arg(&search_expr)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(CoreError::Other(format!(
                    "yt-dlp executable '{ytdlp_bin}' not found; install yt-dlp or set VEORA_YTDLP_BIN to enable L3 public audio sourcing"
                )));
            }
            Err(e) => {
                return Err(CoreError::Other(format!(
                    "Failed to launch yt-dlp '{ytdlp_bin}': {e}"
                )));
            }
        };

        let started = Instant::now();
        let mut timed_out = false;
        let exit_status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {
                    if started.elapsed() >= timeout {
                        let _ = child.kill();
                        let _ = child.wait();
                        timed_out = true;
                        break None;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    warnings.push(format!("Query {} wait error: {e}", idx + 1));
                    break None;
                }
            }
        };

        if timed_out {
            warnings.push(format!(
                "L3 sourcing query '{}' timed out after {} s and was terminated.",
                clean_query,
                timeout.as_secs()
            ));
        } else if let Some(status) = exit_status {
            if !status.success() {
                warnings.push(format!(
                    "yt-dlp exited with status {} on query '{}' (partial files kept if valid).",
                    status, clean_query
                ));
            }
        }

        let (cur_files, cur_dur, cur_bytes) = scan_sourced_audio_dir(output_dir);
        if cur_dur >= target_dur {
            stopped_reason = "duration_budget_reached".to_string();
            break;
        }
        if cur_files.len() >= max_total_files {
            stopped_reason = "file_count_budget_reached".to_string();
            break;
        }
        if cur_bytes >= max_disk_bytes {
            stopped_reason = "disk_quota_reached".to_string();
            break;
        }
    }

    let (downloaded_files, total_duration_sec, total_bytes) = scan_sourced_audio_dir(output_dir);
    if downloaded_files.is_empty() {
        warnings.push(
            "L3 public sourcing completed with 0 downloaded audio files; verify network access or provide local raw_source_paths."
                .to_string(),
        );
    }

    Ok(PublicSourcingOutcome {
        output_dir: output_dir.to_string_lossy().into_owned(),
        ytdlp_binary: ytdlp_bin,
        queries_attempted,
        downloaded_files,
        total_duration_sec,
        total_bytes,
        stopped_reason,
        warnings,
    })
}

fn default_autonomous_harmony_gain_db() -> f32 {
    -9.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousCoverRequest {
    pub prompt: String,
    /// Path to the source song (WAV/FLAC/MP3/OGG/M4A) to separate & cover.
    pub song_audio_path: String,
    /// Output directory for separated stems, converted vocal, master mix, and optional curated dataset.
    pub output_dir: String,
    #[serde(default)]
    pub character_override: Option<String>,
    #[serde(default)]
    pub song_override: Option<String>,
    /// Optional 15–30 s clean reference clip enabling L2 Seed-VC zero-shot audition when L1 misses.
    #[serde(default)]
    pub reference_clip_path: Option<String>,
    /// Optional raw vocal files/directories enabling L3 auto-curate -> `/v1/train` -> vault -> cover.
    #[serde(default)]
    pub raw_source_paths: Vec<String>,
    #[serde(default)]
    pub allow_online_lookup: bool,
    /// Allow L3 to automatically download public solo vocals/character songs via `yt-dlp` when no local model or raw_source_paths exist.
    #[serde(default)]
    pub allow_public_sourcing: bool,
    /// Optional resource/duration budget configuration for L3 `yt-dlp` public sourcing.
    #[serde(default)]
    pub sourcing_config: Option<PublicSourcingConfig>,
    /// Allow L3 to submit and wait for remote GPU `/v1/train` when raw sources (local or L3-sourced) are available.
    #[serde(default)]
    pub allow_auto_train: bool,
    #[serde(default)]
    pub train_epochs: Option<u32>,
    #[serde(default)]
    pub train_poll_interval_ms: Option<u64>,
    #[serde(default)]
    pub train_max_wait_secs: Option<u64>,
    /// Optional pre-dereverb pass during L3 dataset curation (uses remote UVR-DeReverb when online, or transparent pure-Rust spectral dereverb).
    #[serde(default)]
    pub pre_dereverb: bool,
    /// Automatically run `veora-dsp::qc` on the converted vocal stem so cracks are flagged immediately.
    #[serde(default = "default_true")]
    pub run_post_qc: bool,
    /// Optional automatic studio harmony stem generator mode (default `Off`).
    #[serde(default)]
    pub harmony_mode: StudioHarmonyMode,
    /// Independent harmony stem level in dB when `harmony_mode != Off` (default `-9.0`).
    #[serde(default = "default_autonomous_harmony_gain_db")]
    pub harmony_gain_db: f32,
    /// Smart breath/air expression control (`-1.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub breath_control: f32,
    /// Soft-knee vocal compressor intensity (`0.0..=1.0`, default `0.35`).
    #[serde(default = "default_autonomous_comp_amount")]
    pub comp_amount: f32,
    /// Dynamic 40–110 Hz sub-bass plosive/pop guard (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub plosive_guard: f32,
    /// Adaptive split-band de-esser intensity (`0.0..=1.0`, default `0.35`).
    #[serde(default = "default_autonomous_deesser_amount")]
    pub deesser_amount: f32,
    /// Optional Soothe-style dynamic spectral vocal resonance / de-harshness suppressor (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub vocal_deharsh: f32,
    /// Optional vibrato-preserving studio vocal intonation tuner strength (`0.0..=1.0`, default `0.0`).
    #[serde(default)]
    pub vocal_tuner: f32,
    /// Optional explicit vocal formant shift in semitones (`-4.0..=4.0`, default `0.0`).
    /// When `0.0` and `auto_formant_guard` is true, wide transposes (`|Δst| >= 5`) automatically
    /// apply gentle opposite-sign cepstral formant protection to avoid chipmunk/muffled timbre.
    #[serde(default)]
    pub vocal_formant_shift: f32,
    /// Enable automatic formant & register guard on wide transposes (`|Δst| >= 5`, default `true`).
    #[serde(default = "default_true")]
    pub auto_formant_guard: bool,
    /// Optional one-click studio mix archetype (`Custom` uses manual expression knobs;
    /// studio archetypes activate full vocal rider + 2x warmth + BPM-synced space FX + M/S pocket).
    #[serde(default)]
    pub mix_profile: StudioMixProfile,
}

fn default_autonomous_comp_amount() -> f32 {
    0.35
}

fn default_autonomous_deesser_amount() -> f32 {
    0.35
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousCoverOutcome {
    pub plan: VoiceHuntPlan,
    pub executed_tier: HuntTier,
    pub completed: bool,
    pub backend_used: String,
    pub vocal_stem_path: Option<String>,
    pub backing_stem_path: Option<String>,
    pub converted_vocal_path: Option<String>,
    #[serde(default)]
    pub harmony_stem_path: Option<String>,
    #[serde(default)]
    pub harmony_report: Option<StudioHarmonyReport>,
    #[serde(default)]
    pub expression_report: Option<VocalExpressionReport>,
    #[serde(default)]
    pub mix_profile: StudioMixProfile,
    #[serde(default)]
    pub vocal_rider_report: Option<VocalRiderReport>,
    #[serde(default)]
    pub vocal_warmth_report: Option<VocalWarmthReport>,
    #[serde(default)]
    pub vocal_deharsh_report: Option<VocalDeharshReport>,
    #[serde(default)]
    pub intonation_report: Option<VocalIntonationReport>,
    #[serde(default)]
    pub formant_report: Option<VocalFormantReport>,
    #[serde(default)]
    pub space_fx_report: Option<VocalSpaceFxReport>,
    #[serde(default)]
    pub backing_key: Option<BackingKeyAnalysis>,
    pub master_mix_path: Option<String>,
    #[serde(default)]
    pub master_qc: Option<MasteringQcReport>,
    pub qc_report: Option<VocalQualityReport>,
    pub sourcing_outcome: Option<PublicSourcingOutcome>,
    pub curation_outcome: Option<DatasetCurationOutcome>,
    pub train_job: Option<NeuralTrainJobStatus>,
    pub registered_asset: Option<CharacterAssetCard>,
    pub steps: Vec<AutonomousStepReport>,
    pub warnings: Vec<String>,
}

fn sanitize_slug(raw: &str) -> String {
    let s: String = raw
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let trimmed = s.trim_matches('_');
    if trimmed.is_empty() {
        "target_voice".to_string()
    } else {
        trimmed.to_string()
    }
}

fn decode_48k_stereo(path: &Path) -> Result<AudioBuffer, CoreError> {
    let buf = decode_audio_file(path)?;
    let normalized = if buf.sample_rate != INTERNAL_SAMPLE_RATE {
        resample_buffer(&buf, INTERNAL_SAMPLE_RATE)?
    } else {
        buf
    };
    if normalized.num_channels() == 2 {
        Ok(normalized)
    } else {
        Ok(normalized.to_stereo())
    }
}

fn pad_or_trim_stereo(mut buf: AudioBuffer, target_frames: usize) -> Result<AudioBuffer, CoreError> {
    if buf.num_channels() != 2 {
        buf = buf.to_stereo();
    }
    if buf.num_frames() == target_frames {
        return Ok(buf);
    }
    buf.resize_frames(target_frames);
    Ok(buf)
}

/// Execute the Mode 3 autonomous cover orchestrator end-to-end:
/// - **L1 Hit (Studio RVC v2)** -> BS-RoFormer separate -> RMVPE + RVC v2 48k convert -> master mix -> post-QC.
/// - **L2 Hit (Zero-Shot Reference Clip)** -> BS-RoFormer separate -> Seed-VC zero-shot audition -> master mix -> post-QC.
/// - **L3 Auto-Upgrade (`raw_source_paths` + `allow_auto_train`)** -> 67-D speaker-purity curation -> remote GPU `/v1/train`
///   with live polling -> automatic `CharacterAssetVault` registration (promoting to L1) -> studio RVC v2 cover -> post-QC.
/// - Never fabricates a DSP filter disguised as a studio neural cover; respects `StrictStudio` fail-closed policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousProgressEvent {
    /// Mode identifier: `"mode2_curate"` | `"mode2_train"` | `"mode3_autonomous"`.
    pub mode: String,
    /// Stage identifier (e.g. `"voice_hunt_waterfall"`, `"l3_public_sourcing"`, `"l3_neural_train"`).
    pub stage: String,
    /// `"running"` | `"completed"` | `"degraded"` | `"blocked"` | `"skipped"` | `"pending_external_action"`.
    pub status: String,
    /// Coarse progress fraction in `0.0..=1.0`.
    pub progress: f32,
    pub detail: String,
    pub elapsed_ms: u64,
}

fn stage_status_str(status: AutonomousStageStatus) -> &'static str {
    match status {
        AutonomousStageStatus::Completed => "completed",
        AutonomousStageStatus::Skipped => "skipped",
        AutonomousStageStatus::Degraded => "degraded",
        AutonomousStageStatus::Blocked => "blocked",
        AutonomousStageStatus::PendingExternalAction => "pending_external_action",
    }
}

pub fn execute_autonomous_cover(
    req: &AutonomousCoverRequest,
    data_dir: &Path,
) -> Result<AutonomousCoverOutcome, CoreError> {
    execute_autonomous_cover_with_progress(req, data_dir, |_| {})
}

/// Same end-to-end Mode 3 autonomous runner as [`execute_autonomous_cover`], streaming
/// real-time [`AutonomousProgressEvent`] updates to `on_progress` as each stage starts,
/// ticks (including live L3 GPU training epochs), and completes.
pub fn execute_autonomous_cover_with_progress<F>(
    req: &AutonomousCoverRequest,
    data_dir: &Path,
    mut on_progress: F,
) -> Result<AutonomousCoverOutcome, CoreError>
where
    F: FnMut(&AutonomousProgressEvent),
{
    let mut emit = |stage: &str, status: &str, progress: f32, detail: String, elapsed_ms: u64| {
        on_progress(&AutonomousProgressEvent {
            mode: "mode3_autonomous".to_string(),
            stage: stage.to_string(),
            status: status.to_string(),
            progress: progress.clamp(0.0, 1.0),
            detail,
            elapsed_ms,
        });
    };
    let song_path = Path::new(req.song_audio_path.trim());
    if !song_path.is_file() {
        return Err(CoreError::Other(format!(
            "source song audio file not found: '{}'",
            req.song_audio_path
        )));
    }
    let out_dir = Path::new(req.output_dir.trim());
    if req.output_dir.trim().is_empty() {
        return Err(CoreError::Other("output_dir must not be empty".to_string()));
    }
    fs::create_dir_all(out_dir)?;

    let mut steps: Vec<AutonomousStepReport> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // Stage 1: Parse intent & run 3-tier Voice Hunter Waterfall
    emit(
        "voice_hunt_waterfall",
        "running",
        0.05,
        format!("Parsing intent & scanning L1/L2/L3 waterfall for '{}'", req.prompt.trim()),
        0,
    );
    let t0 = Instant::now();
    let hunt_req = VoiceHuntRequest {
        prompt: req.prompt.clone(),
        character_override: req.character_override.clone(),
        song_override: req.song_override.clone(),
        reference_clip_path: req.reference_clip_path.clone(),
        allow_online_lookup: req.allow_online_lookup,
    };
    let plan = hunt_voice_waterfall(&hunt_req, data_dir)?;
    warnings.extend(plan.warnings.clone());
    let s1 = AutonomousStepReport {
        stage: "voice_hunt_waterfall".to_string(),
        status: AutonomousStageStatus::Completed,
        detail: format!(
            "character='{}', song='{}', selected_tier={:?}, local_candidates={}",
            plan.intent.character_query,
            plan.intent.song_query,
            plan.selected_tier,
            plan.local_candidates.len()
        ),
        elapsed_ms: t0.elapsed().as_millis() as u64,
    };
    emit("voice_hunt_waterfall", "completed", 0.12, s1.detail.clone(), s1.elapsed_ms);
    steps.push(s1);

    // Stage 2: Single-probe neural bridge health
    emit(
        "neural_node_probe",
        "running",
        0.14,
        "Probing configured Studio Neural Node /health".to_string(),
        0,
    );
    let t_probe = Instant::now();
    let node_cfg = NeuralNodeConfig::load(data_dir)?;
    let node_status = probe_neural_node(&node_cfg);
    let caps = node_status.health.as_ref().map(|h| h.capabilities.clone());
    let s2 = AutonomousStepReport {
        stage: "neural_node_probe".to_string(),
        status: if node_status.reachable {
            AutonomousStageStatus::Completed
        } else if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
            AutonomousStageStatus::Blocked
        } else {
            AutonomousStageStatus::Degraded
        },
        detail: if node_status.reachable {
            format!(
                "online at {} ({})",
                node_status.configured_url,
                node_status
                    .health
                    .as_ref()
                    .map(|h| format!("{} / {:.1} GB VRAM", h.device, h.vram_gb))
                    .unwrap_or_else(|| "ready".to_string())
            )
        } else {
            format!(
                "offline at {} ({})",
                node_status.configured_url,
                node_status
                    .error
                    .as_deref()
                    .unwrap_or("unreachable")
            )
        },
        elapsed_ms: t_probe.elapsed().as_millis() as u64,
    };
    emit("neural_node_probe", stage_status_str(s2.status), 0.18, s2.detail.clone(), s2.elapsed_ms);
    steps.push(s2);

    // Stage 3: Resolve executable voice target (L1 Studio RVC -> L3 Curate+Train+Vault -> L2 Seed-VC)
    let mut executed_tier = plan.selected_tier;
    let mut target_engine: Option<NeuralEngineKind> = None;
    let mut model_path: Option<String> = None;
    let mut index_path: Option<String> = None;
    let mut reference_clip: Option<String> = None;
    let mut sourcing_outcome: Option<PublicSourcingOutcome> = None;
    let mut curation_outcome: Option<DatasetCurationOutcome> = None;
    let mut train_job: Option<NeuralTrainJobStatus> = None;
    let mut registered_asset: Option<CharacterAssetCard> = None;

    if let Some(studio) = plan
        .local_candidates
        .iter()
        .find(|c| c.model_tier == ModelTier::StudioRvcV2)
    {
        executed_tier = HuntTier::L1LocalVaultHit;
        target_engine = Some(NeuralEngineKind::RvcV2);
        model_path = Some(studio.model_path.clone());
        index_path = studio.index_path.clone();
        let detail = format!("L1 Studio RVC v2 hit: {}", studio.model_path);
        emit("voice_resolution", "completed", 0.35, detail.clone(), 0);
        steps.push(AutonomousStepReport {
            stage: "voice_resolution".to_string(),
            status: AutonomousStageStatus::Completed,
            detail,
            elapsed_ms: 0,
        });
    } else if let Some(top_comm) = plan.community_candidates.first().filter(|_| req.allow_online_lookup) {
        emit(
            "l1_community_download",
            "running",
            0.22,
            format!("Downloading L1 community RVC v2 model '{}' with SHA-256 verification", top_comm.repo_id),
            0,
        );
        let t_dl = Instant::now();
        let voice_name = if plan.intent.character_query.trim().is_empty() {
            top_comm.repo_id.clone()
        } else {
            plan.intent.character_query.clone()
        };
        let dl_req = CommunityDownloadRequest {
            repo_id: top_comm.repo_id.clone(),
            character_name: voice_name.clone(),
            aliases: expand_character_aliases(&voice_name),
            base_url: None,
            max_file_size_mb: default_max_model_mb(),
            timeout_secs: default_download_timeout_secs(),
        };
        match download_community_rvc_model(&dl_req, data_dir) {
            Ok(dl) => {
                warnings.extend(dl.warnings.clone());
                executed_tier = HuntTier::L1CommunityModelHit;
                target_engine = Some(NeuralEngineKind::RvcV2);
                model_path = Some(dl.model_path.clone());
                index_path = dl.index_path.clone();
                let dl_detail = format!(
                    "downloaded {} ({} B, sha256:{}) and promoted '{}' to L1 Vault",
                    dl.repo_id,
                    dl.model_bytes,
                    &dl.model_sha256[..12.min(dl.model_sha256.len())],
                    dl.registered_asset.character_name
                );
                let dl_ms = t_dl.elapsed().as_millis() as u64;
                emit("l1_community_download", "completed", 0.35, dl_detail.clone(), dl_ms);
                steps.push(AutonomousStepReport {
                    stage: "l1_community_download".to_string(),
                    status: AutonomousStageStatus::Completed,
                    detail: dl_detail,
                    elapsed_ms: dl_ms,
                });
                registered_asset = Some(dl.registered_asset);
            }
            Err(e) => {
                let msg = format!("L1 community model download failed for '{}': {e}", top_comm.repo_id);
                let dl_ms = t_dl.elapsed().as_millis() as u64;
                emit("l1_community_download", "blocked", 0.35, msg.clone(), dl_ms);
                warnings.push(msg.clone());
                steps.push(AutonomousStepReport {
                    stage: "l1_community_download".to_string(),
                    status: AutonomousStageStatus::Blocked,
                    detail: msg,
                    elapsed_ms: dl_ms,
                });
            }
        }
    } else if (!req.raw_source_paths.is_empty() || req.allow_public_sourcing) && req.allow_auto_train {
        executed_tier = HuntTier::L3AutonomousSourcingAndTrain;
        let voice_name = if plan.intent.character_query.trim().is_empty() {
            "AutonomousVoice".to_string()
        } else {
            plan.intent.character_query.clone()
        };
        let safe_slug = sanitize_slug(&voice_name);
        let curated_dir = out_dir.join(format!("curated_{safe_slug}"));

        // L3.1: Optional controlled public audio sourcing via yt-dlp when no local raw_source_paths exist
        let mut raw_paths: Vec<PathBuf> = req.raw_source_paths.iter().map(PathBuf::from).collect();
        if raw_paths.is_empty() && req.allow_public_sourcing {
            emit(
                "l3_public_sourcing",
                "running",
                0.22,
                format!("Sourcing public vocals for '{}' via controlled yt-dlp", voice_name),
                0,
            );
            let t_src = Instant::now();
            let sourced_dir = out_dir.join(format!("sourced_{safe_slug}"));
            let src_cfg = req.sourcing_config.clone().unwrap_or_default();
            match download_public_sourcing_audio(&plan.sourcing_plan, &sourced_dir, &src_cfg) {
                Ok(outcome) => {
                    warnings.extend(outcome.warnings.clone());
                    let count = outcome.downloaded_files.len();
                    let dur_s = outcome.total_duration_sec;
                    let stopped = outcome.stopped_reason.clone();
                    raw_paths = outcome.downloaded_files.iter().map(PathBuf::from).collect();
                    let src_status = if count > 0 {
                        AutonomousStageStatus::Completed
                    } else {
                        AutonomousStageStatus::Blocked
                    };
                    let src_detail = format!(
                        "sourced {count} file(s) ({dur_s:.1} s, reason={stopped}) -> {}",
                        outcome.output_dir
                    );
                    let src_ms = t_src.elapsed().as_millis() as u64;
                    emit("l3_public_sourcing", stage_status_str(src_status), 0.35, src_detail.clone(), src_ms);
                    steps.push(AutonomousStepReport {
                        stage: "l3_public_sourcing".to_string(),
                        status: src_status,
                        detail: src_detail,
                        elapsed_ms: src_ms,
                    });
                    sourcing_outcome = Some(outcome);
                }
                Err(e) => {
                    let msg = format!("L3 public sourcing failed: {e}");
                    let src_ms = t_src.elapsed().as_millis() as u64;
                    emit("l3_public_sourcing", "blocked", 0.35, msg.clone(), src_ms);
                    if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                        return Err(CoreError::Other(msg));
                    }
                    warnings.push(msg.clone());
                    steps.push(AutonomousStepReport {
                        stage: "l3_public_sourcing".to_string(),
                        status: AutonomousStageStatus::Blocked,
                        detail: msg,
                        elapsed_ms: src_ms,
                    });
                }
            }
        }

        // L3.2: 67-D speaker-purity curation (proceed only when we have raw audio files)
        if !raw_paths.is_empty() {
        emit(
            "l3_dataset_curation",
            "running",
            0.38,
            format!("Curating & 67-D clustering {} raw audio file(s) for '{}'", raw_paths.len(), voice_name),
            0,
        );
        let t_curate = Instant::now();
        let curate_cfg = CurationConfig {
            separate_vocals: false,
            dereverb_lead: req.pre_dereverb,
            ..CurationConfig::default()
        };
        let curated = curate_dataset_files_with_node(
            &raw_paths,
            &curated_dir,
            &voice_name,
            &curate_cfg,
            false,
            Some(data_dir),
        )?;
        let accepted = curated.curation.accepted_slices;
        let slices_dir = curated.slices_dir.clone();
        let manifest_path = curated.manifest_path.clone();
        let cur_detail = format!(
            "purified {accepted}/{} slices ({:.1} s) -> {slices_dir}",
            curated.curation.candidate_slices, curated.curation.accepted_duration_sec
        );
        let cur_ms = t_curate.elapsed().as_millis() as u64;
        emit("l3_dataset_curation", "completed", 0.48, cur_detail.clone(), cur_ms);
        steps.push(AutonomousStepReport {
            stage: "l3_dataset_curation".to_string(),
            status: AutonomousStageStatus::Completed,
            detail: cur_detail,
            elapsed_ms: cur_ms,
        });
        curation_outcome = Some(curated);

        // L3.3: Remote GPU /v1/train -> Poll -> Auto-Register Vault
        let can_train = node_status.reachable
            && caps.as_ref().is_some_and(|c| c.rvc_v2_train);
        if !can_train {
            let msg = format!(
                "L3 training requires an online GPU neural node with rvc_v2_train capability (configured: {}). Curated slices are ready at '{slices_dir}'.",
                node_status.configured_url
            );
            if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
                return Err(CoreError::Other(msg));
            }
            warnings.push(msg.clone());
            steps.push(AutonomousStepReport {
                stage: "l3_neural_train".to_string(),
                status: AutonomousStageStatus::Blocked,
                detail: msg,
                elapsed_ms: 0,
            });
        } else {
            let t_train = Instant::now();
            let aliases = expand_character_aliases(&voice_name);
            let train_req = NeuralTrainRequest {
                voice_name: voice_name.clone(),
                aliases: aliases.clone(),
                dataset_dir: slices_dir,
                manifest_path: Some(manifest_path),
                sample_rate: INTERNAL_SAMPLE_RATE,
                f0_method: "rmvpe".to_string(),
                total_epochs: req.train_epochs.unwrap_or(200),
                batch_size: 8,
                save_every_epoch: 50,
                build_faiss_index: true,
            };
            let mut job = submit_neural_train(&node_cfg, &train_req)?;
            emit(
                "l3_neural_train",
                "running",
                0.50,
                format!("Submitted remote GPU RVC v2 48k job '{}' ({} epochs)", job.job_id, job.total_epochs),
                t_train.elapsed().as_millis() as u64,
            );
            let poll_interval = Duration::from_millis(req.train_poll_interval_ms.unwrap_or(1500).max(5));
            let max_wait = Duration::from_secs(req.train_max_wait_secs.unwrap_or(3600).max(1));
            let mut consecutive_poll_errors: u32 = 0;
            const MAX_TRANSIENT_POLL_ERRORS: u32 = 3;
            while !matches!(
                job.state,
                TrainJobState::Completed | TrainJobState::Failed | TrainJobState::Cancelled
            ) {
                if t_train.elapsed() >= max_wait {
                    return Err(CoreError::Other(format!(
                        "L3 training job '{}' exceeded max wait of {} s (last state: {:?})",
                        job.job_id,
                        max_wait.as_secs(),
                        job.state
                    )));
                }
                thread::sleep(poll_interval);
                match poll_neural_train(&node_cfg, &job.job_id) {
                    Ok(updated) => {
                        consecutive_poll_errors = 0;
                        job = updated;
                        let train_frac = 0.50 + 0.24 * job.progress.clamp(0.0, 1.0);
                        emit(
                            "l3_neural_train",
                            "running",
                            train_frac,
                            format!(
                                "job '{}' {:?} · Epoch {}/{} ({:.0}%){}",
                                job.job_id,
                                job.state,
                                job.current_epoch,
                                job.total_epochs,
                                job.progress * 100.0,
                                job.loss_g
                                    .map(|l| format!(" · loss_g={l:.2}"))
                                    .unwrap_or_default()
                            ),
                            t_train.elapsed().as_millis() as u64,
                        );
                    }
                    Err(e) => {
                        consecutive_poll_errors += 1;
                        warnings.push(format!(
                            "Transient poll error ({consecutive_poll_errors}/{MAX_TRANSIENT_POLL_ERRORS}) for job '{}': {e}",
                            job.job_id
                        ));
                        if consecutive_poll_errors >= MAX_TRANSIENT_POLL_ERRORS {
                            return Err(e);
                        }
                    }
                }
            }
            if job.state != TrainJobState::Completed {
                let err_msg = format!(
                    "L3 training job '{}' ended in {:?}: {}",
                    job.job_id, job.state, job.message
                );
                steps.push(AutonomousStepReport {
                    stage: "l3_neural_train".to_string(),
                    status: AutonomousStageStatus::Blocked,
                    detail: err_msg.clone(),
                    elapsed_ms: t_train.elapsed().as_millis() as u64,
                });
                return Err(CoreError::Other(err_msg));
            }
            let card = register_trained_voice_to_vault(data_dir, &job, aliases)?;
            let tr_detail = format!(
                "trained job '{}' ({}/{} epochs) and promoted '{}' to L1 CharacterAssetVault",
                job.job_id, job.current_epoch, job.total_epochs, card.character_name
            );
            let tr_ms = t_train.elapsed().as_millis() as u64;
            emit("l3_neural_train_and_vault", "completed", 0.75, tr_detail.clone(), tr_ms);
            steps.push(AutonomousStepReport {
                stage: "l3_neural_train_and_vault".to_string(),
                status: AutonomousStageStatus::Completed,
                detail: tr_detail,
                elapsed_ms: tr_ms,
            });
            model_path = Some(card.model_path.clone());
            index_path = card.index_path.clone();
            target_engine = Some(NeuralEngineKind::RvcV2);
            registered_asset = Some(card);
            train_job = Some(job);
        }
        }
    }

    // Fallback to L2 Seed-VC zero-shot if L1/L3 didn't yield an RVC v2 checkpoint and a reference clip exists
    if target_engine.is_none() {
        if let Some(ref clip) = req
            .reference_clip_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !Path::new(clip).is_file() {
                return Err(CoreError::Other(format!(
                    "L2 reference clip not found: '{clip}'"
                )));
            }
            executed_tier = HuntTier::L2ZeroShotAudition;
            target_engine = Some(NeuralEngineKind::SeedVc);
            reference_clip = Some((*clip).to_string());
            steps.push(AutonomousStepReport {
                stage: "voice_resolution".to_string(),
                status: AutonomousStageStatus::Completed,
                detail: format!("L2 Seed-VC zero-shot audition using reference clip '{clip}'"),
                elapsed_ms: 0,
            });
        }
    }

    // If still no studio-executable voice target, stop cleanly with actionable plan (never fake audio!)
    let Some(engine) = target_engine else {
        let reason = if plan
            .local_candidates
            .iter()
            .any(|c| c.model_tier == ModelTier::PreviewVvoice)
        {
            "Only a lightweight .vvoice preview capsule matched locally; studio autonomous cover refuses to masquerade .vvoice as RVC v2. Provide a 15-30s reference clip (L2 Seed-VC) or raw solo vocals with auto-train (L3)."
        } else {
            "No local Studio RVC v2 model, L2 reference clip, or L3 raw training audio was provided. Follow `plan.sourcing_plan` or attach raw vocals / a 15-30s reference clip."
        };
        if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
            return Err(CoreError::Other(reason.to_string()));
        }
        warnings.push(reason.to_string());
        emit("voice_resolution", "pending_external_action", 0.35, reason.to_string(), 0);
        steps.push(AutonomousStepReport {
            stage: "voice_resolution".to_string(),
            status: AutonomousStageStatus::PendingExternalAction,
            detail: reason.to_string(),
            elapsed_ms: 0,
        });
        return Ok(AutonomousCoverOutcome {
            plan,
            executed_tier,
            completed: false,
            backend_used: "pending_voice_asset".to_string(),
            vocal_stem_path: None,
            backing_stem_path: None,
            converted_vocal_path: None,
            harmony_stem_path: None,
            harmony_report: None,
            expression_report: None,
            mix_profile: req.mix_profile,
            vocal_rider_report: None,
            vocal_warmth_report: None,
            vocal_deharsh_report: None,
            intonation_report: None,
            formant_report: None,
            space_fx_report: None,
            backing_key: None,
            master_mix_path: None,
            master_qc: None,
            qc_report: None,
            sourcing_outcome,
            curation_outcome,
            train_job,
            registered_asset,
            steps,
            warnings,
        });
    };

    // Stage 4: Stem Separation (BS-RoFormer via /v1/separate or transparent DSP fallback under AllowPreviewWithWarning)
    emit(
        "stem_separation",
        "running",
        0.78,
        "Separating vocals & backing track (BS-RoFormer)".to_string(),
        0,
    );
    let t_sep = Instant::now();
    let sep_dir = out_dir.join("stems");
    fs::create_dir_all(&sep_dir)?;
    let (vocal_stem_path, backing_stem_path, sep_backend) =
        if node_status.reachable && caps.as_ref().is_some_and(|c| c.bs_roformer) {
            let sep_resp = request_neural_separate(
                &node_cfg,
                &NeuralSeparateRequest {
                    input_wav_path: song_path.to_string_lossy().into_owned(),
                    output_dir: sep_dir.to_string_lossy().into_owned(),
                    model: "bs-roformer".to_string(),
                },
            )?;
            warnings.extend(sep_resp.warnings);
            let sep_detail = format!("BS-RoFormer ({}) -> {}", sep_resp.model_used, sep_resp.vocal_path);
            let sep_ms = t_sep.elapsed().as_millis() as u64;
            emit("stem_separation", "completed", 0.85, sep_detail.clone(), sep_ms);
            steps.push(AutonomousStepReport {
                stage: "stem_separation".to_string(),
                status: AutonomousStageStatus::Completed,
                detail: sep_detail,
                elapsed_ms: sep_ms,
            });
            (sep_resp.vocal_path, sep_resp.backing_path, sep_resp.model_used)
        } else if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
            return Err(CoreError::Other(format!(
                "StrictStudio blocked stem separation: BS-RoFormer neural node at {} is offline or unsupported.",
                node_status.configured_url
            )));
        } else {
            let warn = format!(
                "[DEGRADED PREVIEW SEPARATION] Neural BS-RoFormer node at {} unavailable; fell back to local Mid/Side DSP stem isolation (NOT studio separation quality).",
                node_status.configured_url
            );
            warnings.push(warn.clone());
            let src_buf = decode_48k_stereo(song_path)?;
            let sep = separate_stems_dsp(&src_buf)?;
            let v_path = sep_dir.join("vocal_preview_dsp.wav");
            let b_path = sep_dir.join("backing_preview_dsp.wav");
            export_wav(&sep.vocal, &v_path, WavBitDepth::Int24, INTERNAL_SAMPLE_RATE)?;
            export_wav(&sep.backing, &b_path, WavBitDepth::Int24, INTERNAL_SAMPLE_RATE)?;
            let sep_ms = t_sep.elapsed().as_millis() as u64;
            emit("stem_separation", "degraded", 0.85, warn.clone(), sep_ms);
            steps.push(AutonomousStepReport {
                stage: "stem_separation".to_string(),
                status: AutonomousStageStatus::Degraded,
                detail: warn,
                elapsed_ms: sep_ms,
            });
            (
                v_path.to_string_lossy().into_owned(),
                b_path.to_string_lossy().into_owned(),
                "dsp-mid-side-preview".to_string(),
            )
        };

    // Stage 5: Studio Neural Vocal Conversion (RMVPE + RVC v2 48k or Seed-VC)
    emit(
        "neural_voice_convert",
        "running",
        0.87,
        format!("Running studio neural vocal conversion ({engine:?} + RMVPE)"),
        0,
    );
    let t_vc = Instant::now();
    let engine_supported = node_status.reachable
        && caps.as_ref().is_some_and(|c| match engine {
            NeuralEngineKind::RvcV2 => c.rvc_v2_48k,
            NeuralEngineKind::SeedVc => c.seed_vc,
        });
    if !engine_supported {
        let msg = format!(
            "Studio neural conversion ({engine:?}) requires an online neural node at {} supporting that engine; Veora refuses to masquerade DSP filters as neural vocal conversion.",
            node_status.configured_url
        );
        if node_cfg.fallback_policy == FallbackPolicy::StrictStudio {
            return Err(CoreError::Other(msg));
        }
        warnings.push(msg.clone());
        let vc_ms = t_vc.elapsed().as_millis() as u64;
        emit("neural_voice_convert", "blocked", 0.93, msg.clone(), vc_ms);
        steps.push(AutonomousStepReport {
            stage: "neural_voice_convert".to_string(),
            status: AutonomousStageStatus::Blocked,
            detail: msg,
            elapsed_ms: vc_ms,
        });
        return Ok(AutonomousCoverOutcome {
            plan,
            executed_tier,
            completed: false,
            backend_used: format!("{sep_backend} + blocked_vc"),
            vocal_stem_path: Some(vocal_stem_path),
            backing_stem_path: Some(backing_stem_path),
            converted_vocal_path: None,
            harmony_stem_path: None,
            harmony_report: None,
            expression_report: None,
            mix_profile: req.mix_profile,
            vocal_rider_report: None,
            vocal_warmth_report: None,
            vocal_deharsh_report: None,
            intonation_report: None,
            formant_report: None,
            space_fx_report: None,
            backing_key: None,
            master_mix_path: None,
            master_qc: None,
            qc_report: None,
            sourcing_outcome,
            curation_outcome,
            train_job,
            registered_asset,
            steps,
            warnings,
        });
    }

    // Auto-recommend transpose from Vault vocal range when user did not specify an explicit shift.
    let mut auto_transpose_note: Option<String> = None;
    let effective_transpose = if let Some(explicit) = plan.intent.transpose_hint {
        explicit
    } else if let Some(ref mp) = model_path {
        let vault_opt = CharacterAssetVault::load(data_dir).ok();
        let matched_range = vault_opt
            .as_ref()
            .and_then(|v| v.assets.iter().find(|a| a.model_path == *mp))
            .and_then(|a| a.vocal_range.as_ref());
        if let Some(char_range) = matched_range {
            if let Ok(Some(song_range)) = analyze_vocal_range_file(Path::new(&vocal_stem_path)) {
                let rec = recommend_transpose_semitones(
                    song_range.median_midi,
                    char_range.median_midi,
                );
                if rec != 0 {
                    auto_transpose_note = Some(format!(
                        "auto_transpose={:+}st (song {} -> voice {})",
                        rec, song_range.range_label, char_range.range_label
                    ));
                }
                rec
            } else {
                0
            }
        } else {
            0
        }
    } else {
        0
    };

    let converted_out = out_dir.join("converted_vocal.wav");
    let conv_resp = request_neural_convert(
        &node_cfg,
        &NeuralConvertRequest {
            vocal_wav_path: vocal_stem_path.clone(),
            output_wav_path: converted_out.to_string_lossy().into_owned(),
            engine,
            model_path,
            index_path,
            reference_clip_path: reference_clip,
            f0_method: "rmvpe".to_string(),
            transpose: effective_transpose,
            index_rate: 0.72,
            protect: 0.35,
            formant_shift: 0.0,
        },
    )?;
    warnings.extend(conv_resp.warnings);
    let converted_vocal_path = conv_resp.output_wav_path.clone();
    let backend_used = format!(
        "{sep_backend} + {} ({})",
        conv_resp.engine_used, conv_resp.f0_method_used
    );
    let vc_detail = match auto_transpose_note {
        Some(note) => format!(
            "{} (f0={}, {}) -> {}",
            conv_resp.engine_used, conv_resp.f0_method_used, note, converted_vocal_path
        ),
        None => format!(
            "{} (f0={}) -> {}",
            conv_resp.engine_used, conv_resp.f0_method_used, converted_vocal_path
        ),
    };
    let vc_ms = t_vc.elapsed().as_millis() as u64;
    emit("neural_voice_convert", "completed", 0.93, vc_detail.clone(), vc_ms);
    steps.push(AutonomousStepReport {
        stage: "neural_voice_convert".to_string(),
        status: AutonomousStageStatus::Completed,
        detail: vc_detail,
        elapsed_ms: vc_ms,
    });

    // Stage 6: Master Mixdown (24-bit 48 kHz WAV)
    let t_mix = Instant::now();
    let original_buf = decode_48k_stereo(song_path)?;
    let dry_vocal_buf = decode_48k_stereo(Path::new(&vocal_stem_path))?;
    let backing_buf = decode_48k_stereo(Path::new(&backing_stem_path))?;
    let converted_buf = decode_48k_stereo(Path::new(&converted_vocal_path))?;
    let frames = backing_buf.num_frames().max(converted_buf.num_frames());
    let qc_report = if req.run_post_qc {
        emit(
            "post_qc_inspection",
            "running",
            0.94,
            "Running automatic post-conversion vocal crack QC inspection".to_string(),
            0,
        );
        let t_qc = Instant::now();
        let report = inspect_vocal_quality(&converted_buf);
        let qc_detail = format!(
            "health={:.1}/100, defects={} (ready for Mode 1 surgical neural patch)",
            report.health_score,
            report.defects.len()
        );
        let qc_ms = t_qc.elapsed().as_millis() as u64;
        emit("post_qc_inspection", "completed", 0.96, qc_detail.clone(), qc_ms);
        steps.push(AutonomousStepReport {
            stage: "post_qc_inspection".to_string(),
            status: AutonomousStageStatus::Completed,
            detail: qc_detail,
            elapsed_ms: qc_ms,
        });
        Some(report)
    } else {
        emit("post_qc_inspection", "skipped", 0.96, "skipped by request".to_string(), 0);
        steps.push(AutonomousStepReport {
            stage: "post_qc_inspection".to_string(),
            status: AutonomousStageStatus::Skipped,
            detail: "skipped by request".to_string(),
            elapsed_ms: 0,
        });
        None
    };
    let orig_aligned = pad_or_trim_stereo(original_buf, frames)?;
    let dry_aligned = pad_or_trim_stereo(dry_vocal_buf, frames)?;
    let back_aligned = pad_or_trim_stereo(backing_buf, frames)?;
    let mut conv_aligned = pad_or_trim_stereo(converted_buf, frames)?;
    let harmony_gain_db = if req.harmony_gain_db.is_finite() {
        req.harmony_gain_db.clamp(-30.0, 6.0)
    } else {
        default_autonomous_harmony_gain_db()
    };
    let prof_spec = req.mix_profile.spec();
    let eff_vocal_tuner = prof_spec.map_or(req.vocal_tuner, |s| s.vocal_tuner);
    let vocal_tuner_strength = if eff_vocal_tuner.is_finite() {
        eff_vocal_tuner.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let backing_key_analysis = detect_backing_key_and_tuning(&back_aligned);
    let backing_key = if backing_key_analysis.analyzed_frames > 0 {
        Some(backing_key_analysis)
    } else {
        None
    };
    let backing_scale_override = backing_key
        .as_ref()
        .filter(|bk| bk.scale.confidence >= 0.22)
        .map(|bk| &bk.scale);
    let backing_tuning_cents = backing_key
        .as_ref()
        .filter(|bk| bk.tuning_confidence >= 0.25)
        .map_or(0.0, |bk| bk.tuning_offset_cents);

    let intonation_report = if vocal_tuner_strength >= 1e-3 {
        Some(apply_vocal_intonation_tuner_with_guide_in_place(
            &mut conv_aligned,
            vocal_tuner_strength,
            None,
            backing_scale_override,
            backing_tuning_cents,
        ))
    } else {
        None
    };
    let explicit_formant = if req.vocal_formant_shift.is_finite() {
        req.vocal_formant_shift.clamp(-4.0, 4.0)
    } else {
        0.0
    };
    let (eff_formant_st, formant_auto_recommended) = if explicit_formant.abs() >= 0.05 {
        (explicit_formant, false)
    } else if req.auto_formant_guard {
        let rec = recommend_formant_shift_semitones(effective_transpose as f32);
        (rec, rec.abs() >= 0.05)
    } else {
        (0.0, false)
    };
    let formant_report = if eff_formant_st.abs() >= 0.05 {
        Some(apply_vocal_formant_shift_in_place(
            &mut conv_aligned,
            eff_formant_st,
            formant_auto_recommended,
            effective_transpose as f32,
        ))
    } else {
        None
    };
    let mut mix_params = MixRackParams {
        harmony_gain_db,
        ..Default::default()
    };
    if let Some(spec) = prof_spec {
        mix_params.reverb.enabled = spec.reverb_wet > 1e-4;
        mix_params.reverb.mix = spec.reverb_wet;
        mix_params.pocket_ducker.enabled = spec.pocket_depth_db > 0.05;
        mix_params.pocket_ducker.depth_db = spec.pocket_depth_db;
        mix_params.pocket_ducker.mid_only = spec.mid_side_pocket;
    }
    let expr_params = VocalExpressionParams {
        breath_control: prof_spec.map_or(req.breath_control, |s| s.breath_control),
        comp_amount: prof_spec.map_or(req.comp_amount, |s| s.comp_amount),
        presence_db: prof_spec.map_or(0.0, |s| s.presence_db),
        plosive_guard: prof_spec.map_or(req.plosive_guard, |s| s.plosive_guard),
        deesser_amount: prof_spec.map_or(req.deesser_amount, |s| s.deesser_amount),
    }
    .sanitized();
    let comp_info = configure_mix_rack_expression(&mut mix_params, expr_params);
    let expression_report =
        apply_vocal_expression_in_place(&mut conv_aligned, expr_params, Some(comp_info));

    let vocal_rider_report = prof_spec.and_then(|spec| {
        if spec.vocal_rider >= 1e-3 {
            Some(apply_auto_vocal_rider_in_place(
                &mut conv_aligned,
                &back_aligned,
                spec.vocal_rider,
            ))
        } else {
            None
        }
    });
    let eff_vocal_deharsh = prof_spec.map_or(req.vocal_deharsh, |s| s.vocal_deharsh);
    let vocal_deharsh_amount = if eff_vocal_deharsh.is_finite() {
        eff_vocal_deharsh.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vocal_deharsh_report = if vocal_deharsh_amount >= 1e-3 {
        Some(apply_vocal_deharsh_in_place(
            &mut conv_aligned,
            vocal_deharsh_amount,
        ))
    } else {
        None
    };
    let vocal_warmth_report = prof_spec.and_then(|spec| {
        if spec.vocal_warmth >= 1e-3 {
            Some(apply_vocal_warmth_exciter_in_place(
                &mut conv_aligned,
                spec.vocal_warmth,
            ))
        } else {
            None
        }
    });

    let (harmony_buf, harmony_stem_path, harmony_report) = if req.harmony_mode.is_enabled() {
        let (hbuf, hrep) = generate_studio_harmony_stem_with_scale(
            &conv_aligned,
            req.harmony_mode,
            harmony_gain_db,
            0.65,
            backing_scale_override,
        )?;
        let hpath = out_dir.join("harmony_stem.wav");
        export_wav(&hbuf, &hpath, WavBitDepth::Int24, INTERNAL_SAMPLE_RATE)?;
        (
            hbuf,
            Some(hpath.to_string_lossy().into_owned()),
            Some(hrep),
        )
    } else {
        (
            AudioBuffer {
                sample_rate: INTERNAL_SAMPLE_RATE,
                channels: vec![Vec::new(), Vec::new()],
            },
            None,
            None,
        )
    };

    let space_fx_report = prof_spec.and_then(|spec| {
        let mut sp = VocalSpaceFxParams {
            stereo_doubler: spec.stereo_doubler,
            delay_throw: spec.delay_throw,
            delay_time_ms: 260.0,
            delay_feedback: spec.delay_feedback,
            delay_sync_mode: spec.delay_sync_mode,
        }
        .sanitized();
        if !sp.is_active() {
            return None;
        }
        let detected_bpm = if sp.delay_throw >= 1e-3 && sp.delay_sync_mode != DelaySyncMode::FreeMs {
            let est = estimate_tempo_bpm(&back_aligned);
            if est.bpm > 0.0 && est.confidence >= 0.12 {
                sp.delay_time_ms = sp.delay_sync_mode.resolve_delay_ms(Some(est.bpm), sp.delay_time_ms);
                Some(est.bpm)
            } else {
                None
            }
        } else {
            None
        };
        let mut rep = apply_vocal_space_fx_in_place(&mut conv_aligned, sp);
        rep.detected_bpm = detected_bpm;
        Some(rep)
    });

    emit(
        "master_mixdown",
        "running",
        0.97,
        "Rendering 24-bit/48kHz studio master mixdown".to_string(),
        0,
    );
    let (mut master_buf, _trim_db) = render_master_offline(
        &orig_aligned,
        &conv_aligned,
        &dry_aligned,
        &back_aligned,
        &harmony_buf,
        &mix_params,
    )?;
    drop(harmony_buf);
    drop(orig_aligned);
    drop(conv_aligned);
    drop(dry_aligned);
    drop(back_aligned);
    let master_qc = normalize_master_lufs_true_peak(
        &mut master_buf,
        mix_params.master_target_lufs,
        mix_params.true_peak_ceiling_dbtp,
    )?;
    let master_path = out_dir.join("master_cover.wav");
    export_wav(&master_buf, &master_path, WavBitDepth::Int24, INTERNAL_SAMPLE_RATE)?;
    let harmony_note = harmony_report
        .as_ref()
        .map(|h| format!(", harmony={} ({}, {:+.1} dB)", h.mode.label(), h.detected_scale, h.harmony_gain_db))
        .unwrap_or_default();
    let formant_note = formant_report
        .as_ref()
        .map(|f| {
            format!(
                ", formant={:+.1} st{}",
                f.formant_shift_semitones,
                if f.auto_recommended { " [auto]" } else { "" }
            )
        })
        .unwrap_or_default();
    let mix_detail = format!(
        "exported 24-bit/48kHz master ({:.1} LUFS / {:.2} dBTP, BS.1770-4 {}{}{}) -> {}",
        master_qc.after_lufs,
        master_qc.after_true_peak_dbtp,
        if master_qc.compliant { "OK" } else { "WARN" },
        harmony_note,
        formant_note,
        master_path.display()
    );
    let mix_ms = t_mix.elapsed().as_millis() as u64;
    emit("master_mixdown", "completed", 1.0, mix_detail.clone(), mix_ms);
    steps.push(AutonomousStepReport {
        stage: "master_mixdown".to_string(),
        status: AutonomousStageStatus::Completed,
        detail: mix_detail,
        elapsed_ms: mix_ms,
    });

    Ok(AutonomousCoverOutcome {
        plan,
        executed_tier,
        completed: true,
        backend_used,
        vocal_stem_path: Some(vocal_stem_path),
        backing_stem_path: Some(backing_stem_path),
        converted_vocal_path: Some(converted_vocal_path),
        harmony_stem_path,
        harmony_report,
        expression_report: Some(expression_report),
        mix_profile: req.mix_profile,
        vocal_rider_report,
        vocal_warmth_report,
        vocal_deharsh_report,
        intonation_report,
        formant_report,
        space_fx_report,
        backing_key,
        master_mix_path: Some(master_path.to_string_lossy().into_owned()),
        master_qc: Some(master_qc),
        qc_report,
        sourcing_outcome,
        curation_outcome,
        train_job,
        registered_asset,
        steps,
        warnings,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchCoverQueueItem {
    pub prompt: String,
    pub song_audio_path: String,
    #[serde(default)]
    pub character_override: Option<String>,
    #[serde(default)]
    pub song_override: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchCoverQueueRequest {
    pub items: Vec<BatchCoverQueueItem>,
    pub output_root_dir: String,
    #[serde(default)]
    pub allow_online_lookup: bool,
    #[serde(default)]
    pub allow_public_sourcing: bool,
    #[serde(default)]
    pub allow_auto_train: bool,
    #[serde(default)]
    pub pre_dereverb: bool,
    #[serde(default)]
    pub export_preset: Option<LoudnessPreset>,
    #[serde(default)]
    pub export_format: Option<ExportBitDepth>,
    /// When true, items whose output directory already contains a verified completion
    /// checkpoint and non-empty master file are skipped so interrupted/failed queues can resume.
    #[serde(default)]
    pub skip_completed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchCoverQueueItemResult {
    pub index: usize,
    pub prompt: String,
    pub song_audio_path: String,
    pub succeeded: bool,
    #[serde(default)]
    pub skipped: bool,
    pub error: Option<String>,
    pub outcome: Option<AutonomousCoverOutcome>,
    pub exported_master_path: Option<String>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchCoverQueueOutcome {
    pub total_items: usize,
    pub succeeded_items: usize,
    #[serde(default)]
    pub skipped_items: usize,
    pub failed_items: usize,
    pub cancelled: bool,
    pub total_elapsed_ms: u64,
    pub items: Vec<BatchCoverQueueItemResult>,
}

const BATCH_ITEM_CHECKPOINT_FILE: &str = ".veora_item_done.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BatchItemCheckpoint {
    song_audio_path: String,
    output_path: String,
    #[serde(default)]
    export_preset: Option<LoudnessPreset>,
    #[serde(default)]
    export_format: Option<ExportBitDepth>,
}

fn try_load_completed_batch_item(
    item_dir: &Path,
    song_audio_path: &str,
    export_preset: Option<LoudnessPreset>,
    export_format: Option<ExportBitDepth>,
) -> Option<String> {
    let ckpt_path = item_dir.join(BATCH_ITEM_CHECKPOINT_FILE);
    let raw = fs::read_to_string(&ckpt_path).ok()?;
    let ckpt: BatchItemCheckpoint = serde_json::from_str(&raw).ok()?;
    if ckpt.song_audio_path != song_audio_path
        || ckpt.output_path.trim().is_empty()
        || ckpt.export_preset != export_preset
        || ckpt.export_format != export_format
    {
        return None;
    }
    let canon_dir = fs::canonicalize(item_dir).ok()?;
    let canon_out = fs::canonicalize(&ckpt.output_path).ok()?;
    if !canon_out.starts_with(&canon_dir) {
        return None;
    }
    let meta = fs::metadata(&canon_out).ok()?;
    if meta.is_file() && meta.len() > 0 {
        Some(ckpt.output_path)
    } else {
        None
    }
}

fn write_batch_item_checkpoint(
    item_dir: &Path,
    song_audio_path: &str,
    output_path: &str,
    export_preset: Option<LoudnessPreset>,
    export_format: Option<ExportBitDepth>,
) {
    let ckpt = BatchItemCheckpoint {
        song_audio_path: song_audio_path.to_string(),
        output_path: output_path.to_string(),
        export_preset,
        export_format,
    };
    if let Ok(json) = serde_json::to_string(&ckpt) {
        let tmp_path = item_dir.join(format!("{BATCH_ITEM_CHECKPOINT_FILE}.{}.tmp", Uuid::new_v4()));
        if fs::write(&tmp_path, json).is_ok()
            && fs::rename(&tmp_path, item_dir.join(BATCH_ITEM_CHECKPOINT_FILE)).is_err()
        {
            let _ = fs::remove_file(&tmp_path);
        }
    }
}

/// Upper bound on items accepted in a single Mode 3 batch cover queue to prevent unbounded runs.
pub const MAX_BATCH_COVER_QUEUE_ITEMS: usize = 64;

/// Execute a Mode 3 multi-song batch cover queue sequentially with isolated per-item output
/// directories, optional streaming loudness master export (WAV24/FLAC24), per-item error isolation,
/// and cooperative cancellation between items.
pub fn execute_batch_cover_queue_with_progress<F>(
    req: &BatchCoverQueueRequest,
    data_dir: &Path,
    cancel_flag: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<BatchCoverQueueOutcome, CoreError>
where
    F: FnMut(&AutonomousProgressEvent),
{
    if req.items.is_empty() {
        return Err(CoreError::Other(
            "batch cover queue must contain at least one item".to_string(),
        ));
    }
    if req.items.len() > MAX_BATCH_COVER_QUEUE_ITEMS {
        return Err(CoreError::Other(format!(
            "batch cover queue exceeds maximum of {} items (got {})",
            MAX_BATCH_COVER_QUEUE_ITEMS,
            req.items.len()
        )));
    }
    let root = Path::new(req.output_root_dir.trim());
    if req.output_root_dir.trim().is_empty() {
        return Err(CoreError::Other(
            "output_root_dir must not be empty".to_string(),
        ));
    }
    fs::create_dir_all(root)?;

    let t_total = Instant::now();
    let total_items = req.items.len();
    let mut results = Vec::with_capacity(total_items);
    let mut succeeded_items = 0usize;
    let mut skipped_items = 0usize;
    let mut failed_items = 0usize;
    let mut cancelled = false;

    for (idx, item) in req.items.iter().enumerate() {
        if cancel_flag.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            cancelled = true;
            on_progress(&AutonomousProgressEvent {
                mode: "mode3_batch_queue".to_string(),
                stage: "batch_cancelled".to_string(),
                status: "cancelled".to_string(),
                progress: idx as f32 / total_items as f32,
                detail: format!(
                    "批量队列已在第 {}/{} 首前安全中止",
                    idx + 1,
                    total_items
                ),
                elapsed_ms: t_total.elapsed().as_millis() as u64,
            });
            break;
        }

        let t_item = Instant::now();
        let slug = sanitize_slug(
            Path::new(&item.song_audio_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&item.prompt),
        );
        let item_dir = root.join(format!("{:02}_{}", idx + 1, slug));

        if req.skip_completed {
            if let Some(existing_output) = try_load_completed_batch_item(
                &item_dir,
                &item.song_audio_path,
                req.export_preset,
                req.export_format,
            ) {
                succeeded_items += 1;
                skipped_items += 1;
                on_progress(&AutonomousProgressEvent {
                    mode: "mode3_batch_queue".to_string(),
                    stage: format!("queue_item_{}_skipped", idx + 1),
                    status: "skipped".to_string(),
                    progress: (idx + 1) as f32 / total_items as f32,
                    detail: format!(
                        "[{}/{}] 已完成断点跳过：{}",
                        idx + 1,
                        total_items,
                        item.prompt
                    ),
                    elapsed_ms: t_total.elapsed().as_millis() as u64,
                });
                results.push(BatchCoverQueueItemResult {
                    index: idx,
                    prompt: item.prompt.clone(),
                    song_audio_path: item.song_audio_path.clone(),
                    succeeded: true,
                    skipped: true,
                    error: None,
                    outcome: None,
                    exported_master_path: Some(existing_output),
                    elapsed_ms: 0,
                });
                continue;
            }
        }

        on_progress(&AutonomousProgressEvent {
            mode: "mode3_batch_queue".to_string(),
            stage: format!("queue_item_{}", idx + 1),
            status: "running".to_string(),
            progress: idx as f32 / total_items as f32,
            detail: format!("[{}/{}] {}", idx + 1, total_items, item.prompt),
            elapsed_ms: t_total.elapsed().as_millis() as u64,
        });

        let cover_req = AutonomousCoverRequest {
            prompt: item.prompt.clone(),
            song_audio_path: item.song_audio_path.clone(),
            output_dir: item_dir.to_string_lossy().into_owned(),
            character_override: item.character_override.clone(),
            song_override: item.song_override.clone(),
            reference_clip_path: None,
            raw_source_paths: Vec::new(),
            allow_online_lookup: req.allow_online_lookup,
            allow_public_sourcing: req.allow_public_sourcing,
            sourcing_config: None,
            allow_auto_train: req.allow_auto_train,
            train_epochs: None,
            train_poll_interval_ms: None,
            train_max_wait_secs: None,
            run_post_qc: true,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            pre_dereverb: req.pre_dereverb,
        };

        match execute_autonomous_cover_with_progress(&cover_req, data_dir, |ev| {
            let scaled = (idx as f32 + ev.progress) / total_items as f32;
            on_progress(&AutonomousProgressEvent {
                mode: "mode3_batch_queue".to_string(),
                stage: format!("[{}/{}] {}", idx + 1, total_items, ev.stage),
                status: ev.status.clone(),
                progress: scaled.clamp(0.0, 1.0),
                detail: ev.detail.clone(),
                elapsed_ms: ev.elapsed_ms,
            });
        }) {
            Ok(outcome) => {
                let mut exported_master_path: Option<String> = None;
                let mut export_err: Option<String> = None;
                if outcome.completed {
                    if let (Some(master_in), Some(preset)) =
                        (outcome.master_mix_path.as_deref(), req.export_preset)
                    {
                        let fmt = req.export_format.unwrap_or(ExportBitDepth::Flac24);
                        let ext = match fmt {
                            ExportBitDepth::Flac24 => "flac",
                            _ => "wav",
                        };
                        let export_path = item_dir.join(format!("master_export.{ext}"));
                        match export_master_audio_file(&MasterExportRequest {
                            input_path: master_in.to_string(),
                            output_path: export_path.to_string_lossy().into_owned(),
                            format: fmt,
                            preset,
                            target_lufs_override: None,
                            true_peak_ceiling_override: None,
                            target_sample_rate: None,
                            reference_match_path: None,
                            reference_match_strength: 0.65,
                        }) {
                            Ok(exp) => exported_master_path = Some(exp.output_path),
                            Err(e) => export_err = Some(format!("master export failed: {e}")),
                        }
                    }
                }
                let ok = outcome.completed && export_err.is_none();
                if ok {
                    succeeded_items += 1;
                    if let Some(final_out) = exported_master_path
                        .as_deref()
                        .or(outcome.master_mix_path.as_deref())
                    {
                        write_batch_item_checkpoint(
                            &item_dir,
                            &item.song_audio_path,
                            final_out,
                            req.export_preset,
                            req.export_format,
                        );
                    }
                } else {
                    failed_items += 1;
                    let _ = fs::remove_file(item_dir.join(BATCH_ITEM_CHECKPOINT_FILE));
                }
                results.push(BatchCoverQueueItemResult {
                    index: idx,
                    prompt: item.prompt.clone(),
                    song_audio_path: item.song_audio_path.clone(),
                    succeeded: ok,
                    skipped: false,
                    error: export_err.or_else(|| {
                        if !outcome.completed {
                            Some(
                                outcome
                                    .warnings
                                    .last()
                                    .cloned()
                                    .unwrap_or_else(|| "cover did not complete".to_string()),
                            )
                        } else {
                            None
                        }
                    }),
                    outcome: Some(outcome),
                    exported_master_path,
                    elapsed_ms: t_item.elapsed().as_millis() as u64,
                });
            }
            Err(e) => {
                failed_items += 1;
                let _ = fs::remove_file(item_dir.join(BATCH_ITEM_CHECKPOINT_FILE));
                results.push(BatchCoverQueueItemResult {
                    index: idx,
                    prompt: item.prompt.clone(),
                    song_audio_path: item.song_audio_path.clone(),
                    succeeded: false,
                    skipped: false,
                    error: Some(e.to_string()),
                    outcome: None,
                    exported_master_path: None,
                    elapsed_ms: t_item.elapsed().as_millis() as u64,
                });
            }
        }
    }

    let total_elapsed_ms = t_total.elapsed().as_millis() as u64;
    on_progress(&AutonomousProgressEvent {
        mode: "mode3_batch_queue".to_string(),
        stage: "batch_done".to_string(),
        status: if cancelled { "cancelled" } else { "completed" }.to_string(),
        progress: 1.0,
        detail: format!(
            "批量队列结束：成功 {}/{}（跳过 {}），失败 {}",
            succeeded_items, total_items, skipped_items, failed_items
        ),
        elapsed_ms: total_elapsed_ms,
    });

    Ok(BatchCoverQueueOutcome {
        total_items,
        succeeded_items,
        skipped_items,
        failed_items,
        cancelled,
        total_elapsed_ms,
        items: results,
    })
}

/// Role assigned to a phrase segment in a two-character duet arrangement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuetVoiceRole {
    LeadA,
    LeadB,
    BothDuet,
}

/// Strategy for routing vocal phrases between two character voices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuetRoutingMode {
    /// Quiet/verse phrases alternate Lead A / Lead B; high-energy chorus phrases sing `BothDuet`.
    #[default]
    AlternatingPhrases,
    /// Strict A → B → A → B phrase alternation across the entire song.
    StrictAlternate,
    /// Lead A sings verses alone; Lead B joins for high-energy chorus sections (`BothDuet`).
    ChorusBoth,
}

impl DuetRoutingMode {
    pub fn from_name(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "strict_alternate" | "alternate" => Self::StrictAlternate,
            "chorus" | "chorus_both" | "harmony_chorus" => Self::ChorusBoth,
            _ => Self::AlternatingPhrases,
        }
    }
}

/// Single routed phrase inside a duet arrangement timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuetSegment {
    pub index: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub role: DuetVoiceRole,
    pub rms_db: f32,
    pub energy_rank: f32,
    pub is_chorus: bool,
    #[serde(default)]
    pub lyric_text: Option<String>,
}

/// Full phrase-level routing plan computed from a guide vocal stem.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuetPhrasePlan {
    pub total_duration_sec: f64,
    pub mode: DuetRoutingMode,
    pub chorus_threshold_rank: f32,
    pub lead_a_sec: f64,
    pub lead_b_sec: f64,
    pub both_duet_sec: f64,
    pub segments: Vec<DuetSegment>,
}

/// Request for composing two converted character vocal stems into a single duet track
/// (and optionally remixing against a backing track with BS.1770-4 mastering QC).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuetCoverRequest {
    pub vocal_a_path: String,
    pub vocal_b_path: String,
    #[serde(default)]
    pub backing_path: Option<String>,
    pub output_dir: String,
    #[serde(default)]
    pub mode: DuetRoutingMode,
    /// Energy rank threshold (`0.0..=1.0`, default `0.70`) above which a phrase is marked chorus.
    #[serde(default = "default_duet_chorus_rank")]
    pub chorus_rank_threshold: f32,
    /// Stereo spread during `BothDuet` chorus sections (`0.0` centered .. `0.8` wide).
    #[serde(default = "default_duet_pan_width")]
    pub duet_pan_width: f32,
    /// Gain balance applied to Lead B relative to Lead A in dB (`-12.0..=12.0`).
    #[serde(default)]
    pub balance_b_db: f32,
    /// Equal-power phrase transition crossfade duration in milliseconds (`5.0..=250.0`).
    #[serde(default = "default_duet_crossfade_ms")]
    pub crossfade_ms: f32,
    #[serde(default)]
    pub master_preset: Option<LoudnessPreset>,
    #[serde(default)]
    pub master_format: Option<ExportBitDepth>,
    /// Optional `.lrc` / `.srt` lyric file guiding phrase boundaries and `[A]`/`[B]`/`[合]` roles.
    #[serde(default)]
    pub lyrics_path: Option<String>,
}

fn default_duet_chorus_rank() -> f32 {
    0.70
}

fn default_duet_pan_width() -> f32 {
    0.35
}

fn default_duet_crossfade_ms() -> f32 {
    45.0
}

/// Result of a duet phrase routing & optional backing remix job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuetCoverOutcome {
    pub plan: DuetPhrasePlan,
    pub duet_vocal_path: String,
    #[serde(default)]
    pub master_mix_path: Option<String>,
    #[serde(default)]
    pub master_qc: Option<MasteringQcReport>,
    pub vocal_qc: VocalQualityReport,
    pub warnings: Vec<String>,
}

fn sanitized_mono_downmix(buf: &AudioBuffer) -> Vec<f32> {
    let n = buf.num_frames();
    let chs = buf.channels.len();
    if n == 0 || chs == 0 {
        return Vec::new();
    }
    let scale = 1.0 / chs as f32;
    let mut mono = vec![0.0_f32; n];
    for ch in &buf.channels {
        for (dst, &s) in mono.iter_mut().zip(ch.iter()) {
            if s.is_finite() {
                *dst += s * scale;
            }
        }
    }
    mono
}

/// Segment a vocal buffer into contiguous breath-bounded phrases and assign Lead A / Lead B /
/// BothDuet roles based on phrase intensity rank and the requested `DuetRoutingMode`.
pub fn plan_duet_phrases(
    vocal: &AudioBuffer,
    mode: DuetRoutingMode,
    chorus_rank_threshold: f32,
) -> DuetPhrasePlan {
    let sr = vocal.sample_rate.max(1);
    let n = vocal.num_frames();
    let total_duration_sec = n as f64 / sr as f64;
    let threshold = if chorus_rank_threshold.is_finite() {
        chorus_rank_threshold.clamp(0.0, 1.0)
    } else {
        0.70
    };

    if n == 0 {
        return DuetPhrasePlan {
            total_duration_sec: 0.0,
            mode,
            chorus_threshold_rank: threshold,
            lead_a_sec: 0.0,
            lead_b_sec: 0.0,
            both_duet_sec: 0.0,
            segments: Vec::new(),
        };
    }

    let mono = sanitized_mono_downmix(vocal);
    let hop = (sr / 50).max(1) as usize;
    let track = extract_f0_yin_fft(&mono, sr, hop, 65.0, 1100.0);
    let phrases = segment_vocal_phrases(&mono, &track.f0_hz, sr, hop);

    let mut segments = Vec::with_capacity(phrases.len());
    let mut lead_a_sec = 0.0_f64;
    let mut lead_b_sec = 0.0_f64;
    let mut both_duet_sec = 0.0_f64;
    let mut alt_cursor = 0usize;

    for (idx, p) in phrases.into_iter().enumerate() {
        let dur = (p.end_sec - p.start_sec).max(0.0);
        let rms = if p.mean_rms.is_finite() {
            p.mean_rms.max(1e-6)
        } else {
            1e-6
        };
        let rms_db = (20.0 * rms.log10()).clamp(-96.0, 12.0);
        let rank = if p.energy_rank.is_finite() {
            p.energy_rank.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let is_chorus = rank >= threshold && mode != DuetRoutingMode::StrictAlternate;

        let role = match mode {
            DuetRoutingMode::StrictAlternate => {
                if idx % 2 == 0 {
                    DuetVoiceRole::LeadA
                } else {
                    DuetVoiceRole::LeadB
                }
            }
            DuetRoutingMode::ChorusBoth => {
                if is_chorus {
                    DuetVoiceRole::BothDuet
                } else {
                    DuetVoiceRole::LeadA
                }
            }
            DuetRoutingMode::AlternatingPhrases => {
                if is_chorus {
                    DuetVoiceRole::BothDuet
                } else {
                    let r = if alt_cursor % 2 == 0 {
                        DuetVoiceRole::LeadA
                    } else {
                        DuetVoiceRole::LeadB
                    };
                    alt_cursor += 1;
                    r
                }
            }
        };

        match role {
            DuetVoiceRole::LeadA => lead_a_sec += dur,
            DuetVoiceRole::LeadB => lead_b_sec += dur,
            DuetVoiceRole::BothDuet => both_duet_sec += dur,
        }

        segments.push(DuetSegment {
            index: idx,
            start_sec: (p.start_sec * 1000.0).round() / 1000.0,
            end_sec: (p.end_sec * 1000.0).round() / 1000.0,
            role,
            rms_db: (rms_db * 10.0).round() / 10.0,
            energy_rank: (rank * 1000.0).round() / 1000.0,
            is_chorus,
            lyric_text: None,
        });
    }

    DuetPhrasePlan {
        total_duration_sec: (total_duration_sec * 1000.0).round() / 1000.0,
        mode,
        chorus_threshold_rank: threshold,
        lead_a_sec: (lead_a_sec * 1000.0).round() / 1000.0,
        lead_b_sec: (lead_b_sec * 1000.0).round() / 1000.0,
        both_duet_sec: (both_duet_sec * 1000.0).round() / 1000.0,
        segments,
    }
}

/// Build a `DuetPhrasePlan` directly from parsed LRC/SRT lyric lines.
/// Explicit speaker tags (`[A]`/`[B]`/`[合]`/`[All]`) take precedence over `DuetRoutingMode`;
/// untagged lines follow `mode` and energy-ranked chorus detection on lyric sentence boundaries.
pub fn plan_duet_phrases_from_lyrics(
    vocal: &AudioBuffer,
    lyrics: &crate::lyrics::ParsedLyrics,
    mode: DuetRoutingMode,
    chorus_rank_threshold: f32,
) -> DuetPhrasePlan {
    let sr = vocal.sample_rate.max(1);
    let n = vocal.num_frames();
    let total_duration_sec = n as f64 / sr as f64;
    let threshold = if chorus_rank_threshold.is_finite() {
        chorus_rank_threshold.clamp(0.0, 1.0)
    } else {
        0.70
    };

    if n == 0 || lyrics.lines.is_empty() {
        return plan_duet_phrases(vocal, mode, threshold);
    }

    let mono = sanitized_mono_downmix(vocal);
    let compute_rms_db = |start_s: f64, end_s: f64| -> f32 {
        let s_idx = ((start_s.max(0.0) * sr as f64).round() as usize).min(n);
        let e_idx = ((end_s.max(0.0) * sr as f64).round() as usize).min(n);
        if e_idx <= s_idx {
            return -90.0;
        }
        let mut sq = 0.0_f64;
        for &v in &mono[s_idx..e_idx] {
            sq += (v as f64) * (v as f64);
        }
        let rms = (sq / (e_idx - s_idx) as f64).sqrt();
        if rms <= 1e-6 {
            -90.0
        } else {
            (20.0 * rms.log10()) as f32
        }
    };

    // Collect clipped lyric windows inside [0, total_duration_sec] and fill leading/trailing spans.
    struct RawSpan {
        start_sec: f64,
        end_sec: f64,
        speaker_tag: Option<crate::lyrics::LyricSpeakerTag>,
        lyric_text: Option<String>,
        rms_db: f32,
    }

    let mut spans: Vec<RawSpan> = Vec::with_capacity(lyrics.lines.len() + 2);
    let mut cursor = 0.0_f64;
    for line in &lyrics.lines {
        let s = line.start_sec.clamp(0.0, total_duration_sec);
        let e = line.end_sec.clamp(0.0, total_duration_sec);
        if e <= s + 0.02 {
            continue;
        }
        if s > cursor + 0.05 {
            spans.push(RawSpan {
                start_sec: cursor,
                end_sec: s,
                speaker_tag: None,
                lyric_text: None,
                rms_db: compute_rms_db(cursor, s),
            });
        }
        let clipped_start = s.max(cursor);
        if e > clipped_start + 0.02 {
            spans.push(RawSpan {
                start_sec: clipped_start,
                end_sec: e,
                speaker_tag: line.speaker_tag,
                lyric_text: Some(line.text.clone()),
                rms_db: compute_rms_db(clipped_start, e),
            });
            cursor = e;
        }
    }
    if total_duration_sec > cursor + 0.05 {
        spans.push(RawSpan {
            start_sec: cursor,
            end_sec: total_duration_sec,
            speaker_tag: None,
            lyric_text: None,
            rms_db: compute_rms_db(cursor, total_duration_sec),
        });
    }

    if spans.is_empty() {
        return plan_duet_phrases(vocal, mode, threshold);
    }

    // Rank lyric spans by RMS energy for chorus detection.
    let mut rms_sorted: Vec<f32> = spans
        .iter()
        .filter(|s| s.lyric_text.is_some())
        .map(|s| s.rms_db)
        .collect();
    rms_sorted.sort_by(|a, b| a.total_cmp(b));
    let min_rms = rms_sorted.first().copied().unwrap_or(-60.0);
    let max_rms = rms_sorted.last().copied().unwrap_or(-12.0);
    let span_rms = (max_rms - min_rms).max(1e-3);

    let mut segments = Vec::with_capacity(spans.len());
    let mut lead_a_sec = 0.0_f64;
    let mut lead_b_sec = 0.0_f64;
    let mut both_duet_sec = 0.0_f64;
    let mut alt_cursor = 0usize;

    for (idx, sp) in spans.into_iter().enumerate() {
        let rank = if sp.lyric_text.is_some() {
            ((sp.rms_db - min_rms) / span_rms).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let is_chorus = sp.speaker_tag == Some(crate::lyrics::LyricSpeakerTag::BothDuet)
            || (sp.speaker_tag.is_none() && sp.lyric_text.is_some() && rank >= threshold);

        let role = if let Some(tag) = sp.speaker_tag {
            match tag {
                crate::lyrics::LyricSpeakerTag::LeadA => DuetVoiceRole::LeadA,
                crate::lyrics::LyricSpeakerTag::LeadB => DuetVoiceRole::LeadB,
                crate::lyrics::LyricSpeakerTag::BothDuet => DuetVoiceRole::BothDuet,
            }
        } else if sp.lyric_text.is_none() {
            DuetVoiceRole::LeadA
        } else {
            match mode {
                DuetRoutingMode::StrictAlternate => {
                    let r = if alt_cursor % 2 == 0 {
                        DuetVoiceRole::LeadA
                    } else {
                        DuetVoiceRole::LeadB
                    };
                    alt_cursor += 1;
                    r
                }
                DuetRoutingMode::ChorusBoth => {
                    if is_chorus {
                        DuetVoiceRole::BothDuet
                    } else {
                        DuetVoiceRole::LeadA
                    }
                }
                DuetRoutingMode::AlternatingPhrases => {
                    if is_chorus {
                        DuetVoiceRole::BothDuet
                    } else {
                        let r = if alt_cursor % 2 == 0 {
                            DuetVoiceRole::LeadA
                        } else {
                            DuetVoiceRole::LeadB
                        };
                        alt_cursor += 1;
                        r
                    }
                }
            }
        };

        let dur = (sp.end_sec - sp.start_sec).max(0.0);
        match role {
            DuetVoiceRole::LeadA => lead_a_sec += dur,
            DuetVoiceRole::LeadB => lead_b_sec += dur,
            DuetVoiceRole::BothDuet => both_duet_sec += dur,
        }

        segments.push(DuetSegment {
            index: idx,
            start_sec: (sp.start_sec * 1000.0).round() / 1000.0,
            end_sec: (sp.end_sec * 1000.0).round() / 1000.0,
            role,
            rms_db: (sp.rms_db * 10.0).round() / 10.0,
            energy_rank: (rank * 1000.0).round() / 1000.0,
            is_chorus,
            lyric_text: sp.lyric_text,
        });
    }

    DuetPhrasePlan {
        total_duration_sec: (total_duration_sec * 1000.0).round() / 1000.0,
        mode,
        chorus_threshold_rank: threshold,
        lead_a_sec: (lead_a_sec * 1000.0).round() / 1000.0,
        lead_b_sec: (lead_b_sec * 1000.0).round() / 1000.0,
        both_duet_sec: (both_duet_sec * 1000.0).round() / 1000.0,
        segments,
    }
}

/// Compose two aligned vocal stems into a stereo duet vocal stem according to `DuetPhrasePlan`,
/// applying equal-power cosine/sine phrase transitions and stereo pan separation on `BothDuet`.
pub fn compose_duet_vocal_buffer(
    lead_a: &AudioBuffer,
    lead_b: &AudioBuffer,
    plan: &DuetPhrasePlan,
    duet_pan_width: f32,
    balance_b_db: f32,
    crossfade_ms: f32,
) -> Result<AudioBuffer, CoreError> {
    let sr = lead_a.sample_rate.max(1);
    let n = lead_a.num_frames();
    if n == 0 {
        return Err(CoreError::Other("lead_a vocal buffer is empty".to_string()));
    }
    let resampled_b = if lead_b.sample_rate != sr {
        Some(resample_buffer(lead_b, sr)?)
    } else {
        None
    };
    let b_ref = resampled_b.as_ref().unwrap_or(lead_b);
    let b_len = b_ref.num_frames();
    if lead_a.channels.is_empty() {
        return Err(CoreError::Other("lead_a vocal buffer has no channels".to_string()));
    }
    let a_l = lead_a.channels[0].as_slice();
    let a_r = lead_a.channels.get(1).unwrap_or(&lead_a.channels[0]).as_slice();
    let b_l = b_ref.channels.first().map(Vec::as_slice).unwrap_or(&[]);
    let b_r = b_ref
        .channels
        .get(1)
        .or_else(|| b_ref.channels.first())
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let pan = if duet_pan_width.is_finite() {
        duet_pan_width.clamp(0.0, 0.85)
    } else {
        0.35
    };
    let bal_b = if balance_b_db.is_finite() {
        10.0_f32.powf(balance_b_db.clamp(-12.0, 12.0) / 20.0)
    } else {
        1.0
    };
    let fade_frames = ((if crossfade_ms.is_finite() {
        crossfade_ms.clamp(5.0, 250.0)
    } else {
        45.0
    }) * 0.001
        * sr as f32)
        .round() as usize;

    // Constant-power pan weights for BothDuet chorus sections (-3 dB headroom trim).
    let duet_trim = std::f32::consts::FRAC_1_SQRT_2;
    let angle_a = (0.5 - 0.5 * pan) * std::f32::consts::FRAC_PI_2;
    let angle_b = (0.5 + 0.5 * pan) * std::f32::consts::FRAC_PI_2;
    let a_pan_l = angle_a.cos() * std::f32::consts::SQRT_2 * duet_trim;
    let a_pan_r = angle_a.sin() * std::f32::consts::SQRT_2 * duet_trim;
    let b_pan_l = angle_b.cos() * std::f32::consts::SQRT_2 * duet_trim * bal_b;
    let b_pan_r = angle_b.sin() * std::f32::consts::SQRT_2 * duet_trim * bal_b;

    let role_gains = |role: DuetVoiceRole| -> (f32, f32, f32, f32) {
        match role {
            DuetVoiceRole::LeadA => (1.0, 1.0, 0.0, 0.0),
            DuetVoiceRole::LeadB => (0.0, 0.0, bal_b, bal_b),
            DuetVoiceRole::BothDuet => (a_pan_l, a_pan_r, b_pan_l, b_pan_r),
        }
    };

    let mut out_l = vec![0.0_f32; n];
    let mut out_r = vec![0.0_f32; n];

    let sample_at = |ch: &[f32], i: usize| -> f32 {
        let v = ch.get(i).copied().unwrap_or(0.0);
        if v.is_finite() { v } else { 0.0 }
    };

    if plan.segments.is_empty() {
        for i in 0..n {
            out_l[i] = sample_at(a_l, i);
            out_r[i] = sample_at(a_r, i);
        }
        return Ok(AudioBuffer::from_planar(sr, vec![out_l, out_r])?);
    }

    for (seg_idx, seg) in plan.segments.iter().enumerate() {
        let start = ((seg.start_sec.max(0.0) * sr as f64).round() as usize).min(n);
        let end = ((seg.end_sec.max(0.0) * sr as f64).round() as usize).min(n);
        if end <= start {
            continue;
        }
        let (al, ar, bl, br) = role_gains(seg.role);
        let prev_gains = if seg_idx > 0 {
            role_gains(plan.segments[seg_idx - 1].role)
        } else {
            (al, ar, bl, br)
        };
        let xf = if seg_idx > 0 && plan.segments[seg_idx - 1].role != seg.role {
            fade_frames.min(end - start)
        } else {
            0
        };

        let xf_end = start + xf;
        for i in start..xf_end {
            let t = (i - start) as f32 / xf as f32;
            let (w_in, w_prev) = (t * std::f32::consts::FRAC_PI_2).sin_cos();
            let gal = prev_gains.0 * w_prev + al * w_in;
            let gar = prev_gains.1 * w_prev + ar * w_in;
            let gbl = prev_gains.2 * w_prev + bl * w_in;
            let gbr = prev_gains.3 * w_prev + br * w_in;

            let a0 = sample_at(a_l, i);
            let a1 = sample_at(a_r, i);
            let b0 = if i < b_len { sample_at(b_l, i) } else { 0.0 };
            let b1 = if i < b_len { sample_at(b_r, i) } else { 0.0 };
            out_l[i] = (a0 * gal + b0 * gbl).clamp(-1.0, 1.0);
            out_r[i] = (a1 * gar + b1 * gbr).clamp(-1.0, 1.0);
        }
        for i in xf_end..end {
            let a0 = sample_at(a_l, i);
            let a1 = sample_at(a_r, i);
            let b0 = if i < b_len { sample_at(b_l, i) } else { 0.0 };
            let b1 = if i < b_len { sample_at(b_r, i) } else { 0.0 };
            out_l[i] = (a0 * al + b0 * bl).clamp(-1.0, 1.0);
            out_r[i] = (a1 * ar + b1 * br).clamp(-1.0, 1.0);
        }
    }

    Ok(AudioBuffer::from_planar(sr, vec![out_l, out_r])?)
}

/// Execute file-to-file duet phrase routing across two converted character vocal stems,
/// writing `duet_vocal.wav` and optionally remixing against a backing track with verified
/// BS.1770-4 mastering QC.
pub fn execute_duet_cover_file(req: &DuetCoverRequest) -> Result<DuetCoverOutcome, CoreError> {
    let lead_a = decode_audio_file(Path::new(&req.vocal_a_path))?;
    let lead_b = decode_audio_file(Path::new(&req.vocal_b_path))?;
    let mut warnings = Vec::new();
    let sr = lead_a.sample_rate;
    let dur_a = lead_a.num_frames() as f64 / sr.max(1) as f64;
    let dur_b = lead_b.num_frames() as f64 / lead_b.sample_rate.max(1) as f64;
    if (dur_a - dur_b).abs() > 0.25 {
        warnings.push(format!(
            "Vocal A ({dur_a:.2}s) and Vocal B ({dur_b:.2}s) durations differ by {:.2}s; output follows Vocal A length.",
            (dur_a - dur_b).abs()
        ));
    }

    let plan = if let Some(ref lyr_path) = req.lyrics_path {
        let trimmed = lyr_path.trim();
        if !trimmed.is_empty() {
            match crate::lyrics::parse_lyrics_file(Path::new(trimmed), Some(dur_a)) {
                Ok(parsed) => plan_duet_phrases_from_lyrics(
                    &lead_a,
                    &parsed,
                    req.mode,
                    req.chorus_rank_threshold,
                ),
                Err(e) => {
                    warnings.push(format!(
                        "Failed to parse lyrics '{}': {e}; fell back to acoustic phrase segmentation.",
                        trimmed
                    ));
                    plan_duet_phrases(&lead_a, req.mode, req.chorus_rank_threshold)
                }
            }
        } else {
            plan_duet_phrases(&lead_a, req.mode, req.chorus_rank_threshold)
        }
    } else {
        plan_duet_phrases(&lead_a, req.mode, req.chorus_rank_threshold)
    };
    let duet_buf = compose_duet_vocal_buffer(
        &lead_a,
        &lead_b,
        &plan,
        req.duet_pan_width,
        req.balance_b_db,
        req.crossfade_ms,
    )?;

    let out_dir = PathBuf::from(&req.output_dir);
    fs::create_dir_all(&out_dir)?;
    let duet_vocal_path = out_dir.join("duet_vocal.wav");
    export_wav(&duet_buf, &duet_vocal_path, WavBitDepth::Int24, sr)?;
    let vocal_qc = inspect_vocal_quality(&duet_buf);
    // Drop decoded/composed stems before invoking full-track backing remix to cap peak RSS.
    drop(duet_buf);
    drop(lead_a);
    drop(lead_b);

    let (master_mix_path, master_qc) = if let Some(ref backing) = req.backing_path {
        let backing_trimmed = backing.trim();
        if !backing_trimmed.is_empty() {
            let preset = req.master_preset.unwrap_or(LoudnessPreset::Spotify);
            let format = req.master_format.unwrap_or(ExportBitDepth::Flac24);
            let ext = match format {
                ExportBitDepth::Flac24 => "flac",
                ExportBitDepth::Wav24 | ExportBitDepth::Wav32f => "wav",
            };
            let master_out = out_dir.join(format!("duet_master.{ext}"));
            let remix = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
                vocal_path: duet_vocal_path.to_string_lossy().into_owned(),
                backing_path: backing_trimmed.to_string(),
                output_path: master_out.to_string_lossy().into_owned(),
                vocal_gain_db: 0.0,
                backing_gain_db: 0.0,
                reverb_wet: 0.12,
                harmony_mode: StudioHarmonyMode::Off,
                harmony_gain_db: -9.0,
                harmony_width: 0.0,
                breath_control: 0.0,
                comp_amount: 0.0,
                presence_db: 0.0,
                plosive_guard: 0.0,
                deesser_amount: 0.35,
                preset,
                format,
                target_lufs_override: None,
                true_peak_ceiling_override: None,
                target_sample_rate: None,
                reference_match_path: None,
                reference_match_strength: 0.65,
                timing_reference_vocal_path: None,
                timing_max_shift_ms: 40.0,
                stereo_doubler: 0.0,
                delay_throw: 0.0,
                delay_time_ms: 260.0,
                delay_feedback: 0.35,
                delay_sync_mode: veora_dsp::DelaySyncMode::FreeMs,
                mid_side_pocket: true,
                pocket_depth_db: 2.4,
                vocal_rider: 0.0,
                vocal_warmth: 0.0,
                vocal_deharsh: 0.0,
                vocal_tuner: 0.0,
                consonant_protection_spans: Vec::new(),
                vocal_formant_shift: 0.0,
                mix_profile: StudioMixProfile::Custom,
                lock_key_to_backing: true,
            })?;
            (Some(remix.output_path), Some(remix.qc))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(DuetCoverOutcome {
        plan,
        duet_vocal_path: duet_vocal_path.to_string_lossy().into_owned(),
        master_mix_path,
        master_qc,
        vocal_qc,
        warnings,
    })
}

/// Request for the Mode 3 one-click autonomous two-character duet pipeline:
/// takes a single source song + two character names, runs the 3-tier Voice Hunter
/// Waterfall & vocal conversion for each character (with automatic vocal-range
/// transposition when omitted), routes vocal phrases across A / B / BothDuet,
/// and exports a BS.1770-4 mastered duet mix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousDuetRequest {
    pub song_audio_path: String,
    pub character_a: String,
    pub character_b: String,
    #[serde(default)]
    pub song_title: Option<String>,
    pub output_dir: String,
    #[serde(default)]
    pub transpose_a: Option<i8>,
    #[serde(default)]
    pub transpose_b: Option<i8>,
    #[serde(default)]
    pub mode: DuetRoutingMode,
    #[serde(default = "default_duet_chorus_rank")]
    pub chorus_rank_threshold: f32,
    #[serde(default = "default_duet_pan_width")]
    pub duet_pan_width: f32,
    #[serde(default)]
    pub balance_b_db: f32,
    #[serde(default = "default_duet_crossfade_ms")]
    pub crossfade_ms: f32,
    #[serde(default)]
    pub master_preset: Option<LoudnessPreset>,
    #[serde(default)]
    pub master_format: Option<ExportBitDepth>,
    #[serde(default)]
    pub allow_online_lookup: bool,
    /// Optional `.lrc` / `.srt` lyric file guiding duet phrase boundaries and `[A]`/`[B]`/`[合]` roles.
    #[serde(default)]
    pub lyrics_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousDuetOutcome {
    pub character_a: String,
    pub character_b: String,
    pub cover_a: AutonomousCoverOutcome,
    pub cover_b: AutonomousCoverOutcome,
    pub duet: DuetCoverOutcome,
    pub warnings: Vec<String>,
}

fn build_duet_character_prompt(character: &str, song_title: &str, transpose: Option<i8>) -> String {
    match transpose {
        Some(st) if st > 0 => format!("让{character}唱《{song_title}》，升{st}半音"),
        Some(st) if st < 0 => format!("让{character}唱《{song_title}》，降{}半音", st.unsigned_abs()),
        _ => format!("让{character}唱《{song_title}》"),
    }
}

/// Convenience wrapper for [`execute_autonomous_duet_with_progress`] without a progress callback.
pub fn execute_autonomous_duet(
    req: &AutonomousDuetRequest,
    data_dir: &Path,
) -> Result<AutonomousDuetOutcome, CoreError> {
    execute_autonomous_duet_with_progress(req, data_dir, |_| {})
}

/// Execute the Mode 3 autonomous one-click two-character duet pipeline end-to-end.
pub fn execute_autonomous_duet_with_progress<F>(
    req: &AutonomousDuetRequest,
    data_dir: &Path,
    mut on_progress: F,
) -> Result<AutonomousDuetOutcome, CoreError>
where
    F: FnMut(&AutonomousProgressEvent),
{
    let char_a_clean: String = req
        .character_a
        .chars()
        .filter(|c| !c.is_control())
        .collect();
    let char_b_clean: String = req
        .character_b
        .chars()
        .filter(|c| !c.is_control())
        .collect();
    let char_a = char_a_clean.trim();
    let char_b = char_b_clean.trim();
    if char_a.is_empty() || char_b.is_empty() {
        return Err(CoreError::Other(
            "Both character_a and character_b must be non-empty".to_string(),
        ));
    }
    let song_path = Path::new(req.song_audio_path.trim());
    if !song_path.is_file() {
        return Err(CoreError::Other(format!(
            "source song audio file not found: '{}'",
            req.song_audio_path
        )));
    }
    let out_dir = PathBuf::from(req.output_dir.trim());
    if req.output_dir.trim().is_empty() {
        return Err(CoreError::Other("output_dir must not be empty".to_string()));
    }
    fs::create_dir_all(&out_dir)?;

    let song_title = req
        .song_title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            song_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("DuetSong")
                .to_string()
        });

    let dir_a = out_dir.join(format!("char_a_{}", sanitize_slug(char_a)));
    let dir_b = out_dir.join(format!("char_b_{}", sanitize_slug(char_b)));
    let dir_final = out_dir.join("duet_final");

    on_progress(&AutonomousProgressEvent {
        mode: "mode3_autonomous_duet".to_string(),
        stage: "duet_char_a".to_string(),
        status: "running".to_string(),
        progress: 0.05,
        detail: format!("Character A ({char_a}): running autonomous voice hunt & conversion"),
        elapsed_ms: 0,
    });

    let cover_a_req = AutonomousCoverRequest {
        prompt: build_duet_character_prompt(char_a, &song_title, req.transpose_a),
        song_audio_path: req.song_audio_path.clone(),
        output_dir: dir_a.to_string_lossy().into_owned(),
        character_override: Some(char_a.to_string()),
        song_override: Some(song_title.clone()),
        reference_clip_path: None,
        raw_source_paths: Vec::new(),
        allow_online_lookup: req.allow_online_lookup,
        allow_public_sourcing: false,
        sourcing_config: None,
        allow_auto_train: false,
        train_epochs: None,
        train_poll_interval_ms: None,
        train_max_wait_secs: None,
        pre_dereverb: false,
        run_post_qc: false,
        harmony_mode: StudioHarmonyMode::Off,
        harmony_gain_db: -9.0,
        breath_control: 0.0,
        comp_amount: 0.35,
        plosive_guard: 0.0,
        deesser_amount: 0.35,
        vocal_deharsh: 0.0,
        vocal_tuner: 0.0,
        vocal_formant_shift: 0.0,
        auto_formant_guard: true,
        mix_profile: StudioMixProfile::Custom,
    };
    let cover_a = execute_autonomous_cover_with_progress(&cover_a_req, data_dir, |ev| {
        on_progress(&AutonomousProgressEvent {
            mode: "mode3_autonomous_duet".to_string(),
            stage: format!("char_a:{}", ev.stage),
            status: ev.status.clone(),
            progress: (0.05 + ev.progress * 0.38).clamp(0.0, 1.0),
            detail: format!("[A:{char_a}] {}", ev.detail),
            elapsed_ms: ev.elapsed_ms,
        });
    })?;
    let vocal_a_path = cover_a.converted_vocal_path.clone().ok_or_else(|| {
        CoreError::Other(format!(
            "Character A ('{char_a}') did not produce a converted vocal stem (completed={}, warnings={:?})",
            cover_a.completed, cover_a.warnings
        ))
    })?;

    on_progress(&AutonomousProgressEvent {
        mode: "mode3_autonomous_duet".to_string(),
        stage: "duet_char_b".to_string(),
        status: "running".to_string(),
        progress: 0.45,
        detail: format!("Character B ({char_b}): running autonomous voice hunt & conversion"),
        elapsed_ms: 0,
    });

    let cover_b_req = AutonomousCoverRequest {
        prompt: build_duet_character_prompt(char_b, &song_title, req.transpose_b),
        song_audio_path: req.song_audio_path.clone(),
        output_dir: dir_b.to_string_lossy().into_owned(),
        character_override: Some(char_b.to_string()),
        song_override: Some(song_title),
        reference_clip_path: None,
        raw_source_paths: Vec::new(),
        allow_online_lookup: req.allow_online_lookup,
        allow_public_sourcing: false,
        sourcing_config: None,
        allow_auto_train: false,
        train_epochs: None,
        train_poll_interval_ms: None,
        train_max_wait_secs: None,
        pre_dereverb: false,
        run_post_qc: false,
        harmony_mode: StudioHarmonyMode::Off,
        harmony_gain_db: -9.0,
        breath_control: 0.0,
        comp_amount: 0.35,
        plosive_guard: 0.0,
        deesser_amount: 0.35,
        vocal_deharsh: 0.0,
        vocal_tuner: 0.0,
        vocal_formant_shift: 0.0,
        auto_formant_guard: true,
        mix_profile: StudioMixProfile::Custom,
    };
    let cover_b = execute_autonomous_cover_with_progress(&cover_b_req, data_dir, |ev| {
        on_progress(&AutonomousProgressEvent {
            mode: "mode3_autonomous_duet".to_string(),
            stage: format!("char_b:{}", ev.stage),
            status: ev.status.clone(),
            progress: (0.45 + ev.progress * 0.38).clamp(0.0, 1.0),
            detail: format!("[B:{char_b}] {}", ev.detail),
            elapsed_ms: ev.elapsed_ms,
        });
    })?;
    let vocal_b_path = cover_b.converted_vocal_path.clone().ok_or_else(|| {
        CoreError::Other(format!(
            "Character B ('{char_b}') did not produce a converted vocal stem (completed={}, warnings={:?})",
            cover_b.completed, cover_b.warnings
        ))
    })?;

    on_progress(&AutonomousProgressEvent {
        mode: "mode3_autonomous_duet".to_string(),
        stage: "duet_phrase_compose".to_string(),
        status: "running".to_string(),
        progress: 0.85,
        detail: format!("Composing phrase-routed duet ({char_a} + {char_b}) & BS.1770-4 master"),
        elapsed_ms: 0,
    });

    let backing_path = cover_a
        .backing_stem_path
        .clone()
        .or_else(|| cover_b.backing_stem_path.clone());
    let duet = execute_duet_cover_file(&DuetCoverRequest {
        vocal_a_path,
        vocal_b_path,
        backing_path,
        output_dir: dir_final.to_string_lossy().into_owned(),
        mode: req.mode,
        chorus_rank_threshold: req.chorus_rank_threshold,
        duet_pan_width: req.duet_pan_width,
        balance_b_db: req.balance_b_db,
        crossfade_ms: req.crossfade_ms,
        master_preset: Some(req.master_preset.unwrap_or(LoudnessPreset::Spotify)),
        master_format: Some(req.master_format.unwrap_or(ExportBitDepth::Flac24)),
        lyrics_path: req.lyrics_path.clone(),
    })?;

    let mut warnings = Vec::new();
    for w in &cover_a.warnings {
        warnings.push(format!("[A:{char_a}] {w}"));
    }
    for w in &cover_b.warnings {
        warnings.push(format!("[B:{char_b}] {w}"));
    }
    warnings.extend(duet.warnings.clone());

    on_progress(&AutonomousProgressEvent {
        mode: "mode3_autonomous_duet".to_string(),
        stage: "duet_phrase_compose".to_string(),
        status: "completed".to_string(),
        progress: 1.0,
        detail: format!(
            "Autonomous duet ready: {} phrases (A {:.1}s / B {:.1}s / Both {:.1}s)",
            duet.plan.segments.len(),
            duet.plan.lead_a_sec,
            duet.plan.lead_b_sec,
            duet.plan.both_duet_sec
        ),
        elapsed_ms: 0,
    });

    Ok(AutonomousDuetOutcome {
        character_a: char_a.to_string(),
        character_b: char_b.to_string(),
        cover_a,
        cover_b,
        duet,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chinese_and_english_cover_intents() {
        let zh = parse_cover_intent("让弦卷心唱《Idol》，降2个半音");
        assert_eq!(zh.character_query, "弦卷心");
        assert_eq!(zh.song_query, "Idol");
        assert_eq!(zh.transpose_hint, Some(-2));

        let en = parse_cover_intent("Have Kokoro sing Renai Circulation");
        assert_eq!(en.character_query, "Kokoro");
        assert_eq!(en.song_query, "Renai Circulation");
        assert_eq!(en.transpose_hint, None);

        let miku = parse_cover_intent("让初音未来唱《千本樱》");
        assert_eq!(miku.character_query, "初音未来");
        assert_eq!(miku.song_query, "千本樱");
    }

    #[test]
    fn waterfall_hits_l1_studio_rvc_via_alias_and_falls_back_cleanly_to_l2_and_l3() {
        let tmp = std::env::temp_dir().join(format!("veora_hunter_test_{}", Uuid::new_v4()));
        let char_dir = tmp.join("models/characters/Kokoro_Studio_TITAN_48k");
        fs::create_dir_all(&char_dir).unwrap();
        let pth = char_dir.join("Kokoro_Studio_TITAN_48k.pth");
        let idx = char_dir.join("added_IVF256_Kokoro_Studio_TITAN_48k_v2.index");
        fs::write(&pth, b"dummy_pth").unwrap();
        fs::write(&idx, b"dummy_idx").unwrap();

        // L1 hit via Chinese alias "弦卷心" -> Kokoro_Studio_TITAN_48k.pth
        let l1 = hunt_voice_waterfall(
            &VoiceHuntRequest {
                prompt: "让弦卷心唱《Idol》".into(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                allow_online_lookup: false,
            },
            &tmp,
        )
        .unwrap();
        assert_eq!(l1.selected_tier, HuntTier::L1LocalVaultHit);
        assert_eq!(l1.local_candidates[0].model_tier, ModelTier::StudioRvcV2);
        assert!(l1.local_candidates[0].index_path.is_some());

        // L2 hit when character misses L1 but reference clip is provided
        let l2 = hunt_voice_waterfall(
            &VoiceHuntRequest {
                prompt: "让未知歌姬唱《千本樱》".into(),
                character_override: None,
                song_override: None,
                reference_clip_path: Some("/tmp/ref_15s.wav".into()),
                allow_online_lookup: false,
            },
            &tmp,
        )
        .unwrap();
        assert_eq!(l2.selected_tier, HuntTier::L2ZeroShotAudition);

        // L3 fallback when neither model nor reference clip exists
        let l3 = hunt_voice_waterfall(
            &VoiceHuntRequest {
                prompt: "让未知歌姬唱《千本樱》".into(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                allow_online_lookup: false,
            },
            &tmp,
        )
        .unwrap();
        assert_eq!(l3.selected_tier, HuntTier::L3AutonomousSourcingAndTrain);
        assert!(!l3.sourcing_plan.is_empty());

        // Vault persistence roundtrip
        let mut vault = CharacterAssetVault::load(&tmp).unwrap();
        vault.register_asset(RegisterAssetInput {
            character_name: "Kokoro".into(),
            aliases: vec!["弦卷心".into(), "kkr".into()],
            model_tier: ModelTier::StudioRvcV2,
            model_path: pth.to_string_lossy().into_owned(),
            index_path: Some(idx.to_string_lossy().into_owned()),
            sample_preview_path: None,
            source_origin: "local_train".into(),
        });
        vault.save(&tmp).unwrap();
        let reloaded = CharacterAssetVault::load(&tmp).unwrap();
        assert_eq!(reloaded.assets.len(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    fn write_test_sine_wav(path: &Path, freq_hz: f32, secs: f32) {
        let sr = INTERNAL_SAMPLE_RATE;
        let frames = (sr as f32 * secs) as usize;
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            // Gentle amplitude envelope + rich harmonics so speaker curation & QC pass cleanly
            let env = if i < 2400 {
                i as f32 / 2400.0
            } else if i + 2400 > frames {
                (frames - i) as f32 / 2400.0
            } else {
                1.0
            };
            let s = env
                * (0.28 * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
                    + 0.10 * (2.0 * std::f32::consts::PI * freq_hz * 2.0 * t).sin()
                    + 0.05 * (2.0 * std::f32::consts::PI * freq_hz * 3.0 * t).sin());
            left.push(s);
            right.push(s);
        }
        let buf = AudioBuffer::from_planar(sr, vec![left, right]).unwrap();
        export_wav(&buf, path, WavBitDepth::Int24, INTERNAL_SAMPLE_RATE).unwrap();
    }

    fn spawn_mock_studio_node(
        trained_pth: PathBuf,
        trained_idx: PathBuf,
    ) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen_requests: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen_requests);
        let poll_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let poll_clone = Arc::clone(&poll_count);

        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = vec![0u8; 65536];
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let raw = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = raw.lines().next().unwrap_or("").to_string();
                let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").trim().to_string();
                seen_clone.lock().unwrap().push(format!("{first_line} | {body}"));

                let resp_json = if first_line.starts_with("GET /health") {
                    serde_json::json!({
                        "status": "ok",
                        "device": "Mock-RTX-4090",
                        "vram_gb": 24.0,
                        "version": "1.0.0-test",
                        "capabilities": {
                            "bs_roformer": true,
                            "rmvpe": true,
                            "rvc_v2_48k": true,
                            "seed_vc": true,
                            "uvr_dereverb": true,
                            "rvc_v2_train": true
                        }
                    })
                    .to_string()
                } else if first_line.starts_with("POST /v1/separate") {
                    let req: serde_json::Value = serde_json::from_str(&body).unwrap();
                    let out_dir = PathBuf::from(req["output_dir"].as_str().unwrap());
                    let _ = fs::create_dir_all(&out_dir);
                    let vocal = out_dir.join("bs_roformer_vocal.wav");
                    let backing = out_dir.join("bs_roformer_backing.wav");
                    write_test_sine_wav(&vocal, 330.0, 1.0);
                    write_test_sine_wav(&backing, 165.0, 1.0);
                    serde_json::json!({
                        "vocal_path": vocal.to_string_lossy(),
                        "backing_path": backing.to_string_lossy(),
                        "model_used": "bs-roformer-viperx-1297",
                        "elapsed_ms": 12,
                        "warnings": []
                    })
                    .to_string()
                } else if first_line.starts_with("POST /v1/convert") {
                    let req: serde_json::Value = serde_json::from_str(&body).unwrap();
                    let out_wav = PathBuf::from(req["output_wav_path"].as_str().unwrap());
                    let engine = req["engine"].as_str().unwrap_or("rvc_v2");
                    write_test_sine_wav(&out_wav, 392.0, 1.0);
                    serde_json::json!({
                        "output_wav_path": out_wav.to_string_lossy(),
                        "engine_used": format!("{engine}-studio-48k"),
                        "f0_method_used": "rmvpe",
                        "elapsed_ms": 18,
                        "warnings": []
                    })
                    .to_string()
                } else if first_line.starts_with("POST /v1/train") {
                    let req: serde_json::Value = serde_json::from_str(&body).unwrap();
                    let voice = req["voice_name"].as_str().unwrap_or("voice");
                    let epochs = req["total_epochs"].as_u64().unwrap_or(200);
                    serde_json::json!({
                        "job_id": "job_l3_auto_01",
                        "voice_name": voice,
                        "state": "queued",
                        "current_epoch": 0,
                        "total_epochs": epochs,
                        "progress": 0.0,
                        "loss_g": null,
                        "loss_d": null,
                        "eta_secs": 2,
                        "model_path": null,
                        "index_path": null,
                        "sample_preview_path": null,
                        "message": "queued",
                        "warnings": []
                    })
                    .to_string()
                } else if first_line.starts_with("GET /v1/train/job_l3_auto_01") {
                    let c = poll_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if c == 0 {
                        serde_json::json!({
                            "job_id": "job_l3_auto_01",
                            "voice_name": "StarAria",
                            "state": "training",
                            "current_epoch": 100,
                            "total_epochs": 200,
                            "progress": 0.5,
                            "loss_g": 12.4,
                            "loss_d": 2.1,
                            "eta_secs": 1,
                            "model_path": null,
                            "index_path": null,
                            "sample_preview_path": null,
                            "message": "epoch 100/200",
                            "warnings": []
                        })
                        .to_string()
                    } else {
                        let _ = fs::write(&trained_pth, b"mock_rvc_v2_48k_weights");
                        let _ = fs::write(&trained_idx, b"mock_faiss_index");
                        serde_json::json!({
                            "job_id": "job_l3_auto_01",
                            "voice_name": "StarAria",
                            "state": "completed",
                            "current_epoch": 200,
                            "total_epochs": 200,
                            "progress": 1.0,
                            "loss_g": 4.2,
                            "loss_d": 1.8,
                            "eta_secs": 0,
                            "model_path": trained_pth.to_string_lossy(),
                            "index_path": trained_idx.to_string_lossy(),
                            "sample_preview_path": null,
                            "message": "completed",
                            "warnings": []
                        })
                        .to_string()
                    }
                } else {
                    "{}".to_string()
                };

                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    resp_json.len(),
                    resp_json
                );
                let _ = stream.write_all(response.as_bytes());
                let _ = stream.flush();
            }
        });

        (format!("http://127.0.0.1:{}", addr.port()), seen_requests)
    }

    #[test]
    fn autonomous_cover_l1_studio_rvc_and_l2_seed_vc_execute_end_to_end() {
        let tmp = std::env::temp_dir().join(format!("veora_auto_l1_l2_{}", Uuid::new_v4()));
        let char_dir = tmp.join("models/characters/Kokoro_Studio_TITAN_48k");
        fs::create_dir_all(&char_dir).unwrap();
        let pth = char_dir.join("Kokoro_Studio_TITAN_48k.pth");
        let idx = char_dir.join("Kokoro_Studio_TITAN_48k.index");
        fs::write(&pth, b"dummy_pth").unwrap();
        fs::write(&idx, b"dummy_idx").unwrap();

        let song_wav = tmp.join("idol_song.wav");
        let ref_wav = tmp.join("ref_clip.wav");
        write_test_sine_wav(&song_wav, 261.63, 1.0);
        write_test_sine_wav(&ref_wav, 311.13, 1.0);

        let (base_url, seen) = spawn_mock_studio_node(tmp.join("unused.pth"), tmp.join("unused.index"));
        let cfg = NeuralNodeConfig {
            endpoint_url: base_url,
            api_token: None,
            timeout_secs: 15,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        cfg.save(&tmp).unwrap();

        // 1) L1 Studio RVC v2 Hit
        let out_l1 = tmp.join("out_l1");
        let l1_res = execute_autonomous_cover(
            &AutonomousCoverRequest {
                prompt: "让弦卷心唱《Idol》，升2半音".into(),
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                output_dir: out_l1.to_string_lossy().into_owned(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                raw_source_paths: vec![],
                allow_online_lookup: false,
                allow_public_sourcing: false,
                sourcing_config: None,
            allow_auto_train: false,
                train_epochs: None,
                train_poll_interval_ms: None,
                train_max_wait_secs: None,
                pre_dereverb: false,
                run_post_qc: true,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            },
            &tmp,
        )
        .unwrap();

        assert!(l1_res.completed);
        assert_eq!(l1_res.executed_tier, HuntTier::L1LocalVaultHit);
        assert!(Path::new(l1_res.master_mix_path.as_deref().unwrap()).is_file());
        assert!(l1_res.qc_report.is_some());
        assert!(l1_res.warnings.is_empty());
        assert!(
            seen.lock()
                .unwrap()
                .iter()
                .any(|r| r.contains("POST /v1/convert") && r.contains("\"transpose\":2")),
            "expected transpose +2 dispatched to /v1/convert"
        );

        // 2) L2 Seed-VC Zero-Shot Audition
        let out_l2 = tmp.join("out_l2");
        let l2_res = execute_autonomous_cover(
            &AutonomousCoverRequest {
                prompt: "让未知星灵唱《夜驱》".into(),
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                output_dir: out_l2.to_string_lossy().into_owned(),
                character_override: None,
                song_override: None,
                reference_clip_path: Some(ref_wav.to_string_lossy().into_owned()),
                raw_source_paths: vec![],
                allow_online_lookup: false,
                allow_public_sourcing: false,
                sourcing_config: None,
            allow_auto_train: false,
                train_epochs: None,
                train_poll_interval_ms: None,
                train_max_wait_secs: None,
                pre_dereverb: false,
                run_post_qc: true,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            },
            &tmp,
        )
        .unwrap();

        assert!(l2_res.completed);
        assert_eq!(l2_res.executed_tier, HuntTier::L2ZeroShotAudition);
        assert!(Path::new(l2_res.master_mix_path.as_deref().unwrap()).is_file());
        assert!(
            seen.lock()
                .unwrap()
                .iter()
                .any(|r| r.contains("POST /v1/convert") && r.contains("\"engine\":\"seed_vc\"")),
            "expected seed_vc engine dispatched for L2 zero-shot audition"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn autonomous_cover_l3_curate_train_register_and_cover_closes_full_loop() {
        let tmp = std::env::temp_dir().join(format!("veora_auto_l3_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let song_wav = tmp.join("song.wav");
        let raw_vocal = tmp.join("raw_star_aria.wav");
        write_test_sine_wav(&song_wav, 261.63, 1.0);
        // 4.5s clean vocal sample so purity curation slices & accepts it cleanly
        write_test_sine_wav(&raw_vocal, 293.66, 4.5);

        let trained_pth = tmp.join("models/characters/StarAria_48k.pth");
        let trained_idx = tmp.join("models/characters/StarAria_48k.index");
        fs::create_dir_all(trained_pth.parent().unwrap()).unwrap();
        let (base_url, _seen) = spawn_mock_studio_node(trained_pth.clone(), trained_idx.clone());
        let cfg = NeuralNodeConfig {
            endpoint_url: base_url,
            api_token: None,
            timeout_secs: 15,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        cfg.save(&tmp).unwrap();

        let out_l3 = tmp.join("out_l3");
        let res = execute_autonomous_cover(
            &AutonomousCoverRequest {
                prompt: "让 StarAria 唱《星辰》".into(),
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                output_dir: out_l3.to_string_lossy().into_owned(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                raw_source_paths: vec![raw_vocal.to_string_lossy().into_owned()],
                allow_online_lookup: false,
                allow_public_sourcing: false,
                sourcing_config: None,
            allow_auto_train: true,
                train_epochs: Some(200),
                train_poll_interval_ms: Some(15),
                train_max_wait_secs: Some(10),
                pre_dereverb: false,
                run_post_qc: true,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            },
            &tmp,
        )
        .unwrap();

        assert!(res.completed);
        assert_eq!(res.executed_tier, HuntTier::L3AutonomousSourcingAndTrain);
        assert!(res.curation_outcome.is_some());
        assert_eq!(res.train_job.as_ref().unwrap().state, TrainJobState::Completed);
        assert!(res.registered_asset.is_some());
        assert!(Path::new(res.master_mix_path.as_deref().unwrap()).is_file());

        // Subsequent hunt for the same character MUST now hit L1 instantly!
        let next_plan = hunt_voice_waterfall(
            &VoiceHuntRequest {
                prompt: "让 StarAria 唱《夜空》".into(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                allow_online_lookup: false,
            },
            &tmp,
        )
        .unwrap();
        assert_eq!(next_plan.selected_tier, HuntTier::L1LocalVaultHit);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn autonomous_cover_strict_studio_blocks_when_node_offline() {
        let tmp = std::env::temp_dir().join(format!("veora_auto_offline_{}", Uuid::new_v4()));
        let char_dir = tmp.join("models/characters/Kokoro_Studio");
        fs::create_dir_all(&char_dir).unwrap();
        fs::write(char_dir.join("Kokoro_Studio.pth"), b"dummy").unwrap();
        let song_wav = tmp.join("song.wav");
        write_test_sine_wav(&song_wav, 261.63, 0.6);

        let cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:1".to_string(),
            api_token: None,
            timeout_secs: 2,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        cfg.save(&tmp).unwrap();

        let err = execute_autonomous_cover(
            &AutonomousCoverRequest {
                prompt: "让弦卷心唱《Idol》".into(),
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                output_dir: tmp.join("out").to_string_lossy().into_owned(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                raw_source_paths: vec![],
                allow_online_lookup: false,
                allow_public_sourcing: false,
                sourcing_config: None,
            allow_auto_train: false,
                train_epochs: None,
                train_poll_interval_ms: None,
                train_max_wait_secs: None,
                pre_dereverb: false,
                run_post_qc: false,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            },
            &tmp,
        )
        .unwrap_err();
        assert!(err.to_string().contains("StrictStudio"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_l3_train_polling_recovers_from_transient_503_and_stops_on_failed() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let tmp = std::env::temp_dir().join(format!("veora_auto_rt_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let song_wav = tmp.join("song.wav");
        let raw_vocal = tmp.join("raw.wav");
        write_test_sine_wav(&song_wav, 261.63, 0.8);
        write_test_sine_wav(&raw_vocal, 293.66, 4.5);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let poll_ticks = Arc::new(AtomicUsize::new(0));
        let poll_clone = Arc::clone(&poll_ticks);

        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut buf = vec![0u8; 32768];
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let raw = String::from_utf8_lossy(&buf[..n]).to_string();
                let first = raw.lines().next().unwrap_or("");
                let (status_line, json) = if first.starts_with("GET /health") {
                    (
                        "HTTP/1.1 200 OK",
                        serde_json::json!({
                            "status": "ok", "device": "Mock-GPU", "vram_gb": 24.0, "version": "1.0",
                            "capabilities": {
                                "bs_roformer": true, "rmvpe": true, "rvc_v2_48k": true,
                                "seed_vc": true, "uvr_dereverb": true, "rvc_v2_train": true
                            }
                        })
                        .to_string(),
                    )
                } else if first.starts_with("POST /v1/train") {
                    (
                        "HTTP/1.1 200 OK",
                        serde_json::json!({
                            "job_id": "job_rt_fail",
                            "voice_name": "TransientTest",
                            "state": "queued",
                            "current_epoch": 0,
                            "total_epochs": 100,
                            "progress": 0.0,
                            "loss_g": null, "loss_d": null, "eta_secs": 2,
                            "model_path": null, "index_path": null, "sample_preview_path": null,
                            "message": "queued", "warnings": []
                        })
                        .to_string(),
                    )
                } else if first.starts_with("GET /v1/train/job_rt_fail") {
                    let tick = poll_clone.fetch_add(1, Ordering::SeqCst);
                    if tick == 0 {
                        // Simulate transient 503 blip -> state machine must retry instead of aborting!
                        ("HTTP/1.1 503 Service Unavailable", r#"{"error":"gpu busy"}"#.to_string())
                    } else {
                        // Next tick returns terminal Failed -> must abort cleanly without polluting vault
                        (
                            "HTTP/1.1 200 OK",
                            serde_json::json!({
                                "job_id": "job_rt_fail",
                                "voice_name": "TransientTest",
                                "state": "failed",
                                "current_epoch": 12,
                                "total_epochs": 100,
                                "progress": 0.12,
                                "loss_g": null, "loss_d": null, "eta_secs": null,
                                "model_path": null, "index_path": null, "sample_preview_path": null,
                                "message": "CUDA OOM", "warnings": []
                            })
                            .to_string(),
                        )
                    }
                } else {
                    ("HTTP/1.1 200 OK", "{}".to_string())
                };
                let resp = format!(
                    "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    json.len(), json
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        NeuralNodeConfig {
            endpoint_url: format!("http://127.0.0.1:{}", addr.port()),
            api_token: None,
            timeout_secs: 10,
            fallback_policy: FallbackPolicy::StrictStudio,
        }
        .save(&tmp)
        .unwrap();

        let err = execute_autonomous_cover(
            &AutonomousCoverRequest {
                prompt: "让 TransientTest 唱《测试》".into(),
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                output_dir: tmp.join("out").to_string_lossy().into_owned(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                raw_source_paths: vec![raw_vocal.to_string_lossy().into_owned()],
                allow_online_lookup: false,
                allow_public_sourcing: false,
                sourcing_config: None,
            allow_auto_train: true,
                train_epochs: Some(100),
                train_poll_interval_ms: Some(10),
                train_max_wait_secs: Some(10),
                pre_dereverb: false,
                run_post_qc: false,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            },
            &tmp,
        )
        .unwrap_err();

        assert!(
            poll_ticks.load(Ordering::SeqCst) >= 2,
            "expected state machine to survive transient 503 and poll again"
        );
        assert!(err.to_string().contains("CUDA OOM"));
        // Vault must NOT be polluted by a failed training job
        assert!(CharacterAssetVault::load(&tmp).unwrap().assets.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    fn write_mock_ytdlp_script(
        dir: &Path,
        sample_wav: &Path,
        target_dir: &Path,
        log_file: &Path,
    ) -> PathBuf {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let script = dir.join("mock_ytdlp.sh");
            let body = format!(
                "#!/bin/sh\n\
echo \"$*\" >> \"{log}\"\n\
mkdir -p \"{out}\"\n\
N=$(ls -1 \"{out}\"/*.wav 2>/dev/null | wc -l | tr -d ' ')\n\
cp \"{wav}\" \"{out}/sourced_$((N + 1)).wav\"\n",
                log = log_file.display(),
                out = target_dir.display(),
                wav = sample_wav.display()
            );
            fs::write(&script, body).unwrap();
            let mut perms = fs::metadata(&script).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&script, perms).unwrap();
            script
        }
        #[cfg(windows)]
        {
            let _ = log_file;
            let script = dir.join("mock_ytdlp.cmd");
            let body = format!(
                "@echo off\r\n\
if not exist \"{out}\" mkdir \"{out}\"\r\n\
copy /Y \"{wav}\" \"{out}\\sourced_%RANDOM%_%TIME:~6,2%.wav\" >nul\r\n\
exit /b 0\r\n",
                out = target_dir.display(),
                wav = sample_wav.display()
            );
            fs::write(&script, body).unwrap();
            script
        }
    }

    #[test]
    fn red_team_sourcing_query_sanitizer_blocks_injection_and_control_chars() {
        let q1 = sanitize_sourcing_query("---exec rm -rf / TestCharacter\r\n\0--evil");
        assert!(!q1.starts_with('-'));
        assert!(!q1.contains('\r') && !q1.contains('\n') && !q1.contains('\0'));
        assert_eq!(q1, "exec rm -rf / TestCharacter--evil");

        let q_empty = sanitize_sourcing_query("   ----   \n\t ");
        assert!(q_empty.is_empty());

        let long_in = "a".repeat(300);
        assert_eq!(sanitize_sourcing_query(&long_in).chars().count(), 160);
    }

    #[test]
    fn red_team_public_sourcing_missing_binary_fails_honestly() {
        let tmp = std::env::temp_dir().join(format!("veora_l3_missing_{}", Uuid::new_v4()));
        let plan = vec![SourcingQuerySpec {
            channel: "youtube".to_string(),
            query: "TestCharacter solo".to_string(),
            target_minutes: 5,
            suggested_command: String::new(),
        }];
        let cfg = PublicSourcingConfig {
            ytdlp_bin: Some(tmp.join("definitely_nonexistent_ytdlp_bin").to_string_lossy().into_owned()),
            ..PublicSourcingConfig::default()
        };
        let err = download_public_sourcing_audio(&plan, &tmp.join("dl"), &cfg)
            .expect_err("missing yt-dlp binary must fail honestly");
        assert!(err.to_string().contains("not found"));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn l3_public_sourcing_enforces_duration_budget_and_sanitizes_flag_injection() {
        let tmp = std::env::temp_dir().join(format!("veora_l3_src_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let sr = INTERNAL_SAMPLE_RATE;
        // 12-second clean sine vocal fixture so a 10-second duration budget stops after 1st query!
        let frames = sr as usize * 12;
        let samples: Vec<f32> = (0..frames)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 260.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
        let fixture_wav = tmp.join("fixture_12s.wav");
        export_wav(&buf, &fixture_wav, WavBitDepth::Int24, sr).unwrap();

        let out_dir = tmp.join("downloads");
        let log_file = tmp.join("argv.log");
        let mock_bin = write_mock_ytdlp_script(&tmp, &fixture_wav, &out_dir, &log_file);

        let plan = vec![
            SourcingQuerySpec {
                channel: "youtube".to_string(),
                query: "--exec rm -rf / TestCharacter solo acapella\n--bad-flag".to_string(),
                target_minutes: 10,
                suggested_command: String::new(),
            },
            SourcingQuerySpec {
                channel: "bilibili".to_string(),
                query: "TestCharacter voice lines".to_string(),
                target_minutes: 10,
                suggested_command: String::new(),
            },
        ];

        let cfg = PublicSourcingConfig {
            ytdlp_bin: Some(mock_bin.to_string_lossy().into_owned()),
            max_items_per_query: 2,
            max_total_files: 6,
            target_duration_secs: 10.0,
            max_single_item_secs: 300,
            max_disk_mb: 64,
            per_query_timeout_secs: 30,
        };

        let outcome = download_public_sourcing_audio(&plan, &out_dir, &cfg).unwrap();
        assert_eq!(
            outcome.queries_attempted, 1,
            "must stop immediately after duration budget reached"
        );
        assert_eq!(outcome.stopped_reason, "duration_budget_reached");
        assert_eq!(outcome.downloaded_files.len(), 1);
        assert!(outcome.total_duration_sec >= 11.5);
        assert!(outcome.total_bytes > 1_000_000);

        #[cfg(unix)]
        {
            let logged = fs::read_to_string(&log_file).unwrap();
            assert!(logged.contains("-- ytsearch2:exec rm -rf / TestCharacter solo acapella--bad-flag"));
            assert!(!logged.contains("ytsearch2:--exec"), "leading dashes must be stripped");
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn autonomous_cover_l3_public_sourcing_closes_full_zero_asset_loop() {
        let tmp = std::env::temp_dir().join(format!("veora_l3_full_zero_{}", Uuid::new_v4()));
        let data_dir = tmp.join("data");
        let out_dir = tmp.join("out");
        fs::create_dir_all(&data_dir).unwrap();

        let sr = INTERNAL_SAMPLE_RATE;
        // 4.5s clean voiced harmonic fixture (passes 67-D purity SNR + voicing + duration checks)
        let frames = (sr as f32 * 4.5) as usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let env = if t < 0.05 {
                    t / 0.05
                } else if t > 4.45 {
                    (4.5 - t) / 0.05
                } else {
                    1.0
                };
                env * (0.35 * (2.0 * std::f32::consts::PI * 240.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 480.0 * t).sin())
            })
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![samples.clone(), samples]).unwrap();
        let song_wav = tmp.join("song.wav");
        let sourced_fixture = tmp.join("public_solo.wav");
        export_wav(&buf, &song_wav, WavBitDepth::Int24, sr).unwrap();
        export_wav(&buf, &sourced_fixture, WavBitDepth::Int24, sr).unwrap();

        let expected_sourced_dir = out_dir.join("sourced_零素材新星");
        let log_file = tmp.join("ytdlp.log");
        let mock_ytdlp =
            write_mock_ytdlp_script(&tmp, &sourced_fixture, &expected_sourced_dir, &log_file);

        let pth = tmp.join("trained_zero.pth");
        let idx = tmp.join("trained_zero.index");
        fs::write(&pth, b"RVC_V2_MOCK_PTH").unwrap();
        fs::write(&idx, b"FAISS_MOCK_IDX").unwrap();
        let (url, _srv_handle) = spawn_mock_studio_node(pth, idx);
        NeuralNodeConfig {
            endpoint_url: url,
            api_token: None,
            timeout_secs: 10,
            fallback_policy: FallbackPolicy::StrictStudio,
        }
        .save(&data_dir)
        .unwrap();

        let outcome = execute_autonomous_cover(
            &AutonomousCoverRequest {
                prompt: "让零素材新星唱《星海》".to_string(),
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                output_dir: out_dir.to_string_lossy().into_owned(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                raw_source_paths: Vec::new(),
                allow_online_lookup: false,
                allow_public_sourcing: true,
                sourcing_config: Some(PublicSourcingConfig {
                    ytdlp_bin: Some(mock_ytdlp.to_string_lossy().into_owned()),
                    max_items_per_query: 1,
                    max_total_files: 1,
                    target_duration_secs: 10.0,
                    max_single_item_secs: 300,
                    max_disk_mb: 64,
                    per_query_timeout_secs: 30,
                }),
                allow_auto_train: true,
                train_epochs: Some(50),
                train_poll_interval_ms: Some(10),
                train_max_wait_secs: Some(10),
                pre_dereverb: false,
                run_post_qc: true,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            },
            &data_dir,
        )
        .unwrap();

        assert!(outcome.completed);
        assert_eq!(outcome.executed_tier, HuntTier::L3AutonomousSourcingAndTrain);
        let src_out = outcome.sourcing_outcome.as_ref().expect("sourcing_outcome present");
        assert_eq!(src_out.downloaded_files.len(), 1);
        assert!(outcome.curation_outcome.is_some());
        assert!(outcome.train_job.is_some());
        assert!(outcome.registered_asset.is_some());
        assert!(outcome.master_mix_path.as_ref().is_some_and(|p| Path::new(p).is_file()));
        assert!(outcome
            .steps
            .iter()
            .any(|s| s.stage == "l3_public_sourcing" && s.status == AutonomousStageStatus::Completed));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn l1_community_download_streams_pth_index_verifies_sha256_and_promotes_to_vault() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let pth_payload = b"VEORA_RVC_V2_48K_CHECKPOINT_MOCK_BYTES_0123456789".to_vec();
        let idx_payload = b"VEORA_FAISS_INDEX_MOCK_BYTES_ABCDEF".to_vec();
        let expected_pth_sha = hex_encode_lower(&Sha256::digest(&pth_payload));
        let expected_idx_sha = hex_encode_lower(&Sha256::digest(&idx_payload));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let pth_clone = pth_payload.clone();
        let idx_clone = idx_payload.clone();

        let srv = thread::spawn(move || {
            for _ in 0..3 {
                let Ok((mut stream, _)) = listener.accept() else { break };
                let mut req_buf = [0u8; 2048];
                let n = stream.read(&mut req_buf).unwrap_or(0);
                let req_str = String::from_utf8_lossy(&req_buf[..n]);
                let first_line = req_str.lines().next().unwrap_or("");
                let (ct, body): (&str, Vec<u8>) = if first_line.contains("/api/models/testowner/kokoro-rvc") {
                    (
                        "application/json",
                        br#"{"siblings":[{"rfilename":"../evil.pth"},{"rfilename":"G_1000.pth"},{"rfilename":"weights/kokoro_v2.pth"},{"rfilename":"added_kokoro.index"}]}"#.to_vec(),
                    )
                } else if first_line.contains("/resolve/main/weights/kokoro_v2.pth") {
                    ("application/octet-stream", pth_clone.clone())
                } else if first_line.contains("/resolve/main/added_kokoro.index") {
                    ("application/octet-stream", idx_clone.clone())
                } else {
                    ("text/plain", b"not found".to_vec())
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.write_all(&body);
            }
        });

        let tmp = std::env::temp_dir().join(format!("veora_comm_dl_{}", Uuid::new_v4()));
        let outcome = download_community_rvc_model(
            &CommunityDownloadRequest {
                repo_id: "testowner/kokoro-rvc".to_string(),
                character_name: "弦卷心".to_string(),
                aliases: vec!["Kokoro".to_string()],
                base_url: Some(format!("http://{addr}")),
                max_file_size_mb: 16,
                timeout_secs: 15,
            },
            &tmp,
        )
        .unwrap();

        let _ = srv.join();
        assert_eq!(outcome.model_bytes, pth_payload.len() as u64);
        assert_eq!(outcome.model_sha256, expected_pth_sha);
        assert!(outcome.model_path.ends_with("kokoro_v2.pth"), "must prefer inference .pth over G_1000.pth & skip ../evil.pth");
        assert_eq!(outcome.index_sha256.as_deref(), Some(expected_idx_sha.as_str()));
        assert_eq!(outcome.registered_asset.model_tier, ModelTier::StudioRvcV2);

        // Verify immediate L1 Local Vault hit on subsequent hunt
        let plan = hunt_voice_waterfall(
            &VoiceHuntRequest {
                prompt: "让Kokoro唱《Idol》".to_string(),
                character_override: None,
                song_override: None,
                reference_clip_path: None,
                allow_online_lookup: false,
            },
            &tmp,
        )
        .unwrap();
        assert_eq!(plan.selected_tier, HuntTier::L1LocalVaultHit);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_community_download_blocks_path_traversal_and_insecure_urls() {
        let tmp = std::env::temp_dir().join(format!("veora_comm_rt_{}", Uuid::new_v4()));
        assert!(validate_hf_repo_id("../etc/passwd").is_err());
        assert!(validate_hf_repo_id("owner/repo/extra").is_err());
        assert!(validate_hf_repo_id("owner/..").is_err());
        assert!(validate_hf_repo_id("owner/repo;rm -rf /").is_err());
        assert!(validate_hf_sibling_path("../../evil.pth").is_none());
        assert!(validate_hf_sibling_path("/abs/evil.pth").is_none());
        assert!(validate_hf_sibling_path("ok/model.pth").is_some());

        let err = download_community_rvc_model(
            &CommunityDownloadRequest {
                repo_id: "valid/repo".to_string(),
                character_name: "Test".to_string(),
                aliases: vec![],
                base_url: Some("http://evil.example.com".to_string()),
                max_file_size_mb: 16,
                timeout_secs: 10,
            },
            &tmp,
        )
        .expect_err("non-HTTPS non-loopback base_url must be rejected");
        assert!(err.to_string().contains("insecure"));
        // Red-team: spoofed loopback-prefix hostnames must also be rejected
        assert!(!is_safe_community_base_url("http://localhost.evil.com"));
        assert!(!is_safe_community_base_url("http://127.0.0.1.evil.com"));
        assert!(is_safe_community_base_url("http://127.0.0.1:8080"));
        assert!(is_safe_community_base_url("https://huggingface.co"));

        // Red-team: oversized streaming download must abort cleanly and leave zero .part files
        use std::io::Write;
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req_buf = [0u8; 512];
                let _ = std::io::Read::read(&mut stream, &mut req_buf);
                let payload = vec![0xABu8; 4096];
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    payload.len()
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&payload);
            }
        });
        fs::create_dir_all(&tmp).unwrap();
        let dest = tmp.join("oversized.pth");
        let over_err = stream_download_with_sha256(
            &format!("http://{addr}/oversized.pth"),
            &dest,
            512,
            10,
        )
        .expect_err("payload > max_bytes must fail");
        let _ = server.join();
        assert!(!over_err.to_string().is_empty());
        assert!(!dest.exists());
        let leftover_parts: Vec<_> = fs::read_dir(&tmp)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".part."))
            .collect();
        assert!(leftover_parts.is_empty(), "RAII PartFileGuard must clean up .part files");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn autonomous_cover_with_progress_emits_ordered_stage_events() {
        let tmp = std::env::temp_dir().join(format!("veora_prog_evt_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let song_path = tmp.join("song.wav");
        let sr = 48_000u32;
        let buf = AudioBuffer::zeros(sr, 2, (sr / 4) as usize).unwrap();
        export_wav(&buf, &song_path, WavBitDepth::Int24, sr).unwrap();

        let out_dir = tmp.join("out");
        let req = AutonomousCoverRequest {
            prompt: "让未入库角色唱《TestSong》".to_string(),
            song_audio_path: song_path.to_string_lossy().into_owned(),
            output_dir: out_dir.to_string_lossy().into_owned(),
            character_override: None,
            song_override: None,
            reference_clip_path: None,
            raw_source_paths: vec![],
            allow_online_lookup: false,
            allow_public_sourcing: false,
            sourcing_config: None,
            allow_auto_train: false,
            train_epochs: None,
            pre_dereverb: false,
            run_post_qc: true,
            harmony_mode: StudioHarmonyMode::Off,
            harmony_gain_db: -9.0,
            breath_control: 0.0,
            comp_amount: 0.35,
            plosive_guard: 0.0,
            deesser_amount: 0.35,
            vocal_deharsh: 0.0,
            vocal_tuner: 0.0,
            vocal_formant_shift: 0.0,
            auto_formant_guard: true,
            mix_profile: StudioMixProfile::Custom,
            train_poll_interval_ms: None,
            train_max_wait_secs: None,
        };

        let mut events = Vec::new();
        let outcome = execute_autonomous_cover_with_progress(&req, &tmp, |e| {
            events.push(e.clone());
        })
        .unwrap();

        assert!(!outcome.completed);
        assert!(events.len() >= 4, "expected at least 4 live events, got {}", events.len());
        assert_eq!(events[0].mode, "mode3_autonomous");
        assert_eq!(events[0].stage, "voice_hunt_waterfall");
        assert_eq!(events[0].status, "running");
        assert!(events.iter().any(|e| e.stage == "voice_hunt_waterfall" && e.status == "completed"));
        assert!(events.iter().any(|e| e.stage == "neural_node_probe" && e.status == "degraded"));
        for w in events.windows(2) {
            assert!(
                w[1].progress >= w[0].progress,
                "progress must be monotonic: {} -> {}",
                w[0].progress,
                w[1].progress
            );
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vault_health_inspect_update_and_remove_lifecycle() {
        let tmp = std::env::temp_dir().join(format!("veora_vault_mgr_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let pth = tmp.join("kokoro_48k.pth");
        let idx = tmp.join("kokoro_48k.index");
        fs::write(&pth, b"VEORA_RVC_V2_MOCK_WEIGHTS_48K").unwrap();
        fs::write(&idx, b"FAISS_IDX_DATA").unwrap();

        let mut vault = CharacterAssetVault::load(&tmp).unwrap();
        let card = vault.register_asset(RegisterAssetInput {
            character_name: "弦卷心".to_string(),
            aliases: vec!["Kokoro".to_string()],
            model_tier: ModelTier::StudioRvcV2,
            model_path: pth.to_string_lossy().into_owned(),
            index_path: Some(idx.to_string_lossy().into_owned()),
            sample_preview_path: None,
            source_origin: "unit-test".to_string(),
        });
        vault.save(&tmp).unwrap();

        let health = vault.inspect_health(true);
        assert_eq!(health.total_assets, 1);
        assert_eq!(health.healthy_assets, 1);
        assert_eq!(health.broken_assets, 0);
        let item = &health.items[0];
        assert!(item.healthy);
        assert!(item.model_exists);
        assert_eq!(item.index_exists, Some(true));
        assert_eq!(item.model_size_bytes, 29);
        assert_eq!(item.model_sha256.as_deref().map(str::len), Some(64));

        // Update name & deduplicate aliases cleanly.
        let updated = vault
            .update_asset(
                &card.asset_id,
                UpdateAssetInput {
                    character_name: Some("  弦卷心 (48k)  ".to_string()),
                    aliases: Some(vec![
                        "Kokoro".to_string(),
                        "kokoro".to_string(),
                        " 心心 ".to_string(),
                        "".to_string(),
                    ]),
                    model_path: None,
                    index_path: None,
                    vocal_range: None,
                },
            )
            .unwrap();
        assert_eq!(updated.character_name, "弦卷心 (48k)");
        assert_eq!(updated.aliases, vec!["Kokoro".to_string(), "心心".to_string()]);

        // Remove .index on disk -> health inspector must detect broken index immediately.
        fs::remove_file(&idx).unwrap();
        let broken = vault.inspect_health(false);
        assert_eq!(broken.healthy_assets, 0);
        assert_eq!(broken.broken_assets, 1);
        assert!(!broken.items[0].healthy);
        assert_eq!(broken.items[0].index_exists, Some(false));
        assert!(!broken.items[0].issues.is_empty());

        // Clear index_path via empty string -> asset recovers to healthy.
        vault
            .update_asset(
                &card.asset_id,
                UpdateAssetInput {
                    index_path: Some("".to_string()),
                    ..Default::default()
                },
            )
            .unwrap();
        let recovered = vault.inspect_health(false);
        assert_eq!(recovered.healthy_assets, 1);
        assert_eq!(recovered.items[0].index_path, None);

        // Remove from Vault registry must NEVER delete the underlying .pth file on disk.
        let removed = vault.remove_asset(&card.asset_id).unwrap();
        assert_eq!(removed.asset_id, card.asset_id);
        vault.save(&tmp).unwrap();
        let reloaded = CharacterAssetVault::load(&tmp).unwrap();
        assert!(reloaded.assets.is_empty());
        assert!(pth.is_file(), "remove_asset must never delete model files on disk");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vault_health_flags_missing_and_zero_byte_models() {
        let tmp = std::env::temp_dir().join(format!("veora_vault_zero_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let empty_pth = tmp.join("empty.pth");
        fs::write(&empty_pth, b"").unwrap();

        let mut vault = CharacterAssetVault::default();
        vault.register_asset(RegisterAssetInput {
            character_name: "EmptyModel".to_string(),
            aliases: vec![],
            model_tier: ModelTier::StudioRvcV2,
            model_path: empty_pth.to_string_lossy().into_owned(),
            index_path: None,
            sample_preview_path: None,
            source_origin: "unit-test".to_string(),
        });
        vault.register_asset(RegisterAssetInput {
            character_name: "MissingModel".to_string(),
            aliases: vec![],
            model_tier: ModelTier::StudioRvcV2,
            model_path: tmp.join("does_not_exist.pth").to_string_lossy().into_owned(),
            index_path: None,
            sample_preview_path: None,
            source_origin: "unit-test".to_string(),
        });

        let report = vault.inspect_health(true);
        assert_eq!(report.total_assets, 2);
        assert_eq!(report.healthy_assets, 0);
        assert_eq!(report.broken_assets, 2);
        assert!(report.items[0].model_exists);
        assert!(!report.items[0].healthy);
        assert!(!report.items[1].model_exists);
        assert_eq!(report.items[1].model_sha256, None);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn vocal_range_auto_tagging_and_transpose_recommendation_work_accurately() {
        let tmp = std::env::temp_dir().join(format!("veora_vault_range_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        // Synthesize a 1.5s soprano-range vocal (A4=440Hz, MIDI 69) and save as WAV.
        let sr = 48_000u32;
        let n = (1.5 * sr as f32) as usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin())
            .collect();
        let buf = AudioBuffer::from_planar(sr, vec![samples]).unwrap();
        let ref_wav = tmp.join("soprano_ref.wav");
        export_wav(&buf, &ref_wav, WavBitDepth::Int24, sr).unwrap();

        let pth = tmp.join("kokoro.pth");
        fs::write(&pth, b"mock-rvc").unwrap();

        let mut vault = CharacterAssetVault::default();
        let card = vault.register_asset(RegisterAssetInput {
            character_name: "Kokoro".to_string(),
            aliases: vec!["弦卷心".to_string()],
            model_tier: ModelTier::StudioRvcV2,
            model_path: pth.to_string_lossy().into_owned(),
            index_path: None,
            sample_preview_path: None,
            source_origin: "unit-test".to_string(),
        });
        assert!(card.vocal_range.is_none());

        let tagged = vault.auto_tag_asset_range(&card.asset_id, &ref_wav).unwrap();
        let vr = tagged.vocal_range.as_ref().expect("vocal_range should be populated");
        assert!((vr.median_midi - 69.0).abs() < 0.8, "got {}", vr.median_midi);
        assert_eq!(vr.tessitura_class, "soprano");
        assert!(vr.range_label.contains("A4"));

        // Persist and reload to verify JSON roundtrip.
        vault.save(&tmp).unwrap();
        let reloaded = CharacterAssetVault::load(&tmp).unwrap();
        assert_eq!(
            reloaded.assets[0].vocal_range.as_ref().unwrap().tessitura_class,
            "soprano"
        );

        // Smart transpose recommendation clamps to [-12, 12] and handles NaN safely.
        assert_eq!(recommend_transpose_semitones(57.0, 69.0), 12);
        assert_eq!(recommend_transpose_semitones(40.0, 69.0), 12);
        assert_eq!(recommend_transpose_semitones(72.0, 69.0), -3);
        assert_eq!(recommend_transpose_semitones(f32::NAN, 69.0), 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn batch_cover_queue_isolates_failures_and_respects_cancellation() {
        let tmp = std::env::temp_dir().join(format!("veora_batch_q_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let out_root = tmp.join("batch_out");

        let req = BatchCoverQueueRequest {
            items: vec![
                BatchCoverQueueItem {
                    prompt: "让弦卷心唱《Missing1》".to_string(),
                    song_audio_path: tmp.join("missing_1.wav").to_string_lossy().into_owned(),
                    character_override: None,
                    song_override: None,
                },
                BatchCoverQueueItem {
                    prompt: "让弦卷心唱《Missing2》".to_string(),
                    song_audio_path: tmp.join("missing_2.wav").to_string_lossy().into_owned(),
                    character_override: None,
                    song_override: None,
                },
            ],
            output_root_dir: out_root.to_string_lossy().into_owned(),
            allow_online_lookup: false,
            allow_public_sourcing: false,
            allow_auto_train: false,
            pre_dereverb: false,
            export_preset: None,
            export_format: None,
            skip_completed: false,
        };

        // Without cancel: both items are attempted and failures are cleanly isolated.
        let res = execute_batch_cover_queue_with_progress(&req, &tmp, None, |_| {}).unwrap();
        assert_eq!(res.total_items, 2);
        assert_eq!(res.succeeded_items, 0);
        assert_eq!(res.failed_items, 2);
        assert!(!res.cancelled);
        assert_eq!(res.items.len(), 2);
        assert!(res.items[0].error.is_some());
        assert!(res.items[1].error.is_some());

        // With cancel flag already set: stops immediately before item 0.
        let cancel = AtomicBool::new(true);
        let res_cancel =
            execute_batch_cover_queue_with_progress(&req, &tmp, Some(&cancel), |_| {}).unwrap();
        assert!(res_cancel.cancelled);
        assert_eq!(res_cancel.items.len(), 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn batch_cover_queue_rejects_oversized_and_sanitizes_extreme_slugs_and_nan_range() {
        let tmp = std::env::temp_dir().join(format!("veora_batch_guard_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();

        // 1) NaN/Inf-poisoned vocal buffer must safely return None without panicking.
        let mut bad_samples = vec![f32::NAN; 4096];
        bad_samples[1] = f32::INFINITY;
        bad_samples[2] = f32::NEG_INFINITY;
        let bad = AudioBuffer::from_planar(48_000, vec![bad_samples]).unwrap();
        assert!(analyze_vocal_range_buffer(&bad).is_none());

        // 2) sanitize_slug caps extreme lengths and collapses punctuation-only strings.
        let long_slug = sanitize_slug(&"a".repeat(400));
        assert_eq!(long_slug.len(), 48);
        assert_eq!(sanitize_slug("///...***   "), "target_voice");

        // 3) Oversized batch queue (> MAX_BATCH_COVER_QUEUE_ITEMS) fails closed.
        let oversized = BatchCoverQueueRequest {
            items: (0..=MAX_BATCH_COVER_QUEUE_ITEMS)
                .map(|i| BatchCoverQueueItem {
                    prompt: format!("让弦卷心唱《Song{i}》"),
                    song_audio_path: tmp.join(format!("s{i}.wav")).to_string_lossy().into_owned(),
                    character_override: None,
                    song_override: None,
                })
                .collect(),
            output_root_dir: tmp.join("out").to_string_lossy().into_owned(),
            allow_online_lookup: false,
            allow_public_sourcing: false,
            allow_auto_train: false,
            pre_dereverb: false,
            export_preset: None,
            export_format: None,
            skip_completed: false,
        };
        let err = execute_batch_cover_queue_with_progress(&oversized, &tmp, None, |_| {})
            .expect_err("oversized batch queue must be rejected");
        assert!(err.to_string().contains("exceeds maximum"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn batch_cover_queue_resume_skips_completed_and_retries_failed_or_cancelled() {
        let tmp = std::env::temp_dir().join(format!("veora_batch_resume_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let out_root = tmp.join("batch_out");

        let song1 = tmp.join("song_one.wav");
        let song2 = tmp.join("song_two.wav");
        let item1_dir = out_root.join("01_song_one");
        fs::create_dir_all(&item1_dir).unwrap();
        let fake_master = item1_dir.join("master_export.flac");
        fs::write(&fake_master, b"fLaC_verified_master_bytes").unwrap();
        write_batch_item_checkpoint(
            &item1_dir,
            &song1.to_string_lossy(),
            &fake_master.to_string_lossy(),
            None,
            None,
        );

        let req = BatchCoverQueueRequest {
            items: vec![
                BatchCoverQueueItem {
                    prompt: "让弦卷心唱《Song1》".to_string(),
                    song_audio_path: song1.to_string_lossy().into_owned(),
                    character_override: None,
                    song_override: None,
                },
                BatchCoverQueueItem {
                    prompt: "让弦卷心唱《Song2》".to_string(),
                    song_audio_path: song2.to_string_lossy().into_owned(),
                    character_override: None,
                    song_override: None,
                },
            ],
            output_root_dir: out_root.to_string_lossy().into_owned(),
            allow_online_lookup: false,
            allow_public_sourcing: false,
            allow_auto_train: false,
            pre_dereverb: false,
            export_preset: None,
            export_format: None,
            skip_completed: true,
        };

        // Item 0 has a valid checkpoint + non-empty output so it must be skipped in 0ms;
        // Item 1 has no checkpoint and missing audio so it fails cleanly without disturbing Item 0.
        let res = execute_batch_cover_queue_with_progress(&req, &tmp, None, |_| {}).unwrap();
        assert_eq!(res.total_items, 2);
        assert_eq!(res.succeeded_items, 1);
        assert_eq!(res.skipped_items, 1);
        assert_eq!(res.failed_items, 1);
        assert!(!res.cancelled);
        assert!(res.items[0].succeeded && res.items[0].skipped);
        assert_eq!(
            res.items[0].exported_master_path.as_deref(),
            Some(fake_master.to_string_lossy().as_ref())
        );
        assert!(!res.items[1].succeeded && !res.items[1].skipped);

        // If the checkpointed master file was deleted, resume must NOT blindly skip it.
        fs::remove_file(&fake_master).unwrap();
        assert!(
            try_load_completed_batch_item(&item1_dir, &song1.to_string_lossy(), None, None)
                .is_none()
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn red_team_batch_checkpoint_blocks_traversal_and_preset_mismatch() {
        let tmp = std::env::temp_dir().join(format!("veora_batch_ckpt_rt_{}", Uuid::new_v4()));
        let item_dir = tmp.join("01_song");
        fs::create_dir_all(&item_dir).unwrap();
        let outside_file = tmp.join("unrelated_secret.wav");
        fs::write(&outside_file, b"RIFF_OUTSIDE_DATA").unwrap();
        let inside_file = item_dir.join("master_export.flac");
        fs::write(&inside_file, b"fLaC_INSIDE_DATA").unwrap();

        // 1) Checkpoint pointing outside item_dir must be rejected even if the file exists.
        write_batch_item_checkpoint(
            &item_dir,
            "/tmp/song.wav",
            &outside_file.to_string_lossy(),
            Some(LoudnessPreset::Spotify),
            Some(ExportBitDepth::Flac24),
        );
        assert!(try_load_completed_batch_item(
            &item_dir,
            "/tmp/song.wav",
            Some(LoudnessPreset::Spotify),
            Some(ExportBitDepth::Flac24),
        )
        .is_none());

        // 2) Valid inside-dir checkpoint matches exact preset/format, but rejects mismatched preset.
        write_batch_item_checkpoint(
            &item_dir,
            "/tmp/song.wav",
            &inside_file.to_string_lossy(),
            Some(LoudnessPreset::Spotify),
            Some(ExportBitDepth::Flac24),
        );
        assert!(try_load_completed_batch_item(
            &item_dir,
            "/tmp/song.wav",
            Some(LoudnessPreset::Spotify),
            Some(ExportBitDepth::Flac24),
        )
        .is_some());
        assert!(try_load_completed_batch_item(
            &item_dir,
            "/tmp/song.wav",
            Some(LoudnessPreset::AppleMusic),
            Some(ExportBitDepth::Flac24),
        )
        .is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn duet_phrase_router_alternates_verses_and_blends_chorus_smoothly() {
        let sr = INTERNAL_SAMPLE_RATE;
        // 12 s synthetic guide vocal: quiet verse (0-3s), quiet verse (3-6s), loud chorus (6-12s)
        let n = sr as usize * 12;
        let mut a_sig = vec![0.0_f32; n];
        let mut b_sig = vec![0.0_f32; n];
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let amp = if t < 6.0 { 0.14 } else { 0.45 };
            a_sig[i] = amp * (2.0 * std::f32::consts::PI * 330.0 * t).sin();
            b_sig[i] = amp * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        }
        let buf_a = AudioBuffer::from_planar(sr, vec![a_sig.clone(), a_sig]).unwrap();
        let buf_b = AudioBuffer::from_planar(sr, vec![b_sig.clone(), b_sig]).unwrap();

        let plan = plan_duet_phrases(&buf_a, DuetRoutingMode::AlternatingPhrases, 0.65);
        assert!(plan.segments.len() >= 3);
        assert!(plan.lead_a_sec > 0.0);
        assert!(plan.lead_b_sec > 0.0);
        assert!(plan.both_duet_sec > 0.0);

        let duet = compose_duet_vocal_buffer(&buf_a, &buf_b, &plan, 0.45, 0.0, 45.0).unwrap();
        assert_eq!(duet.num_frames(), n);
        assert_eq!(duet.channels.len(), 2);
        assert!(duet.channels[0].iter().all(|s| s.is_finite()));
        assert!(duet.channels[1].iter().all(|s| s.is_finite()));

        // During BothDuet chorus, pan width creates measurable L/R difference.
        if let Some(ch_seg) = plan.segments.iter().find(|s| s.role == DuetVoiceRole::BothDuet) {
            let mid = ((ch_seg.start_sec + ch_seg.end_sec) * 0.5 * sr as f64) as usize;
            let win = (mid + 2048).min(n);
            let diff: f32 = duet.channels[0][mid..win]
                .iter()
                .zip(duet.channels[1][mid..win].iter())
                .map(|(l, r)| (l - r).abs())
                .sum();
            assert!(diff > 1.0, "expected stereo pan separation during BothDuet chorus");
        }
    }

    #[test]
    fn duet_phrase_router_handles_strict_alternate_and_nan_poisoned_stems() {
        let sr = INTERNAL_SAMPLE_RATE;
        let n = sr as usize * 8;
        let mut a = vec![0.2_f32; n];
        let mut b = vec![-0.2_f32; n];
        a[10] = f32::NAN;
        a[20] = f32::INFINITY;
        b[15] = f32::NEG_INFINITY;
        let buf_a = AudioBuffer::from_planar(sr, vec![a]).unwrap();
        let buf_b = AudioBuffer::from_planar(sr, vec![b]).unwrap();

        let plan = plan_duet_phrases(&buf_a, DuetRoutingMode::StrictAlternate, 0.70);
        assert_eq!(plan.both_duet_sec, 0.0);
        assert!(plan.segments.windows(2).all(|w| w[0].role != w[1].role));

        let out = compose_duet_vocal_buffer(&buf_a, &buf_b, &plan, f32::NAN, f32::INFINITY, f32::NAN)
            .unwrap();
        assert_eq!(out.num_frames(), n);
        assert!(out.channels[0].iter().all(|s| s.is_finite()));
        assert!(out.channels[1].iter().all(|s| s.is_finite()));
    }

    #[test]
    fn autonomous_duet_closes_full_single_song_two_character_loop() {
        let tmp = std::env::temp_dir().join(format!("veora_auto_duet_{}", Uuid::new_v4()));
        for name in ["Kokoro_Studio_48k", "Miku_Studio_48k"] {
            let char_dir = tmp.join("models/characters").join(name);
            fs::create_dir_all(&char_dir).unwrap();
            fs::write(char_dir.join(format!("{name}.pth")), b"dummy_pth").unwrap();
            fs::write(char_dir.join(format!("{name}.index")), b"dummy_idx").unwrap();
        }
        let song_wav = tmp.join("duet_song.wav");
        write_test_sine_wav(&song_wav, 330.0, 2.0);

        let (base_url, _seen) =
            spawn_mock_studio_node(tmp.join("unused.pth"), tmp.join("unused.index"));
        let cfg = NeuralNodeConfig {
            endpoint_url: base_url,
            api_token: None,
            timeout_secs: 15,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        cfg.save(&tmp).unwrap();

        let mut progress_vals = Vec::new();
        let outcome = execute_autonomous_duet_with_progress(
            &AutonomousDuetRequest {
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                character_a: "Kokoro".into(),
                character_b: "Miku".into(),
                song_title: Some("Starlight".into()),
                output_dir: tmp.join("duet_out").to_string_lossy().into_owned(),
                transpose_a: Some(2),
                transpose_b: Some(-1),
                mode: DuetRoutingMode::AlternatingPhrases,
                chorus_rank_threshold: 0.70,
                duet_pan_width: 0.35,
                balance_b_db: 0.0,
                crossfade_ms: 45.0,
                master_preset: Some(LoudnessPreset::Spotify),
                master_format: Some(ExportBitDepth::Flac24),
                allow_online_lookup: false,
                lyrics_path: None,
            },
            &tmp,
            |ev| progress_vals.push(ev.progress),
        )
        .unwrap();

        assert!(outcome.cover_a.completed);
        assert!(outcome.cover_b.completed);
        assert_eq!(outcome.cover_a.executed_tier, HuntTier::L1LocalVaultHit);
        assert_eq!(outcome.cover_b.executed_tier, HuntTier::L1LocalVaultHit);
        assert!(Path::new(&outcome.duet.duet_vocal_path).is_file());
        assert!(Path::new(outcome.duet.master_mix_path.as_deref().unwrap()).is_file());
        assert!(outcome.duet.master_qc.is_some());
        assert!(outcome.warnings.is_empty(), "strict studio duet should have 0 warnings: {:?}", outcome.warnings);
        assert!(progress_vals.len() >= 4);
        assert_eq!(*progress_vals.last().unwrap(), 1.0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn autonomous_duet_enforces_strict_studio_and_rejects_empty_characters() {
        let tmp = std::env::temp_dir().join(format!("veora_auto_duet_err_{}", Uuid::new_v4()));
        fs::create_dir_all(&tmp).unwrap();
        let song_wav = tmp.join("song.wav");
        write_test_sine_wav(&song_wav, 261.63, 1.0);

        // 1) Empty / control-char-only character name rejected immediately
        let empty_err = execute_autonomous_duet(
            &AutonomousDuetRequest {
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                character_a: " \r\n\0 ".into(),
                character_b: "Miku".into(),
                song_title: None,
                output_dir: tmp.join("out_empty").to_string_lossy().into_owned(),
                transpose_a: None,
                transpose_b: None,
                mode: DuetRoutingMode::AlternatingPhrases,
                chorus_rank_threshold: 0.70,
                duet_pan_width: 0.35,
                balance_b_db: 0.0,
                crossfade_ms: 45.0,
                master_preset: None,
                master_format: None,
                allow_online_lookup: false,
                lyrics_path: None,
            },
            &tmp,
        );
        assert!(empty_err.is_err());

        // 2) Offline neural node under StrictStudio must fail closed cleanly (no silent DSP cover)
        let cfg = NeuralNodeConfig {
            endpoint_url: "http://127.0.0.1:9".into(),
            api_token: None,
            timeout_secs: 2,
            fallback_policy: FallbackPolicy::StrictStudio,
        };
        cfg.save(&tmp).unwrap();
        let strict_err = execute_autonomous_duet(
            &AutonomousDuetRequest {
                song_audio_path: song_wav.to_string_lossy().into_owned(),
                character_a: "Kokoro".into(),
                character_b: "Miku".into(),
                song_title: None,
                output_dir: tmp.join("out_strict").to_string_lossy().into_owned(),
                transpose_a: None,
                transpose_b: None,
                mode: DuetRoutingMode::AlternatingPhrases,
                chorus_rank_threshold: 0.70,
                duet_pan_width: 0.35,
                balance_b_db: 0.0,
                crossfade_ms: 45.0,
                master_preset: None,
                master_format: None,
                allow_online_lookup: false,
                lyrics_path: None,
            },
            &tmp,
        );
        assert!(strict_err.is_err(), "StrictStudio with offline node must fail closed");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn duet_phrase_router_from_lyrics_honors_speaker_tags_and_attaches_text() {
        let sr = INTERNAL_SAMPLE_RATE;
        let n = sr as usize * 10;
        let buf_a = AudioBuffer::from_planar(sr, vec![vec![0.25_f32; n]]).unwrap();
        let lrc = "\
[00:01.00][A] 第一句由A唱
[00:04.00][B] 第二句由B唱
[00:07.00][合] 第三句副歌合唱
";
        let parsed = crate::lyrics::parse_lyrics_text(lrc, Some(10.0)).unwrap();
        let plan = plan_duet_phrases_from_lyrics(
            &buf_a,
            &parsed,
            DuetRoutingMode::AlternatingPhrases,
            0.70,
        );
        let tagged: Vec<&DuetSegment> = plan
            .segments
            .iter()
            .filter(|s| s.lyric_text.is_some())
            .collect();
        assert_eq!(tagged.len(), 3);
        assert_eq!(tagged[0].role, DuetVoiceRole::LeadA);
        assert_eq!(tagged[0].lyric_text.as_deref(), Some("第一句由A唱"));
        assert_eq!(tagged[1].role, DuetVoiceRole::LeadB);
        assert_eq!(tagged[1].lyric_text.as_deref(), Some("第二句由B唱"));
        assert_eq!(tagged[2].role, DuetVoiceRole::BothDuet);
        assert!(tagged[2].is_chorus);
        assert_eq!(tagged[2].lyric_text.as_deref(), Some("第三句副歌合唱"));
    }
}
