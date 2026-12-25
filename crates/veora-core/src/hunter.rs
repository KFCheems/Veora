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

use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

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
        let tmp = data_dir.join(format!(".character_assets.tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec_pretty(self)?;
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &p)?;
        Ok(p)
    }

    /// Upsert a character asset card (by `model_path`) so trained or imported models auto-promote to L1.
    pub fn register_asset(&mut self, input: RegisterAssetInput) -> CharacterAssetCard {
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
        };
        self.assets.push(card.clone());
        card
    }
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
}
