//! Zero-dependency pure-Rust LRC & SRT lyric/subtitle parser with speaker role tags
//! (`[A]`, `[B]`, `[合]`/`[All]`/`[Both]`) and Mode 1 vocal QC defect binding.

use std::fs;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use veora_dsp::VocalDefect;

use crate::CoreError;

/// Maximum lyric file size accepted (2 MiB) to prevent accidental binary file ingestion or OOM.
pub const MAX_LYRICS_FILE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum number of parsed lyric lines retained.
pub const MAX_LYRIC_LINES: usize = 4096;
/// Maximum fallback search radius (seconds) when matching a vocal defect in a breath gap to a lyric line.
const DEFECT_NEAREST_LINE_RADIUS_SEC: f64 = 1.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LyricFormat {
    Lrc,
    Srt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LyricSpeakerTag {
    LeadA,
    LeadB,
    BothDuet,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricLine {
    pub index: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub text: String,
    #[serde(default)]
    pub speaker_tag: Option<LyricSpeakerTag>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedLyrics {
    pub format: LyricFormat,
    pub offset_ms: i64,
    pub duration_sec: f64,
    pub has_speaker_tags: bool,
    pub lines: Vec<LyricLine>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnnotatedDefect {
    pub defect: VocalDefect,
    #[serde(default)]
    pub lyric_index: Option<usize>,
    #[serde(default)]
    pub lyric_text: Option<String>,
    #[serde(default)]
    pub lyric_start_sec: Option<f64>,
    #[serde(default)]
    pub lyric_end_sec: Option<f64>,
}

fn sanitize_lyric_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        if ch == '<' {
            in_tag = true;
            continue;
        }
        if ch == '>' && in_tag {
            in_tag = false;
            continue;
        }
        if in_tag {
            continue;
        }
        if ch == '\0' || (ch.is_control() && ch != '\t') {
            continue;
        }
        out.push(if ch == '\t' { ' ' } else { ch });
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Extract an optional leading duet speaker role tag (`[A]`, `[B]`, `[合]`, `[合唱]`, `[All]`,
/// `[Both]`, `A:`, `B:`, `合:`) and return `(tag, remaining_text)`.
pub(crate) fn extract_speaker_tag(text: &str) -> (Option<LyricSpeakerTag>, String) {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(close_idx) = rest.find(']') {
            let tag_raw = rest[..close_idx].trim();
            let tag_lower = tag_raw.to_ascii_lowercase();
            let parsed = match tag_lower.as_str() {
                "a" | "lead_a" | "leada" | "singer_a" | "1" => Some(LyricSpeakerTag::LeadA),
                "b" | "lead_b" | "leadb" | "singer_b" | "2" => Some(LyricSpeakerTag::LeadB),
                "all" | "both" | "duet" | "chorus" | "ab" => Some(LyricSpeakerTag::BothDuet),
                _ => match tag_raw {
                    "合" | "合唱" | "齐唱" | "全" => Some(LyricSpeakerTag::BothDuet),
                    "甲" | "男" => Some(LyricSpeakerTag::LeadA),
                    "乙" | "女" => Some(LyricSpeakerTag::LeadB),
                    _ => None,
                },
            };
            if parsed.is_some() {
                let rem = rest[close_idx + 1..].trim();
                return (parsed, rem.to_string());
            }
        }
    }

    // Also accept compact colon prefixes: "A:", "B:", "All:", "Both:", "合:", "合唱:"
    for (prefix, tag) in [
        ("A:", LyricSpeakerTag::LeadA),
        ("a:", LyricSpeakerTag::LeadA),
        ("A：", LyricSpeakerTag::LeadA),
        ("B:", LyricSpeakerTag::LeadB),
        ("b:", LyricSpeakerTag::LeadB),
        ("B：", LyricSpeakerTag::LeadB),
        ("All:", LyricSpeakerTag::BothDuet),
        ("all:", LyricSpeakerTag::BothDuet),
        ("Both:", LyricSpeakerTag::BothDuet),
        ("both:", LyricSpeakerTag::BothDuet),
        ("合:", LyricSpeakerTag::BothDuet),
        ("合：", LyricSpeakerTag::BothDuet),
        ("合唱:", LyricSpeakerTag::BothDuet),
        ("合唱：", LyricSpeakerTag::BothDuet),
    ] {
        if let Some(rem) = trimmed.strip_prefix(prefix) {
            return (Some(tag), rem.trim().to_string());
        }
    }

    (None, trimmed.to_string())
}

fn parse_lrc_timestamp(token: &str) -> Option<f64> {
    let token = token.trim();
    let (min_str, sec_str) = token.split_once(':')?;
    if min_str.is_empty() || !min_str.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let minutes: u64 = min_str.parse().ok()?;
    let secs: f64 = sec_str.parse().ok()?;
    if !secs.is_finite() || !(0.0..60.0).contains(&secs) {
        return None;
    }
    let total = minutes as f64 * 60.0 + secs;
    if total.is_finite() && total <= 86_400.0 {
        Some(total)
    } else {
        None
    }
}

fn parse_srt_timestamp(token: &str) -> Option<f64> {
    let token = token.trim().replace(',', ".");
    let mut parts = token.split(':');
    let h_str = parts.next()?;
    let m_str = parts.next()?;
    let s_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let hours: u64 = h_str.trim().parse().ok()?;
    let minutes: u64 = m_str.trim().parse().ok()?;
    let secs: f64 = s_str.trim().parse().ok()?;
    if minutes >= 60 || !secs.is_finite() || !(0.0..60.0).contains(&secs) {
        return None;
    }
    let total = hours as f64 * 3600.0 + minutes as f64 * 60.0 + secs;
    if total.is_finite() && total <= 86_400.0 {
        Some(total)
    } else {
        None
    }
}

fn round_ms(v: f64) -> f64 {
    if v.is_finite() {
        (v.max(0.0) * 1000.0).round() / 1000.0
    } else {
        0.0
    }
}

fn parse_srt(raw: &str, duration_hint_sec: Option<f64>) -> ParsedLyrics {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<LyricLine> = Vec::new();
    let mut has_speaker_tags = false;

    for block in normalized.split("\n\n") {
        if lines.len() >= MAX_LYRIC_LINES {
            break;
        }
        let block_lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if block_lines.is_empty() {
            continue;
        }
        let Some(arrow_pos) = block_lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let timing_line = block_lines[arrow_pos];
        let Some((left, right)) = timing_line.split_once("-->") else {
            continue;
        };
        let right_token = right.split_whitespace().next().unwrap_or("");
        let (Some(start_sec), Some(end_sec)) =
            (parse_srt_timestamp(left), parse_srt_timestamp(right_token))
        else {
            continue;
        };
        if end_sec <= start_sec {
            continue;
        }
        let joined = block_lines[arrow_pos + 1..].join(" ");
        let clean = sanitize_lyric_text(&joined);
        if clean.is_empty() {
            continue;
        }
        let (speaker_tag, text) = extract_speaker_tag(&clean);
        if speaker_tag.is_some() {
            has_speaker_tags = true;
        }
        if text.is_empty() {
            continue;
        }
        lines.push(LyricLine {
            index: 0,
            start_sec: round_ms(start_sec),
            end_sec: round_ms(end_sec),
            text,
            speaker_tag,
        });
    }

    lines.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
    for (idx, line) in lines.iter_mut().enumerate() {
        line.index = idx;
    }

    let last_end = lines.last().map(|l| l.end_sec).unwrap_or(0.0);
    let duration_sec = duration_hint_sec
        .filter(|d| d.is_finite() && *d > 0.0)
        .map(|d| d.max(last_end))
        .unwrap_or(last_end);

    ParsedLyrics {
        format: LyricFormat::Srt,
        offset_ms: 0,
        duration_sec: round_ms(duration_sec),
        has_speaker_tags,
        lines,
    }
}

fn parse_lrc(raw: &str, duration_hint_sec: Option<f64>) -> ParsedLyrics {
    let mut offset_ms: i64 = 0;
    let mut raw_entries: Vec<(f64, Option<LyricSpeakerTag>, String)> = Vec::new();
    let mut has_speaker_tags = false;

    for raw_line in raw.lines() {
        let mut cursor = raw_line.trim();
        if cursor.is_empty() {
            continue;
        }

        // Check [offset:+/-ms] tag.
        if let Some(inner) = cursor
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
        {
            if let Some(val) = inner
                .strip_prefix("offset:")
                .or_else(|| inner.strip_prefix("OFFSET:"))
            {
                if let Ok(parsed) = val.trim().parse::<i64>() {
                    offset_ms = parsed.clamp(-60_000, 60_000);
                }
                continue;
            }
        }

        let mut timestamps: Vec<f64> = Vec::new();
        while let Some(rest) = cursor.strip_prefix('[') {
            let Some(close_idx) = rest.find(']') else {
                break;
            };
            let token = &rest[..close_idx];
            if let Some(ts) = parse_lrc_timestamp(token) {
                timestamps.push(ts);
                cursor = rest[close_idx + 1..].trim_start();
            } else {
                // Non-timestamp bracket (e.g. [A] speaker tag or metadata [ti:...]) — stop scanning timestamps.
                break;
            }
        }

        if timestamps.is_empty() {
            continue;
        }

        let clean = sanitize_lyric_text(cursor);
        if clean.is_empty() {
            continue;
        }
        let (speaker_tag, text) = extract_speaker_tag(&clean);
        if speaker_tag.is_some() {
            has_speaker_tags = true;
        }
        if text.is_empty() {
            continue;
        }

        for ts in timestamps {
            if raw_entries.len() >= MAX_LYRIC_LINES {
                break;
            }
            raw_entries.push((ts, speaker_tag, text.clone()));
        }
    }

    let offset_sec = offset_ms as f64 / 1000.0;
    for entry in &mut raw_entries {
        entry.0 = (entry.0 + offset_sec).max(0.0);
    }
    raw_entries.sort_by(|a, b| a.0.total_cmp(&b.0));

    let valid_hint = duration_hint_sec.filter(|d| d.is_finite() && *d > 0.0);
    let mut lines: Vec<LyricLine> = Vec::with_capacity(raw_entries.len());
    for i in 0..raw_entries.len() {
        let (start_sec, speaker_tag, ref text) = raw_entries[i];
        // Look ahead past identical-timestamp bilingual/translation lines to find the true next phrase start.
        let next_distinct_start = raw_entries[i + 1..]
            .iter()
            .map(|e| e.0)
            .find(|&ts| ts > start_sec + 0.05);
        let end_sec = match next_distinct_start {
            Some(ns) => ns,
            None => match valid_hint {
                Some(h) if h > start_sec + 0.1 => h.min(start_sec + 8.0),
                _ => start_sec + 4.0,
            },
        };
        lines.push(LyricLine {
            index: i,
            start_sec: round_ms(start_sec),
            end_sec: round_ms(end_sec),
            text: text.clone(),
            speaker_tag,
        });
    }

    let last_end = lines.last().map(|l| l.end_sec).unwrap_or(0.0);
    let duration_sec = valid_hint.map(|h| h.max(last_end)).unwrap_or(last_end);

    ParsedLyrics {
        format: LyricFormat::Lrc,
        offset_ms,
        duration_sec: round_ms(duration_sec),
        has_speaker_tags,
        lines,
    }
}

/// Auto-detect and parse LRC or SRT lyric/subtitle text into normalized chronological `ParsedLyrics`.
pub fn parse_lyrics_text(
    raw: &str,
    total_duration_hint_sec: Option<f64>,
) -> Result<ParsedLyrics, CoreError> {
    if raw.len() > MAX_LYRICS_FILE_BYTES {
        return Err(CoreError::Other(format!(
            "Lyrics payload exceeds maximum size of {} bytes",
            MAX_LYRICS_FILE_BYTES
        )));
    }
    let stripped = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    let looks_like_srt = stripped.lines().any(|l| l.contains("-->"));
    let parsed = if looks_like_srt {
        parse_srt(stripped, total_duration_hint_sec)
    } else {
        parse_lrc(stripped, total_duration_hint_sec)
    };
    if parsed.lines.is_empty() {
        return Err(CoreError::Other(
            "No valid timed lyric lines found (expected LRC [mm:ss.xx] or SRT hh:mm:ss,mmm --> format)"
                .to_string(),
        ));
    }
    Ok(parsed)
}

fn format_speaker_prefix(tag: Option<LyricSpeakerTag>) -> &'static str {
    match tag {
        Some(LyricSpeakerTag::LeadA) => "[A] ",
        Some(LyricSpeakerTag::LeadB) => "[B] ",
        Some(LyricSpeakerTag::BothDuet) => "[合] ",
        None => "",
    }
}

/// Format [`ParsedLyrics`] into canonical `[mm:ss.xx]` LRC text, preserving duet speaker tags.
pub fn format_parsed_lyrics_as_lrc(parsed: &ParsedLyrics) -> String {
    let mut out = String::new();
    for line in &parsed.lines {
        let secs = if line.start_sec.is_finite() {
            line.start_sec.max(0.0)
        } else {
            0.0
        };
        let total_cs = (secs * 100.0).round() as u64;
        let mins = total_cs / 6000;
        let rem_cs = total_cs % 6000;
        let whole_s = rem_cs / 100;
        let cs = rem_cs % 100;
        let prefix = format_speaker_prefix(line.speaker_tag);
        out.push_str(&format!(
            "[{mins:02}:{whole_s:02}.{cs:02}]{prefix}{}\n",
            line.text
        ));
    }
    out
}

/// Format [`ParsedLyrics`] into canonical SubRip (`.srt`) text, preserving duet speaker tags.
pub fn format_parsed_lyrics_as_srt(parsed: &ParsedLyrics) -> String {
    fn fmt_srt_ts(sec: f64) -> String {
        let s = if sec.is_finite() { sec.max(0.0) } else { 0.0 };
        let total_ms = (s * 1000.0).round() as u64;
        let h = total_ms / 3_600_000;
        let m = (total_ms % 3_600_000) / 60_000;
        let sec_whole = (total_ms % 60_000) / 1000;
        let ms = total_ms % 1000;
        format!("{h:02}:{m:02}:{sec_whole:02},{ms:03}")
    }
    let mut out = String::new();
    for (idx, line) in parsed.lines.iter().enumerate() {
        let start = if line.start_sec.is_finite() {
            line.start_sec.max(0.0)
        } else {
            0.0
        };
        let end = if line.end_sec.is_finite() && line.end_sec > start {
            line.end_sec
        } else {
            start + 0.25
        };
        let prefix = format_speaker_prefix(line.speaker_tag);
        out.push_str(&format!(
            "{}\n{} --> {}\n{prefix}{}\n\n",
            idx + 1,
            fmt_srt_ts(start),
            fmt_srt_ts(end),
            line.text
        ));
    }
    out
}

/// Optional word/token-level time span used to generate exact `\kf` karaoke sweeps in `.ass` subtitles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KaraokeWordSpan {
    pub text: String,
    pub start_sec: f64,
    pub end_sec: f64,
}

/// Style configuration for Advanced SubStation Alpha (`.ass`) karaoke subtitle export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssKaraokeStyleOptions {
    pub title: String,
    pub play_res_x: u32,
    pub play_res_y: u32,
    pub font_name: String,
    pub font_size: u32,
    /// When true (default), emit smooth progressive wipe `{\kf<cs>}` tags; otherwise discrete `{\k<cs>}`.
    pub progressive_fill: bool,
}

impl Default for AssKaraokeStyleOptions {
    fn default() -> Self {
        Self {
            title: "Veora AI Cover".to_string(),
            play_res_x: 1920,
            play_res_y: 1080,
            font_name: "Noto Sans CJK SC".to_string(),
            font_size: 58,
            progressive_fill: true,
        }
    }
}

fn sanitize_ass_field(raw: &str) -> String {
    raw.chars()
        .filter(|&c| c != '\0' && c != '\r' && c != '\n')
        .map(|c| match c {
            '{' => '(',
            '}' => ')',
            '\\' => '/',
            other => other,
        })
        .collect()
}

fn format_ass_timestamp_cs(total_cs: u64) -> String {
    let h = total_cs / 360_000;
    let m = (total_cs % 360_000) / 6_000;
    let s = (total_cs % 6_000) / 100;
    let cs = total_cs % 100;
    format!("{h}:{m:02}:{s:02}.{cs:02}")
}

fn sec_to_ass_cs(sec: f64) -> u64 {
    if sec.is_finite() && sec > 0.0 {
        (sec * 100.0).round() as u64
    } else {
        0
    }
}

fn is_cjk_or_kana_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x30FF // Hiragana & Katakana
            | 0x3400..=0x4DBF // CJK Ext A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xAC00..=0xD7AF // Hangul Syllables
            | 0xF900..=0xFAFF // CJK Compatibility Ideographs
    )
}

/// Split a lyric line into karaoke sweep units: individual CJK/Kana/Hangul glyphs and
/// whitespace-grouped Latin/numeric words so proportional `\kf` wipes feel natural in any language.
fn tokenize_karaoke_units(text: &str) -> Vec<String> {
    let mut units: Vec<String> = Vec::new();
    let mut latin_buf = String::new();
    let flush_latin = |buf: &mut String, out: &mut Vec<String>| {
        if !buf.is_empty() {
            out.push(std::mem::take(buf));
        }
    };
    for c in text.chars() {
        if is_cjk_or_kana_char(c) {
            flush_latin(&mut latin_buf, &mut units);
            units.push(c.to_string());
        } else if c.is_whitespace() {
            if !latin_buf.is_empty() {
                latin_buf.push(' ');
                flush_latin(&mut latin_buf, &mut units);
            } else if let Some(last) = units.last_mut() {
                if !last.ends_with(' ') {
                    last.push(' ');
                }
            }
        } else {
            latin_buf.push(c);
        }
    }
    flush_latin(&mut latin_buf, &mut units);
    units
}

/// Format [`ParsedLyrics`] into a studio-ready Advanced SubStation Alpha (`.ass`) karaoke subtitle
/// script with `\kf` progressive fill tags and color-coded `[A]` / `[B]` / `[合]` duet styles
/// (`Default`, `SingerA`, `SingerB`, `DuetBoth`) for FFmpeg / OBS / Bilibili / YouTube MV rendering.
///
/// When `word_spans` from Local ONNX CTC Forced Alignment are provided, each line emits exact
/// millisecond-derived `\kf` timings per aligned word/token; otherwise it distributes centiseconds
/// proportionally across CJK characters and Latin words.
pub fn format_parsed_lyrics_as_ass(
    parsed: &ParsedLyrics,
    word_spans: Option<&[KaraokeWordSpan]>,
    opts: &AssKaraokeStyleOptions,
) -> String {
    let title = sanitize_ass_field(if opts.title.trim().is_empty() {
        "Veora AI Cover"
    } else {
        opts.title.trim()
    });
    let font = sanitize_ass_field(if opts.font_name.trim().is_empty() {
        "Noto Sans CJK SC"
    } else {
        opts.font_name.trim()
    });
    let res_x = opts.play_res_x.clamp(320, 7680);
    let res_y = opts.play_res_y.clamp(240, 4320);
    let font_size = opts.font_size.clamp(16, 180);
    let k_tag = if opts.progressive_fill { "\\kf" } else { "\\k" };

    // ASS colors use &HAABBGGRR. SecondaryColour is unsung text; PrimaryColour fills during \kf sweep.
    let mut out = format!(
        "[Script Info]\n\
         ; Generated by Veora Studio Karaoke Engine\n\
         Title: {title}\n\
         ScriptType: v4.00+\n\
         WrapStyle: 0\n\
         ScaledBorderAndShadow: yes\n\
         PlayResX: {res_x}\n\
         PlayResY: {res_y}\n\n\
         [V4+ Styles]\n\
         Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
         Style: Default,{font},{font_size},&H00F8D860,&H00FFFFFF,&H00181818,&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,40,40,56,1\n\
         Style: SingerA,{font},{font_size},&H00FCA538,&H00F0F8FF,&H00181818,&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,40,40,56,1\n\
         Style: SingerB,{font},{font_size},&H00B672F4,&H00FFF0F8,&H00181818,&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,40,40,56,1\n\
         Style: DuetBoth,{font},{font_size},&H004BD4FA,&H00FFFCE8,&H00181818,&H80000000,-1,0,0,0,100,100,0,0,1,3,1.5,2,40,40,56,1\n\n\
         [Events]\n\
         Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    );

    let spans = word_spans.unwrap_or(&[]);
    let mut span_cursor = 0usize;

    for line in &parsed.lines {
        let clean_text = sanitize_ass_field(line.text.trim());
        if clean_text.is_empty() {
            continue;
        }
        let start_cs = sec_to_ass_cs(line.start_sec);
        let raw_end_cs = sec_to_ass_cs(line.end_sec);
        let end_cs = if raw_end_cs > start_cs + 10 {
            raw_end_cs
        } else {
            start_cs + 25
        };
        let line_dur_cs = end_cs - start_cs;

        let style = match line.speaker_tag {
            Some(LyricSpeakerTag::LeadA) => "SingerA",
            Some(LyricSpeakerTag::LeadB) => "SingerB",
            Some(LyricSpeakerTag::BothDuet) => "DuetBoth",
            None => "Default",
        };

        // Advance monotonic cursor to first word span potentially overlapping this line.
        while span_cursor < spans.len() {
            let sp = &spans[span_cursor];
            let sp_end = if sp.end_sec.is_finite() {
                sp.end_sec
            } else {
                0.0
            };
            if sp_end + 0.05 < line.start_sec {
                span_cursor += 1;
            } else {
                break;
            }
        }

        let mut matched_spans: Vec<&KaraokeWordSpan> = Vec::new();
        let mut scan = span_cursor;
        while scan < spans.len() {
            let sp = &spans[scan];
            if !sp.start_sec.is_finite() || !sp.end_sec.is_finite() {
                scan += 1;
                continue;
            }
            let mid = 0.5 * (sp.start_sec + sp.end_sec);
            if mid > line.end_sec + 0.05 {
                break;
            }
            if mid >= line.start_sec - 0.05 {
                matched_spans.push(sp);
            }
            scan += 1;
        }
        span_cursor = scan;

        let mut body = String::new();
        if !matched_spans.is_empty() {
            let mut cur_cs = start_cs;
            for sp in matched_spans {
                let tok = sanitize_ass_field(&sp.text);
                if tok.is_empty() {
                    continue;
                }
                let sp_start = sec_to_ass_cs(sp.start_sec).clamp(cur_cs, end_cs);
                let sp_end = sec_to_ass_cs(sp.end_sec).clamp(sp_start, end_cs);
                if sp_start > cur_cs {
                    body.push_str(&format!("{{{k_tag}{}}}", sp_start - cur_cs));
                }
                let dur = (sp_end - sp_start).max(1);
                body.push_str(&format!("{{{k_tag}{dur}}}{tok}"));
                cur_cs = sp_end;
            }
        }

        if body.is_empty() {
            let units = tokenize_karaoke_units(&clean_text);
            let total_weight: usize = units
                .iter()
                .map(|u| u.trim().chars().count().max(1))
                .sum::<usize>()
                .max(1);
            let mut allocated = 0u64;
            for (idx, unit) in units.iter().enumerate() {
                let cs = if idx + 1 == units.len() {
                    line_dur_cs.saturating_sub(allocated).max(1)
                } else {
                    let w = unit.trim().chars().count().max(1) as u64;
                    let share = ((line_dur_cs * w) / total_weight as u64).max(1);
                    let remaining_min = (units.len() - 1 - idx) as u64;
                    share.min(line_dur_cs.saturating_sub(allocated + remaining_min).max(1))
                };
                allocated = allocated.saturating_add(cs);
                body.push_str(&format!("{{{k_tag}{cs}}}{unit}"));
            }
        }

        out.push_str(&format!(
            "Dialogue: 0,{},{},{style},,0,0,0,,{body}\n",
            format_ass_timestamp_cs(start_cs),
            format_ass_timestamp_cs(end_cs),
        ));
    }

    out
}

/// Atomically write an `.lrc` / `.srt` / `.ass` subtitle file to disk with crash-safe temp rename.
pub fn write_lyrics_file_atomic(path: &Path, content: &str) -> Result<u64, CoreError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp_{}_{}", std::process::id(), seq));
    if let Err(e) = fs::write(&tmp, content.as_bytes()) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(content.len() as u64)
}

/// Load and parse an `.lrc` or `.srt` file from disk with strict bounded-read size capping
/// (immune to TOCTOU races or special files).
pub fn parse_lyrics_file(
    path: &Path,
    total_duration_hint_sec: Option<f64>,
) -> Result<ParsedLyrics, CoreError> {
    let file = fs::File::open(path)?;
    let mut buf = Vec::new();
    file.take((MAX_LYRICS_FILE_BYTES + 1) as u64)
        .read_to_end(&mut buf)?;
    if buf.len() > MAX_LYRICS_FILE_BYTES {
        return Err(CoreError::Other(format!(
            "Lyrics file '{}' exceeds {} byte cap",
            path.display(),
            MAX_LYRICS_FILE_BYTES
        )));
    }
    let raw = String::from_utf8(buf)
        .map_err(|e| CoreError::Other(format!("Lyrics file '{}' is not valid UTF-8: {e}", path.display())))?;
    parse_lyrics_text(&raw, total_duration_hint_sec)
}

/// Bind each Mode 1 `VocalDefect` to the best-overlapping (or nearest within ±1.5 s) lyric line.
pub fn annotate_defects_with_lyrics(
    defects: &[VocalDefect],
    lyrics: &ParsedLyrics,
) -> Vec<AnnotatedDefect> {
    defects
        .iter()
        .map(|d| {
            let d_start = if d.start_sec.is_finite() {
                d.start_sec as f64
            } else {
                0.0
            };
            let d_end = if d.end_sec.is_finite() {
                (d.end_sec as f64).max(d_start)
            } else {
                d_start
            };
            let d_mid = 0.5 * (d_start + d_end);

            // First prefer maximum temporal overlap.
            let mut best_overlap_idx: Option<usize> = None;
            let mut best_overlap_sec = 0.0_f64;
            for line in &lyrics.lines {
                let ov = (d_end.min(line.end_sec) - d_start.max(line.start_sec)).max(0.0);
                if ov > best_overlap_sec {
                    best_overlap_sec = ov;
                    best_overlap_idx = Some(line.index);
                }
            }

            // Fallback: nearest line within DEFECT_NEAREST_LINE_RADIUS_SEC.
            let matched = best_overlap_idx.or_else(|| {
                lyrics
                    .lines
                    .iter()
                    .filter_map(|line| {
                        let dist = if d_mid < line.start_sec {
                            line.start_sec - d_mid
                        } else if d_mid > line.end_sec {
                            d_mid - line.end_sec
                        } else {
                            0.0
                        };
                        (dist <= DEFECT_NEAREST_LINE_RADIUS_SEC).then_some((line.index, dist))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(idx, _)| idx)
            });

            if let Some(idx) = matched {
                let line = &lyrics.lines[idx];
                AnnotatedDefect {
                    defect: d.clone(),
                    lyric_index: Some(line.index),
                    lyric_text: Some(line.text.clone()),
                    lyric_start_sec: Some(line.start_sec),
                    lyric_end_sec: Some(line.end_sec),
                }
            } else {
                AnnotatedDefect {
                    defect: d.clone(),
                    lyric_index: None,
                    lyric_text: None,
                    lyric_start_sec: None,
                    lyric_end_sec: None,
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use veora_dsp::DefectKind;

    #[test]
    fn lrc_multi_timestamp_offset_and_speaker_tags_parse_cleanly() {
        let lrc = r#"
[ti:Test Song]
[offset:+500]
[00:01.00][00:10.00][合]夜空中最亮的星
[00:04.50][A]能否听清
[00:07.25]B: 那仰望的人心底的孤独
"#;
        let parsed = parse_lyrics_text(lrc, Some(15.0)).expect("parse lrc");
        assert_eq!(parsed.format, LyricFormat::Lrc);
        assert_eq!(parsed.offset_ms, 500);
        assert!(parsed.has_speaker_tags);
        assert_eq!(parsed.lines.len(), 4);

        // Chronological order with +0.5s offset applied.
        assert!((parsed.lines[0].start_sec - 1.5).abs() < 1e-3);
        assert_eq!(parsed.lines[0].speaker_tag, Some(LyricSpeakerTag::BothDuet));
        assert_eq!(parsed.lines[0].text, "夜空中最亮的星");

        assert!((parsed.lines[1].start_sec - 5.0).abs() < 1e-3);
        assert_eq!(parsed.lines[1].speaker_tag, Some(LyricSpeakerTag::LeadA));
        assert_eq!(parsed.lines[1].text, "能否听清");

        assert!((parsed.lines[2].start_sec - 7.75).abs() < 1e-3);
        assert_eq!(parsed.lines[2].speaker_tag, Some(LyricSpeakerTag::LeadB));
        assert_eq!(parsed.lines[2].text, "那仰望的人心底的孤独");

        assert!((parsed.lines[3].start_sec - 10.5).abs() < 1e-3);
        assert_eq!(parsed.lines[3].speaker_tag, Some(LyricSpeakerTag::BothDuet));
        assert_eq!(parsed.lines[3].text, "夜空中最亮的星");

        // Verify defect-to-lyric binding.
        let defects = vec![VocalDefect {
            id: 1,
            kind: DefectKind::OctaveJump,
            start_sec: 5.4,
            end_sec: 5.9,
            peak_sec: 5.6,
            severity: 0.85,
            metric_value: 12.0,
            summary: "octave crack".to_string(),
            suggested_patch: veora_dsp::SuggestedPatch::default(),
        }];
        let annotated = annotate_defects_with_lyrics(&defects, &parsed);
        assert_eq!(annotated.len(), 1);
        assert_eq!(annotated[0].lyric_index, Some(1));
        assert_eq!(annotated[0].lyric_text.as_deref(), Some("能否听清"));
    }

    #[test]
    fn srt_parser_and_red_team_malformed_bom_nan_guard() {
        let srt = "\u{FEFF}1\r\n00:00:02,000 --> 00:00:05,250\r\n<i>[A] First line</i>\r\nsecond part\r\n\r\n2\r\n00:00:06,000 --> 00:00:05,000\r\nInvalid reversed range\r\n\r\n3\r\n00:00:06,500 --> 00:00:09,000\r\n[All] Chorus\0Line\r\n";
        let parsed = parse_lyrics_text(srt, Some(f64::NAN)).expect("parse srt");
        assert_eq!(parsed.format, LyricFormat::Srt);
        assert_eq!(parsed.lines.len(), 2);
        assert_eq!(parsed.lines[0].speaker_tag, Some(LyricSpeakerTag::LeadA));
        assert_eq!(parsed.lines[0].text, "First line second part");
        assert_eq!(parsed.lines[1].speaker_tag, Some(LyricSpeakerTag::BothDuet));
        assert_eq!(parsed.lines[1].text, "ChorusLine");
        assert!(parsed.duration_sec.is_finite());

        // Empty/garbage text fails honestly.
        assert!(parse_lyrics_text("just plain text without timestamps", None).is_err());
    }

    #[test]
    fn red_team_lyrics_bilingual_same_timestamp_and_bounded_file_cap() {
        let bilingual = "\
[00:02.00]Original Japanese line
[00:02.00]中文翻译歌词
[00:06.50]Next phrase
";
        let parsed = parse_lyrics_text(bilingual, Some(10.0)).unwrap();
        assert_eq!(parsed.lines.len(), 3);
        // Both bilingual lines at 00:02.00 share the true phrase end (6.5s) instead of 0.25s stub.
        assert!((parsed.lines[0].end_sec - 6.5).abs() < 1e-3);
        assert!((parsed.lines[1].end_sec - 6.5).abs() < 1e-3);

        // Oversized payload rejected cleanly without panic.
        let huge = "[00:01.00]x\n".repeat(MAX_LYRICS_FILE_BYTES / 10);
        assert!(parse_lyrics_text(&huge, None).is_err());
    }

    #[test]
    fn ass_karaoke_formats_duet_styles_word_spans_and_escapes_control_chars() {
        let lrc = "\
[00:01.00][A]Hello {world}\\test
[00:03.00][B]星光闪耀
[00:05.00][合]Together now
";
        let parsed = parse_lyrics_text(lrc, Some(7.0)).unwrap();
        let word_spans = vec![
            KaraokeWordSpan {
                text: "Hello ".to_string(),
                start_sec: 1.0,
                end_sec: 1.6,
            },
            KaraokeWordSpan {
                text: "{world}\\test".to_string(),
                start_sec: 1.8,
                end_sec: 2.9,
            },
        ];
        let ass = format_parsed_lyrics_as_ass(
            &parsed,
            Some(&word_spans),
            &AssKaraokeStyleOptions {
                title: "Test {Inject}".to_string(),
                ..Default::default()
            },
        );
        assert!(ass.contains("[V4+ Styles]"));
        assert!(ass.contains("Title: Test (Inject)"));
        assert!(ass.contains("Style: SingerA,"));
        assert!(ass.contains("Style: SingerB,"));
        assert!(ass.contains("Style: DuetBoth,"));
        // Exact CTC word spans on line 1 with escaped braces/backslash and 20cs inter-word gap.
        assert!(ass.contains("Dialogue: 0,0:00:01.00,0:00:03.00,SingerA,,0,0,0,,{\\kf60}Hello {\\kf20}{\\kf110}(world)/test"));
        // Proportional CJK fallback on line 2 (4 chars across 200cs = 50cs each).
        assert!(ass.contains("Dialogue: 0,0:00:03.00,0:00:05.00,SingerB,,0,0,0,,{\\kf50}星{\\kf50}光{\\kf50}闪{\\kf50}耀"));
        // DuetBoth style on line 3.
        assert!(ass.contains(",DuetBoth,,0,0,0,,"));
    }

    #[test]
    fn ass_karaoke_proportional_fallback_handles_cjk_latin_and_nan_timestamps() {
        let parsed = ParsedLyrics {
            format: LyricFormat::Lrc,
            offset_ms: 0,
            duration_sec: 4.0,
            has_speaker_tags: false,
            lines: vec![LyricLine {
                index: 0,
                start_sec: f64::NAN,
                end_sec: f64::INFINITY,
                text: "AI翻唱 rock".to_string(),
                speaker_tag: None,
            }],
        };
        let ass = format_parsed_lyrics_as_ass(&parsed, None, &AssKaraokeStyleOptions::default());
        assert!(ass.contains("Dialogue: 0,0:00:00.00,0:00:00.25,Default,,0,0,0,,"));
        assert!(ass.contains("AI"));
        assert!(ass.contains("翻"));
        assert!(ass.contains("唱"));
        assert!(ass.contains("rock"));
    }
}
