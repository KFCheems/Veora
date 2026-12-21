use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::CoreError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoExportRequest {
    pub audio_path: String,
    pub output_mp4_path: String,
    pub title: String,
    pub character_name: String,
    pub cover_image_path: Option<String>,
    /// `"9:16"` (1080×1920 vertical Douyin/Shorts) or `"16:9"` (1920×1080 landscape).
    pub aspect_ratio: String,
    pub lufs_display: String,
    pub true_peak_display: String,
    pub backend_summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoExportResult {
    pub mp4_path: String,
    pub duration_seconds: f64,
    pub width: u32,
    pub height: u32,
    pub file_size_bytes: u64,
}

fn find_cjk_font() -> Option<PathBuf> {
    let candidates = [
        // Linux
        "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        // macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        // Windows
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\malgun.ttf",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn escape_drawtext(input: &str) -> String {
    input
        .replace('\\', "\\\\")
        .replace(':', "\\:")
        .replace('\'', "\\'")
        .replace('%', "\\%")
}

fn detect_aac_encoder() -> &'static str {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output();
    if let Ok(o) = out {
        let s = String::from_utf8_lossy(&o.stdout);
        if s.contains("libfdk_aac") {
            return "libfdk_aac";
        }
    }
    "aac"
}

/// Render a studio-grade H.264 + AAC 320 kbps AI cover music video with live
/// audio-reactive spectrum visualization, portrait artwork framing, and crisp CJK typography.
pub fn render_music_video(req: &VideoExportRequest) -> Result<VideoExportResult, CoreError> {
    let audio_path = Path::new(&req.audio_path);
    if !audio_path.is_file() {
        return Err(CoreError::Other(format!(
            "audio file missing for video render: {}",
            audio_path.display()
        )));
    }
    let out_path = PathBuf::from(&req.output_mp4_path);
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let is_landscape = req.aspect_ratio.trim() == "16:9";
    let (w, h) = if is_landscape { (1920u32, 1080u32) } else { (1080u32, 1920u32) };

    let font_opt = find_cjk_font();
    let font_arg = font_opt
        .as_ref()
        .map(|p| {
            let normalized = p.to_string_lossy().replace('\\', "/");
            format!("fontfile={}:", escape_drawtext(&normalized))
        })
        .unwrap_or_default();

    let safe_title = escape_drawtext(&req.title);
    let safe_char = escape_drawtext(&format!("AI 翻唱 · {}", req.character_name));
    let safe_meta = escape_drawtext(&format!(
        "Veora Mastered · {} / {} · {}",
        req.lufs_display, req.true_peak_display, req.backend_summary
    ));

    let has_cover = req
        .cover_image_path
        .as_deref()
        .map(|p| Path::new(p).is_file())
        .unwrap_or(false);

    let aac_codec = detect_aac_encoder();
    let mut cmd = Command::new("ffmpeg");
    cmd.arg("-y").arg("-hide_banner").arg("-loglevel").arg("error");

    if has_cover {
        let cover = req.cover_image_path.as_deref().unwrap();
        cmd.args(["-loop", "1", "-framerate", "30", "-i", cover]);
        cmd.args(["-i", &req.audio_path]);

        let filter_complex = if is_landscape {
            format!(
                "[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},gblur=sigma=28,eq=brightness=-0.26:saturation=0.85[bg];\
                 [0:v]scale=-1:820:force_original_aspect_ratio=decrease[fg];\
                 [bg][fg]overlay=x=110:y=(H-h)/2[stage];\
                 [1:a]showfreqs=s=900x200:mode=bar:ascale=log:fscale=log:win_size=2048:colors=0xE89B3C|0x3BA99C,format=rgba,colorchannelmixer=aa=0.88[spec];\
                 [stage][spec]overlay=x=860:y=630:shortest=1[vs];\
                 [vs]drawtext={font_arg}text='{safe_title}':fontcolor=#F4F5F7:fontsize=62:x=860:y=320:shadowcolor=black@0.65:shadowx=2:shadowy=3,\
                 drawtext={font_arg}text='{safe_char}':fontcolor=#E89B3C:fontsize=36:x=860:y=412:shadowcolor=black@0.55:shadowx=1:shadowy=2,\
                 drawtext={font_arg}text='{safe_meta}':fontcolor=#A2A7B2:fontsize=20:x=860:y=865[vout]"
            )
        } else {
            format!(
                "[0:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},gblur=sigma=24,eq=brightness=-0.30:saturation=0.90[bg];\
                 [0:v]scale={w}:-1:force_original_aspect_ratio=decrease[fg];\
                 [bg][fg]overlay=x=(W-w)/2:y=0[stage];\
                 [stage]drawbox=x=0:y=1420:w={w}:h=500:color=black@0.55:t=fill[barbg];\
                 [1:a]showfreqs=s=920x190:mode=bar:ascale=log:fscale=log:win_size=2048:colors=0xE89B3C|0x3BA99C,format=rgba,colorchannelmixer=aa=0.92[spec];\
                 [barbg][spec]overlay=x=(W-w)/2:y=1465:shortest=1[vs];\
                 [vs]drawtext={font_arg}text='{safe_title}':fontcolor=#F4F5F7:fontsize=64:x=(w-text_w)/2:y=1690:shadowcolor=black@0.75:shadowx=2:shadowy=3,\
                 drawtext={font_arg}text='{safe_char}':fontcolor=#E89B3C:fontsize=34:x=(w-text_w)/2:y=1778:shadowcolor=black@0.65:shadowx=1:shadowy=2,\
                 drawtext={font_arg}text='{safe_meta}':fontcolor=#9AA1AE:fontsize=19:x=(w-text_w)/2:y=1848[vout]"
            )
        };

        cmd.args(["-filter_complex", &filter_complex]);
        cmd.args(["-map", "[vout]", "-map", "1:a"]);
    } else {
        // Pure obsidian studio visualizer fallback when no artwork is provided.
        cmd.args([
            "-f",
            "lavfi",
            "-i",
            &format!("color=c=0x141517:s={w}x{h}:r=30"),
        ]);
        cmd.args(["-i", &req.audio_path]);
        let filter_complex = format!(
            "[1:a]showfreqs=s={spec_w}x260:mode=bar:ascale=log:fscale=log:colors=0xE89B3C|0x3BA99C[spec];\
             [0:v][spec]overlay=x=(W-w)/2:y=(H-h)/2:shortest=1[vs];\
             [vs]drawtext={font_arg}text='{safe_title}':fontcolor=#F4F5F7:fontsize=64:x=(w-text_w)/2:y={title_y},\
             drawtext={font_arg}text='{safe_char}':fontcolor=#E89B3C:fontsize=34:x=(w-text_w)/2:y={char_y},\
             drawtext={font_arg}text='{safe_meta}':fontcolor=#9AA1AE:fontsize=20:x=(w-text_w)/2:y={meta_y}[vout]",
            spec_w = w - 160,
            title_y = h / 2 - 260,
            char_y = h / 2 - 170,
            meta_y = h / 2 + 190,
        );
        cmd.args(["-filter_complex", &filter_complex]);
        cmd.args(["-map", "[vout]", "-map", "1:a"]);
    }

    cmd.args([
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "30",
        "-c:a",
        aac_codec,
        "-b:a",
        "320k",
        "-ar",
        "48000",
        "-shortest",
        "-movflags",
        "+faststart",
    ]);
    cmd.arg(&out_path);

    let output = cmd
        .output()
        .map_err(|e| CoreError::Other(format!("failed to invoke ffmpeg: {e}")))?;
    if !output.status.success() {
        return Err(CoreError::Other(format!(
            "ffmpeg video render failed: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    // Verify rendered MP4 with ffprobe.
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "json",
        ])
        .arg(&out_path)
        .output()
        .map_err(|e| CoreError::Other(format!("ffprobe failed: {e}")))?;

    let probe_json: serde_json::Value = serde_json::from_slice(&probe.stdout)
        .map_err(|e| CoreError::Other(format!("ffprobe json parse error: {e}")))?;
    let duration_seconds = probe_json["format"]["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    let streams = probe_json["streams"]
        .as_array()
        .ok_or_else(|| CoreError::Other("ffprobe returned no streams".to_string()))?;
    let has_video = streams.iter().any(|s| s["codec_type"] == "video");
    let has_audio = streams.iter().any(|s| s["codec_type"] == "audio");
    if !has_video || !has_audio || duration_seconds <= 0.1 {
        return Err(CoreError::Other(format!(
            "rendered MP4 failed verification: video={has_video}, audio={has_audio}, dur={duration_seconds}"
        )));
    }

    let file_size_bytes = std::fs::metadata(&out_path)?.len();
    Ok(VideoExportResult {
        mp4_path: out_path.to_string_lossy().into_owned(),
        duration_seconds,
        width: w,
        height: h,
        file_size_bytes,
    })
}
