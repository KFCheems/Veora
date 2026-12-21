use std::path::{Path, PathBuf};
use std::process::Command;

use std::sync::Arc;

use veora_core::{
    default_data_dir, render_music_video, resolve_worker_dir, ExportRequest, PipelineConfig,
    PipelineOrchestrator, SceneDirector, VideoExportRequest, VoiceTargetConfig,
};
use veora_dsp::{AcousticVenueParams, ExportBitDepth, VenuePreset};

fn cli_worker_dir(data_dir: &Path) -> PathBuf {
    let dev_worker = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../worker");
    resolve_worker_dir(None, Some(&dev_worker), data_dir)
}

fn resolve_python_cmd(worker_dir: &Path) -> (String, Vec<String>) {
    if let Ok(explicit) = std::env::var("VEORA_PYTHON") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return (trimmed.to_string(), Vec::new());
        }
    }
    #[cfg(windows)]
    let venv_py = worker_dir.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let venv_py = worker_dir.join(".venv").join("bin").join("python");
    if venv_py.is_file() {
        return (venv_py.to_string_lossy().into_owned(), Vec::new());
    }
    (
        "uv".to_string(),
        vec![
            "run".into(),
            "--project".into(),
            worker_dir.to_string_lossy().into_owned(),
            "python".into(),
        ],
    )
}

fn acquire_song(song_arg: &str, cache_dir: &Path) -> Result<(PathBuf, String), String> {
    let p = Path::new(song_arg);
    if p.is_file() {
        let title = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Cover")
            .to_string();
        return Ok((p.to_path_buf(), title));
    }

    std::fs::create_dir_all(cache_dir).map_err(|e| e.to_string())?;
    let target_spec = if song_arg.starts_with("http://") || song_arg.starts_with("https://") {
        song_arg.to_string()
    } else {
        format!("ytsearch1:{song_arg}")
    };

    let out_tmpl = cache_dir.join("%(title)s.%(ext)s");
    println!("[Veora] Acquiring studio audio via yt-dlp: {target_spec}");
    let status = Command::new("yt-dlp")
        .args([
            "--js-runtimes",
            "node",
            "--remote-components",
            "ejs:github",
            "-f",
            "bestaudio/best",
            "-x",
            "--audio-format",
            "wav",
            "--audio-quality",
            "0",
            "--no-playlist",
            "--restrict-filenames",
            "-o",
            &out_tmpl.to_string_lossy(),
            &target_spec,
        ])
        .status()
        .map_err(|e| format!("failed to launch yt-dlp: {e}"))?;
    if !status.success() {
        if !song_arg.starts_with("http://") && !song_arg.starts_with("https://") {
            println!("[Veora] yt-dlp failed; trying Archive.org audio search fallback for '{song_arg}'...");
            if let Ok(fallback) = acquire_song_archive_org(song_arg, cache_dir) {
                return Ok(fallback);
            }
        }
        return Err(format!("yt-dlp exited with status {status}"));
    }

    // Return newest wav in cache_dir.
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(cache_dir).map_err(|e| e.to_string())? {
        let e = entry.map_err(|err| err.to_string())?;
        let ep = e.path();
        if ep.extension().and_then(|x| x.to_str()) == Some("wav") {
            let mtime = e
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(t, _)| mtime > *t) {
                best = Some((mtime, ep));
            }
        }
    }
    let (_, path) = best.ok_or_else(|| "yt-dlp produced no WAV file".to_string())?;
    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Cover")
        .to_string();
    Ok((path, title))
}

fn acquire_song_archive_org(query: &str, cache_dir: &Path) -> Result<(PathBuf, String), String> {
    let py = "import sys, json, urllib.parse, urllib.request\n\
q = sys.argv[1]\n\
url = 'https://archive.org/advancedsearch.php?q=mediatype:audio+title:(' + urllib.parse.quote(q) + ')&fl[]=identifier,title&rows=5&output=json'\n\
docs = json.loads(urllib.request.urlopen(url, timeout=15).read().decode())['response']['docs']\n\
for d in docs:\n\
    ident = d['identifier']\n\
    meta = json.loads(urllib.request.urlopen(f'https://archive.org/metadata/{ident}', timeout=15).read().decode())\n\
    files = [f for f in meta.get('files', []) if f['name'].lower().endswith(('.flac','.wav','.mp3','.m4a'))]\n\
    if files:\n\
        best = sorted(files, key=lambda f: int(f.get('size', 0)), reverse=True)[0]\n\
        print('https://archive.org/download/' + ident + '/' + urllib.parse.quote(best['name']))\n\
        print(d.get('title', ident))\n\
        print(best['name'])\n\
        break\n";
    let out = Command::new("python3")
        .args(["-c", py, query])
        .output()
        .or_else(|_| Command::new("python").args(["-c", py, query]).output())
        .map_err(|e| format!("archive.org query failed: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut lines = stdout.lines();
    let dl_url = lines.next().ok_or("no matching Archive.org audio found")?;
    let title = lines.next().unwrap_or(query).to_string();
    let filename = lines.next().unwrap_or("track.mp3");
    let safe_name: String = filename
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' { c } else { '_' })
        .collect();
    let dest = cache_dir.join(safe_name);
    let st = Command::new("curl")
        .args(["-sL", "-o"])
        .arg(&dest)
        .arg(dl_url)
        .status()
        .map_err(|e| format!("curl download failed: {e}"))?;
    if !st.success() || !dest.is_file() {
        return Err("archive.org download failed".to_string());
    }
    Ok((dest, title))
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn print_usage() {
    eprintln!(
        "Veora CLI — End-to-End AI Vocal Cover & Music Video Workstation

USAGE:
  veora direct (--song <path|url|query> | --demo) [OPTIONS]
  veora produce --song <path|url|query> --character <alias|hf://repo/dir|path.pth> [OPTIONS]
  veora train --input <dir_or_file> --name <model_name> --output-dir <dir> [OPTIONS]
  veora characters
  veora --version

OPTIONS (direct — Living Acoustic Performance Engine):
  --song <path|url|query>  Input song audio
  --demo                   Use built-in studio acoustic demo fixture
  --character <spec>       Add RVC v2 voice star (repeatable: alias | hf://... | .pth)
  --direction <text>       Semantic Director prompt (ZH/EN), e.g. '高潮泪腔爆发 + 左侧三度和声 + 玻璃教堂'
  --venue <preset>         booth | studio | hall | cathedral | arena | void
  --target-lufs <num>      Master loudness target (default: -12.0)
  --dsp-only               Run pure-Rust deterministic constellation engine (no GPU worker)
  --output-dir <dir>       Output folder for master WAV, FLAC, spatial stems & manifest

OPTIONS (produce):
  --reference <clip.wav>   Zero-shot reference dry vocal (optional fallback or Seed-VC target)
  --transpose <n|auto>     Semitone shift (integer -12..+12 or 'auto', default: 0)
  --index-rate <0.0..1.0>  FAISS timbre retrieval ratio (default: 0.65)
  --protect <0.0..0.5>     Voiceless consonant protection (default: 0.33)
  --formant-shift <num>    Duration-preserving timbre brightness shift (0.75..1.35, default: 1.0)
  --dereverb <0.0..0.9>    De-reverb strength (default: 0.55)
  --target-lufs <num>      Master integrated loudness target (default: -11.0)
  --title <text>           Song title displayed on rendered MP4
  --cover <image_path>     Cover artwork image for MP4 background & portrait frame
  --aspect <9:16|16:9>     Video aspect ratio (default: 9:16)
  --output-dir <dir>       Output folder for WAV, FLAC, stems, and MP4 (default: ./outputs/cover)

OPTIONS (train):
  --input <path>           Audio file or folder (repeatable)
  --name <model_name>      Output model stem name (e.g. Kokoro_Studio_TITAN_48k)
  --output-dir <dir>       Where .pth checkpoints and FAISS .index are saved
  --work-dir <dir>         Optional cache directory for stems/clips/features
  --separate-vocals        Run 3-stage BS-RoFormer + Karaoke + UVR vocal extraction
  --epochs <n>             Training epochs (default: 250)
  --batch-size <n>         GPU batch size (default: 8)
  --lr <float>             AdamW learning rate (default: 1e-4)
  --save-epochs <csv>      Milestone epochs (default: 100,180,250)
"
    );
}

#[tokio::main]
async fn main() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        std::process::exit(1);
    };

    if matches!(cmd, "--version" | "-V" | "version") {
        println!("veora {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    if cmd == "characters" {
        println!("Built-in character aliases (Wanlau/RVC_BanGDream 48 kHz RVC v2):");
        for line in [
            "  kkr / kokoro / 弦卷心 / 闲卷心  -> Kokoro_v2_48k (弦卷心)",
            "  kasumi                          -> Kasumi_v2_48k (户山香澄)",
            "  ran                             -> Ran_v2_48k (美竹兰)",
            "  aya                             -> MaruyamaAya_v2 (丸山彩)",
            "  yukina                          -> Yukina_v2_48k (凑友希那)",
            "  mashiro                         -> Mashiro_v2_48k (仓田真白)",
            "  anon / soyo / rana              -> MyGO!!!!! models",
            "  hf://<owner>/<repo>/<subdir>    -> Any HuggingFace RVC v2 model",
            "  /path/to/model.pth              -> Any local RVC v2 .pth + optional .index",
        ] {
            println!("{line}");
        }
        return;
    }

    if cmd == "train" {
        let data_dir = default_data_dir();
        let worker_dir = cli_worker_dir(&data_dir);
        let (py_bin, mut py_args) = resolve_python_cmd(&worker_dir);
        py_args.extend(["-m".into(), "veora_infer.trainer".into()]);
        let status = Command::new(&py_bin)
            .args(&py_args)
            .args(&args[1..])
            .current_dir(&worker_dir)
            .status()
            .unwrap_or_else(|e| {
                eprintln!("Failed to launch veora trainer ({py_bin}): {e}");
                std::process::exit(1);
            });
        std::process::exit(status.code().unwrap_or(1));
    }

    if cmd == "direct" {
        run_direct_command(&args).await;
        return;
    }

    if cmd != "produce" {
        print_usage();
        std::process::exit(1);
    }

    let song_arg = parse_arg(&args, "--song").unwrap_or_else(|| {
        print_usage();
        std::process::exit(1);
    });
    let char_arg = parse_arg(&args, "--character");
    let ref_arg = parse_arg(&args, "--reference");
    if char_arg.is_none() && ref_arg.is_none() {
        eprintln!("Error: provide --character or --reference.");
        std::process::exit(1);
    }

    let output_dir = PathBuf::from(
        parse_arg(&args, "--output-dir").unwrap_or_else(|| "./outputs/cover".to_string()),
    );
    std::fs::create_dir_all(&output_dir).expect("create output_dir");

    let aspect = parse_arg(&args, "--aspect").unwrap_or_else(|| "9:16".to_string());
    let cover_path = parse_arg(&args, "--cover");
    let index_rate: f32 = parse_arg(&args, "--index-rate")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.65);
    let protect: f32 = parse_arg(&args, "--protect")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.33);
    let formant_shift: f32 = parse_arg(&args, "--formant-shift")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let dereverb: f32 = parse_arg(&args, "--dereverb")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.55);
    let target_lufs: f32 = parse_arg(&args, "--target-lufs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(-11.0);
    let transpose_raw = parse_arg(&args, "--transpose").unwrap_or_else(|| "0".to_string());
    let auto_transpose = transpose_raw.eq_ignore_ascii_case("auto");
    let semitones: f32 = if auto_transpose {
        0.0
    } else {
        transpose_raw.parse().unwrap_or(0.0)
    };

    let data_dir = default_data_dir();
    let worker_dir = cli_worker_dir(&data_dir);
    let orch = PipelineOrchestrator::open(&data_dir, &worker_dir)
        .expect("open PipelineOrchestrator");

    let (song_path, auto_title) = acquire_song(&song_arg, &data_dir.join("downloads"))
        .unwrap_or_else(|e| {
            eprintln!("Song acquisition failed: {e}");
            std::process::exit(1);
        });
    let title = parse_arg(&args, "--title").unwrap_or(auto_title);

    println!("[Veora] Data dir: {}", data_dir.display());
    println!("[Veora] Source song: {}", song_path.display());

    // Subscribe to live progress updates from the GPU worker & Rust DSP stages.
    let mut rx = orch.subscribe_progress();
    let prog_task = tokio::spawn(async move {
        while let Ok(evt) = rx.recv().await {
            if evt.fraction >= 1.0 || evt.cache_hit {
                println!(
                    "  [Stage {:<13}] {:?} ({}) {} ms — {}",
                    evt.stage.as_str(),
                    evt.status,
                    evt.backend,
                    evt.elapsed_ms,
                    evt.message
                );
                for w in evt.warnings {
                    println!("    ! warning: {w}");
                }
            }
        }
    });

    // Stage 0: Ingest song hygiene + 128-tap Sinc 48 kHz.
    let mut project = orch
        .ingest_source_song(&song_path, None)
        .expect("ingest source song");
    if let Some(ref h) = project.artifacts.hygiene {
        println!(
            "[Veora] Ingest Hygiene: {} Hz -> {} Hz | {:.2}s | {:.1} LUFS | {:.2} dBTP | clipped={}",
            h.original_sample_rate,
            h.internal_sample_rate,
            h.duration_seconds,
            h.integrated_lufs,
            h.true_peak_dbtp,
            h.clipped_sample_count
        );
    }

    // Optional reference dry vocal.
    if let Some(ref rpath) = ref_arg {
        project = orch
            .load_reference_vocal(&project.project_id, Path::new(rpath))
            .expect("load reference vocal");
    }

    // Resolve character model via worker catalog (auto-downloads RVC v2 .pth + .index + ContentVec + RMVPE).
    let mut character_label = "Reference Voice".to_string();
    let mut cfg: PipelineConfig = project.config.clone();
    cfg.dereverb_strength = dereverb;
    cfg.semitones = semitones;
    cfg.auto_transpose = auto_transpose;
    cfg.index_rate = index_rate;
    cfg.protect = protect;
    cfg.formant_shift = formant_shift;
    cfg.pitch_method = "rmvpe".to_string();
    cfg.mix_params.master_target_lufs = target_lufs;
    cfg.mix_params.true_peak_ceiling_dbtp = -1.0;

    if let Some(ref cq) = char_arg {
        println!("[Veora] Resolving character model: {cq}");
        let model = orch
            .resolve_and_import_character(cq)
            .await
            .unwrap_or_else(|e| {
                eprintln!("Character resolution failed: {e}");
                std::process::exit(1);
            });
        character_label = model.name.clone();
        println!(
            "[Veora] Mounted RVC v2 model: {} (sr={:?}, index={})",
            model.weight_path,
            model.sample_rate,
            model.index_path.as_deref().unwrap_or("none")
        );
        cfg.voice_target = VoiceTargetConfig::RvcModel {
            model_id: model.model_id,
            index_rate,
            protect,
        };
    }

    // Execute full 6-stage GPU neural pipeline.
    println!("[Veora] Executing 6-stage AI cover pipeline (ROCm GPU + Rust mastering)...");
    let finished = orch
        .run_pipeline(&project.project_id, Some(cfg), true)
        .await
        .unwrap_or_else(|e| {
            eprintln!("Pipeline failed: {e}");
            std::process::exit(1);
        });

    let master_wav = output_dir.join("master_24bit.wav");
    let master_flac = output_dir.join("master_24bit.flac");
    let mp4_out = output_dir.join("cover_video.mp4");

    let wav_res = orch
        .export_master(
            &finished.project_id,
            &ExportRequest {
                output_path: master_wav.to_string_lossy().into_owned(),
                format: ExportBitDepth::Wav24,
                target_sample_rate: 48_000,
                export_stems: true,
            },
        )
        .expect("export master WAV + stems");
    let flac_res = orch
        .export_master(
            &finished.project_id,
            &ExportRequest {
                output_path: master_flac.to_string_lossy().into_owned(),
                format: ExportBitDepth::Flac24,
                target_sample_rate: 48_000,
                export_stems: false,
            },
        )
        .expect("export master FLAC");

    let backend_summary = finished
        .checkpoints
        .iter()
        .find(|c| c.stage_id == "voice_convert")
        .map(|c| c.backend_used.clone())
        .unwrap_or_else(|| "RVC v2".to_string());

    println!("[Veora] Rendering {aspect} H.264/AAC-320k music video...");
    let video_res = render_music_video(&VideoExportRequest {
        audio_path: master_wav.to_string_lossy().into_owned(),
        output_mp4_path: mp4_out.to_string_lossy().into_owned(),
        title: title.clone(),
        character_name: character_label.clone(),
        cover_image_path: cover_path,
        aspect_ratio: aspect,
        lufs_display: format!("{:.1} LUFS", wav_res.integrated_lufs),
        true_peak_display: format!("{:.2} dBTP", wav_res.true_peak_dbtp),
        backend_summary,
    })
    .unwrap_or_else(|e| {
        eprintln!("Video render failed: {e}");
        std::process::exit(1);
    });

    println!("\n=== VEORA PRODUCTION SUMMARY ===");
    println!("Title:        {title}");
    println!("Character:    {character_label}");
    println!("Master WAV:   {} ({:.2} MB)", wav_res.master_path, wav_res.file_size_bytes as f64 / 1_048_576.0);
    println!("Master FLAC:  {} ({:.2} MB)", flac_res.master_path, flac_res.file_size_bytes as f64 / 1_048_576.0);
    println!("Stems:        {}", wav_res.stem_paths.join(", "));
    println!(
        "Music Video:  {} ({}x{}, {:.2}s, {:.2} MB)",
        video_res.mp4_path,
        video_res.width,
        video_res.height,
        video_res.duration_seconds,
        video_res.file_size_bytes as f64 / 1_048_576.0
    );
    println!(
        "Loudness:     {:.2} LUFS | True Peak: {:.2} dBTP",
        wav_res.integrated_lufs, wav_res.true_peak_dbtp
    );

    let summary_json = serde_json::json!({
        "title": title,
        "character": character_label,
        "master_wav": wav_res.master_path,
        "master_flac": flac_res.master_path,
        "stems": wav_res.stem_paths,
        "mp4": video_res.mp4_path,
        "video_width": video_res.width,
        "video_height": video_res.height,
        "duration_seconds": video_res.duration_seconds,
        "integrated_lufs": wav_res.integrated_lufs,
        "true_peak_dbtp": wav_res.true_peak_dbtp,
        "checkpoints": finished.checkpoints,
    });
    let _ = std::fs::write(
        output_dir.join("production_manifest.json"),
        serde_json::to_string_pretty(&summary_json).unwrap(),
    );

    orch.worker.shutdown().await;
    prog_task.abort();
}

fn parse_venue_preset(s: &str) -> VenuePreset {
    match s.to_ascii_lowercase().as_str() {
        "booth" | "intimate" => VenuePreset::IntimateBooth,
        "hall" | "concert" => VenuePreset::ConcertHall,
        "cathedral" | "glass" => VenuePreset::GlassCathedral,
        "arena" | "neon" => VenuePreset::NeonArena,
        "void" | "space" => VenuePreset::OpenVoid,
        _ => VenuePreset::MidnightStudio,
    }
}

fn parse_all_args(args: &[String], flag: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .collect()
}

async fn run_direct_command(args: &[String]) {
    let use_demo = args.iter().any(|a| a == "--demo");
    let dsp_only = args.iter().any(|a| a == "--dsp-only");
    let song_arg = parse_arg(args, "--song");
    if !use_demo && song_arg.is_none() {
        eprintln!("Error: provide --song <path|url|query> or --demo for `veora direct`.");
        std::process::exit(1);
    }

    let output_dir = PathBuf::from(
        parse_arg(args, "--output-dir").unwrap_or_else(|| "./outputs/living_scene".to_string()),
    );
    std::fs::create_dir_all(&output_dir).expect("create output_dir");
    let target_lufs: f32 = parse_arg(args, "--target-lufs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(-12.0);
    let venue_arg = parse_arg(args, "--venue");
    let direction_arg = parse_arg(args, "--direction");
    let characters = parse_all_args(args, "--character");

    let data_dir = default_data_dir();
    let worker_dir = cli_worker_dir(&data_dir);
    let orch = Arc::new(
        PipelineOrchestrator::open(&data_dir, &worker_dir).expect("open PipelineOrchestrator"),
    );
    let director = SceneDirector::new(Arc::clone(&orch));
    let use_worker = !dsp_only;

    let mut scene = if use_demo {
        println!("[Veora v2] Atomizing built-in studio demo into Living Acoustic Scene...");
        director
            .create_demo_scene(use_worker, dsp_only)
            .await
            .unwrap_or_else(|e| {
                eprintln!("Demo scene creation failed: {e}");
                std::process::exit(1);
            })
    } else {
        let s_arg = song_arg.unwrap();
        let (song_path, _auto_title) = acquire_song(&s_arg, &data_dir.join("downloads"))
            .unwrap_or_else(|e| {
                eprintln!("Song acquisition failed: {e}");
                std::process::exit(1);
            });
        println!("[Veora v2] Atomizing {} into breath-bounded phrases...", song_path.display());
        director
            .create_scene_from_song(&song_path, use_worker, dsp_only)
            .await
            .unwrap_or_else(|e| {
                eprintln!("Scene creation failed: {e}");
                std::process::exit(1);
            })
    };

    println!(
        "[Veora v2] Detected key: {} ({:.0}% conf) | {} phrases | {:.2}s",
        scene.scale.label,
        scene.scale.confidence * 100.0,
        scene.phrases.len(),
        scene.duration_seconds
    );

    if use_worker {
        for ch_query in &characters {
            println!("[Veora v2] Mounting Voice Star: {ch_query}");
            let model = orch
                .resolve_and_import_character(ch_query)
                .await
                .unwrap_or_else(|e| {
                    eprintln!("Character resolution failed: {e}");
                    std::process::exit(1);
                });
            scene = director
                .add_model_star(&scene.scene_id, &model)
                .expect("add model star");
        }
    }

    if let Some(ref vp) = venue_arg {
        let preset = parse_venue_preset(vp);
        scene = director
            .update_venue(&scene.scene_id, AcousticVenueParams::from_preset(preset))
            .expect("update venue");
    }

    if let Some(ref prompt) = direction_arg {
        let outcome = director
            .apply_semantic_direction(&scene.scene_id, prompt)
            .expect("apply semantic direction");
        println!("[Veora v2 Director] {}", outcome.summary);
        scene = outcome.scene;
    }

    scene = director
        .update_master_settings(&scene.scene_id, None, None, Some(target_lufs), Some(-1.0))
        .expect("update master settings");

    println!(
        "[Veora v2] Crystallizing {} phrase tiles across {} vocal actors...",
        scene.phrases.len() * scene.actors.len(),
        scene.actors.len()
    );
    let finished = director
        .crystallize_scene_streaming(
            &scene.scene_id,
            0.0,
            Some(0),
            use_worker,
            dsp_only,
            |aid, pidx, _buf| {
                println!("  [Tile ready] actor={aid} phrase=#{pidx}");
            },
        )
        .await
        .unwrap_or_else(|e| {
            eprintln!("Tile crystallization failed: {e}");
            std::process::exit(1);
        });

    let master_wav = output_dir.join("living_master_24bit.wav");
    let master_flac = output_dir.join("living_master_24bit.flac");
    let wav_res = director
        .export_scene_master(
            &finished.scene_id,
            &ExportRequest {
                output_path: master_wav.to_string_lossy().into_owned(),
                format: ExportBitDepth::Wav24,
                target_sample_rate: 48_000,
                export_stems: true,
            },
        )
        .expect("export living scene WAV + spatial stems");
    let flac_res = director
        .export_scene_master(
            &finished.scene_id,
            &ExportRequest {
                output_path: master_flac.to_string_lossy().into_owned(),
                format: ExportBitDepth::Flac24,
                target_sample_rate: 48_000,
                export_stems: false,
            },
        )
        .expect("export living scene FLAC");

    let manifest = serde_json::json!({
        "scene_id": finished.scene_id,
        "title": finished.title,
        "scale": finished.scale,
        "venue": finished.venue,
        "phrases": finished.phrases.len(),
        "stars": finished.stars.iter().map(|s| &s.name).collect::<Vec<_>>(),
        "actors": finished.actors.iter().map(|a| serde_json::json!({
            "id": a.actor_id,
            "name": a.name,
            "harmony": a.harmony,
            "position": a.position,
            "expression": a.expression,
        })).collect::<Vec<_>>(),
        "last_direction": finished.last_direction,
        "master_wav": wav_res.master_path,
        "master_flac": flac_res.master_path,
        "spatial_stems": wav_res.stem_paths,
        "integrated_lufs": wav_res.integrated_lufs,
        "true_peak_dbtp": wav_res.true_peak_dbtp,
    });
    std::fs::write(
        output_dir.join("living_scene_manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .expect("write manifest");

    println!("\n=== VEORA v2 LIVING ACOUSTIC SCENE SUMMARY ===");
    println!("Title:         {}", finished.title);
    println!("Key / Scale:   {}", finished.scale.label);
    println!("Venue:         {:?} (RT60 {:.2}s)", finished.venue.preset, finished.venue.decay_seconds);
    println!("Vocal Actors:  {}", finished.actors.len());
    println!("Voice Stars:   {}", finished.stars.len());
    println!("Master WAV:    {}", wav_res.master_path);
    println!("Master FLAC:   {}", flac_res.master_path);
    println!("Spatial Stems: {}", wav_res.stem_paths.len());
    println!(
        "Loudness:      {:.2} LUFS | True Peak: {:.2} dBTP",
        wav_res.integrated_lufs, wav_res.true_peak_dbtp
    );

    orch.worker.shutdown().await;
}
