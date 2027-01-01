//! Veora v2 Pure-Native CLI — Zero Python, zero PyTorch, zero external runtime.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use veora_core::{
    align_wav_file_lyrics_local_onnx, batch_auto_patch_vocal_buffer_with_node, cancel_neural_train,
    clear_local_onnx_session_pool,
    curate_dataset_files_with_options, default_data_dir, diagnose_neural_node,
    download_community_rvc_model, enhance_wav_file_bandwidth_local_onnx, execute_autonomous_cover,
    execute_batch_cover_queue_with_progress, execute_duet_cover_file, export_cover_archive_bundle,
    format_parsed_lyrics_as_ass, hunt_voice_waterfall,
    local_onnx_session_pool_stats, native_simd_profile, parse_lyrics_file, poll_neural_train,
    probe_local_onnx,
    probe_neural_node, prune_curated_dataset_slices, register_trained_voice_to_vault,
    run_live_vc_preview_file, submit_neural_train, surgical_patch_vocal_buffer_with_node,
    write_lyrics_file_atomic, AssKaraokeStyleOptions,
    AutonomousCoverRequest, BatchAutoPatchRequest, BatchCoverQueueItem, BatchCoverQueueRequest,
    CharacterAssetVault, CommunityDownloadRequest, CoverArchiveRequest, DuetCoverRequest,
    DuetRoutingMode, ExportRequest,
    FallbackPolicy, LiveVcPreviewConfig, LocalOnnxConfig, LocalOnnxExecutionProvider,
    ModelTier, NeuralNodeConfig, NeuralTrainRequest, PipelineConfig, PipelineOrchestrator,
    PublicSourcingConfig, RegisterAssetInput, SceneDirector, SurgicalPatchRequest, TrainJobState,
    UpdateAssetInput, VoiceHuntRequest, VoiceTargetConfig,
};
use veora_dsp::{
    decode_audio_file, detect_backing_key_and_tuning, estimate_tempo_bpm,
    export_master_audio_file, export_wav, inspect_vocal_quality, remix_vocal_with_backing_file,
    AcousticVenueParams, CurationConfig, DelaySyncMode, ExportBitDepth, LoudnessPreset,
    MasterExportRequest, StudioHarmonyMode, StudioMixProfile, VenuePreset,
    VocalBackingRemixRequest, WavBitDepth,
};
use veora_nn::{distill_voice_capsule, inspect_safetensors_file, VoiceDnaCapsule};

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn parse_all_args(args: &[String], flag: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .collect()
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

fn print_usage() {
    eprintln!(
        "Veora v{} — 100% Pure-Native Living Acoustic Performance Engine

USAGE:
  veora direct (--song <audio> | --demo | --void) [OPTIONS]
  veora forge --input <vocal_or_song> --name <VoiceName> --output <voice.vvoice> [--separate]
  veora curate --input <file_or_dir> [--input ...] --name <VoiceName> --output-dir <dir> [--separate] [--pre-dereverb|--dereverb] [--speaker-cluster <id>] [--json] [OPTIONS]
  veora curate-prune --manifest <curation_manifest.json> --exclude <slice.wav> [--exclude ...] [--json]
  veora hunt --prompt '<character + song request>' [--ref <15s_clip.wav>] [--online] [--json]
  veora vault (list | health [--no-sha256] | register --name <n> --model <p> | update --id <id> | remove --id <id>) [--json]
  veora node (status [--url <url>] [--json] | diagnose [--url <url>] [--json] | configure --url <url> [--token <tok>] [--policy strict|preview] [--timeout <sec>])
  veora onnx (status [--json] | clear-pool [--json] | configure [--dylib <path>] [--separator-model <path.onnx>] [--rmvpe-model <path.onnx>] [--contentvec-model <path.onnx>] [--rvc-model <path.onnx>] [--rvc-index <path>] [--index-rate <0..1>] [--rvc-sr <hz>] [--speaker-id <id>] [--rvc-chunk-secs <sec>] [--rvc-overlap-secs <sec>] [--pool-max-mb <0..16384>] [--fp16|--no-fp16] [--ep auto|cpu|cuda|coreml|directml] [--enable|--disable] [--json])
  veora train (--dataset <slices_dir> --name <VoiceName> [--epochs 200] [--wait] [--json] | status --job-id <id> [--auto-register] [--json] | cancel --job-id <id> [--json])
  veora inspect <file.vvoice | file.safetensors>
  veora inspect-qc --vocal <audio> [--json]
  veora patch --vocal <audio> --start <sec> --end <sec> --output <out.wav> [OPTIONS]
  veora master --input <audio> --output <out.flac|out.wav> [--preset spotify|apple_music|bilibili|club|custom] [--format wav24|wav32f|flac24] [--target-lufs <num>] [--true-peak <num>] [--sample-rate <hz>] [--ref-tone <ref.wav>] [--ref-strength 0.65] [--json]
  veora remix --vocal <vocal.wav> --backing <backing.wav> --output <out.flac|out.wav> [--vocal-gain-db 0] [--backing-gain-db 0] [--reverb-wet 0.12] [--ref-tone <ref.wav>] [--ref-strength 0.65] [--align-ref-vocal <orig_vocal.wav>] [--align-max-ms 40] [--preset spotify|apple_music|bilibili|club|custom] [--format wav24|wav32f|flac24] [--json]
  veora live-preview --input <mic.wav> --output <out.wav> [--model <voice.onnx|.pth>] [--index <voice.veora_index>] [--ref <clip.wav>] [--semitone 0] [--formant 0] [--index-rate 0.5] [--block-ms 320] [--vad-db -42] [--strict] [--json]
  veora archive --title <name> --output-dir <dir> [--character <name>] [--master <path>] [--vocal <path>] [--backing <path>] [--harmony <path>] [--backend <name>] [--no-zip] [--json]
  veora duet --vocal-a <path> --vocal-b <path> --output-dir <dir> [--backing <path>] [--mode alternating|strict|chorus_both] [--pan-width 0.35] [--balance-db 0] [--crossfade-ms 45] [--chorus-rank 0.70] [--preset spotify|apple_music|bilibili|club|custom] [--format wav24|wav32f|flac24] [--json]
  veora produce --song <audio> [--voice <voice.vvoice|vocal.wav>] [OPTIONS]
  veora --version

OPTIONS (direct):
  --song <path>            Local audio file (WAV/FLAC/MP3/OGG/M4A/AAC)
  --demo                   Built-in studio acoustic demo stage
  --void                   Create From Void (zero-input neural singing sanctuary)
  --voice <path>           Add .vvoice capsule or distill audio into a Voice Star (repeatable)
  --direction <text>       Semantic Director prompt (ZH/EN)
  --venue <preset>         booth | studio | hall | cathedral | arena | void
  --target-lufs <num>      Master loudness target (default: -12.0)
  --output-dir <dir>       Output folder (default: ./outputs/living_scene)

OPTIONS (forge):
  --input <path>           5-30s dry vocal or song clip
  --name <name>            Voice DNA Star name
  --output <path.vvoice>   Output portable ~62 KB .vvoice neural capsule
  --separate               Run dual-resolution vocal isolation before distillation

OPTIONS (produce):
  --song <path>            Source song audio file
  --voice <path>           Target .vvoice capsule or reference vocal clip
  --transpose <n>          Semitone shift (default: 0)
  --protect <0.0..0.5>     Consonant residual protection (default: 0.35)
  --formant-shift <num>    Vocal-tract formant scale (default: 1.0)
  --target-lufs <num>      Master loudness target (default: -12.0)
  --output-dir <dir>       Output folder (default: ./outputs/cover)
",
        env!("CARGO_PKG_VERSION")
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

    match cmd {
        "--version" | "-V" | "version" => {
            println!("veora {} (pure-native {})", env!("CARGO_PKG_VERSION"), native_simd_profile());
        }
        "forge" => run_forge(&args),
        "curate" => run_curate(&args),
        "curate-prune" => run_curate_prune(&args),
        "hunt" => run_hunt(&args),
        "vault" => run_vault(&args),
        "batch-cover" => run_batch_cover(&args),
        "download-model" => run_download_model(&args),
        "node" => run_node(&args),
        "onnx" => run_onnx(&args),
        "train" => run_train(&args),
        "inspect" => run_inspect(&args),
        "inspect-qc" => run_inspect_qc(&args),
        "inspect-key" => run_inspect_key(&args),
        "patch" => run_patch(&args),
        "master" => run_master(&args),
        "remix" => run_remix(&args),
        "live-preview" => run_live_preview(&args),
        "archive" => run_archive(&args),
        "lyrics-ass" => run_lyrics_ass(&args),
        "duet" => run_duet(&args),
        "direct" => run_direct(&args),
        "produce" => run_produce(&args).await,
        _ => {
            print_usage();
            std::process::exit(1);
        }
    }
}

fn run_forge(args: &[String]) {
    let input = parse_arg(args, "--input").unwrap_or_else(|| {
        print_usage();
        std::process::exit(1);
    });
    let name = parse_arg(args, "--name").unwrap_or_else(|| "CustomVoice".to_string());
    let output = parse_arg(args, "--output").unwrap_or_else(|| format!("{name}.vvoice"));
    let auto_separate = args.iter().any(|a| a == "--separate");

    let audio = decode_audio_file(Path::new(&input)).unwrap_or_else(|e| {
        eprintln!("Failed to decode {}: {e}", input);
        std::process::exit(1);
    });
    println!("[Veora Forge] Distilling neural Voice DNA from {input} (auto_separate={auto_separate})...");
    let (capsule, report) = distill_voice_capsule(&audio, &name, auto_separate).unwrap_or_else(|e| {
        eprintln!("Voice DNA distillation failed: {e}");
        std::process::exit(1);
    });
    let out_path = PathBuf::from(&output);
    let bytes = capsule.save_to_file(&out_path).unwrap_or_else(|e| {
        eprintln!("Failed to save .vvoice capsule: {e}");
        std::process::exit(1);
    });

    println!("\n=== VOICE DNA CAPSULE FORGED ===");
    println!("Name:        {}", capsule.meta.name);
    println!("Star ID:     {}", capsule.meta.star_id);
    println!("File:        {} ({:.1} KB)", out_path.display(), bytes as f64 / 1024.0);
    println!("Params:      {}", capsule.net.param_count());
    println!("Loss:        {:.5} -> {:.5}", report.initial_loss, report.final_loss);
    println!("Elapsed:     {} ms ({} frames)", report.elapsed_ms, report.trained_frames);
    println!(
        "Fingerprint: centroid={:.0} Hz | vibrato={:.1} Hz | HNR={:.2}",
        report.centroid_hz, report.vibrato_hz, report.mean_hnr
    );
}

fn run_inspect(args: &[String]) {
    let Some(target) = args.get(1) else {
        eprintln!("Usage: veora inspect <file.vvoice | file.safetensors>");
        std::process::exit(1);
    };
    let path = Path::new(target);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "vvoice" {
        let cap = VoiceDnaCapsule::load_from_file(path).unwrap_or_else(|e| {
            eprintln!("Invalid .vvoice capsule: {e}");
            std::process::exit(1);
        });
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        println!("Format:      VEORAVOX (.vvoice) v1");
        println!("Name:        {}", cap.meta.name);
        println!("Star ID:     {}", cap.meta.star_id);
        println!("Size:        {} bytes ({:.1} KB)", size, size as f64 / 1024.0);
        println!("Params:      {}", cap.net.param_count());
        println!(
            "Coords:      brightness_x={:.2}, register_y={:.2}",
            cap.meta.brightness_x, cap.meta.register_y
        );
        println!(
            "Acoustics:   centroid={:.0} Hz | median_midi={:?} | vibrato={:.1} Hz | HNR={:.2}",
            cap.meta.centroid_hz, cap.meta.median_midi, cap.meta.natural_vibrato_hz, cap.meta.mean_hnr
        );
        println!(
            "Training:    {} frames | loss {:.5} -> {:.5}",
            cap.meta.trained_frames, cap.meta.training_loss_initial, cap.meta.training_loss_final
        );
    } else if ext == "safetensors" {
        let summary = inspect_safetensors_file(path).unwrap_or_else(|e| {
            eprintln!("Invalid .safetensors file: {e}");
            std::process::exit(1);
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    } else {
        eprintln!("Unsupported inspection format '.{ext}' (expected .vvoice or .safetensors)");
        std::process::exit(1);
    }
}

fn run_duet(args: &[String]) {
    let output_dir = parse_arg(args, "--output-dir")
        .unwrap_or_else(|| "./outputs/duet".to_string());
    let mode = parse_arg(args, "--mode")
        .map(|m| DuetRoutingMode::from_name(&m))
        .unwrap_or_default();
    let duet_pan_width = parse_arg(args, "--pan-width")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.35);
    let balance_b_db = parse_arg(args, "--balance-db")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let crossfade_ms = parse_arg(args, "--crossfade-ms")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(45.0);
    let chorus_rank_threshold = parse_arg(args, "--chorus-rank")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.70);
    let master_preset = parse_arg(args, "--preset")
        .map(|p| LoudnessPreset::from_name(&p).unwrap_or(LoudnessPreset::Spotify));
    let master_format = parse_arg(args, "--format").map(|f| match f.to_ascii_lowercase().as_str() {
        "wav24" | "int24" => ExportBitDepth::Wav24,
        "wav32f" | "f32" | "float32" => ExportBitDepth::Wav32f,
        _ => ExportBitDepth::Flac24,
    });
    let as_json = args.iter().any(|a| a == "--json");
    let lyrics_path = parse_arg(args, "--lyrics");

    if let (Some(song_audio_path), Some(character_a), Some(character_b)) = (
        parse_arg(args, "--song"),
        parse_arg(args, "--char-a"),
        parse_arg(args, "--char-b"),
    ) {
        let data_dir = parse_arg(args, "--data-dir")
            .map(PathBuf::from)
            .unwrap_or_else(default_data_dir);
        let req = veora_core::AutonomousDuetRequest {
            song_audio_path,
            character_a,
            character_b,
            song_title: parse_arg(args, "--title"),
            output_dir,
            transpose_a: parse_arg(args, "--transpose-a").and_then(|v| v.parse::<i8>().ok()),
            transpose_b: parse_arg(args, "--transpose-b").and_then(|v| v.parse::<i8>().ok()),
            mode,
            chorus_rank_threshold,
            duet_pan_width,
            balance_b_db,
            crossfade_ms,
            master_preset,
            master_format,
            allow_online_lookup: args.iter().any(|a| a == "--online"),
            lyrics_path: lyrics_path.clone(),
        };
        let outcome = veora_core::execute_autonomous_duet(&req, &data_dir).unwrap_or_else(|e| {
            eprintln!("Autonomous duet cover failed: {e}");
            std::process::exit(1);
        });
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&outcome).expect("serialize autonomous duet outcome")
            );
            return;
        }
        println!(
            "[Veora Auto-Duet] {} + {} | {} phrases ({:.1}s) | A={:.1}s B={:.1}s Both={:.1}s | vocal_qc={}/100",
            outcome.character_a,
            outcome.character_b,
            outcome.duet.plan.segments.len(),
            outcome.duet.plan.total_duration_sec,
            outcome.duet.plan.lead_a_sec,
            outcome.duet.plan.lead_b_sec,
            outcome.duet.plan.both_duet_sec,
            outcome.duet.vocal_qc.health_score
        );
        println!("  Duet vocal: {}", outcome.duet.duet_vocal_path);
        if let Some(ref master) = outcome.duet.master_mix_path {
            println!("  Master mix: {master}");
        }
        for w in &outcome.warnings {
            println!("  [WARN] {w}");
        }
        return;
    }

    let vocal_a_path = parse_arg(args, "--vocal-a").unwrap_or_else(|| {
        eprintln!("Missing required --vocal-a <path> (or pass --song <path> --char-a <name> --char-b <name>)");
        std::process::exit(1);
    });
    let vocal_b_path = parse_arg(args, "--vocal-b").unwrap_or_else(|| {
        eprintln!("Missing required --vocal-b <path>");
        std::process::exit(1);
    });
    let backing_path = parse_arg(args, "--backing");

    let req = DuetCoverRequest {
        vocal_a_path,
        vocal_b_path,
        backing_path,
        output_dir,
        mode,
        chorus_rank_threshold,
        duet_pan_width,
        balance_b_db,
        crossfade_ms,
        master_preset,
        master_format,
        lyrics_path,
    };
    let outcome = execute_duet_cover_file(&req).unwrap_or_else(|e| {
        eprintln!("Duet cover failed: {e}");
        std::process::exit(1);
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&outcome).expect("serialize duet outcome")
        );
        return;
    }
    println!(
        "[Veora Duet] {} phrases ({:.1}s) | A={:.1}s B={:.1}s Both={:.1}s | vocal_qc={}/100",
        outcome.plan.segments.len(),
        outcome.plan.total_duration_sec,
        outcome.plan.lead_a_sec,
        outcome.plan.lead_b_sec,
        outcome.plan.both_duet_sec,
        outcome.vocal_qc.health_score
    );
    println!("  Duet vocal: {}", outcome.duet_vocal_path);
    if let Some(ref master) = outcome.master_mix_path {
        println!("  Master mix: {master}");
    }
    for w in &outcome.warnings {
        println!("  [WARN] {w}");
    }
}

fn run_direct(args: &[String]) {
    let use_demo = args.iter().any(|a| a == "--demo");
    let use_void = args.iter().any(|a| a == "--void");
    let song_arg = parse_arg(args, "--song");
    if !use_demo && !use_void && song_arg.is_none() {
        eprintln!("Error: provide --song <audio>, --demo, or --void.");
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
    let voices = parse_all_args(args, "--voice");

    let data_dir = default_data_dir();
    let orch = Arc::new(PipelineOrchestrator::open(&data_dir).expect("open PipelineOrchestrator"));
    let director = SceneDirector::new(Arc::clone(&orch));

    let mut scene = if use_void {
        println!("[Veora v2 Native] Materializing Living Sanctuary from Void...");
        director.create_void_scene(8.0).expect("create void scene")
    } else if use_demo {
        println!("[Veora v2 Native] Atomizing studio demo & forging neural .vvoice capsule...");
        director.create_demo_scene().expect("create demo scene")
    } else {
        let p = song_arg.unwrap();
        println!("[Veora v2 Native] Atomizing {p} into breath-bounded phrases...");
        director
            .create_scene_from_song(Path::new(&p))
            .expect("create scene from song")
    };

    for vpath in &voices {
        let p = Path::new(vpath);
        let is_capsule = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("vvoice"));
        if is_capsule {
            println!("[Veora v2 Native] Mounting .vvoice star: {vpath}");
            scene = director
                .import_vvoice_star(&scene.scene_id, p)
                .expect("import vvoice");
        } else {
            let vname = p.file_stem().and_then(|s| s.to_str()).unwrap_or("VoiceStar");
            let (updated, rep) = director
                .forge_voice_star(&scene.scene_id, p, vname, true)
                .expect("forge voice star");
            println!(
                "[Veora v2 Native] Forged neural star '{vname}' ({:.1} KB, {} ms, loss {:.4}->{:.4})",
                rep.capsule_bytes as f64 / 1024.0,
                rep.elapsed_ms,
                rep.initial_loss,
                rep.final_loss
            );
            scene = updated;
        }
    }

    if let Some(ref vp) = venue_arg {
        scene = director
            .update_venue(&scene.scene_id, AcousticVenueParams::from_preset(parse_venue_preset(vp)))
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
        "[Veora v2 Native] Parallel HNM crystallizing {} phrase tiles across {} actors...",
        scene.phrases.len() * scene.actors.len(),
        scene.actors.len()
    );
    let finished = director
        .crystallize_scene_streaming(&scene.scene_id, 0.0, Some(0), |aid, pidx, _buf| {
            println!("  [HNM tile ready] actor={aid} phrase=#{pidx}");
        })
        .expect("crystallize scene");

    let master_wav = output_dir.join("living_master_24bit.wav");
    let master_flac = output_dir.join("living_master_24bit.flac");
    let capsule_json = output_dir.join("scene.veora.json");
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
        .expect("export WAV");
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
        .expect("export FLAC");
    director
        .export_scene_capsule_json(&finished.scene_id, &capsule_json)
        .expect("export capsule json");

    let manifest = serde_json::json!({
        "engine": "veora-native-nn",
        "simd": native_simd_profile(),
        "scene_id": finished.scene_id,
        "title": finished.title,
        "is_void": finished.is_void_scene,
        "scale": finished.scale,
        "venue": finished.venue,
        "actors": finished.actors.len(),
        "stars": finished.stars.len(),
        "master_wav": wav_res.master_path,
        "master_flac": flac_res.master_path,
        "scene_capsule": capsule_json,
        "spatial_stems": wav_res.stem_paths,
        "integrated_lufs": wav_res.integrated_lufs,
        "true_peak_dbtp": wav_res.true_peak_dbtp,
    });
    std::fs::write(
        output_dir.join("living_scene_manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .expect("write manifest");

    println!("\n=== VEORA v2 PURE-NATIVE LIVING SCENE SUMMARY ===");
    println!("Engine:        veora-native-nn (Zero Python · {})", native_simd_profile());
    println!("Title:         {} (void={})", finished.title, finished.is_void_scene);
    println!("Key / Scale:   {}", finished.scale.label);
    println!("Venue:         {:?} (RT60 {:.2}s)", finished.venue.preset, finished.venue.decay_seconds);
    println!("Master WAV:    {}", wav_res.master_path);
    println!("Master FLAC:   {}", flac_res.master_path);
    println!("Scene Capsule: {}", capsule_json.display());
    println!("Spatial Stems: {}", wav_res.stem_paths.len());
    println!(
        "Loudness:      {:.2} LUFS | True Peak: {:.2} dBTP",
        wav_res.integrated_lufs, wav_res.true_peak_dbtp
    );
}

async fn run_produce(args: &[String]) {
    let song_arg = parse_arg(args, "--song").unwrap_or_else(|| {
        print_usage();
        std::process::exit(1);
    });
    let output_dir = PathBuf::from(
        parse_arg(args, "--output-dir").unwrap_or_else(|| "./outputs/cover".to_string()),
    );
    std::fs::create_dir_all(&output_dir).expect("create output_dir");

    let orch = PipelineOrchestrator::open(default_data_dir()).expect("open orchestrator");
    let mut project = orch
        .ingest_source_song(Path::new(&song_arg), None)
        .expect("ingest song");
    let mut cfg: PipelineConfig = project.config.clone();
    cfg.semitones = parse_arg(args, "--transpose").and_then(|s| s.parse().ok()).unwrap_or(0.0);
    cfg.protect = parse_arg(args, "--protect").and_then(|s| s.parse().ok()).unwrap_or(0.35);
    cfg.formant_shift = parse_arg(args, "--formant-shift").and_then(|s| s.parse().ok()).unwrap_or(1.0);
    cfg.mix_params.master_target_lufs = parse_arg(args, "--target-lufs").and_then(|s| s.parse().ok()).unwrap_or(-12.0);

    if let Some(voice_arg) = parse_arg(args, "--voice") {
        let p = Path::new(&voice_arg);
        if p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("vvoice")) {
            cfg.voice_target = VoiceTargetConfig::NativeCapsule { capsule_path: voice_arg };
        } else {
            project = orch.load_reference_vocal(&project.project_id, p).expect("load reference vocal");
            cfg.voice_target = project.config.voice_target.clone();
        }
    }

    let finished = orch
        .run_pipeline(&project.project_id, Some(cfg))
        .await
        .expect("run native pipeline");
    let out_wav = output_dir.join("master_24bit.wav");
    let res = orch
        .export_master(
            &finished.project_id,
            &ExportRequest {
                output_path: out_wav.to_string_lossy().into_owned(),
                format: ExportBitDepth::Wav24,
                target_sample_rate: 48_000,
                export_stems: true,
            },
        )
        .expect("export master");
    println!(
        "Pure-native cover exported: {} ({:.2} LUFS | {:.2} dBTP | {} stems)",
        res.master_path, res.integrated_lufs, res.true_peak_dbtp, res.stem_paths.len()
    );
}

fn run_inspect_qc(args: &[String]) {
    let vocal_path = parse_arg(args, "--vocal")
        .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
        .unwrap_or_else(|| {
            print_usage();
            std::process::exit(1);
        });
    let as_json = args.iter().any(|a| a == "--json");
    let lyrics_path = parse_arg(args, "--lyrics");

    let audio = decode_audio_file(Path::new(&vocal_path)).unwrap_or_else(|e| {
        eprintln!("Failed to decode {}: {e}", vocal_path);
        std::process::exit(1);
    });
    let report = inspect_vocal_quality(&audio);
    let parsed_lyrics = lyrics_path.as_deref().map(|lp| {
        veora_core::parse_lyrics_file(Path::new(lp), Some(report.duration_sec as f64))
            .unwrap_or_else(|e| {
                eprintln!("Failed to parse lyrics {}: {e}", lp);
                std::process::exit(1);
            })
    });
    let annotated = parsed_lyrics
        .as_ref()
        .map(|lyr| veora_core::annotate_defects_with_lyrics(&report.defects, lyr));

    if as_json {
        if let (Some(ref lyr), Some(ref ann)) = (parsed_lyrics, annotated) {
            let payload = serde_json::json!({
                "report": report,
                "lyrics": lyr,
                "annotated_defects": ann,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&payload).expect("serialize qc+lyrics report")
            );
        } else {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).expect("serialize qc report")
            );
        }
        return;
    }

    println!(
        "[Veora QC] {} | {:.2}s | Health: {:.1}/100 | Voiced: {:.1}% | Peak: {:.2} dBFS",
        vocal_path,
        report.duration_sec,
        report.health_score,
        report.voiced_ratio * 100.0,
        report.peak_dbfs
    );
    println!(
        "  Defects: {} total (octave_jumps={}, hard_clips={}, sibilance_spikes={}, voicing_dropouts={})",
        report.defect_counts.total(),
        report.defect_counts.octave_jumps,
        report.defect_counts.hard_clips,
        report.defect_counts.sibilance_spikes,
        report.defect_counts.voicing_dropouts
    );
    for (idx, d) in report.defects.iter().take(20).enumerate() {
        let lyric_tag = annotated
            .as_ref()
            .and_then(|a| a.get(idx))
            .and_then(|a| a.lyric_text.as_deref())
            .map(|t| format!(" | lyric: \"{}\"", t))
            .unwrap_or_default();
        println!(
            "  #{:<2} [{:>6.2}s - {:>6.2}s] sev={:.2} {:?}: {} | suggest: pitch={:+.1}st deess={:.2} declip={:.2} gain={:+.1}dB{}",
            d.id,
            d.start_sec,
            d.end_sec,
            d.severity,
            d.kind,
            d.summary,
            d.suggested_patch.pitch_shift_semitones,
            d.suggested_patch.deess_amount,
            d.suggested_patch.declip_strength,
            d.suggested_patch.gain_db,
            lyric_tag
        );
    }
    if report.defects.len() > 20 {
        println!(
            "  ... and {} more (pass --json for full list)",
            report.defects.len() - 20
        );
    }
}

fn run_patch(args: &[String]) {
    let vocal_path = parse_arg(args, "--vocal").unwrap_or_else(|| {
        print_usage();
        std::process::exit(1);
    });
    let auto_all = args.iter().any(|a| a == "--auto-all");
    let start_sec: f32 = if auto_all {
        0.0
    } else {
        parse_arg(args, "--start")
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                eprintln!("Missing or invalid --start <sec>");
                std::process::exit(1);
            })
    };
    let end_sec: f32 = if auto_all {
        0.0
    } else {
        parse_arg(args, "--end")
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                eprintln!("Missing or invalid --end <sec>");
                std::process::exit(1);
            })
    };
    let output_path = parse_arg(args, "--output").unwrap_or_else(|| {
        eprintln!("Missing --output <out.wav>");
        std::process::exit(1);
    });

    let audio = decode_audio_file(Path::new(&vocal_path)).unwrap_or_else(|e| {
        eprintln!("Failed to decode {}: {e}", vocal_path);
        std::process::exit(1);
    });

    let capsule = parse_arg(args, "--voice").map(|vp| {
        VoiceDnaCapsule::load_from_file(Path::new(&vp)).unwrap_or_else(|e| {
            eprintln!("Failed to load .vvoice capsule {}: {e}", vp);
            std::process::exit(1);
        })
    });

    let neural_model_path = parse_arg(args, "--model");
    let neural_index_path = parse_arg(args, "--index");
    let neural_reference_clip_path = parse_arg(args, "--ref");
    let resynth_with_voice =
        capsule.is_some() || neural_model_path.is_some() || neural_reference_clip_path.is_some();

    let req = SurgicalPatchRequest {
        start_sec,
        end_sec,
        crossfade_ms: parse_arg(args, "--crossfade-ms")
            .and_then(|s| s.parse().ok())
            .unwrap_or(80.0),
        pitch_shift_semitones: parse_arg(args, "--pitch")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0),
        deess_amount: parse_arg(args, "--deess")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0),
        declip_strength: parse_arg(args, "--declip")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0),
        gain_db: parse_arg(args, "--gain-db")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0),
        resynth_with_voice,
        protect: parse_arg(args, "--protect")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.42),
        formant_shift: parse_arg(args, "--formant-shift")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1.0),
        neural_model_path,
        neural_index_path,
        neural_reference_clip_path,
        pitch_brush_semitones: parse_arg(args, "--pitch-brush")
            .map(|s| {
                s.split(',')
                    .filter_map(|p| p.trim().parse::<f32>().ok())
                    .collect()
            })
            .unwrap_or_default(),
    };

    let data_dir = default_data_dir();
    if auto_all {
        let batch_req = BatchAutoPatchRequest {
            min_severity: parse_arg(args, "--min-severity")
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.35),
            max_defects: parse_arg(args, "--max-defects")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8),
            crossfade_ms: req.crossfade_ms,
            resynth_with_voice: req.resynth_with_voice,
            protect: req.protect,
            formant_shift: req.formant_shift,
            neural_model_path: req.neural_model_path.clone(),
            neural_index_path: req.neural_index_path.clone(),
            neural_reference_clip_path: req.neural_reference_clip_path.clone(),
        };
        let (patched, bres) = batch_auto_patch_vocal_buffer_with_node(
            &audio,
            &batch_req,
            capsule.as_ref(),
            Some(&data_dir),
        )
        .unwrap_or_else(|e| {
            eprintln!("Batch auto-patch failed: {e}");
            std::process::exit(1);
        });
        export_wav(
            &patched,
            Path::new(&output_path),
            WavBitDepth::Int24,
            patched.sample_rate,
        )
        .unwrap_or_else(|e| {
            eprintln!("Failed to write {}: {e}", output_path);
            std::process::exit(1);
        });
        println!(
            "[Veora Batch Patch] Patched {}/{} defects -> {} | Health: {:.1} -> {:.1} | Defects: {} -> {}",
            bres.defects_patched,
            bres.defects_targeted,
            output_path,
            bres.before.health_score,
            bres.after.health_score,
            bres.before.defect_counts.total(),
            bres.after.defect_counts.total(),
        );
        for w in &bres.warnings {
            println!("  [WARN] {w}");
        }
        return;
    }

    let (patched, result) =
        surgical_patch_vocal_buffer_with_node(&audio, &req, capsule.as_ref(), Some(&data_dir))
            .unwrap_or_else(|e| {
                eprintln!("Surgical patch failed: {e}");
                std::process::exit(1);
            });

    export_wav(
        &patched,
        Path::new(&output_path),
        WavBitDepth::Int24,
        patched.sample_rate,
    )
    .unwrap_or_else(|e| {
        eprintln!("Failed to write {}: {e}", output_path);
        std::process::exit(1);
    });

    println!(
        "[Veora Patch] [{:.2}s - {:.2}s] ({}) -> {} | Health: {:.1} -> {:.1} | Defects: {} -> {}",
        result.patched_start_sec,
        result.patched_end_sec,
        result.backend_used,
        output_path,
        result.before.health_score,
        result.after.health_score,
        result.before.defect_counts.total(),
        result.after.defect_counts.total()
    );
    for w in &result.warnings {
        println!("  [WARN] {w}");
    }
}

fn run_curate(args: &[String]) {
    let inputs: Vec<PathBuf> = parse_all_args(args, "--input")
        .into_iter()
        .map(PathBuf::from)
        .collect();
    if inputs.is_empty() {
        eprintln!("Missing --input <file_or_dir>");
        print_usage();
        std::process::exit(1);
    }
    let name = parse_arg(args, "--name").unwrap_or_else(|| "CustomVoice".to_string());
    let output_dir = PathBuf::from(
        parse_arg(args, "--output-dir").unwrap_or_else(|| format!("./outputs/curated_{name}")),
    );
    let forge_vvoice = args.iter().any(|a| a == "--forge-vvoice");
    let as_json = args.iter().any(|a| a == "--json");
    let data_dir = parse_arg(args, "--data-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_data_dir);

    let mut cfg = CurationConfig {
        separate_vocals: args.iter().any(|a| a == "--separate"),
        dereverb_lead: args.iter().any(|a| a == "--dereverb" || a == "--pre-dereverb"),
        deduplicate_slices: !args.iter().any(|a| a == "--no-dedup"),
        ..Default::default()
    };
    if let Some(v) = parse_arg(args, "--min-sim").and_then(|s| s.parse().ok()) {
        cfg.min_speaker_similarity = v;
    }
    if let Some(v) = parse_arg(args, "--min-snr").and_then(|s| s.parse().ok()) {
        cfg.min_snr_db = v;
    }
    if let Some(v) = parse_arg(args, "--dedup-threshold").and_then(|s| s.parse::<f32>().ok()) {
        if v.is_finite() {
            cfg.dedup_similarity_threshold = v.clamp(0.85, 0.999);
        }
    }
    if let Some(cid) = parse_arg(args, "--speaker-cluster").and_then(|s| s.parse::<usize>().ok()) {
        cfg.target_speaker_cluster = Some(cid);
    }
    let auto_bwe = args.iter().any(|a| a == "--auto-bwe");

    if !as_json {
        println!(
            "[Veora Curate] Purifying {} input path(s) for '{}' -> {} (pre_dereverb={}, auto_bwe={}) ...",
            inputs.len(),
            name,
            output_dir.display(),
            cfg.dereverb_lead,
            auto_bwe
        );
    }
    let outcome = curate_dataset_files_with_options(
        &inputs,
        &output_dir,
        &name,
        &cfg,
        forge_vvoice,
        Some(&data_dir),
        auto_bwe,
    )
    .unwrap_or_else(|e| {
        eprintln!("Dataset curation failed: {e}");
        std::process::exit(1);
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&outcome).expect("serialize curation outcome")
        );
        return;
    }
    let r = &outcome.curation;
    println!(
        "[Veora Curate] Done: {} files ({:.1}s) -> {} accepted slices ({:.1}s, mean SNR {:.1} dB, mean speaker sim {:.2}) | {} rejected (short={}, snr={}, voiced={}, clip={}, off_speaker={}, dup={})",
        r.total_input_files,
        r.total_input_sec,
        r.accepted_slices,
        r.accepted_duration_sec,
        r.mean_snr_db,
        r.mean_speaker_similarity,
        r.rejected_slices,
        r.rejection_breakdown.too_short,
        r.rejection_breakdown.low_snr,
        r.rejection_breakdown.low_voicing,
        r.rejection_breakdown.hard_clipped,
        r.rejection_breakdown.off_speaker_outlier,
        r.rejection_breakdown.near_duplicate
    );
    if r.speaker_clusters.len() > 1 {
        let desc: Vec<String> = r
            .speaker_clusters
            .iter()
            .map(|c| {
                format!(
                    "#{}({}{}段/{:.1}s/{})",
                    c.cluster_id,
                    if c.selected { "*" } else { "" },
                    c.slice_count,
                    c.total_duration_sec,
                    c.representative_source
                )
            })
            .collect();
        println!(
            "[Veora Curate] Discovered {} speaker clusters (selected #{}): {}",
            r.speaker_clusters.len(),
            r.selected_cluster_id,
            desc.join(", ")
        );
    }
    if let Some(ref db) = outcome.pre_dereverb_backend {
        println!("  Pre-DeReverb: {db}");
    }
    if outcome.bandwidth_extended_slices > 0 {
        println!(
            "  BWE:        {} slice(s) restored via {}",
            outcome.bandwidth_extended_slices,
            outcome
                .bandwidth_extension_backend
                .as_deref()
                .unwrap_or("local-onnx:bwe")
        );
    }
    if let Some(ref sc) = r.spectral_ceiling {
        println!(
            "  Spectral:   median {:.1} kHz (range {:.1}–{:.1} kHz) | {:?} | limited {}/{} ({:.0}%){}",
            sc.median_cutoff_hz / 1000.0,
            sc.min_cutoff_hz / 1000.0,
            sc.max_cutoff_hz / 1000.0,
            sc.grade,
            sc.bandwidth_limited_slices,
            sc.total_audited_slices,
            sc.bandwidth_limited_ratio * 100.0,
            if sc.needs_bandwidth_extension {
                " [BWE RECOMMENDED]"
            } else {
                ""
            }
        );
    }
    if let Some(ref gate) = outcome.readiness {
        println!(
            "  Readiness:  {}/100 ({:?}) | dur={} snr={} purity={} voiced={} | recommended_epochs={}",
            gate.score,
            gate.grade,
            gate.duration_score,
            gate.snr_score,
            gate.purity_score,
            gate.voicing_score,
            gate.recommended_epochs
        );
        for risk in &gate.risks {
            println!("  [RISK] {risk}");
        }
    }
    if let Some(ref cov) = outcome.coverage {
        let range_str = match (&cov.min_note, &cov.max_note, &cov.median_note) {
            (Some(lo), Some(hi), Some(med)) => {
                format!("{lo}..{hi} (median {med}, span {:.1} st)", cov.span_semitones)
            }
            _ => "n/a".to_string(),
        };
        println!(
            "  Coverage:   {}/100 | pitch {range_str} | high>=G4 {:.1}%{} | vowel_balance={}/100 (warm={:.0}% mid={:.0}% bright={:.0}%)",
            cov.coverage_score,
            cov.high_register_ratio * 100.0,
            if cov.high_register_scarce { " [SCARCE]" } else { "" },
            cov.vowel_balance_score,
            cov.warm_formant_ratio * 100.0,
            cov.mid_formant_ratio * 100.0,
            cov.bright_formant_ratio * 100.0
        );
        for tip in &cov.suggestions {
            println!("  [COVERAGE] {tip}");
        }
    }
    println!("  Slices dir: {}", outcome.slices_dir);
    println!("  Manifest:   {}", outcome.manifest_path);
    if let Some(cap) = &outcome.vvoice_capsule_path {
        println!("  Preview:    {cap}");
    }
    for w in &r.warnings {
        println!("  [WARN] {w}");
    }
}

fn run_hunt(args: &[String]) {
    let prompt = parse_arg(args, "--prompt")
        .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
        .unwrap_or_else(|| {
            eprintln!("Missing --prompt \"<character + song>\"");
            print_usage();
            std::process::exit(1);
        });
    let req = VoiceHuntRequest {
        prompt,
        character_override: parse_arg(args, "--character"),
        song_override: parse_arg(args, "--song"),
        reference_clip_path: parse_arg(args, "--ref"),
        allow_online_lookup: args.iter().any(|a| a == "--online"),
    };
    let as_json = args.iter().any(|a| a == "--json");
    let data_dir = default_data_dir();
    if let Some(song_audio_path) = parse_arg(args, "--song-audio") {
        let output_dir = parse_arg(args, "--output-dir")
            .unwrap_or_else(|| "./autonomous_cover_out".to_string());
        let raw_source_paths = parse_all_args(args, "--raw-source");
        let allow_public_sourcing = args.iter().any(|a| a == "--public-sourcing");
        let sourcing_config = if allow_public_sourcing {
            let mut sc = PublicSourcingConfig::default();
            if let Some(bin) = parse_arg(args, "--ytdlp-bin") {
                sc.ytdlp_bin = Some(bin);
            }
            if let Some(mins) = parse_arg(args, "--sourcing-max-min").and_then(|v| v.parse::<u32>().ok()) {
                sc.target_duration_secs = (mins as f32) * 60.0;
            }
            Some(sc)
        } else {
            None
        };
        let allow_auto_train = args.iter().any(|a| a == "--auto-train");
        let pre_dereverb = args.iter().any(|a| a == "--pre-dereverb" || a == "--dereverb");
        let train_epochs = parse_arg(args, "--epochs").and_then(|v| v.parse::<u32>().ok());
        let run_post_qc = !args.iter().any(|a| a == "--no-qc");
        let harmony_mode = match parse_arg(args, "--harmony") {
            Some(raw) => StudioHarmonyMode::from_name(&raw).unwrap_or_else(|| {
                eprintln!(
                    "Error: unknown --harmony '{raw}'. Expected off | third_above | third_below | octave | third_and_octave."
                );
                std::process::exit(1);
            }),
            None => StudioHarmonyMode::Off,
        };
        let harmony_gain_db = parse_arg(args, "--harmony-gain-db")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(-9.0);
        let breath_control = parse_arg(args, "--breath")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        let comp_amount = parse_arg(args, "--comp")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.35);
        let plosive_guard = parse_arg(args, "--plosive-guard")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        let deesser_amount = parse_arg(args, "--deesser")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.35);
        let vocal_deharsh = parse_arg(args, "--vocal-deharsh")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        let vocal_tuner = parse_arg(args, "--vocal-tuner")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        let vocal_formant_shift = parse_arg(args, "--vocal-formant")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        let auto_formant_guard = !args.iter().any(|a| a == "--no-auto-formant");
        let mix_profile = match parse_arg(args, "--mix-profile") {
            Some(raw) => StudioMixProfile::parse_str(&raw).unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            }),
            None => StudioMixProfile::Custom,
        };
        let auto_req = AutonomousCoverRequest {
            prompt: req.prompt,
            song_audio_path,
            output_dir,
            character_override: req.character_override,
            song_override: req.song_override,
            reference_clip_path: req.reference_clip_path,
            raw_source_paths,
            allow_online_lookup: req.allow_online_lookup,
            allow_public_sourcing,
            sourcing_config,
            allow_auto_train,
            train_epochs,
            train_poll_interval_ms: None,
            train_max_wait_secs: None,
            pre_dereverb,
            run_post_qc,
            harmony_mode,
            harmony_gain_db,
            breath_control,
            comp_amount,
            plosive_guard,
            deesser_amount,
            vocal_deharsh,
            vocal_tuner,
            vocal_formant_shift,
            auto_formant_guard,
            mix_profile,
        };
        let outcome = execute_autonomous_cover(&auto_req, &data_dir).unwrap_or_else(|e| {
            eprintln!("Autonomous cover execution failed: {e}");
            std::process::exit(1);
        });
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&outcome).expect("serialize autonomous cover outcome")
            );
            return;
        }
        println!(
            "[Veora Autonomous Cover] Character='{}' | Song='{}' | Tier={:?} | Completed={} | Backend={}",
            outcome.plan.intent.character_query,
            outcome.plan.intent.song_query,
            outcome.executed_tier,
            outcome.completed,
            outcome.backend_used
        );
        for (idx, step) in outcome.steps.iter().enumerate() {
            println!(
                "  {}. [{:?}] {} ({} ms) — {}",
                idx + 1,
                step.status,
                step.stage,
                step.elapsed_ms,
                step.detail
            );
        }
        if let Some(src) = &outcome.sourcing_outcome {
            println!(
                "  Sourced Audio: {} file(s), {:.1} s ({}) -> {}",
                src.downloaded_files.len(),
                src.total_duration_sec,
                src.stopped_reason,
                src.output_dir
            );
        }
        if let Some(master) = &outcome.master_mix_path {
            println!("  Master Mix: {master}");
        }
        if let Some(qc) = &outcome.qc_report {
            println!(
                "  Post-QC:    health={:.1}/100, defects={}",
                qc.health_score,
                qc.defects.len()
            );
        }
        if let Some(asset) = &outcome.registered_asset {
            println!(
                "  Vault L1+:  {} ({:?}) -> {}",
                asset.character_name, asset.model_tier, asset.model_path
            );
        }
        for w in &outcome.warnings {
            println!("  [WARN] {w}");
        }
        return;
    }
    let plan = hunt_voice_waterfall(&req, &data_dir).unwrap_or_else(|e| {
        eprintln!("Voice hunt failed: {e}");
        std::process::exit(1);
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&plan).expect("serialize hunt plan")
        );
        return;
    }

    println!(
        "[Veora Hunt] Character='{}' | Song='{}' | Tier={:?}{}",
        plan.intent.character_query,
        plan.intent.song_query,
        plan.selected_tier,
        plan.intent
            .transpose_hint
            .map(|t| format!(" | Transpose={:+}st", t))
            .unwrap_or_default()
    );
    if !plan.local_candidates.is_empty() {
        println!("  Local Candidates ({}):", plan.local_candidates.len());
        for c in plan.local_candidates.iter().take(5) {
            println!(
                "    - [{:?}] {} (score={:.2}{}) -> {}",
                c.model_tier,
                c.character_name,
                c.match_score,
                if c.from_vault { ", vault" } else { "" },
                c.model_path
            );
        }
    }
    if !plan.community_candidates.is_empty() {
        println!("  Community Candidates ({}):", plan.community_candidates.len());
        for c in &plan.community_candidates {
            println!("    - [{}] {} (dl={})", c.source, c.url, c.downloads);
        }
    }
    println!("  Plan:");
    for (idx, step) in plan.execution_steps.iter().enumerate() {
        println!("    {}. {}", idx + 1, step);
    }
    for w in &plan.warnings {
        println!("  [WARN] {w}");
    }
}

fn run_node(args: &[String]) {
    let sub = args.get(1).map(String::as_str).unwrap_or("status");
    let data_dir = default_data_dir();
    let as_json = args.iter().any(|a| a == "--json");

    match sub {
        "configure" => {
            let mut cfg = NeuralNodeConfig::load(&data_dir).unwrap_or_default();
            if let Some(url) = parse_arg(args, "--url") {
                cfg.endpoint_url = url;
            }
            if let Some(tok) = parse_arg(args, "--token") {
                cfg.api_token = if tok.is_empty() { None } else { Some(tok) };
            }
            if let Some(policy) = parse_arg(args, "--policy") {
                cfg.fallback_policy = match policy.to_ascii_lowercase().as_str() {
                    "strict" | "strict_studio" => FallbackPolicy::StrictStudio,
                    _ => FallbackPolicy::AllowPreviewWithWarning,
                };
            }
            if let Some(timeout) = parse_arg(args, "--timeout").and_then(|s| s.parse::<u64>().ok())
            {
                cfg.timeout_secs = timeout.max(5);
            }
            if let Err(e) = cfg.save(&data_dir) {
                eprintln!("Failed to save neural bridge config: {e}");
                std::process::exit(1);
            }
            let status = probe_neural_node(&cfg);
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&status).expect("serialize neural node status")
                );
                return;
            }
            println!(
                "[Veora Node] Saved config -> {} (policy={:?}, reachable={})",
                status.configured_url, status.fallback_policy, status.reachable
            );
            for w in &status.warnings {
                println!("  [WARN] {w}");
            }
        }
        "diagnose" => {
            let mut cfg = NeuralNodeConfig::load(&data_dir).unwrap_or_default();
            if let Some(url) = parse_arg(args, "--url") {
                cfg.endpoint_url = url;
            }
            let run_synth = !args.iter().any(|a| a == "--no-synth");
            let report = diagnose_neural_node(&cfg, run_synth);
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).expect("serialize neural diagnostics")
                );
                return;
            }
            println!(
                "[Veora Node Diagnose] URL={} | Reachable={} | StudioReady={} | HealthRTT={}ms",
                report.configured_url,
                report.reachable,
                report.overall_studio_ready,
                report.health_latency_ms
            );
            for c in &report.checks {
                println!("  [{:?}] {} ({}ms): {}", c.state, c.name, c.latency_ms, c.detail);
            }
            for w in &report.warnings {
                println!("  [WARN] {w}");
            }
        }
        _ => {
            let mut cfg = NeuralNodeConfig::load(&data_dir).unwrap_or_default();
            if let Some(url) = parse_arg(args, "--url") {
                cfg.endpoint_url = url;
            }
            let status = probe_neural_node(&cfg);
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&status).expect("serialize neural node status")
                );
                return;
            }
            println!(
                "[Veora Node] URL={} | Reachable={} | Policy={:?}",
                status.configured_url, status.reachable, status.fallback_policy
            );
            if let Some(ref h) = status.health {
                println!(
                    "  Device={} ({:.1} GB VRAM) | Version={} | BS-RoFormer={} | RMVPE={} | RVCv2-48k={} | Seed-VC={}",
                    h.device,
                    h.vram_gb,
                    h.version,
                    h.capabilities.bs_roformer,
                    h.capabilities.rmvpe,
                    h.capabilities.rvc_v2_48k,
                    h.capabilities.seed_vc
                );
            }
            if let Some(ref err) = status.error {
                println!("  Error: {err}");
            }
            for w in &status.warnings {
                println!("  [WARN] {w}");
            }
        }
    }
}

fn run_train(args: &[String]) {
    let data_dir = default_data_dir();
    let cfg = NeuralNodeConfig::load(&data_dir).unwrap_or_default();
    let as_json = args.iter().any(|a| a == "--json");
    let aliases: Vec<String> = parse_arg(args, "--aliases")
        .map(|s| {
            s.split([',', '，'])
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_default();

    if args.get(1).map(String::as_str) == Some("cancel") {
        let job_id = parse_arg(args, "--job-id").unwrap_or_else(|| {
            eprintln!("Usage: veora train cancel --job-id <id> [--json]");
            std::process::exit(1);
        });
        let status = cancel_neural_train(&cfg, &job_id).unwrap_or_else(|e| {
            eprintln!("Failed to cancel training job: {e}");
            std::process::exit(1);
        });
        if as_json {
            println!("{}", serde_json::to_string_pretty(&status).unwrap());
            return;
        }
        println!(
            "[Veora Train] Cancelled job={} | Voice='{}' | State={:?} | Epoch={}/{} | {}",
            status.job_id,
            status.voice_name,
            status.state,
            status.current_epoch,
            status.total_epochs,
            status.message
        );
        return;
    }

    if args.get(1).map(String::as_str) == Some("status") {
        let job_id = parse_arg(args, "--job-id").unwrap_or_else(|| {
            eprintln!("Usage: veora train status --job-id <id> [--auto-register] [--aliases a,b] [--json]");
            std::process::exit(1);
        });
        let status = poll_neural_train(&cfg, &job_id).unwrap_or_else(|e| {
            eprintln!("Failed to poll training job: {e}");
            std::process::exit(1);
        });
        if args.iter().any(|a| a == "--auto-register") && status.state == TrainJobState::Completed {
            if let Ok(card) = register_trained_voice_to_vault(&data_dir, &status, aliases) {
                if !as_json {
                    println!(
                        "[Veora Vault] Auto-registered '{}' ({:?}) -> {}",
                        card.character_name, card.model_tier, card.model_path
                    );
                }
            }
        }
        if as_json {
            println!("{}", serde_json::to_string_pretty(&status).unwrap());
            return;
        }
        let loss_str = format!(
            "loss_g={} loss_d={} mel={} pts={}",
            status
                .loss_g
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "-".to_string()),
            status
                .loss_d
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "-".to_string()),
            status
                .mel_loss
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "-".to_string()),
            status.loss_history.len()
        );
        let eta_str = status
            .eta_secs
            .map(|s| format!(" | ETA={s}s"))
            .unwrap_or_default();
        println!(
            "[Veora Train] Job={} | Voice='{}' | State={:?} | Epoch={}/{} ({:.0}%) | {}{} | {}",
            status.job_id,
            status.voice_name,
            status.state,
            status.current_epoch,
            status.total_epochs,
            status.progress * 100.0,
            loss_str,
            eta_str,
            status.message
        );
        return;
    }

    let dataset_dir = parse_arg(args, "--dataset").unwrap_or_else(|| {
        eprintln!("Usage: veora train --dataset <slices_dir> --name <VoiceName> [--epochs 200] [--batch-size 8] [--wait] [--json]");
        std::process::exit(1);
    });
    let voice_name = parse_arg(args, "--name").unwrap_or_else(|| "TrainedVoice".to_string());
    let total_epochs = parse_arg(args, "--epochs")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(200);
    let batch_size = parse_arg(args, "--batch-size")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(8);

    let req = NeuralTrainRequest {
        voice_name,
        aliases: aliases.clone(),
        dataset_dir,
        manifest_path: parse_arg(args, "--manifest"),
        sample_rate: 48_000,
        f0_method: "rmvpe".to_string(),
        total_epochs,
        batch_size,
        save_every_epoch: (total_epochs / 4).max(25),
        build_faiss_index: true,
    };
    let mut status = submit_neural_train(&cfg, &req).unwrap_or_else(|e| {
        eprintln!("Failed to submit neural training job: {e}");
        std::process::exit(1);
    });

    if args.iter().any(|a| a == "--wait") {
        while !matches!(
            status.state,
            TrainJobState::Completed | TrainJobState::Failed | TrainJobState::Cancelled
        ) {
            std::thread::sleep(std::time::Duration::from_secs(3));
            status = poll_neural_train(&cfg, &status.job_id).unwrap_or_else(|e| {
                eprintln!("Failed while polling training job: {e}");
                std::process::exit(1);
            });
        }
        if status.state == TrainJobState::Completed {
            if let Ok(card) = register_trained_voice_to_vault(&data_dir, &status, aliases) {
                if !as_json {
                    println!(
                        "[Veora Vault] Auto-registered '{}' -> {}",
                        card.character_name, card.model_path
                    );
                }
            }
        }
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&status).unwrap());
        return;
    }
    println!(
        "[Veora Train] Submitted job={} | Voice='{}' | State={:?} | Epochs={} | {}",
        status.job_id, status.voice_name, status.state, status.total_epochs, status.message
    );
}

fn run_download_model(args: &[String]) {
    let repo_id = parse_arg(args, "--repo")
        .or_else(|| args.get(1).filter(|a| !a.starts_with("--")).cloned())
        .unwrap_or_else(|| {
            eprintln!("Missing --repo <owner/repo>");
            std::process::exit(1);
        });
    let character_name = parse_arg(args, "--name")
        .unwrap_or_else(|| repo_id.split('/').nth(1).unwrap_or("CommunityVoice").to_string());
    let max_file_size_mb = parse_arg(args, "--max-mb")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(256);
    let data_dir = default_data_dir();
    let req = CommunityDownloadRequest {
        repo_id,
        character_name,
        aliases: Vec::new(),
        base_url: None,
        max_file_size_mb,
        timeout_secs: 180,
    };
    let out = download_community_rvc_model(&req, &data_dir).unwrap_or_else(|e| {
        eprintln!("Community model download failed: {e}");
        std::process::exit(1);
    });
    println!(
        "[Veora L1 Community Download] {} -> {} ({} B, sha256:{})",
        out.repo_id, out.model_path, out.model_bytes, out.model_sha256
    );
    if let Some(idx) = &out.index_path {
        println!("  Index: {idx} ({} B)", out.index_bytes);
    }
    println!(
        "  Promoted to L1 CharacterAssetVault as '{}' ({})",
        out.registered_asset.character_name, out.registered_asset.asset_id
    );
    for w in &out.warnings {
        println!("  [WARN] {w}");
    }
}

fn parse_csv_aliases(raw: &str) -> Vec<String> {
    raw.split([',', '，', '/'])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_model_tier(raw: &str) -> ModelTier {
    match raw.trim().to_ascii_lowercase().as_str() {
        "vvoice" | "preview" | "preview_vvoice" => ModelTier::PreviewVvoice,
        "safetensors" => ModelTier::Safetensors,
        _ => ModelTier::StudioRvcV2,
    }
}

fn execute_vault_command(args: &[String], data_dir: &Path) -> Result<String, String> {
    let sub = args.get(1).map(String::as_str).unwrap_or("list");
    let as_json = args.iter().any(|a| a == "--json");

    match sub {
        "list" => {
            let vault = CharacterAssetVault::load(data_dir).map_err(|e| e.to_string())?;
            if as_json {
                return serde_json::to_string_pretty(&vault.assets).map_err(|e| e.to_string());
            }
            if vault.assets.is_empty() {
                return Ok("[Veora Vault] 0 registered character assets.".to_string());
            }
            let mut lines = vec![format!(
                "[Veora Vault] {} character asset(s):",
                vault.assets.len()
            )];
            for a in &vault.assets {
                let aliases = if a.aliases.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", a.aliases.join(", "))
                };
                lines.push(format!(
                    "  {} | {}{} | {:?} | {}",
                    a.asset_id, a.character_name, aliases, a.model_tier, a.model_path
                ));
            }
            Ok(lines.join("\n"))
        }
        "health" => {
            let no_sha = args.iter().any(|a| a == "--no-sha256");
            let vault = CharacterAssetVault::load(data_dir).map_err(|e| e.to_string())?;
            let report = vault.inspect_health(!no_sha);
            if as_json {
                return serde_json::to_string_pretty(&report).map_err(|e| e.to_string());
            }
            let mut lines = vec![format!(
                "[Veora Vault Health] {}/{} healthy ({} broken)",
                report.healthy_assets, report.total_assets, report.broken_assets
            )];
            for item in &report.items {
                let sha = item
                    .model_sha256
                    .as_deref()
                    .map(|s| format!(" sha256:{}", &s[..12.min(s.len())]))
                    .unwrap_or_default();
                let status = if item.healthy { "OK" } else { "BROKEN" };
                lines.push(format!(
                    "  [{}] {} ({}) | {:.2} MB{} | {}",
                    status,
                    item.character_name,
                    item.asset_id,
                    item.model_size_bytes as f64 / 1_048_576.0,
                    sha,
                    item.model_path
                ));
                for issue in &item.issues {
                    lines.push(format!("      ! {issue}"));
                }
            }
            Ok(lines.join("\n"))
        }
        "register" => {
            let name = parse_arg(args, "--name")
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Missing --name <CharacterName>".to_string())?;
            let model_path = parse_arg(args, "--model")
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Missing --model <path>".to_string())?;
            let tier = parse_arg(args, "--tier")
                .map(|t| parse_model_tier(&t))
                .unwrap_or(ModelTier::StudioRvcV2);
            let aliases = parse_arg(args, "--aliases")
                .map(|a| parse_csv_aliases(&a))
                .unwrap_or_default();
            let index_path = parse_arg(args, "--index").filter(|s| !s.trim().is_empty());

            let mut vault = CharacterAssetVault::load(data_dir).map_err(|e| e.to_string())?;
            let card = vault.register_asset(RegisterAssetInput {
                character_name: name,
                aliases,
                model_tier: tier,
                model_path,
                index_path,
                sample_preview_path: None,
                source_origin: "cli-register".to_string(),
            });
            vault.save(data_dir).map_err(|e| e.to_string())?;
            if as_json {
                return serde_json::to_string_pretty(&card).map_err(|e| e.to_string());
            }
            Ok(format!(
                "[Veora Vault] Registered '{}' ({}) -> {}",
                card.character_name, card.asset_id, card.model_path
            ))
        }
        "update" => {
            let asset_id = parse_arg(args, "--id")
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Missing --id <asset_id>".to_string())?;
            let input = UpdateAssetInput {
                character_name: parse_arg(args, "--name"),
                aliases: parse_arg(args, "--aliases").map(|a| parse_csv_aliases(&a)),
                model_path: parse_arg(args, "--model"),
                index_path: parse_arg(args, "--index"),
                vocal_range: None,
            };
            let mut vault = CharacterAssetVault::load(data_dir).map_err(|e| e.to_string())?;
            let updated = vault
                .update_asset(&asset_id, input)
                .ok_or_else(|| format!("Character asset not found: {asset_id}"))?;
            vault.save(data_dir).map_err(|e| e.to_string())?;
            if as_json {
                return serde_json::to_string_pretty(&updated).map_err(|e| e.to_string());
            }
            Ok(format!(
                "[Veora Vault] Updated '{}' ({}) | aliases={:?}",
                updated.character_name, updated.asset_id, updated.aliases
            ))
        }
        "remove" => {
            let asset_id = parse_arg(args, "--id")
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Missing --id <asset_id>".to_string())?;
            let mut vault = CharacterAssetVault::load(data_dir).map_err(|e| e.to_string())?;
            let removed = vault
                .remove_asset(&asset_id)
                .ok_or_else(|| format!("Character asset not found: {asset_id}"))?;
            vault.save(data_dir).map_err(|e| e.to_string())?;
            if as_json {
                return serde_json::to_string_pretty(&removed).map_err(|e| e.to_string());
            }
            Ok(format!(
                "[Veora Vault] Removed registry entry '{}' ({}) — local model files untouched.",
                removed.character_name, removed.asset_id
            ))
        }
        "tag-range" => {
            let asset_id = parse_arg(args, "--id")
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Missing --id <asset_id>".to_string())?;
            let audio_path = parse_arg(args, "--audio")
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "Missing --audio <reference_vocal.wav>".to_string())?;
            let mut vault = CharacterAssetVault::load(data_dir).map_err(|e| e.to_string())?;
            let tagged = vault
                .auto_tag_asset_range(&asset_id, Path::new(&audio_path))
                .map_err(|e| e.to_string())?;
            vault.save(data_dir).map_err(|e| e.to_string())?;
            if as_json {
                return serde_json::to_string_pretty(&tagged).map_err(|e| e.to_string());
            }
            let label = tagged
                .vocal_range
                .as_ref()
                .map(|r| r.range_label.as_str())
                .unwrap_or("unknown");
            Ok(format!(
                "[Veora Vault] Tagged '{}' ({}) vocal range: {}",
                tagged.character_name, tagged.asset_id, label
            ))
        }
        other => Err(format!(
            "Unknown vault subcommand '{other}'. Expected: list | health | register | update | remove | tag-range"
        )),
    }
}

fn run_vault(args: &[String]) {
    let data_dir = parse_arg(args, "--data-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_data_dir);
    match execute_vault_command(args, &data_dir) {
        Ok(out) => println!("{out}"),
        Err(e) => {
            eprintln!("Vault command failed: {e}");
            std::process::exit(1);
        }
    }
}

fn run_batch_cover(args: &[String]) {
    let queue_path = parse_arg(args, "--queue").unwrap_or_else(|| {
        eprintln!("Missing --queue <queue.json> (JSON array of BatchCoverQueueItem)");
        std::process::exit(1);
    });
    let out_dir = parse_arg(args, "--out-dir").unwrap_or_else(|| {
        eprintln!("Missing --out-dir <output_root_dir>");
        std::process::exit(1);
    });
    let data_dir = parse_arg(args, "--data-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_data_dir);
    let as_json = args.iter().any(|a| a == "--json");
    let raw = std::fs::read_to_string(&queue_path).unwrap_or_else(|e| {
        eprintln!("Failed to read queue JSON '{}': {e}", queue_path);
        std::process::exit(1);
    });
    let items: Vec<BatchCoverQueueItem> = serde_json::from_str(&raw).unwrap_or_else(|e| {
        eprintln!("Invalid queue JSON '{}': {e}", queue_path);
        std::process::exit(1);
    });
    let export_preset = parse_arg(args, "--preset").and_then(|s| LoudnessPreset::from_name(&s));
    let export_format = parse_arg(args, "--format").map(|s| match s.to_ascii_lowercase().as_str() {
        "wav24" => ExportBitDepth::Wav24,
        "wav32f" => ExportBitDepth::Wav32f,
        _ => ExportBitDepth::Flac24,
    });
    let req = BatchCoverQueueRequest {
        items,
        output_root_dir: out_dir,
        allow_online_lookup: args.iter().any(|a| a == "--online"),
        allow_public_sourcing: args.iter().any(|a| a == "--public-sourcing"),
        allow_auto_train: args.iter().any(|a| a == "--auto-train"),
        pre_dereverb: args.iter().any(|a| a == "--pre-dereverb"),
        export_preset,
        export_format,
        skip_completed: args.iter().any(|a| a == "--resume"),
    };
    match execute_batch_cover_queue_with_progress(&req, &data_dir, None, |ev| {
        if !as_json {
            eprintln!("[Batch {:.0}%] {} — {}", ev.progress * 100.0, ev.stage, ev.detail);
        }
    }) {
        Ok(outcome) => {
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&outcome).unwrap_or_else(|_| "{}".to_string())
                );
            } else {
                println!(
                    "[Veora Batch Cover] Succeeded {}/{} (skipped {}, failed {}, {:.1}s){}",
                    outcome.succeeded_items,
                    outcome.total_items,
                    outcome.skipped_items,
                    outcome.failed_items,
                    outcome.total_elapsed_ms as f32 / 1000.0,
                    if outcome.cancelled { " [CANCELLED]" } else { "" }
                );
            }
        }
        Err(e) => {
            eprintln!("Batch cover queue failed: {e}");
            std::process::exit(1);
        }
    }
}

fn execute_curate_prune_command(args: &[String]) -> Result<String, String> {
    let manifest = parse_arg(args, "--manifest")
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "Missing --manifest <curation_manifest.json>".to_string())?;
    let excludes = parse_all_args(args, "--exclude");
    if excludes.is_empty() {
        return Err("Provide at least one --exclude <slice.wav> path".to_string());
    }
    let as_json = args.iter().any(|a| a == "--json");
    let updated = prune_curated_dataset_slices(Path::new(&manifest), &excludes)
        .map_err(|e| e.to_string())?;
    if as_json {
        return serde_json::to_string_pretty(&updated).map_err(|e| e.to_string());
    }
    Ok(format!(
        "[Veora Curate Prune] Updated '{}' -> {} accepted slices ({:.1}s, mean SNR {:.1} dB, speaker sim {:.2})",
        updated.voice_name,
        updated.curation.accepted_slices,
        updated.curation.accepted_duration_sec,
        updated.curation.mean_snr_db,
        updated.curation.mean_speaker_similarity
    ))
}

fn run_curate_prune(args: &[String]) {
    match execute_curate_prune_command(args) {
        Ok(out) => println!("{out}"),
        Err(e) => {
            eprintln!("Curate prune failed: {e}");
            std::process::exit(1);
        }
    }
}

fn execute_onnx_command(args: &[String], data_dir: &Path) -> Result<String, String> {
    let sub = args.get(1).map(String::as_str).unwrap_or("status");
    let as_json = args.iter().any(|a| a == "--json");
    match sub {
        "status" => {
            let cfg = LocalOnnxConfig::load(data_dir).map_err(|e| e.to_string())?;
            let status = probe_local_onnx(&cfg);
            if as_json {
                return serde_json::to_string_pretty(&status).map_err(|e| e.to_string());
            }
            let mut out = format!(
                "[Veora Local ONNX] compiled_in={} enabled={} ep={} fp16={} pool={}/{}MB (sessions={}, hits={}, misses={}, evictions={}) dylib={} (exists={}) separator_ready={} rmvpe_ready={} contentvec_ready={} rvc_ready={} bwe_ready={}",
                status.compiled_in,
                status.enabled,
                status.execution_provider.as_str(),
                status.prefer_fp16,
                status.session_pool.resident_bytes / (1024 * 1024),
                status.session_pool_max_mb,
                status.session_pool.resident_sessions,
                status.session_pool.hits,
                status.session_pool.misses,
                status.session_pool.evictions,
                status.ort_dylib_resolved.as_deref().unwrap_or("<unresolved>"),
                status.ort_dylib_exists,
                status.separator_model_ready,
                status.rmvpe_model_ready,
                status.contentvec_model_ready,
                status.rvc_model_ready,
                status.bwe_model_ready
            );
            for w in &status.warnings {
                out.push_str(&format!("\n  [WARN] {w}"));
            }
            Ok(out)
        }
        "configure" => {
            let mut cfg = LocalOnnxConfig::load(data_dir).unwrap_or_default();
            if let Some(dylib) = parse_arg(args, "--dylib") {
                cfg.ort_dylib_path = if dylib.trim().is_empty() { None } else { Some(dylib) };
            }
            if let Some(sep) = parse_arg(args, "--separator-model") {
                cfg.separator_model_path = if sep.trim().is_empty() { None } else { Some(sep) };
            }
            if let Some(rmvpe) = parse_arg(args, "--rmvpe-model") {
                cfg.rmvpe_model_path = if rmvpe.trim().is_empty() { None } else { Some(rmvpe) };
            }
            if let Some(cv) = parse_arg(args, "--contentvec-model") {
                cfg.contentvec_model_path = if cv.trim().is_empty() { None } else { Some(cv) };
            }
            if let Some(rvc) = parse_arg(args, "--rvc-model") {
                cfg.rvc_model_path = if rvc.trim().is_empty() { None } else { Some(rvc) };
            }
            if let Some(idx) = parse_arg(args, "--rvc-index") {
                cfg.rvc_index_path = if idx.trim().is_empty() { None } else { Some(idx) };
            }
            if let Some(bwe) = parse_arg(args, "--bwe-model") {
                cfg.bwe_model_path = if bwe.trim().is_empty() { None } else { Some(bwe) };
            }
            if let Some(ctc_m) = parse_arg(args, "--ctc-model") {
                cfg.ctc_align_model_path =
                    if ctc_m.trim().is_empty() { None } else { Some(ctc_m) };
            }
            if let Some(ctc_v) = parse_arg(args, "--ctc-vocab") {
                cfg.ctc_vocab_path =
                    if ctc_v.trim().is_empty() { None } else { Some(ctc_v) };
            }
            if let Some(sr_str) = parse_arg(args, "--bwe-sr") {
                cfg.bwe_sample_rate = sr_str
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --bwe-sr '{sr_str}'"))?
                    .clamp(16_000, 96_000);
            }
            if let Some(cs_str) = parse_arg(args, "--bwe-chunk-secs") {
                let cs = cs_str
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --bwe-chunk-secs '{cs_str}'"))?;
                if !cs.is_finite() {
                    return Err(format!("invalid --bwe-chunk-secs '{cs_str}'"));
                }
                cfg.bwe_chunk_secs = cs.clamp(2.0, 30.0);
            }
            if let Some(ov_str) = parse_arg(args, "--bwe-overlap-secs") {
                let ov = ov_str
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --bwe-overlap-secs '{ov_str}'"))?;
                if !ov.is_finite() {
                    return Err(format!("invalid --bwe-overlap-secs '{ov_str}'"));
                }
                cfg.bwe_overlap_secs = ov.clamp(0.1, (cfg.bwe_chunk_secs * 0.25).max(0.1));
            }
            if let Some(rate_str) = parse_arg(args, "--index-rate") {
                let rate = rate_str
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --index-rate '{rate_str}'"))?;
                if !rate.is_finite() {
                    return Err(format!("invalid --index-rate '{rate_str}'"));
                }
                cfg.rvc_index_rate = rate.clamp(0.0, 1.0);
            }
            if let Some(sr_str) = parse_arg(args, "--rvc-sr") {
                cfg.rvc_sample_rate = sr_str
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --rvc-sr '{sr_str}'"))?
                    .clamp(16_000, 96_000);
            }
            if let Some(sid_str) = parse_arg(args, "--speaker-id") {
                cfg.rvc_speaker_id = sid_str
                    .parse::<i64>()
                    .map_err(|_| format!("invalid --speaker-id '{sid_str}'"))?
                    .max(0);
            }
            if let Some(cs_str) = parse_arg(args, "--rvc-chunk-secs") {
                let cs = cs_str
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --rvc-chunk-secs '{cs_str}'"))?;
                if !cs.is_finite() {
                    return Err(format!("invalid --rvc-chunk-secs '{cs_str}'"));
                }
                cfg.rvc_chunk_secs = cs.clamp(4.0, 60.0);
            }
            if let Some(ov_str) = parse_arg(args, "--rvc-overlap-secs") {
                let ov = ov_str
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --rvc-overlap-secs '{ov_str}'"))?;
                if !ov.is_finite() {
                    return Err(format!("invalid --rvc-overlap-secs '{ov_str}'"));
                }
                cfg.rvc_overlap_secs = ov.clamp(0.25, (cfg.rvc_chunk_secs * 0.25).max(0.25));
            }
            if let Some(ep) = parse_arg(args, "--ep") {
                cfg.execution_provider = ep
                    .parse::<LocalOnnxExecutionProvider>()
                    .map_err(|e| e.to_string())?;
            }
            if let Some(pool_str) = parse_arg(args, "--pool-max-mb") {
                cfg.session_pool_max_mb = pool_str
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --pool-max-mb '{pool_str}'"))?
                    .min(16_384);
            }
            if args.iter().any(|a| a == "--fp16") {
                cfg.prefer_fp16 = true;
            }
            if args.iter().any(|a| a == "--no-fp16") {
                cfg.prefer_fp16 = false;
            }
            if args.iter().any(|a| a == "--enable") {
                cfg.enabled = true;
            }
            if args.iter().any(|a| a == "--disable") {
                cfg.enabled = false;
            }
            cfg.save(data_dir).map_err(|e| e.to_string())?;
            let status = probe_local_onnx(&cfg);
            if as_json {
                return serde_json::to_string_pretty(&status).map_err(|e| e.to_string());
            }
            Ok(format!(
                "[Veora Local ONNX] Saved config -> enabled={} ep={} fp16={} pool_max_mb={} dylib_exists={} separator_ready={} rmvpe_ready={} contentvec_ready={} rvc_ready={} rvc_index_ready={} index_rate={:.2} bwe_ready={} ctc_align_ready={}",
                status.enabled,
                status.execution_provider.as_str(),
                status.prefer_fp16,
                status.session_pool_max_mb,
                status.ort_dylib_exists,
                status.separator_model_ready,
                status.rmvpe_model_ready,
                status.contentvec_model_ready,
                status.rvc_model_ready,
                status.rvc_index_ready,
                status.rvc_index_rate,
                status.bwe_model_ready,
                status.ctc_align_model_ready && status.ctc_vocab_ready
            ))
        }
        "bwe" => {
            let input = parse_arg(args, "--input")
                .ok_or_else(|| "missing --input <audio_path> for `veora onnx bwe`".to_string())?;
            let output = parse_arg(args, "--output")
                .ok_or_else(|| "missing --output <wav_path> for `veora onnx bwe`".to_string())?;
            let cfg = LocalOnnxConfig::load(data_dir).map_err(|e| e.to_string())?;
            let res = enhance_wav_file_bandwidth_local_onnx(
                Path::new(&input),
                Path::new(&output),
                &cfg,
            )
            .map_err(|e| e.to_string())?;
            if as_json {
                let payload = serde_json::json!({
                    "output": output,
                    "backend": res.backend,
                    "elapsed_ms": res.elapsed_ms,
                    "chunks_processed": res.chunks_processed,
                    "input_cutoff_hz": res.input_cutoff_hz,
                    "output_cutoff_hz": res.output_cutoff_hz,
                    "sample_rate": res.audio.sample_rate,
                });
                return serde_json::to_string_pretty(&payload).map_err(|e| e.to_string());
            }
            Ok(format!(
                "[Veora Local ONNX BWE] {} -> {} | backend={} | cutoff {:.1} kHz -> {:.1} kHz | {} chunk(s) in {} ms",
                input,
                output,
                res.backend,
                res.input_cutoff_hz / 1000.0,
                res.output_cutoff_hz / 1000.0,
                res.chunks_processed,
                res.elapsed_ms
            ))
        }
        "align" => {
            let audio = parse_arg(args, "--audio")
                .or_else(|| parse_arg(args, "--input"))
                .ok_or_else(|| {
                    "missing --audio <vocal.wav> for `veora onnx align`".to_string()
                })?;
            let lyrics_raw = if let Some(lpath) = parse_arg(args, "--lyrics") {
                std::fs::read_to_string(&lpath)
                    .map_err(|e| format!("failed to read --lyrics '{lpath}': {e}"))?
            } else if let Some(ltext) = parse_arg(args, "--lyrics-text") {
                ltext
            } else {
                return Err(
                    "missing --lyrics <plain.txt> or --lyrics-text <text> for `veora onnx align`"
                        .to_string(),
                );
            };
            let cfg = LocalOnnxConfig::load(data_dir).map_err(|e| e.to_string())?;
            let res = align_wav_file_lyrics_local_onnx(Path::new(&audio), &lyrics_raw, &cfg)
                .map_err(|e| e.to_string())?;
            if let Some(out_lrc) = parse_arg(args, "--output-lrc") {
                std::fs::write(&out_lrc, &res.lrc_text)
                    .map_err(|e| format!("failed to write --output-lrc '{out_lrc}': {e}"))?;
            }
            if let Some(out_srt) = parse_arg(args, "--output-srt") {
                std::fs::write(&out_srt, &res.srt_text)
                    .map_err(|e| format!("failed to write --output-srt '{out_srt}': {e}"))?;
            }
            if let Some(out_ass) = parse_arg(args, "--output-ass") {
                write_lyrics_file_atomic(Path::new(&out_ass), &res.ass_text)
                    .map_err(|e| format!("failed to write --output-ass '{out_ass}': {e}"))?;
            }
            if as_json {
                return serde_json::to_string_pretty(&res).map_err(|e| e.to_string());
            }
            Ok(format!(
                "[Veora Local ONNX CTC Align] {} | backend={} | {} lines | {} tokens | {} consonant-mask spans | avg_conf={:.1}% in {} ms",
                audio,
                res.backend,
                res.parsed_lyrics.lines.len(),
                res.aligned_tokens.len(),
                res.consonant_mask.len(),
                res.avg_confidence * 100.0,
                res.elapsed_ms
            ))
        }
        "clear-pool" => {
            let released = clear_local_onnx_session_pool();
            let stats = local_onnx_session_pool_stats();
            if as_json {
                return serde_json::to_string_pretty(&stats).map_err(|e| e.to_string());
            }
            Ok(format!(
                "[Veora Local ONNX] Cleared session pool -> released={} resident_sessions={} resident_bytes={} evictions={}",
                released, stats.resident_sessions, stats.resident_bytes, stats.evictions
            ))
        }
        other => Err(format!(
            "Unknown onnx subcommand '{other}'. Expected: status | configure | bwe | align | clear-pool"
        )),
    }
}

fn run_onnx(args: &[String]) {
    let data_dir = parse_arg(args, "--data-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_data_dir);
    match execute_onnx_command(args, &data_dir) {
        Ok(out) => println!("{out}"),
        Err(e) => {
            eprintln!("Local ONNX command failed: {e}");
            std::process::exit(1);
        }
    }
}

fn execute_live_preview_command(args: &[String], data_dir: &Path) -> Result<String, String> {
    let input = parse_arg(args, "--input")
        .ok_or_else(|| "Missing required --input <audio>".to_string())?;
    let output = parse_arg(args, "--output")
        .ok_or_else(|| "Missing required --output <out.wav>".to_string())?;
    let as_json = args.iter().any(|a| a == "--json");
    let mut cfg = LiveVcPreviewConfig::default();
    if let Some(m) = parse_arg(args, "--model") {
        cfg.rvc_model_path = Some(m);
    }
    if let Some(idx) = parse_arg(args, "--index") {
        cfg.rvc_index_path = Some(idx);
    }
    if let Some(r) = parse_arg(args, "--ref") {
        cfg.reference_clip_path = Some(r);
    }
    if let Some(st) = parse_arg(args, "--semitone") {
        cfg.semitone_shift = st
            .parse::<f32>()
            .map_err(|_| format!("invalid --semitone '{st}'"))?;
    }
    if let Some(fm) = parse_arg(args, "--formant") {
        cfg.formant_shift = fm
            .parse::<f32>()
            .map_err(|_| format!("invalid --formant '{fm}'"))?;
    }
    if let Some(ir) = parse_arg(args, "--index-rate") {
        cfg.index_rate = ir
            .parse::<f32>()
            .map_err(|_| format!("invalid --index-rate '{ir}'"))?;
    }
    if let Some(bm) = parse_arg(args, "--block-ms") {
        cfg.block_ms = bm
            .parse::<u32>()
            .map_err(|_| format!("invalid --block-ms '{bm}'"))?;
    }
    if let Some(vd) = parse_arg(args, "--vad-db") {
        cfg.vad_threshold_db = vd
            .parse::<f32>()
            .map_err(|_| format!("invalid --vad-db '{vd}'"))?;
    }
    if args.iter().any(|a| a == "--strict") {
        cfg.fallback_policy = FallbackPolicy::StrictStudio;
    }
    let onnx_cfg = LocalOnnxConfig::load(data_dir).ok();
    let node_cfg = NeuralNodeConfig::load(data_dir).ok();
    let summary = run_live_vc_preview_file(
        Path::new(&input),
        Path::new(&output),
        &cfg,
        onnx_cfg.as_ref(),
        node_cfg.as_ref(),
    )
    .map_err(|e| e.to_string())?;
    if as_json {
        return serde_json::to_string_pretty(&summary).map_err(|e| e.to_string());
    }
    let mut out = format!(
        "[Veora Live VC Preview] backend={} studio_neural={} blocks={}(voiced={}, gated_silence={}) avg_latency={:.1}ms avg_rtf={:.3}x -> {}",
        summary.backend_used,
        summary.is_studio_neural,
        summary.blocks_total,
        summary.blocks_voiced,
        summary.blocks_gated_silence,
        summary.avg_latency_ms,
        summary.avg_rtf,
        summary.output_path
    );
    for w in &summary.warnings {
        out.push_str(&format!("\n  [WARN] {w}"));
    }
    Ok(out)
}

fn run_live_preview(args: &[String]) {
    let data_dir = parse_arg(args, "--data-dir")
        .map(PathBuf::from)
        .unwrap_or_else(default_data_dir);
    match execute_live_preview_command(args, &data_dir) {
        Ok(out) => println!("{out}"),
        Err(e) => {
            eprintln!("Live VC preview failed: {e}");
            std::process::exit(1);
        }
    }
}

fn run_lyrics_ass(args: &[String]) {
    let input = parse_arg(args, "--input").unwrap_or_else(|| {
        eprintln!("Missing required --input <lyrics.lrc|lyrics.srt>");
        std::process::exit(1);
    });
    let output = parse_arg(args, "--output").unwrap_or_else(|| {
        eprintln!("Missing required --output <karaoke.ass>");
        std::process::exit(1);
    });
    let title = parse_arg(args, "--title").unwrap_or_else(|| "Veora AI Cover".to_string());
    let as_json = args.iter().any(|a| a == "--json");
    let parsed = parse_lyrics_file(Path::new(&input), None).unwrap_or_else(|e| {
        eprintln!("Failed to parse lyrics '{input}': {e}");
        std::process::exit(1);
    });
    let opts = AssKaraokeStyleOptions {
        title,
        ..Default::default()
    };
    let ass = format_parsed_lyrics_as_ass(&parsed, None, &opts);
    let bytes = write_lyrics_file_atomic(Path::new(&output), &ass).unwrap_or_else(|e| {
        eprintln!("Failed to write ASS '{output}': {e}");
        std::process::exit(1);
    });
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "output_path": output,
                "lines": parsed.lines.len(),
                "has_speaker_tags": parsed.has_speaker_tags,
                "bytes": bytes,
            }))
            .expect("serialize lyrics-ass result")
        );
    } else {
        println!(
            "[Veora Karaoke ASS] exported {} ({} lines, duet_tags={}, {} bytes)",
            output,
            parsed.lines.len(),
            parsed.has_speaker_tags,
            bytes
        );
    }
}

fn execute_archive_command(args: &[String]) -> Result<String, String> {
    let title = parse_arg(args, "--title")
        .ok_or_else(|| "Missing required --title <name>".to_string())?;
    let output_dir = parse_arg(args, "--output-dir")
        .ok_or_else(|| "Missing required --output-dir <dir>".to_string())?;
    let as_json = args.iter().any(|a| a == "--json");
    let create_zip = !args.iter().any(|a| a == "--no-zip");

    let lyrics_lrc = match parse_arg(args, "--lyrics-lrc") {
        Some(p) => Some(
            std::fs::read_to_string(&p)
                .map_err(|e| format!("failed to read --lyrics-lrc '{p}': {e}"))?,
        ),
        None => None,
    };
    let lyrics_ass = match parse_arg(args, "--lyrics-ass") {
        Some(p) => Some(
            std::fs::read_to_string(&p)
                .map_err(|e| format!("failed to read --lyrics-ass '{p}': {e}"))?,
        ),
        None => None,
    };

    let req = CoverArchiveRequest {
        title,
        character_name: parse_arg(args, "--character"),
        output_dir,
        master_path: parse_arg(args, "--master"),
        vocal_path: parse_arg(args, "--vocal"),
        backing_path: parse_arg(args, "--backing"),
        harmony_path: parse_arg(args, "--harmony"),
        backend_used: parse_arg(args, "--backend"),
        executed_tier: parse_arg(args, "--tier"),
        mastering_qc: None,
        vocal_qc: None,
        warnings: Vec::new(),
        lyrics_lrc,
        lyrics_ass,
        create_zip,
    };
    let res = export_cover_archive_bundle(&req).map_err(|e| e.to_string())?;
    if as_json {
        return serde_json::to_string_pretty(&res).map_err(|e| e.to_string());
    }
    let zip_info = res
        .zip_path
        .as_deref()
        .map(|p| format!(" zip={p} ({} bytes)", res.zip_size_bytes.unwrap_or(0)))
        .unwrap_or_default();
    Ok(format!(
        "[Veora Cover Archive] slug={} stems={} ({} bytes) dir={}{} report={}",
        res.slug,
        res.stems.len(),
        res.total_stem_bytes,
        res.archive_dir,
        zip_info,
        res.report_md_path
    ))
}

fn run_archive(args: &[String]) {
    match execute_archive_command(args) {
        Ok(out) => println!("{out}"),
        Err(e) => {
            eprintln!("Cover archive export failed: {e}");
            std::process::exit(1);
        }
    }
}

fn execute_master_command(args: &[String]) -> Result<String, String> {
    let input_path = parse_arg(args, "--input")
        .ok_or_else(|| "missing --input <audio_path>".to_string())?;
    let output_path = parse_arg(args, "--output")
        .ok_or_else(|| "missing --output <out.flac|out.wav>".to_string())?;
    let preset = match parse_arg(args, "--preset") {
        Some(raw) => LoudnessPreset::from_name(&raw).ok_or_else(|| {
            format!(
                "invalid --preset '{raw}': expected spotify|apple_music|bilibili|club|custom"
            )
        })?,
        None => LoudnessPreset::Spotify,
    };
    let format = match parse_arg(args, "--format") {
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "wav24" | "wav" | "24" => ExportBitDepth::Wav24,
            "wav32f" | "wav32" | "32f" | "float32" => ExportBitDepth::Wav32f,
            "flac24" | "flac" => ExportBitDepth::Flac24,
            _ => {
                return Err(format!(
                    "invalid --format '{raw}': expected wav24|wav32f|flac24"
                ))
            }
        },
        None => {
            if output_path.to_ascii_lowercase().ends_with(".flac") {
                ExportBitDepth::Flac24
            } else {
                ExportBitDepth::Wav24
            }
        }
    };
    let target_lufs_override = match parse_arg(args, "--target-lufs") {
        Some(s) => Some(
            s.parse::<f32>()
                .map_err(|_| format!("invalid --target-lufs '{s}'"))?,
        ),
        None => None,
    };
    let true_peak_ceiling_override = match parse_arg(args, "--true-peak") {
        Some(s) => Some(
            s.parse::<f32>()
                .map_err(|_| format!("invalid --true-peak '{s}'"))?,
        ),
        None => None,
    };
    let target_sample_rate = match parse_arg(args, "--sample-rate") {
        Some(s) => Some(
            s.parse::<u32>()
                .map_err(|_| format!("invalid --sample-rate '{s}'"))?,
        ),
        None => None,
    };
    let reference_match_path = parse_arg(args, "--ref-tone");
    let reference_match_strength = match parse_arg(args, "--ref-strength") {
        Some(s) => s
            .parse::<f32>()
            .map_err(|_| format!("invalid --ref-strength '{s}'"))?,
        None => 0.65,
    };
    let json_mode = args.iter().any(|a| a == "--json");

    let res = export_master_audio_file(&MasterExportRequest {
        input_path,
        output_path,
        format,
        preset,
        target_lufs_override,
        true_peak_ceiling_override,
        target_sample_rate,
        reference_match_path,
        reference_match_strength,
    })
    .map_err(|e| format!("master export failed: {e}"))?;

    if json_mode {
        serde_json::to_string_pretty(&res).map_err(|e| e.to_string())
    } else {
        let tone_line = res
            .spectral_match
            .as_ref()
            .map(|s| {
                format!(
                    "\nTone Match:  strength {:.0}% | boost {:+.2} dB / cut {:+.2} dB (RMS delta {:.2} dB)",
                    s.strength * 100.0,
                    s.max_boost_db,
                    s.max_cut_db,
                    s.rms_delta_db
                )
            })
            .unwrap_or_default();
        Ok(format!(
            "=== VEORA MASTER EXPORT ===\nOutput:      {} ({:.1} KB, {:?}, {} Hz, {} ch, {:.2} s)\nPreset:      {}\nLoudness:    {:.2} -> {:.2} LUFS (target {:.1} LUFS, gain {:+.2} dB)\nTrue Peak:   {:.2} -> {:.2} dBTP (ceiling {:.2} dBTP){}\nCompliance:  {}",
            res.output_path,
            res.file_size_bytes as f64 / 1024.0,
            res.format,
            res.sample_rate,
            res.channels,
            res.duration_sec,
            res.preset.label(),
            res.qc.before_lufs,
            res.qc.after_lufs,
            res.qc.target_lufs,
            res.qc.applied_gain_db,
            res.qc.before_true_peak_dbtp,
            res.qc.after_true_peak_dbtp,
            res.qc.true_peak_ceiling_dbtp,
            tone_line,
            if res.qc.compliant { "PASS" } else { "WARN" }
        ))
    }
}

fn run_master(args: &[String]) {
    match execute_master_command(args) {
        Ok(out) => println!("{out}"),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}

fn execute_remix_command(args: &[String]) -> Result<String, String> {
    let vocal = parse_arg(args, "--vocal")
        .ok_or_else(|| "Error: --vocal <vocal.wav> is required for `veora remix`.".to_string())?;
    let backing = parse_arg(args, "--backing")
        .ok_or_else(|| "Error: --backing <backing.wav> is required for `veora remix`.".to_string())?;
    let output = parse_arg(args, "--output")
        .ok_or_else(|| "Error: --output <out.flac|out.wav> is required for `veora remix`.".to_string())?;
    let preset_raw = parse_arg(args, "--preset").unwrap_or_else(|| "spotify".to_string());
    let preset = LoudnessPreset::from_name(&preset_raw).ok_or_else(|| {
        format!(
            "Error: unknown --preset '{preset_raw}'. Expected spotify | apple_music | bilibili | club | custom."
        )
    })?;
    let format = match parse_arg(args, "--format") {
        Some(f) => match f.to_ascii_lowercase().as_str() {
            "wav24" | "wav" => ExportBitDepth::Wav24,
            "wav32f" | "wav32" | "f32" => ExportBitDepth::Wav32f,
            "flac24" | "flac" => ExportBitDepth::Flac24,
            other => {
                return Err(format!(
                    "Error: unknown --format '{other}'. Expected wav24 | wav32f | flac24."
                ));
            }
        },
        None => {
            if output.to_ascii_lowercase().ends_with(".flac") {
                ExportBitDepth::Flac24
            } else {
                ExportBitDepth::Wav24
            }
        }
    };
    let vocal_gain_db = parse_arg(args, "--vocal-gain-db")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let backing_gain_db = parse_arg(args, "--backing-gain-db")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let reverb_wet = parse_arg(args, "--reverb-wet")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.12);
    let harmony_mode = match parse_arg(args, "--harmony") {
        Some(raw) => StudioHarmonyMode::from_name(&raw).ok_or_else(|| {
            format!(
                "Error: unknown --harmony '{raw}'. Expected off | third_above | third_below | octave | third_and_octave."
            )
        })?,
        None => StudioHarmonyMode::Off,
    };
    let harmony_gain_db = parse_arg(args, "--harmony-gain-db")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(-9.0);
    let harmony_width = parse_arg(args, "--harmony-width")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.65);
    let breath_control = parse_arg(args, "--breath")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let comp_amount = parse_arg(args, "--comp")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.35);
    let presence_db = parse_arg(args, "--presence-db")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let plosive_guard = parse_arg(args, "--plosive-guard")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let deesser_amount = parse_arg(args, "--deesser")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.35);
    let target_lufs_override =
        parse_arg(args, "--target-lufs").and_then(|v| v.parse::<f32>().ok());
    let true_peak_ceiling_override =
        parse_arg(args, "--true-peak").and_then(|v| v.parse::<f32>().ok());
    let target_sample_rate =
        parse_arg(args, "--sample-rate").and_then(|v| v.parse::<u32>().ok());
    let reference_match_path = parse_arg(args, "--ref-tone");
    let reference_match_strength = parse_arg(args, "--ref-strength")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.65);
    let timing_reference_vocal_path = parse_arg(args, "--align-ref-vocal");
    let timing_max_shift_ms = parse_arg(args, "--align-max-ms")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(40.0);
    let stereo_doubler = parse_arg(args, "--doubler")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let delay_throw = parse_arg(args, "--delay-throw")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let delay_time_ms = parse_arg(args, "--delay-ms")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(260.0);
    let delay_feedback = parse_arg(args, "--delay-feedback")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.35);
    let delay_sync_mode = match parse_arg(args, "--delay-sync") {
        Some(raw) => DelaySyncMode::parse_str(&raw)?,
        None => DelaySyncMode::FreeMs,
    };
    let mid_side_pocket = !args.iter().any(|a| a == "--no-mid-side-pocket");
    let pocket_depth_db = parse_arg(args, "--pocket-depth-db")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(2.4);
    let vocal_rider = parse_arg(args, "--vocal-rider")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let vocal_warmth = parse_arg(args, "--vocal-warmth")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let vocal_deharsh = parse_arg(args, "--vocal-deharsh")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let vocal_tuner = parse_arg(args, "--vocal-tuner")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let vocal_formant_shift = parse_arg(args, "--vocal-formant")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let mix_profile = match parse_arg(args, "--mix-profile") {
        Some(raw) => StudioMixProfile::parse_str(&raw)?,
        None => StudioMixProfile::Custom,
    };
    let lock_key_to_backing = !args.iter().any(|a| a == "--no-lock-backing-key");
    let json_mode = args.iter().any(|a| a == "--json");

    let res = remix_vocal_with_backing_file(&VocalBackingRemixRequest {
        vocal_path: vocal,
        backing_path: backing,
        output_path: output,
        vocal_gain_db,
        backing_gain_db,
        reverb_wet,
        harmony_mode,
        harmony_gain_db,
        harmony_width,
        breath_control,
        comp_amount,
        presence_db,
        plosive_guard,
        deesser_amount,
        format,
        preset,
        target_lufs_override,
        true_peak_ceiling_override,
        target_sample_rate,
        reference_match_path,
        reference_match_strength,
        timing_reference_vocal_path,
        timing_max_shift_ms,
        stereo_doubler,
        delay_throw,
        delay_time_ms,
        delay_feedback,
        delay_sync_mode,
        mid_side_pocket,
        pocket_depth_db,
        vocal_rider,
        vocal_warmth,
        vocal_deharsh,
        vocal_tuner,
        consonant_protection_spans: Vec::new(),
        vocal_formant_shift,
        mix_profile,
        lock_key_to_backing,
    })
    .map_err(|e| format!("Remix export failed: {e}"))?;

    if json_mode {
        serde_json::to_string_pretty(&res).map_err(|e| format!("JSON serialize failed: {e}"))
    } else {
        let harmony_desc = res
            .harmony_report
            .as_ref()
            .map(|h| {
                format!(
                    " / harmony {} ({}, {:+.1} dB)",
                    h.mode.label(),
                    h.detected_scale,
                    h.harmony_gain_db
                )
            })
            .unwrap_or_default();
        let tone_desc = res
            .spectral_match
            .as_ref()
            .map(|s| {
                format!(
                    " / ref-tone {:.0}% ({:+.1}/{:+.1} dB)",
                    s.strength * 100.0,
                    s.max_boost_db,
                    s.max_cut_db
                )
            })
            .unwrap_or_default();
        let align_desc = res
            .timing_alignment
            .as_ref()
            .map(|a| {
                format!(
                    " / align {}/{} phrases (max {:.1} ms)",
                    a.aligned_phrases, a.total_phrases, a.max_abs_shift_ms
                )
            })
            .unwrap_or_default();
        let space_desc = res
            .space_fx_report
            .as_ref()
            .map(|s| {
                let bpm_note = s
                    .detected_bpm
                    .map(|b| format!(", {:.1} BPM {}", b, s.delay_sync_mode.label()))
                    .unwrap_or_default();
                format!(
                    " / space dbl {:.0}% + delay {:.0}% ({:.0} ms{}, duck {:.1} dB)",
                    s.stereo_doubler * 100.0,
                    s.delay_throw * 100.0,
                    s.delay_time_ms,
                    bpm_note,
                    s.max_delay_duck_db
                )
            })
            .unwrap_or_default();
        let pocket_desc = if res.pocket_depth_db > 0.05 {
            format!(
                " / pocket {} -{:.1} dB",
                if res.mid_side_pocket { "M/S" } else { "L/R" },
                res.pocket_depth_db
            )
        } else {
            String::new()
        };
        let rider_desc = res
            .vocal_rider_report
            .as_ref()
            .map(|r| {
                format!(
                    " / rider {:.0}% ({:+.1}/{:+.1} dB)",
                    r.strength * 100.0,
                    r.max_boost_db,
                    r.max_cut_db
                )
            })
            .unwrap_or_default();
        let warmth_desc = res
            .vocal_warmth_report
            .as_ref()
            .map(|w| {
                format!(
                    " / warmth {:.0}% (harm {:.1} dB)",
                    w.warmth * 100.0,
                    w.harmonic_level_db
                )
            })
            .unwrap_or_default();
        let tuner_desc = res
            .intonation_report
            .as_ref()
            .map(|t| {
                format!(
                    " / tuner {:.0}% ({}, in-tune {:.0}%->{:.0}%)",
                    t.strength * 100.0,
                    t.detected_scale,
                    t.in_tune_before_pct,
                    t.in_tune_after_pct
                )
            })
            .unwrap_or_default();
        let formant_desc = res
            .formant_report
            .as_ref()
            .map(|f| {
                format!(
                    " / formant {:+.2}st (Δenv {:.1} dB)",
                    f.formant_shift_semitones,
                    f.avg_envelope_delta_db
                )
            })
            .unwrap_or_default();
        let deharsh_desc = res
            .vocal_deharsh_report
            .as_ref()
            .filter(|d| d.applied)
            .map(|d| {
                format!(
                    " / deharsh {:.0}% ({:.1} dB @ {:.0} Hz)",
                    d.amount * 100.0,
                    d.max_reduction_db,
                    d.peak_resonance_hz
                )
            })
            .unwrap_or_default();
        let profile_desc = if res.mix_profile != StudioMixProfile::Custom {
            format!(" / profile {}", res.mix_profile.label())
        } else {
            String::new()
        };
        let backing_key_desc = res
            .backing_key
            .as_ref()
            .map(|bk| {
                format!(
                    " / backing-key {} (conf {:.2}, A4={:.1}Hz {:+.1}c)",
                    bk.scale.label, bk.scale.confidence, bk.a4_hz, bk.tuning_offset_cents
                )
            })
            .unwrap_or_default();
        Ok(format!(
            "Remixed master exported: {} ({:?}, {} Hz, {:.2}s, {} bytes) | vocal {:+.1} dB / backing {:+.1} dB / reverb {:.0}%{}{}{}{}{}{}{}{}{}{}{}{} | LUFS {:.2} | True-Peak {:.2} dBTP | compliant={}",
            res.output_path,
            res.format,
            res.sample_rate,
            res.duration_sec,
            res.file_size_bytes,
            res.vocal_gain_db,
            res.backing_gain_db,
            res.reverb_wet * 100.0,
            harmony_desc,
            tone_desc,
            align_desc,
            space_desc,
            pocket_desc,
            rider_desc,
            warmth_desc,
            deharsh_desc,
            tuner_desc,
            formant_desc,
            profile_desc,
            backing_key_desc,
            res.qc.after_lufs,
            res.qc.after_true_peak_dbtp,
            res.qc.compliant
        ))
    }
}

fn execute_inspect_key_command(args: &[String]) -> Result<String, String> {
    let input = parse_arg(args, "--input")
        .ok_or_else(|| "Usage: veora inspect-key --input <audio> [--json]".to_string())?;
    let json_mode = args.iter().any(|a| a == "--json");
    let buf = decode_audio_file(Path::new(&input))
        .map_err(|e| format!("Failed to decode {input}: {e}"))?;
    let backing_key = detect_backing_key_and_tuning(&buf);
    let tempo = estimate_tempo_bpm(&buf);
    if json_mode {
        serde_json::to_string_pretty(&serde_json::json!({
            "input": input,
            "backing_key": backing_key,
            "tempo": tempo,
        }))
        .map_err(|e| format!("JSON serialize failed: {e}"))
    } else {
        Ok(format!(
            "Key: {} (conf {:.2}) | A4: {:.2} Hz ({:+.1} cents, conf {:.2}) | BPM: {:.1} (conf {:.2}) | Frames: {}",
            backing_key.scale.label,
            backing_key.scale.confidence,
            backing_key.a4_hz,
            backing_key.tuning_offset_cents,
            backing_key.tuning_confidence,
            tempo.bpm,
            tempo.confidence,
            backing_key.analyzed_frames
        ))
    }
}

fn run_inspect_key(args: &[String]) {
    match execute_inspect_key_command(args) {
        Ok(out) => println!("{out}"),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}

fn run_remix(args: &[String]) {
    match execute_remix_command(args) {
        Ok(out) => println!("{out}"),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use veora_core::{CharacterAssetCard, DatasetCurationOutcome, VaultHealthReport};
    use veora_dsp::{AudioBuffer, INTERNAL_SAMPLE_RATE};

    fn sv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn unique_tmp_dir(prefix: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()))
    }

    #[test]
    fn cli_vault_register_health_update_remove_json_roundtrip() {
        let tmp = unique_tmp_dir("veora_cli_vault");
        std::fs::create_dir_all(&tmp).unwrap();
        let pth = tmp.join("kokoro.pth");
        std::fs::write(&pth, b"VEORA_CLI_VAULT_WEIGHTS").unwrap();

        let reg_json = execute_vault_command(
            &sv(&[
                "vault",
                "register",
                "--name",
                "弦卷心",
                "--model",
                &pth.to_string_lossy(),
                "--aliases",
                "Kokoro, 心心",
                "--json",
            ]),
            &tmp,
        )
        .unwrap();
        let card: CharacterAssetCard = serde_json::from_str(&reg_json).unwrap();
        assert_eq!(card.character_name, "弦卷心");
        assert_eq!(card.aliases, vec!["Kokoro".to_string(), "心心".to_string()]);

        let health_json = execute_vault_command(&sv(&["vault", "health", "--json"]), &tmp).unwrap();
        let health: VaultHealthReport = serde_json::from_str(&health_json).unwrap();
        assert_eq!(health.healthy_assets, 1);
        assert_eq!(health.items[0].model_sha256.as_deref().map(str::len), Some(64));

        let upd_json = execute_vault_command(
            &sv(&[
                "vault",
                "update",
                "--id",
                &card.asset_id,
                "--name",
                "弦卷心-48k",
                "--aliases",
                "Kokoro,kokoro,KKR",
                "--json",
            ]),
            &tmp,
        )
        .unwrap();
        let updated: CharacterAssetCard = serde_json::from_str(&upd_json).unwrap();
        assert_eq!(updated.character_name, "弦卷心-48k");
        assert_eq!(updated.aliases, vec!["Kokoro".to_string(), "KKR".to_string()]);

        let rm_json = execute_vault_command(
            &sv(&["vault", "remove", "--id", &card.asset_id, "--json"]),
            &tmp,
        )
        .unwrap();
        let removed: CharacterAssetCard = serde_json::from_str(&rm_json).unwrap();
        assert_eq!(removed.asset_id, card.asset_id);
        assert!(pth.is_file(), "CLI vault remove must never delete model files on disk");

        let list_json = execute_vault_command(&sv(&["vault", "list", "--json"]), &tmp).unwrap();
        let listed: Vec<CharacterAssetCard> = serde_json::from_str(&list_json).unwrap();
        assert!(listed.is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_curate_prune_json_roundtrip_and_traversal_block() {
        let tmp = unique_tmp_dir("veora_cli_prune");
        let in_dir = tmp.join("raw");
        let out_dir = tmp.join("curated");
        std::fs::create_dir_all(&in_dir).unwrap();

        let sr = INTERNAL_SAMPLE_RATE;
        for (idx, f0) in [(1, 440.0_f32), (2, 466.16_f32), (3, 493.88_f32)] {
            let n = (sr as f32 * 2.0) as usize;
            let ch: Vec<f32> = (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    0.28 * (0.6 * (2.0 * PI * f0 * t).sin() + 0.4 * (2.0 * PI * f0 * 2.0 * t).sin())
                })
                .collect();
            let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();
            export_wav(&buf, &in_dir.join(format!("0{idx}_take.wav")), WavBitDepth::Int24, sr)
                .unwrap();
        }

        let cfg = CurationConfig {
            min_speaker_similarity: 0.72,
            ..Default::default()
        };
        let outcome = curate_dataset_files_with_options(
            &[in_dir],
            &out_dir,
            "CliStar",
            &cfg,
            false,
            None,
            false,
        )
        .unwrap();
        assert_eq!(outcome.exported_slice_paths.len(), 3);

        let target = outcome.exported_slice_paths[0].clone();
        let out_json = execute_curate_prune_command(&sv(&[
            "curate-prune",
            "--manifest",
            &outcome.manifest_path,
            "--exclude",
            &target,
            "--json",
        ]))
        .unwrap();
        let pruned: DatasetCurationOutcome = serde_json::from_str(&out_json).unwrap();
        assert_eq!(pruned.curation.accepted_slices, 2);
        assert_eq!(pruned.exported_slice_paths.len(), 2);

        let outside = tmp.join("outside.wav");
        std::fs::write(&outside, b"safe").unwrap();
        let err = execute_curate_prune_command(&sv(&[
            "curate-prune",
            "--manifest",
            &outcome.manifest_path,
            "--exclude",
            &outside.to_string_lossy(),
        ]))
        .expect_err("external path must be blocked");
        assert!(err.contains("outside curated slices_dir"));
        assert!(outside.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_onnx_configure_and_status_json_roundtrip() {
        let tmp = unique_tmp_dir("veora_cli_onnx");
        std::fs::create_dir_all(&tmp).unwrap();
        let dylib = tmp.join("libonnxruntime.so");
        let sep = tmp.join("mel_band_roformer.onnx");
        let rmvpe = tmp.join("rmvpe.onnx");
        std::fs::write(&dylib, b"ORT_DUMMY").unwrap();
        let contentvec = tmp.join("contentvec_768.onnx");
        let rvc = tmp.join("voice_rvc_v2.onnx");
        std::fs::write(&sep, b"ROFORMER_ONNX_DUMMY").unwrap();
        std::fs::write(&rmvpe, b"RMVPE_ONNX_DUMMY").unwrap();
        std::fs::write(&contentvec, b"CONTENTVEC_ONNX_DUMMY").unwrap();
        std::fs::write(&rvc, b"RVC_V2_ONNX_DUMMY").unwrap();

        let cfg_json = execute_onnx_command(
            &sv(&[
                "onnx",
                "configure",
                "--dylib",
                &dylib.to_string_lossy(),
                "--separator-model",
                &sep.to_string_lossy(),
                "--rmvpe-model",
                &rmvpe.to_string_lossy(),
                "--contentvec-model",
                &contentvec.to_string_lossy(),
                "--rvc-model",
                &rvc.to_string_lossy(),
                "--rvc-sr",
                "48000",
                "--speaker-id",
                "0",
                "--rvc-chunk-secs",
                "16",
                "--rvc-overlap-secs",
                "1.5",
                "--pool-max-mb",
                "1024",
                "--no-fp16",
                "--ep",
                "cuda",
                "--enable",
                "--json",
            ]),
            &tmp,
        )
        .unwrap();
        let st: veora_core::LocalOnnxStatus = serde_json::from_str(&cfg_json).unwrap();
        assert!(st.enabled);
        assert_eq!(st.execution_provider, LocalOnnxExecutionProvider::Cuda);
        assert_eq!(st.session_pool_max_mb, 1024);
        assert!(!st.prefer_fp16);
        assert!(st.ort_dylib_exists);
        assert!(st.separator_model_ready);
        assert!(st.rmvpe_model_ready);
        assert!(st.contentvec_model_ready);
        assert!(st.rvc_model_ready);

        let status_json = execute_onnx_command(&sv(&["onnx", "status", "--json"]), &tmp).unwrap();
        let st2: veora_core::LocalOnnxStatus = serde_json::from_str(&status_json).unwrap();
        assert!(st2.enabled);
        assert_eq!(st2.session_pool_max_mb, 1024);
        assert!(!st2.prefer_fp16);
        assert!(st2.separator_model_ready);
        assert!(st2.rmvpe_model_ready);
        assert!(st2.contentvec_model_ready);
        assert!(st2.rvc_model_ready);

        let clear_json =
            execute_onnx_command(&sv(&["onnx", "clear-pool", "--json"]), &tmp).unwrap();
        let pool_stats: veora_core::OnnxSessionPoolStats =
            serde_json::from_str(&clear_json).unwrap();
        assert_eq!(pool_stats.resident_sessions, 0);
        assert_eq!(pool_stats.resident_bytes, 0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_master_export_json_supports_streaming_presets_and_flac24() {
        let tmp = unique_tmp_dir("veora_cli_master");
        std::fs::create_dir_all(&tmp).unwrap();
        let src = tmp.join("dry.wav");
        let out_flac = tmp.join("bilibili_master.flac");

        let sr = 48_000u32;
        let n = sr as usize;
        let ch: Vec<f32> = (0..n)
            .map(|i| 0.14 * (2.0 * std::f32::consts::PI * 330.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = veora_dsp::AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();
        export_wav(&buf, &src, WavBitDepth::Float32, sr).unwrap();

        let json_out = execute_master_command(&sv(&[
            "master",
            "--input",
            &src.to_string_lossy(),
            "--output",
            &out_flac.to_string_lossy(),
            "--preset",
            "bilibili",
            "--json",
        ]))
        .unwrap();
        let parsed: veora_dsp::MasterExportResult = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed.format, ExportBitDepth::Flac24);
        assert_eq!(parsed.preset, LoudnessPreset::Bilibili);
        assert!(parsed.qc.compliant);
        assert!((parsed.qc.after_lufs - (-14.0)).abs() <= 0.8);
        assert!(parsed.qc.after_true_peak_dbtp <= -0.95);
        assert!(out_flac.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_remix_vocal_with_backing_json_roundtrip() {
        let tmp = unique_tmp_dir("veora_cli_remix");
        std::fs::create_dir_all(&tmp).unwrap();
        let vocal = tmp.join("vocal.wav");
        let backing = tmp.join("backing.wav");
        let out_flac = tmp.join("remixed.flac");

        let sr = 48_000u32;
        let n = sr as usize;
        let v_ch: Vec<f32> = (0..n)
            .map(|i| 0.22 * (2.0 * PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let b_ch: Vec<f32> = (0..n)
            .map(|i| 0.16 * (2.0 * PI * 220.0 * (i as f32 / sr as f32)).sin())
            .collect();
        export_wav(&AudioBuffer::from_planar(sr, vec![v_ch.clone(), v_ch]).unwrap(), &vocal, WavBitDepth::Int24, sr).unwrap();
        export_wav(&AudioBuffer::from_planar(sr, vec![b_ch.clone(), b_ch]).unwrap(), &backing, WavBitDepth::Int24, sr).unwrap();

        let json_out = execute_remix_command(&sv(&[
            "remix",
            "--vocal",
            &vocal.to_string_lossy(),
            "--backing",
            &backing.to_string_lossy(),
            "--output",
            &out_flac.to_string_lossy(),
            "--vocal-gain-db",
            "1.0",
            "--backing-gain-db",
            "-1.5",
            "--reverb-wet",
            "0.15",
            "--preset",
            "spotify",
            "--json",
        ]))
        .unwrap();
        let parsed: veora_dsp::VocalBackingRemixResult = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed.format, ExportBitDepth::Flac24);
        assert_eq!(parsed.preset, LoudnessPreset::Spotify);
        assert!(parsed.qc.compliant);
        assert!(out_flac.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_live_preview_json_roundtrip() {
        let tmp = unique_tmp_dir("veora_cli_live_vc");
        std::fs::create_dir_all(&tmp).unwrap();
        let src = tmp.join("mic.wav");
        let dst = tmp.join("live_out.wav");
        let sr = 48_000u32;
        let mut samples = vec![0.0_f32; sr as usize];
        for (i, s) in samples.iter_mut().take(sr as usize / 2).enumerate() {
            *s = 0.25 * (2.0 * PI * 261.63 * (i as f32 / sr as f32)).sin();
        }
        export_wav(&AudioBuffer::from_planar(sr, vec![samples]).unwrap(), &src, WavBitDepth::Int24, sr).unwrap();

        let json_out = execute_live_preview_command(
            &sv(&[
                "live-preview",
                "--input",
                &src.to_string_lossy(),
                "--output",
                &dst.to_string_lossy(),
                "--semitone",
                "2",
                "--block-ms",
                "250",
                "--vad-db",
                "-40",
                "--json",
            ]),
            &tmp,
        )
        .unwrap();
        let summary: veora_core::LiveVcStreamSummary = serde_json::from_str(&json_out).unwrap();
        assert!(summary.blocks_total >= 4);
        assert!(summary.blocks_voiced >= 2);
        assert!(summary.blocks_gated_silence >= 1);
        assert!(!summary.is_studio_neural);
        assert!(summary.warnings.iter().any(|w| w.contains("PREVIEW DEGRADATION")));
        assert!(dst.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_archive_bundle_json_roundtrip() {
        let tmp = unique_tmp_dir("veora_cli_archive");
        let out_dir = tmp.join("bundles");
        std::fs::create_dir_all(&tmp).unwrap();
        let master = tmp.join("master.flac");
        let vocal = tmp.join("vocal.wav");
        std::fs::write(&master, b"FLAC_TEST_DATA").unwrap();
        std::fs::write(&vocal, b"WAV_TEST_DATA").unwrap();

        let json_out = execute_archive_command(&sv(&[
            "archive",
            "--title",
            "Nightcore Test Cover",
            "--character",
            "Hatsune",
            "--output-dir",
            &out_dir.to_string_lossy(),
            "--master",
            &master.to_string_lossy(),
            "--vocal",
            &vocal.to_string_lossy(),
            "--backend",
            "local-onnx:rvc_v2",
            "--json",
        ]))
        .unwrap();
        let parsed: veora_core::CoverArchiveResult = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed.stems.len(), 2);
        assert!(parsed.zip_path.as_deref().is_some_and(|p| Path::new(p).is_file()));
        assert!(Path::new(&parsed.report_md_path).is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_inspect_key_json_roundtrip() {
        let tmp = unique_tmp_dir("veora_cli_inspect_key");
        std::fs::create_dir_all(&tmp).unwrap();
        let backing_path = tmp.join("backing_d_maj.wav");

        let sr = INTERNAL_SAMPLE_RATE;
        let frames = sr as usize * 3;
        let a4_hz = 442.5_f32;
        let notes = [50.0_f32, 62.0, 66.0, 69.0]; // D Major triad
        let mut ch = vec![0.0_f32; frames];
        for (i, sample) in ch.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let mut sum = 0.0_f32;
            for &m in &notes {
                let f = a4_hz * 2.0_f32.powf((m - 69.0) / 12.0);
                sum += (2.0 * PI * f * t).sin();
            }
            *sample = sum * 0.15;
        }
        let buf = AudioBuffer::from_planar(sr, vec![ch.clone(), ch]).unwrap();
        export_wav(&buf, &backing_path, WavBitDepth::Int24, sr).unwrap();

        let json_out = execute_inspect_key_command(&sv(&[
            "inspect-key",
            "--input",
            &backing_path.to_string_lossy(),
            "--json",
        ]))
        .unwrap();
        let val: serde_json::Value = serde_json::from_str(&json_out).unwrap();
        assert_eq!(val["backing_key"]["scale"]["label"], "D Major");
        let detected_a4 = val["backing_key"]["a4_hz"].as_f64().unwrap();
        assert!((detected_a4 - 442.5).abs() < 1.0, "got {detected_a4}");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
