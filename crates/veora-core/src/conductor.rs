//! Semantic Acoustic Director & Live Gesture Automation sampler.
//!
//! Translates natural Chinese/English creative direction prompts directly into structured,
//! acoustically coherent scene transformations (venue morphs, dynamic verse/chorus glottal
//! tension sculpting, 3D binaural actor placement, and scale-locked harmonic twin summoning).

use uuid::Uuid;
use veora_dsp::{
    compute_constellation_weights, AcousticVenueParams, ChoreographyMode, ExpressionParams,
    HarmonyRole, StagePosition, VenuePreset,
};

use crate::scene::{
    DirectionOutcome, GestureKeyframe, LivingScene, SceneActor, StarWeightDisplay,
    TileRealityState, TileStatus, VoiceStarNode,
};

fn recompute_actor_weights(stars: &[VoiceStarNode], actor: &mut SceneActor) {
    let coords: Vec<(String, f32, f32)> = stars
        .iter()
        .map(|s| (s.star_id.clone(), s.x, s.y))
        .collect();
    let weights = compute_constellation_weights(actor.timbre_x, actor.timbre_y, &coords);
    actor.star_weights = weights
        .into_iter()
        .filter(|(_, w)| *w >= 0.02)
        .filter_map(|(id, w)| {
            stars.iter().find(|s| s.star_id == id).map(|s| StarWeightDisplay {
                star_id: id,
                name: s.name.clone(),
                color: s.color.clone(),
                weight: w,
            })
        })
        .collect();
}

#[allow(clippy::too_many_arguments)]
fn spawn_actor(
    scene: &mut LivingScene,
    name: &str,
    color: &str,
    pos: StagePosition,
    timbre_x: f32,
    timbre_y: f32,
    harmony: HarmonyRole,
    expression: ExpressionParams,
    gain_db: f32,
) {
    let tiles = scene
        .phrases
        .iter()
        .map(|p| TileRealityState {
            phrase_idx: p.id,
            status: TileStatus::PhysicalLive,
            blob_hash: None,
            fingerprint: String::new(),
            backend_used: "live-dsp".into(),
            elapsed_ms: 0,
        })
        .collect();
    let mut actor = SceneActor {
        actor_id: format!("actor-{}", &Uuid::new_v4().simple().to_string()[..8]),
        name: name.to_string(),
        color: color.to_string(),
        position: pos.clamped(),
        choreography: ChoreographyMode::BreathingSway,
        timbre_x: timbre_x.clamp(0.05, 0.95),
        timbre_y: timbre_y.clamp(0.05, 0.95),
        star_weights: Vec::new(),
        harmony,
        expression,
        gain_db,
        muted: false,
        solo: false,
        vibrato_depth: 0.20,
        protect: 0.35,
        formant_shift: 1.0,
        tiles,
    };
    recompute_actor_weights(&scene.stars, &mut actor);
    scene.actors.push(actor);
}

fn paint_phrase_curve(curve: &mut [f32], start_idx: usize, end_idx: usize, target: f32, blend: f32) {
    let len = curve.len();
    if len == 0 {
        return;
    }
    let s = start_idx.min(len);
    let e = end_idx.min(len);
    for slot in &mut curve[s..e] {
        *slot = *slot * (1.0 - blend) + target * blend;
    }
}

/// Apply a natural Chinese or English semantic direction prompt to a `LivingScene`.
pub fn apply_direction(scene: &mut LivingScene, prompt: &str) -> DirectionOutcome {
    let raw = prompt.trim();
    let low = raw.to_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| low.contains(k));

    let mut actions: Vec<String> = Vec::new();
    let mut needs_recrystallize = false;

    // 1. Reset / clean slate.
    if has(&["重置", "还原", "清零", "reset", "dry clean"]) {
        scene.tension_curve.fill(0.0);
        scene.breath_curve.fill(0.08);
        scene.venue = AcousticVenueParams::from_preset(VenuePreset::MidnightStudio);
        if let Some(lead) = scene.actors.first_mut() {
            lead.position = StagePosition { x: 0.0, y: 1.1, z: 0.0 };
            lead.expression = ExpressionParams::default();
            lead.muted = false;
            lead.solo = false;
            lead.gain_db = 0.0;
        }
        scene.actors.truncate(1);
        actions.push("已还原为午夜录音室单主唱纯净状态".to_string());
        needs_recrystallize = true;
    }

    // 2. Venue acoustics morphing.
    if has(&["玻璃教堂", "教堂", "圣堂", "cathedral", "church"]) {
        scene.venue = AcousticVenueParams::from_preset(VenuePreset::GlassCathedral);
        actions.push("切换声场 → 玻璃教堂 (RT60 4.1s)".to_string());
    } else if has(&["录音棚", "贴耳棚", "私密", "booth", "intimate", "closet", "dry room"]) {
        scene.venue = AcousticVenueParams::from_preset(VenuePreset::IntimateBooth);
        actions.push("切换声场 → 贴耳录音棚 (RT60 0.42s)".to_string());
    } else if has(&["音乐厅", "大厅", "hall", "symphony"]) {
        scene.venue = AcousticVenueParams::from_preset(VenuePreset::ConcertHall);
        actions.push("切换声场 → 交响音乐厅 (RT60 2.35s)".to_string());
    } else if has(&["体育馆", "霓虹", "arena", "stadium", "live", "演唱会"]) {
        scene.venue = AcousticVenueParams::from_preset(VenuePreset::NeonArena);
        actions.push("切换声场 → 霓虹体育馆 (RT60 2.95s)".to_string());
    } else if has(&["虚空", "太空", "星云", "void", "space", "ether"]) {
        scene.venue = AcousticVenueParams::from_preset(VenuePreset::OpenVoid);
        actions.push("切换声场 → 无界虚空 (RT60 3.4s)".to_string());
    } else if has(&["工作室", "studio", "midnight"]) {
        scene.venue = AcousticVenueParams::from_preset(VenuePreset::MidnightStudio);
        actions.push("切换声场 → 午夜工作室 (RT60 1.15s)".to_string());
    }

    // 3. Verse / Chorus dynamic glottal sculpting.
    let chorus_focus = has(&["高潮", "副歌", "chorus", "climax", "drop", "爆发"]);
    let verse_whisper = has(&["主歌", "轻声", "低语", "耳语", "气声", "whisper", "verse", "soft"]);
    if chorus_focus || has(&["泪腔", "哭腔", "撕裂", "张力", "cry", "belt", "intense", "emo", "passion"]) {
        for p in &scene.phrases {
            if !chorus_focus || p.energy_rank >= 0.48 {
                let target_t = if p.energy_rank >= 0.65 { 0.80 } else { 0.52 };
                let target_b = if has(&["泪腔", "哭腔", "cry"]) { 0.42 } else { 0.25 };
                paint_phrase_curve(&mut scene.tension_curve, p.f0_start_idx, p.f0_end_idx, target_t, 0.85);
                paint_phrase_curve(&mut scene.breath_curve, p.f0_start_idx, p.f0_end_idx, target_b, 0.70);
            }
        }
        if let Some(lead) = scene.actors.first_mut() {
            lead.expression.tension = (lead.expression.tension + 0.35).clamp(-1.0, 1.0);
            if has(&["泪腔", "哭腔", "cry"]) {
                lead.expression.breath = (lead.expression.breath + 0.18).clamp(0.0, 1.0);
                lead.expression.body = (lead.expression.body - 0.18).clamp(-1.0, 1.0);
            }
        }
        actions.push("雕塑声门张力：副歌/高能量乐句注入泪腔共鸣与爆发力".to_string());
        needs_recrystallize = true;
    }

    if verse_whisper {
        for p in &scene.phrases {
            if p.energy_rank < 0.52 || !chorus_focus {
                paint_phrase_curve(&mut scene.tension_curve, p.f0_start_idx, p.f0_end_idx, -0.58, 0.80);
                paint_phrase_curve(&mut scene.breath_curve, p.f0_start_idx, p.f0_end_idx, 0.62, 0.80);
            }
        }
        if let Some(lead) = scene.actors.first_mut() {
            if !chorus_focus {
                lead.expression.tension = -0.45;
                lead.expression.breath = 0.58;
            }
        }
        actions.push("雕塑声门气声：主歌/弱段切换贴耳气声耳语质感".to_string());
        needs_recrystallize = true;
    }

    // 4. Timbre warmth / brightness drift inside the Voice Constellation.
    if has(&["晶莹", "明亮", "通透", "清脆", "bright", "crystal", "sparkle", "airy"]) {
        if let Some(lead) = scene.actors.first_mut() {
            lead.timbre_x = (lead.timbre_x + 0.22).clamp(0.05, 0.95);
            lead.expression.body = (lead.expression.body - 0.24).clamp(-1.0, 1.0);
            recompute_actor_weights(&scene.stars, lead);
        }
        actions.push("主唱音色星轨向「晶莹明亮」象限偏移".to_string());
        needs_recrystallize = true;
    } else if has(&["温暖", "醇厚", "暗沉", "磁", "胸腔", "warm", "dark", "velvet", "deep"]) {
        if let Some(lead) = scene.actors.first_mut() {
            lead.timbre_x = (lead.timbre_x - 0.20).clamp(0.05, 0.95);
            lead.expression.body = (lead.expression.body + 0.28).clamp(-1.0, 1.0);
            lead.expression.warmth = (lead.expression.warmth + 0.28).clamp(0.0, 1.0);
            recompute_actor_weights(&scene.stars, lead);
        }
        actions.push("主唱音色星轨向「醇厚温暖」胸腔共鸣象限偏移".to_string());
        needs_recrystallize = true;
    }

    // 5. Stage spatial positioning for Lead.
    if has(&["贴脸", "贴耳", "更近", "拉近", "closer", "near", "face"]) {
        if let Some(lead) = scene.actors.first_mut() {
            lead.position.y = 0.55;
            lead.position.x = 0.0;
        }
        actions.push("主唱舞台前推至贴耳近场 (0.55m)".to_string());
    } else if has(&["拉远", "远处", "后退", "farther", "far", "distant"]) {
        if let Some(lead) = scene.actors.first_mut() {
            lead.position.y = 3.2;
        }
        actions.push("主唱舞台后移至远景空气感位置 (3.2m)".to_string());
    }

    // 6. Summon scale-locked harmonic twins / ghosts / duets.
    let x_side = if has(&["右侧", "右边", "右", "right"]) {
        1.75
    } else if has(&["左侧", "左边", "左", "left"]) {
        -1.75
    } else {
        -1.55
    };
    let can_add = scene.actors.len() < veora_dsp::MAX_SCENE_ACTORS;

    if can_add && has(&["三度", "3rd", "third", "和声", "harmony", "twin"]) {
        let role = if has(&["低三度", "下三度", "lower third", "-3rd"]) {
            HarmonyRole::DiatonicThirdDown
        } else {
            HarmonyRole::DiatonicThirdUp
        };
        let label = format!("{} {}", if x_side < 0.0 { "左" } else { "右" }, role.display_label());
        spawn_actor(
            scene,
            &label,
            "#9b7bf7",
            StagePosition { x: x_side, y: 1.75, z: 0.25 },
            0.64,
            0.68,
            role,
            ExpressionParams { tension: 0.15, breath: 0.34, body: -0.15, warmth: 0.28 },
            -3.5,
        );
        actions.push(format!("召唤调内锁音和声分身「{label}」（自动匹配 {}）", scene.scale.label));
        needs_recrystallize = true;
    }

    if scene.actors.len() < veora_dsp::MAX_SCENE_ACTORS
        && has(&["五度", "5th", "fifth"])
    {
        spawn_actor(
            scene,
            "五度和声",
            "#70a5fa",
            StagePosition { x: -x_side, y: 2.15, z: 0.45 },
            0.52,
            0.72,
            HarmonyRole::DiatonicFifthUp,
            ExpressionParams { tension: 0.10, breath: 0.32, body: -0.10, warmth: 0.30 },
            -5.0,
        );
        actions.push(format!("召唤调内五度和声分身（锁定 {}）", scene.scale.label));
        needs_recrystallize = true;
    }

    if scene.actors.len() < veora_dsp::MAX_SCENE_ACTORS
        && has(&["八度", "低八度", "octave", "sub", "ghost"])
    {
        let (role, name, ty, z) = if has(&["高八度", "+8va", "upper octave"]) {
            (HarmonyRole::OctaveUp, "空灵高八度", 0.85, 1.2)
        } else {
            (HarmonyRole::OctaveDown, "暗影低八度", 0.20, -0.35)
        };
        spawn_actor(
            scene,
            name,
            "#46d6c9",
            StagePosition { x: 0.55 * x_side.signum(), y: 2.4, z },
            0.30,
            ty,
            role,
            ExpressionParams { tension: -0.10, breath: 0.38, body: 0.40, warmth: 0.35 },
            -5.5,
        );
        actions.push(format!("召唤{name}空间幽灵声部"));
        needs_recrystallize = true;
    }

    if scene.actors.len() < veora_dsp::MAX_SCENE_ACTORS
        && has(&["耳语重唱", "气声叠唱", "double", "shadow", "whisper double"])
    {
        spawn_actor(
            scene,
            "贴耳气声影",
            "#e8647c",
            StagePosition { x: -0.68, y: 0.72, z: 0.08 },
            0.80,
            0.40,
            HarmonyRole::WhisperDouble,
            ExpressionParams { tension: -0.52, breath: 0.74, body: -0.12, warmth: 0.22 },
            -4.5,
        );
        actions.push("召唤贴耳气声叠唱影".to_string());
        needs_recrystallize = true;
    }

    if has(&["对唱", "duet", "合唱", "choir"])
        && scene.actors.len() < veora_dsp::MAX_SCENE_ACTORS
    {
        let x2 = if x_side < 0.0 { 1.45 } else { -1.45 };
        spawn_actor(
            scene,
            "对唱嘉宾",
            "#f0a34b",
            StagePosition { x: x2, y: 1.35, z: 0.0 },
            0.32,
            0.44,
            HarmonyRole::DiatonicThirdDown,
            ExpressionParams { tension: 0.22, breath: 0.20, body: 0.24, warmth: 0.35 },
            -2.0,
        );
        actions.push("召唤对唱声部并自动分配至对称舞台侧".to_string());
        needs_recrystallize = true;
    }

    // 7. Autonomous stage choreography commands.
    if has(&["环绕", "轨道", "旋转", "orbit", "circle"]) {
        for a in &mut scene.actors {
            a.choreography = ChoreographyMode::SlowOrbit;
        }
        actions.push("开启全员 3D 环绕轨道走位 (SlowOrbit)".to_string());
    } else if has(&["摇曳", "呼吸感", "摆动", "sway", "drift"]) {
        for a in &mut scene.actors {
            a.choreography = ChoreographyMode::BreathingSway;
        }
        actions.push("开启自然呼吸摇曳走位 (BreathingSway)".to_string());
    } else if has(&["副歌前推", "涌动", "推进", "surge"]) {
        for a in &mut scene.actors {
            a.choreography = ChoreographyMode::ChorusSurge;
        }
        actions.push("开启副歌能量贴耳涌动 (ChorusSurge)".to_string());
    } else if has(&["静止", "固定", "static"]) {
        for a in &mut scene.actors {
            a.choreography = ChoreographyMode::Static;
        }
        actions.push("舞台声部回归静止锚点 (Static)".to_string());
    }

    if actions.is_empty() {
        // Gentle intelligent default: subtle atmospheric studio lift so any prompt yields musical feedback.
        if let Some(lead) = scene.actors.first_mut() {
            lead.expression.warmth = (lead.expression.warmth + 0.12).clamp(0.0, 1.0);
            lead.expression.tension = (lead.expression.tension + 0.08).clamp(-1.0, 1.0);
        }
        actions.push(format!("已记录导演意图「{raw}」，并微调主唱空气感与共鸣温度"));
    }

    let summary = actions.join(" · ");
    scene.last_direction = Some(raw.to_string());
    DirectionOutcome {
        summary,
        actions,
        needs_recrystallize,
        scene: scene.clone(),
    }
}

/// Linearly interpolate live recorded performance gesture automation for an actor at `time_sec`.
pub fn sample_gesture_automation(
    keyframes: &[GestureKeyframe],
    actor_id: &str,
    time_sec: f64,
) -> Option<GestureKeyframe> {
    let mut prev: Option<&GestureKeyframe> = None;
    let mut next: Option<&GestureKeyframe> = None;
    for kf in keyframes {
        if kf.actor_id != actor_id {
            continue;
        }
        if kf.time_sec <= time_sec {
            prev = Some(kf);
        } else {
            next = Some(kf);
            break;
        }
    }
    match (prev, next) {
        (Some(a), Some(b)) => {
            let dt = (b.time_sec - a.time_sec).max(1.0e-5);
            let t = ((time_sec - a.time_sec) / dt).clamp(0.0, 1.0) as f32;
            let lerp = |u: f32, v: f32| u + (v - u) * t;
            Some(GestureKeyframe {
                time_sec,
                actor_id: actor_id.to_string(),
                x: lerp(a.x, b.x),
                y: lerp(a.y, b.y),
                z: lerp(a.z, b.z),
                tension: lerp(a.tension, b.tension),
                breath: lerp(a.breath, b.breath),
                body: lerp(a.body, b.body),
                timbre_x: lerp(a.timbre_x, b.timbre_x),
                timbre_y: lerp(a.timbre_y, b.timbre_y),
            })
        }
        (Some(a), None) => Some(a.clone()),
        (None, Some(b)) => Some(b.clone()),
        (None, None) => None,
    }
}
