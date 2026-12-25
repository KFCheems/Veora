import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open, save } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import {
  FolderOpen,
  Layers,
  Pause,
  Play,
  Repeat,
  Sliders,
  Sparkles,
  Square,
  Wand2,
} from "lucide-react";

import type {
  AcousticVenueParams,
  CacheStats,
  ChoreographyMode,
  DirectionOutcome,
  ExportBitDepth,
  ExportResult,
  ExpressionParams,
  ForgeVoiceResult,
  GestureKeyframe,
  HarmonyRole,
  LivingBootstrapState,
  LivingScene,
  SceneMeterSnapshot,
  SceneMonitorMode,
  StagePosition,
  TileUpdateEvent,
  VideoExportResult,
} from "./types";
import { AcousticStageCanvas } from "./components/AcousticStageCanvas";
import { VoiceConstellationCanvas } from "./components/VoiceConstellationCanvas";
import { GlottalExpressionPad } from "./components/GlottalExpressionPad";
import { PhraseRibbonCanvas } from "./components/PhraseRibbonCanvas";
import { DirectorCommandBar } from "./components/DirectorCommandBar";
import { AcousticsLabDrawer } from "./components/AcousticsLabDrawer";
import { ThreeModeStudioDrawer, type StudioModeTab } from "./components/ThreeModeStudioDrawer";

const IDLE_METER: SceneMeterSnapshot = {
  playhead_frame: 0,
  playhead_seconds: 0,
  duration_seconds: 0,
  is_playing: false,
  backend_name: "initializing",
  active_phrase_idx: 0,
  peak_l_db: -120,
  peak_r_db: -120,
  rms_l_db: -120,
  rms_r_db: -120,
  true_peak_dbtp: -120,
  momentary_lufs: -120,
  short_term_lufs: -120,
  integrated_lufs: -120,
  deesser_gr_db: 0,
  ducker_gr_db: 0,
  limiter_gr_db: 0,
  stereo_correlation: 1,
  spectrum_db: new Array(64).fill(-90),
  actors: [],
};

const KEY_TO_HZ: Record<string, number> = {
  a: 261.63,
  s: 293.66,
  d: 329.63,
  f: 349.23,
  g: 392.0,
  h: 440.0,
  j: 493.88,
  k: 523.25,
};

function fmtTime(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${String(m).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function App() {
  const [scene, setScene] = useState<LivingScene | null>(null);
  const [selectedActorId, setSelectedActorId] = useState<string>("");
  const [hardware, setHardware] = useState<LivingBootstrapState["hardware"] | null>(null);
  const [cacheStats, setCacheStats] = useState<CacheStats>({ blob_count: 0, total_bytes: 0 });
  const [meter, setMeter] = useState<SceneMeterSnapshot>(IDLE_METER);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [labOpen, setLabOpen] = useState(false);
  const [studioOpen, setStudioOpen] = useState(false);
  const [studioTab, setStudioTab] = useState<StudioModeTab>("qc_patch");
  const [loading, setLoading] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [toast, setToast] = useState<{ msg: string; err?: boolean } | null>(null);
  const gestureBufRef = useRef<GestureKeyframe[]>([]);
  const sceneRef = useRef<LivingScene | null>(null);
  sceneRef.current = scene;

  const showToast = useCallback((msg: string, err = false) => {
    setToast({ msg, err });
    window.setTimeout(() => setToast(null), 4200);
  }, []);

  const syncScene = useCallback((sc: LivingScene | null) => {
    setScene(sc);
    if (sc && sc.actors.length > 0) {
      setSelectedActorId((prev) =>
        sc.actors.some((a) => a.actor_id === prev) ? prev : sc.actors[0].actor_id
      );
    }
  }, []);

  useEffect(() => {
    invoke<LivingBootstrapState>("get_living_bootstrap")
      .then((b) => {
        syncScene(b.scene);
        setHardware(b.hardware);
        setCacheStats(b.cache_stats);
        setMeter(b.meter);
      })
      .catch((e) => showToast(`初始化失败: ${e}`, true));
  }, [showToast, syncScene]);

  useEffect(() => {
    let unlistenMeter: (() => void) | undefined;
    let unlistenTile: (() => void) | undefined;
    let unlistenDrop: (() => void) | undefined;

    listen<SceneMeterSnapshot>("veora://scene-meters", (e) => {
      setMeter(e.payload);
    }).then((u) => (unlistenMeter = u));

    listen<TileUpdateEvent>("veora://tile-update", (e) => {
      const evt = e.payload;
      setScene((prev) => {
        if (!prev || prev.scene_id !== evt.scene_id) return prev;
        return {
          ...prev,
          actors: prev.actors.map((a) => {
            if (a.actor_id !== evt.actor_id) return a;
            const nextTiles = [...a.tiles];
            nextTiles[evt.phrase_idx] = {
              phrase_idx: evt.phrase_idx,
              status: evt.status,
              blob_hash: evt.blob_hash,
              fingerprint: nextTiles[evt.phrase_idx]?.fingerprint ?? "",
              backend_used: evt.backend_used,
              elapsed_ms: evt.elapsed_ms,
            };
            return { ...a, tiles: nextTiles };
          }),
        };
      });
    }).then((u) => (unlistenTile = u));

    getCurrentWebview()
      .onDragDropEvent(async (event) => {
        if (event.payload.type === "drop" && event.payload.paths.length > 0) {
          const path = event.payload.paths[0];
          const lower = path.toLowerCase();
          if (lower.endsWith(".vvoice")) {
            if (!sceneRef.current) {
              showToast("请先开启任意声场后再拖入 .vvoice 音色 DNA 胶囊", true);
              return;
            }
            try {
              const sc = await invoke<LivingScene>("import_vvoice_star", { path });
              syncScene(sc);
              showToast("已点亮拖入的 .vvoice 神经音色胶囊");
            } catch (err) {
              showToast(`胶囊导入失败: ${err}`, true);
            }
            return;
          }
          setLoading(true);
          try {
            const sc = await invoke<LivingScene>("load_song_scene", { path });
            syncScene(sc);
            showToast(`纯原生原子化 ${sc.phrases.length} 个呼吸乐句 · 调性 ${sc.scale.label}`);
          } catch (err) {
            showToast(`载入失败: ${err}`, true);
          } finally {
            setLoading(false);
          }
        }
      })
      .then((u) => (unlistenDrop = u))
      .catch(() => undefined);

    return () => {
      unlistenMeter?.();
      unlistenTile?.();
      unlistenDrop?.();
    };
  }, [showToast, syncScene]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.repeat) return;
      const lower = e.key.toLowerCase();
      if (KEY_TO_HZ[lower]) {
        invoke("trigger_live_note", { freqHz: KEY_TO_HZ[lower] }).catch(() => undefined);
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        invoke(meter.is_playing ? "scene_pause" : "scene_play").catch(() => undefined);
      } else if (lower === "r") {
        toggleRecord();
      } else if (lower === "l") {
        setLabOpen((v) => !v);
      } else if (lower === "m") {
        setStudioOpen((v) => !v);
      } else if (e.key === "1") {
        handleMonitorMode("living_stage");
      } else if (e.key === "2") {
        handleMonitorMode("original");
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (KEY_TO_HZ[e.key.toLowerCase()]) {
        invoke("trigger_live_note", { freqHz: null }).catch(() => undefined);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  });

  const recordPoint = (actorId: string, override?: Partial<GestureKeyframe>) => {
    if (!isRecording || !sceneRef.current) return;
    const a = sceneRef.current.actors.find((x) => x.actor_id === actorId);
    if (!a) return;
    gestureBufRef.current.push({
      time_sec: meter.playhead_seconds,
      actor_id: a.actor_id,
      x: override?.x ?? a.position.x,
      y: override?.y ?? a.position.y,
      z: override?.z ?? a.position.z,
      tension: override?.tension ?? a.expression.tension,
      breath: override?.breath ?? a.expression.breath,
      body: override?.body ?? a.expression.body,
      timbre_x: override?.timbre_x ?? a.timbre_x,
      timbre_y: override?.timbre_y ?? a.timbre_y,
    });
  };

  const toggleRecord = () => {
    if (isRecording) {
      setIsRecording(false);
      const pts = gestureBufRef.current;
      gestureBufRef.current = [];
      if (pts.length > 0) {
        invoke<LivingScene>("record_gesture_keyframes", { keyframes: pts })
          .then((sc) => {
            syncScene(sc);
            showToast(`已固化 ${pts.length} 帧舞台表情轨迹（音频线程零分配回放）`);
          })
          .catch(() => undefined);
      }
    } else {
      gestureBufRef.current = [];
      setIsRecording(true);
      showToast("正在录制实时手势：拖动舞台声部或表情盘");
    }
  };

  const pickSong = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "Audio", extensions: ["wav", "flac", "mp3", "ogg", "m4a", "aac"] }],
    });
    if (typeof sel !== "string") return;
    setLoading(true);
    try {
      const sc = await invoke<LivingScene>("load_song_scene", { path: sel });
      syncScene(sc);
      showToast(`已原子化 ${sc.phrases.length} 个呼吸乐句 · 调性 ${sc.scale.label}`);
    } catch (e) {
      showToast(`载入失败: ${e}`, true);
    } finally {
      setLoading(false);
    }
  };

  const launchDemo = async () => {
    setLoading(true);
    try {
      const sc = await invoke<LivingScene>("load_demo_scene");
      syncScene(sc);
      showToast(`Obsidian 声场就绪 · 已现场蒸馏 ~62KB .vvoice 神经音色 DNA`);
    } catch (e) {
      showToast(`演示声场启动失败: ${e}`, true);
    } finally {
      setLoading(false);
    }
  };

  const launchVoid = async () => {
    setLoading(true);
    try {
      const sc = await invoke<LivingScene>("create_void_scene", { durationSec: 10.0 });
      syncScene(sc);
      showToast(`凭空造声圣堂已展开 · 按键盘 A-K 或涂抹音高丝带直接歌唱`);
    } catch (e) {
      showToast(`凭空造声启动失败: ${e}`, true);
    } finally {
      setLoading(false);
    }
  };

  const handleForgeVoiceStar = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "Vocal or Song", extensions: ["wav", "flac", "mp3", "ogg", "m4a"] }],
    });
    if (typeof sel !== "string") return;
    showToast("正在纯原生 CPU 上瞬间蒸馏神经 Voice DNA (.vvoice)...");
    try {
      const res = await invoke<ForgeVoiceResult>("forge_voice_star", {
        path: sel,
        name: null,
        autoSeparate: false,
      });
      syncScene(res.scene);
      showToast(
        `锻造完成！${(res.report.capsule_bytes / 1024).toFixed(1)} KB · ${res.report.elapsed_ms} ms · loss ${res.report.initial_loss.toFixed(3)}→${res.report.final_loss.toFixed(3)}`
      );
    } catch (e) {
      showToast(`DNA 锻造失败: ${e}`, true);
    }
  };

  const handleImportVvoiceStar = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "Veora Voice DNA", extensions: ["vvoice"] }],
    });
    if (typeof sel !== "string") return;
    try {
      const sc = await invoke<LivingScene>("import_vvoice_star", { path: sel });
      syncScene(sc);
      showToast("便携 .vvoice 神经音色星已挂载");
    } catch (e) {
      showToast(`导入失败: ${e}`, true);
    }
  };

  const handleExportVvoiceStar = async (starId: string, starName: string) => {
    const dest = await save({
      defaultPath: `${starName.replace(/\s+/g, "_")}.vvoice`,
      filters: [{ name: "Veora Voice DNA", extensions: ["vvoice"] }],
    });
    if (!dest) return;
    try {
      const bytes = await invoke<number>("export_vvoice_star", { starId, outputPath: dest });
      showToast(`已导出便携神经胶囊 (${(bytes / 1024).toFixed(1)} KB)`);
    } catch (e) {
      showToast(`导出失败: ${e}`, true);
    }
  };

  const handleMoveActor = (id: string, pos: StagePosition, commit: boolean) => {
    setScene((prev) =>
      prev
        ? { ...prev, actors: prev.actors.map((a) => (a.actor_id === id ? { ...a, position: pos } : a)) }
        : prev
    );
    recordPoint(id, { x: pos.x, y: pos.y, z: pos.z });
    invoke("move_actor_stage", { actorId: id, position: pos })
      .then((sc) => {
        if (commit) syncScene(sc as LivingScene);
      })
      .catch(() => undefined);
  };

  const handleMoveTimbre = (actorId: string, x: number, y: number, commit: boolean) => {
    setScene((prev) =>
      prev
        ? { ...prev, actors: prev.actors.map((a) => (a.actor_id === actorId ? { ...a, timbre_x: x, timbre_y: y } : a)) }
        : prev
    );
    recordPoint(actorId, { timbre_x: x, timbre_y: y });
    invoke<LivingScene>("move_actor_timbre", { actorId, timbreX: x, timbreY: y, crystallize: commit })
      .then((sc) => {
        if (commit) syncScene(sc);
      })
      .catch(() => undefined);
  };

  const handleUpdateExpression = (actorId: string, expr: ExpressionParams, commit: boolean) => {
    setScene((prev) =>
      prev
        ? { ...prev, actors: prev.actors.map((a) => (a.actor_id === actorId ? { ...a, expression: expr } : a)) }
        : prev
    );
    recordPoint(actorId, { tension: expr.tension, breath: expr.breath, body: expr.body });
    invoke<LivingScene>("update_actor_expression", { actorId, expression: expr })
      .then((sc) => {
        if (commit) syncScene(sc);
      })
      .catch(() => undefined);
  };

  const handleMonitorMode = (mode: SceneMonitorMode) => {
    setScene((prev) => (prev ? { ...prev, monitor_mode: mode } : prev));
    invoke("set_scene_monitor_mode", { mode }).catch(() => undefined);
  };

  const handleDirection = async (prompt: string) => {
    try {
      const outcome = await invoke<DirectionOutcome>("apply_scene_direction", { prompt });
      syncScene(outcome.scene);
      showToast(`导演已执导：${outcome.summary}`);
    } catch (e) {
      showToast(`执导失败: ${e}`, true);
    }
  };

  const activeActor =
    scene?.actors.find((a) => a.actor_id === selectedActorId) ?? scene?.actors[0] ?? null;

  return (
    <div className="obs-shell">
      <header className="obs-topbar">
        <div className="obs-brand">
          <div className="obs-brand-orb" />
          <span>VEORA</span>
          <span className="obs-tag cyan">Pure-Native</span>
          {scene && (
            <span style={{ color: "var(--ink-secondary)", fontWeight: 400, marginLeft: 4 }}>
              {scene.title}
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button
            className="cta-cyan"
            disabled={!scene}
            onClick={() => invoke(meter.is_playing ? "scene_pause" : "scene_play").catch(() => undefined)}
          >
            {meter.is_playing ? <Pause size={12} /> : <Play size={12} />}
            {meter.is_playing ? "Pause" : "Play"}
          </button>
          <button disabled={!scene} onClick={() => invoke("scene_stop").catch(() => undefined)}>
            <Square size={11} />
          </button>
          <button
            className={loopEnabled ? "pill-active" : ""}
            disabled={!scene}
            onClick={() => {
              const next = !loopEnabled;
              setLoopEnabled(next);
              invoke("scene_set_loop", {
                enabled: next,
                startSec: 0,
                endSec: scene?.duration_seconds ?? 0,
              }).catch(() => undefined);
            }}
          >
            <Repeat size={11} />
          </button>
          <span className="mono" style={{ minWidth: 86, textAlign: "center", fontSize: 11.5 }}>
            {fmtTime(meter.playhead_seconds)} / {fmtTime(scene?.duration_seconds ?? 0)}
          </span>
          {scene && (
            <div className="obs-seg">
              <button className={scene.monitor_mode === "living_stage" ? "active" : ""} onClick={() => handleMonitorMode("living_stage")}>
                Living Stage
              </button>
              <button className={scene.monitor_mode === "original" ? "active" : ""} onClick={() => handleMonitorMode("original")}>
                Original
              </button>
              <button className={scene.monitor_mode === "actors_only" ? "active" : ""} onClick={() => handleMonitorMode("actors_only")}>
                Actors
              </button>
              <button className={scene.monitor_mode === "world_only" ? "active" : ""} onClick={() => handleMonitorMode("world_only")}>
                World
              </button>
            </div>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button
            className={studioOpen ? "pill-active" : ""}
            onClick={() => setStudioOpen((v) => !v)}
            title="打开三态闭环工作站 (快捷键 M)"
          >
            <Layers size={12} /> 三态工作站
          </button>
          <button onClick={launchVoid} disabled={loading}>
            <Wand2 size={12} /> 凭空造声
          </button>
          <button onClick={pickSong} disabled={loading}>
            <FolderOpen size={12} /> 载入歌曲
          </button>
          <button onClick={() => setLabOpen(true)}>
            <Sliders size={12} /> Lab
          </button>
        </div>
      </header>

      {!scene || !activeActor ? (
        <main className="obs-empty">
          <div className="obs-brand-orb" style={{ width: 52, height: 52 }} />
          <h1>纯原生 · 零依赖 · 活体声学表演引擎</h1>
          <p>
            零 Python，零 PyTorch，零 GB 依赖地狱。在单二进制纯原生 Rust 内核中，
            拖入任意干声 1 秒内蒸馏 ~62 KB 可移植神经音色 DNA (<code>.vvoice</code>)，
            以多核并行谐波+噪声 (HNM) 引擎实时歌唱，甚至无需任何输入歌曲直接「凭空造声」。
          </p>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", justifyContent: "center" }}>
            <button className="cta-cyan" onClick={launchDemo} disabled={loading}>
              <Sparkles size={14} /> {loading ? "正在蒸馏声场..." : "启动 Obsidian 演示声场"}
            </button>
            <button className="cta-amber" onClick={launchVoid} disabled={loading}>
              <Wand2 size={14} /> 凭空造声 (Void Sanctuary)
            </button>
            <button onClick={pickSong} disabled={loading}>
              <FolderOpen size={14} /> 导入本地音频
            </button>
            <button
              onClick={() => {
                setStudioTab("hunter");
                setStudioOpen(true);
              }}
            >
              <Layers size={14} /> 三态工作站（破音精修 / 喂料提纯 / AI寻声）
            </button>
          </div>
        </main>
      ) : (
        <>
          <div className="obs-arena">
            <AcousticStageCanvas
              scene={scene}
              meter={meter}
              selectedActorId={activeActor.actor_id}
              onSelectActor={setSelectedActorId}
              onMoveActor={handleMoveActor}
              onCycleChoreography={(id, mode: ChoreographyMode) => {
                invoke<LivingScene>("set_actor_choreography", { actorId: id, mode })
                  .then(syncScene)
                  .catch(() => undefined);
              }}
              onChangeVenue={(venue: AcousticVenueParams) => {
                setScene((prev) => (prev ? { ...prev, venue } : prev));
                invoke("update_scene_venue", { venue }).catch(() => undefined);
              }}
              onSummonActor={(harmony: HarmonyRole, name: string) => {
                invoke<LivingScene>("summon_scene_actor", { name, harmony, position: null })
                  .then((sc) => {
                    syncScene(sc);
                    showToast(`已召唤声部「${name}」进入声场`);
                  })
                  .catch((e) => showToast(`${e}`, true));
              }}
              onRemoveActor={(id) => {
                invoke<LivingScene>("remove_scene_actor", { actorId: id })
                  .then(syncScene)
                  .catch((e) => showToast(`${e}`, true));
              }}
              onToggleMute={(id, muted) => {
                invoke<LivingScene>("toggle_actor_mute_solo", { actorId: id, muted, solo: null })
                  .then(syncScene)
                  .catch(() => undefined);
              }}
            />

            <div className="obs-right-col">
              <VoiceConstellationCanvas
                scene={scene}
                actor={activeActor}
                onMoveTimbre={handleMoveTimbre}
                onForgeVoiceStar={handleForgeVoiceStar}
                onImportVvoiceStar={handleImportVvoiceStar}
                onExportVvoiceStar={handleExportVvoiceStar}
              />

              <GlottalExpressionPad
                actor={activeActor}
                scale={scene.scale}
                onUpdateExpression={handleUpdateExpression}
                onUpdateHarmony={(actorId, harmony, gainDb) => {
                  invoke<LivingScene>("update_actor_harmony", {
                    actorId,
                    harmony,
                    gainDb: gainDb ?? null,
                  })
                    .then(syncScene)
                    .catch(() => undefined);
                }}
                onTriggerNote={(freqHz) => {
                  invoke("trigger_live_note", { freqHz }).catch(() => undefined);
                }}
              />
            </div>
          </div>

          <PhraseRibbonCanvas
            scene={scene}
            actor={activeActor}
            meter={meter}
            onSeek={(sec) => invoke("scene_seek", { seconds: sec }).catch(() => undefined)}
            onPrioritizePhrase={(phraseIdx) => {
              invoke("prioritize_phrase_crystallize", { phraseIdx }).catch(() => undefined);
              showToast(`优先多核并行结晶第 #${phraseIdx + 1} 呼吸乐句`);
            }}
            onSculptRibbon={(layer, points, commit) => {
              invoke<LivingScene>("sculpt_phrase_ribbon", { layer, points, commitCrystallize: commit })
                .then(syncScene)
                .catch(() => undefined);
            }}
          />
        </>
      )}

      <DirectorCommandBar
        isRecording={isRecording}
        hasGestures={(scene?.gestures.length ?? 0) > 0}
        onDirect={handleDirection}
        onToggleRecord={toggleRecord}
        onClearGestures={() => {
          invoke<LivingScene>("clear_gesture_automation")
            .then((sc) => {
              syncScene(sc);
              showToast("已清除录制的手势自动化轨迹");
            })
            .catch(() => undefined);
        }}
      />

      {labOpen && scene && (
        <AcousticsLabDrawer
          scene={scene}
          meter={meter}
          hardware={hardware}
          cacheStats={cacheStats}
          onClose={() => setLabOpen(false)}
          onUpdateMaster={(settings) => {
            invoke<LivingScene>("update_scene_master_settings", settings)
              .then(syncScene)
              .catch(() => undefined);
          }}
          onGcCache={() => {
            invoke<CacheStats>("gc_blob_cache")
              .then((s) => {
                setCacheStats(s);
                showToast("已清理未引用 .vblob 缓存");
              })
              .catch(() => undefined);
          }}
          onExportAudio={async (outputPath, format: ExportBitDepth, targetSampleRate, exportStems) => {
            try {
              const res = await invoke<ExportResult>("export_living_scene_audio", {
                req: { outputPath, format, targetSampleRate, exportStems },
              });
              showToast(
                `母带已导出 (${res.integrated_lufs.toFixed(1)} LUFS · ${res.true_peak_dbtp.toFixed(2)} dBTP · ${res.stem_paths.length} 分轨)`
              );
            } catch (e) {
              showToast(`导出失败: ${e}`, true);
            }
          }}
          onExportCapsuleJson={async (outputPath) => {
            try {
              const bytes = await invoke<number>("export_living_scene_capsule", { outputPath });
              showToast(`场景胶囊已导出 (${(bytes / 1024).toFixed(1)} KB)`);
            } catch (e) {
              showToast(`胶囊导出失败: ${e}`, true);
            }
          }}
          onExportVideo={async (outputMp4Path, aspectRatio) => {
            try {
              const res = await invoke<VideoExportResult>("export_living_scene_video", {
                outputMp4Path,
                aspectRatio,
                coverImagePath: null,
              });
              showToast(`MP4 已渲染 (${res.width}×${res.height}, ${res.duration_seconds.toFixed(1)}s)`);
            } catch (e) {
              showToast(`视频渲染失败: ${e}`, true);
            }
          }}
        />
      )}

      {studioOpen && (
        <ThreeModeStudioDrawer
          initialTab={studioTab}
          hasActiveScene={Boolean(scene)}
          onImportVvoice={(path) => {
            invoke<LivingScene>("import_vvoice_star", { path })
              .then((sc) => {
                syncScene(sc);
                showToast("已点亮提纯生成的 .vvoice 音色胶囊");
              })
              .catch((e) => showToast(`胶囊导入失败: ${e}`, true));
          }}
          onToast={showToast}
          onClose={() => setStudioOpen(false)}
        />
      )}

      {toast && <div className={`obs-toast ${toast.err ? "err" : ""}`}>{toast.msg}</div>}
    </div>
  );
}

export default App;
