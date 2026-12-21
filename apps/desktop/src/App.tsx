import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import {
  FolderOpen,
  Pause,
  Play,
  Sliders,
  Sparkles,
  Square,
  Repeat,
} from "lucide-react";

import type {
  AcousticVenueParams,
  CacheStats,
  DirectionOutcome,
  ExportBitDepth,
  ExportResult,
  ExpressionParams,
  GestureKeyframe,
  HardwareStatus,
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

function fmtTime(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${String(m).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function App() {
  const [scene, setScene] = useState<LivingScene | null>(null);
  const [selectedActorId, setSelectedActorId] = useState<string>("");
  const [hardware, setHardware] = useState<HardwareStatus | null>(null);
  const [cacheStats, setCacheStats] = useState<CacheStats>({ blob_count: 0, total_bytes: 0 });
  const [meter, setMeter] = useState<SceneMeterSnapshot>(IDLE_METER);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [labOpen, setLabOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [toast, setToast] = useState<{ msg: string; err?: boolean } | null>(null);
  const gestureBufRef = useRef<GestureKeyframe[]>([]);
  const sceneRef = useRef<LivingScene | null>(null);
  sceneRef.current = scene;

  const showToast = useCallback((msg: string, err = false) => {
    setToast({ msg, err });
    window.setTimeout(() => setToast(null), 4000);
  }, []);

  const syncScene = useCallback((sc: LivingScene | null) => {
    setScene(sc);
    if (sc && sc.actors.length > 0) {
      setSelectedActorId((prev) =>
        sc.actors.some((a) => a.actor_id === prev) ? prev : sc.actors[0].actor_id
      );
    }
  }, []);

  // Bootstrap Living Scene state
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

  // Listen to 60 Hz scene meters, streaming tile hot-swap events, and file drag-and-drop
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
          if (lower.endsWith(".pth") || lower.endsWith(".onnx") || lower.endsWith(".safetensors")) {
            if (!sceneRef.current) {
              showToast("请先载入歌曲或启动演示声场后再拖入星节点权重", true);
              return;
            }
            const name = path.split(/[\\/]/).pop()?.replace(/\.[^.]+$/, "") ?? "VoiceStar";
            try {
              const sc = await invoke<LivingScene>("import_model_star", {
                name,
                weightPath: path,
                indexPath: null,
              });
              syncScene(sc);
              showToast(`新神经音色星已诞生: ${name}`);
            } catch (err) {
              showToast(`音色星导入失败: ${err}`, true);
            }
            return;
          }
          setLoading(true);
          try {
            const sc = await invoke<LivingScene>("load_song_scene", { path });
            syncScene(sc);
            showToast(`已原子化 ${sc.phrases.length} 个呼吸乐句 · 调性 ${sc.scale.label}`);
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

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.code === "Space") {
        e.preventDefault();
        invoke(meter.is_playing ? "scene_pause" : "scene_play").catch(() => undefined);
      } else if (e.key === "r" || e.key === "R") {
        toggleRecord();
      } else if (e.key === "l" || e.key === "L") {
        setLabOpen((v) => !v);
      } else if (e.key === "1") {
        handleMonitorMode("living_stage");
      } else if (e.key === "2") {
        handleMonitorMode("original");
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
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
            showToast(`已固化 ${pts.length} 帧舞台表情手势轨迹`);
          })
          .catch(() => undefined);
      }
    } else {
      gestureBufRef.current = [];
      setIsRecording(true);
      showToast("正在录制实时手势：拖动舞台声部、星座或声门表情盘");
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
      showToast(`Obsidian 活体声场就绪 · ${sc.phrases.length} 乐句 · 后台流式神经结晶中`);
    } catch (e) {
      showToast(`演示声场启动失败: ${e}`, true);
    } finally {
      setLoading(false);
    }
  };

  const handleMoveActor = (id: string, pos: StagePosition, commit: boolean) => {
    setScene((prev) =>
      prev
        ? { ...prev, actors: prev.actors.map((a) => (a.actor_id === id ? { ...a, position: pos } : a)) }
        : prev
    );
    recordPoint(id, { x: pos.x, y: pos.y, z: pos.z });
    if (commit) {
      invoke<LivingScene>("move_actor_stage", { actorId: id, position: pos }).catch(() => undefined);
    } else {
      invoke("move_actor_stage", { actorId: id, position: pos }).catch(() => undefined);
    }
  };

  const handleMoveTimbre = (actorId: string, x: number, y: number, commit: boolean) => {
    setScene((prev) =>
      prev
        ? {
            ...prev,
            actors: prev.actors.map((a) =>
              a.actor_id === actorId ? { ...a, timbre_x: x, timbre_y: y } : a
            ),
          }
        : prev
    );
    recordPoint(actorId, { timbre_x: x, timbre_y: y });
    invoke<LivingScene>("move_actor_timbre", {
      actorId,
      timbreX: x,
      timbreY: y,
      crystallize: commit,
    })
      .then((sc) => {
        if (commit) syncScene(sc);
      })
      .catch(() => undefined);
  };

  const handleUpdateExpression = (actorId: string, expr: ExpressionParams, commit: boolean) => {
    setScene((prev) =>
      prev
        ? {
            ...prev,
            actors: prev.actors.map((a) =>
              a.actor_id === actorId ? { ...a, expression: expr } : a
            ),
          }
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

  const handleAddReferenceStar = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "Dry Vocal", extensions: ["wav", "flac", "mp3", "ogg", "m4a"] }],
    });
    if (typeof sel !== "string") return;
    try {
      const sc = await invoke<LivingScene>("add_reference_star", { path: sel });
      syncScene(sc);
      showToast("已将参考干声分析并点亮为星座节点");
    } catch (e) {
      showToast(`干声星添加失败: ${e}`, true);
    }
  };

  const handleImportModelStar = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "RVC Model", extensions: ["pth", "onnx", "safetensors"] }],
    });
    if (typeof sel !== "string") return;
    const name = sel.split(/[\\/]/).pop()?.replace(/\.[^.]+$/, "") ?? "VoiceStar";
    try {
      const sc = await invoke<LivingScene>("import_model_star", {
        name,
        weightPath: sel,
        indexPath: null,
      });
      syncScene(sc);
      showToast(`神经音色星已挂载: ${name}`);
    } catch (e) {
      showToast(`模型星导入失败: ${e}`, true);
    }
  };

  const handleResolveCharacterStar = async (query: string) => {
    showToast(`正在跨星域召唤角色「${query}」...`);
    try {
      const sc = await invoke<LivingScene>("resolve_character_star", { query });
      syncScene(sc);
      showToast(`角色星已点亮并开启流式结晶: ${query}`);
    } catch (e) {
      showToast(`角色召唤失败: ${e}`, true);
    }
  };

  const activeActor =
    scene?.actors.find((a) => a.actor_id === selectedActorId) ?? scene?.actors[0] ?? null;

  return (
    <div className="obs-shell">
      {/* Top Living Observatory Bar */}
      <header className="obs-topbar">
        <div className="obs-brand">
          <div className="obs-brand-orb" />
          <span>VEORA</span>
          <span className="obs-tag cyan">v2 Living Engine</span>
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
              <button
                className={scene.monitor_mode === "living_stage" ? "active" : ""}
                onClick={() => handleMonitorMode("living_stage")}
              >
                Living Stage
              </button>
              <button
                className={scene.monitor_mode === "original" ? "active" : ""}
                onClick={() => handleMonitorMode("original")}
              >
                Original
              </button>
              <button
                className={scene.monitor_mode === "actors_only" ? "active" : ""}
                onClick={() => handleMonitorMode("actors_only")}
              >
                Actors
              </button>
              <button
                className={scene.monitor_mode === "world_only" ? "active" : ""}
                onClick={() => handleMonitorMode("world_only")}
              >
                World
              </button>
            </div>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button onClick={pickSong} disabled={loading}>
            <FolderOpen size={12} /> 载入歌曲
          </button>
          <button onClick={() => setLabOpen(true)}>
            <Sliders size={12} /> Acoustics Lab
          </button>
        </div>
      </header>

      {/* Main Content */}
      {!scene || !activeActor ? (
        <main className="obs-empty">
          <div className="obs-brand-orb" style={{ width: 52, height: 52 }} />
          <h1>活体声学表演引擎 · Living Acoustic Observatory</h1>
          <p>
            忘掉音轨、参数墙和进度条。拖入任意歌曲，Veora 将它原子化为呼吸乐句，
            让你在 3D 物理双耳声场中拖动歌者、在引力音色星图间融合多重声线、
            用指尖雕塑声门张力与泪腔气声，并通过自然语言导演指令瞬间重塑整场演出——
            播放永不中断，神经结晶在耳边实时显影。
          </p>
          <div style={{ display: "flex", gap: 10 }}>
            <button className="cta-cyan" onClick={launchDemo} disabled={loading}>
              <Sparkles size={14} /> {loading ? "正在原子化声场..." : "启动 Obsidian 演示声场"}
            </button>
            <button onClick={pickSong} disabled={loading}>
              <FolderOpen size={14} /> 导入本地歌曲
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
                onAddReferenceStar={handleAddReferenceStar}
                onImportModelStar={handleImportModelStar}
                onResolveCharacterStar={handleResolveCharacterStar}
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
              showToast(`优先流式结晶第 #${phraseIdx + 1} 呼吸乐句`);
            }}
            onSculptRibbon={(layer, points, commit) => {
              invoke<LivingScene>("sculpt_phrase_ribbon", {
                layer,
                points,
                commitCrystallize: commit,
              })
                .then(syncScene)
                .catch(() => undefined);
            }}
          />
        </>
      )}

      {/* Semantic Director Command Bar */}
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
          onSetVramBudget={(mb) => {
            invoke<HardwareStatus>("set_vram_budget", { maxVramMb: mb })
              .then(setHardware)
              .catch(() => undefined);
          }}
          onPurgeVram={() => {
            invoke<HardwareStatus>("purge_vram")
              .then((h) => {
                setHardware(h);
                showToast("已释放 Warm GPU 显存缓存");
              })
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

      {toast && <div className={`obs-toast ${toast.err ? "err" : ""}`}>{toast.msg}</div>}
    </div>
  );
}

export default App;
