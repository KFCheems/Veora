import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { Sliders, AudioLines, Cpu, RotateCcw } from "lucide-react";

import type {
  BootstrapState,
  CacheStats,
  CrashRecoveryInfo,
  ExportBitDepth,
  ExportResult,
  HardwareStatus,
  MeterSnapshot,
  MixRackParams,
  ModelRecord,
  MonitorMode,
  PipelineConfig,
  ProjectSummary,
  StageId,
  StageProgressEvent,
} from "./types";
import { TransportBar } from "./components/TransportBar";
import { WaveformStage } from "./components/WaveformStage";
import { VoiceTargetDock } from "./components/VoiceTargetDock";
import { PitchEditorCanvas } from "./components/PitchEditorCanvas";
import { MixMasterConsole } from "./components/MixMasterConsole";
import { ModelsPipelinePanel } from "./components/ModelsPipelinePanel";
import { ExportModal } from "./components/ExportModal";

const DEFAULT_MIX: MixRackParams = {
  monitor_mode: "cover",
  vocal_gain_db: 0,
  backing_gain_db: 0,
  harmony_gain_db: -3,
  dry_wet: 1,
  auto_lufs_match: true,
  auto_vocal_match_gain_db: 0,
  master_target_lufs: -14,
  master_trim_db: 0,
  true_peak_ceiling_dbtp: -1.0,
  eq_bands: [
    { enabled: true, band_type: "high_pass24", freq_hz: 85, gain_db: 0, q: 0.707 },
    { enabled: true, band_type: "peak", freq_hz: 260, gain_db: -1.5, q: 1.4 },
    { enabled: true, band_type: "peak", freq_hz: 3200, gain_db: 1.8, q: 1.1 },
    { enabled: true, band_type: "high_shelf", freq_hz: 11000, gain_db: 1.5, q: 0.707 },
  ],
  deesser: { enabled: true, freq_hz: 6400, threshold_db: -24, max_reduction_db: 7.5 },
  compressor: {
    enabled: true,
    threshold_db: -18,
    ratio: 3.2,
    knee_db: 6,
    attack_ms: 8,
    release_ms: 110,
    makeup_db: 2.5,
  },
  reverb: { enabled: true, pre_delay_ms: 24, decay_seconds: 1.45, damping: 0.42, mix: 0.14, size: 1.0 },
  pocket_ducker: { enabled: true, freq_hz: 2800, depth_db: 2.4, threshold_db: -28 },
};

const DEFAULT_CONFIG: PipelineConfig = {
  dereverb_strength: 0.55,
  gate_enabled: true,
  pitch_method: "yin_fft",
  semitones: 0,
  index_rate: 0.5,
  protect: 0.33,
  formant_shift: 1.0,
  voice_target: { kind: "acoustic_morph", reference_blob: null, formant_shift: 1.0 },
  mix_params: DEFAULT_MIX,
};

const IDLE_METER: MeterSnapshot = {
  playhead_frame: 0,
  playhead_seconds: 0,
  duration_seconds: 0,
  is_playing: false,
  backend_name: "initializing",
  peak_l_db: -120,
  peak_r_db: -120,
  rms_l_db: -120,
  rms_r_db: -120,
  true_peak_dbtp: -120,
  momentary_lufs: -120,
  short_term_lufs: -120,
  integrated_lufs: -120,
  compressor_gr_db: 0,
  deesser_gr_db: 0,
  ducker_gr_db: 0,
  limiter_gr_db: 0,
  stereo_correlation: 1,
  spectrum_db: new Array(64).fill(-90),
};

export function App() {
  const [project, setProject] = useState<ProjectSummary | null>(null);
  const [config, setConfig] = useState<PipelineConfig>(DEFAULT_CONFIG);
  const [models, setModels] = useState<ModelRecord[]>([]);
  const [recoveries, setRecoveries] = useState<CrashRecoveryInfo[]>([]);
  const [hardware, setHardware] = useState<HardwareStatus | null>(null);
  const [cacheStats, setCacheStats] = useState<CacheStats>({ blob_count: 0, total_bytes: 0 });
  const [meter, setMeter] = useState<MeterSnapshot>(IDLE_METER);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [proTab, setProTab] = useState<"pitch" | "mix" | "models">("pitch");
  const [exportOpen, setExportOpen] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [stageStates, setStageStates] = useState<Record<StageId, StageProgressEvent | undefined>>({
    ingest: undefined,
    separate: undefined,
    de_reverb: undefined,
    pitch_extract: undefined,
    voice_convert: undefined,
    mix_master: undefined,
  });
  const [toast, setToast] = useState<{ msg: string; err?: boolean } | null>(null);

  const showToast = useCallback((msg: string, err = false) => {
    setToast({ msg, err });
    window.setTimeout(() => setToast(null), 3800);
  }, []);

  const syncProject = useCallback((p: ProjectSummary | null) => {
    setProject(p);
    if (p) setConfig(p.config);
  }, []);

  useEffect(() => {
    invoke<BootstrapState>("get_bootstrap_state")
      .then((b) => {
        syncProject(b.project);
        setModels(b.models);
        setRecoveries(b.recoveries);
        setHardware(b.hardware);
        setCacheStats(b.cache_stats);
        setMeter(b.meter);
      })
      .catch((e) => showToast(`初始化失败: ${e}`, true));
  }, [showToast, syncProject]);

  // Listen to 60 Hz real-time meters & pipeline progress events
  useEffect(() => {
    let unlistenMeter: (() => void) | undefined;
    let unlistenProg: (() => void) | undefined;
    let unlistenDrop: (() => void) | undefined;

    listen<MeterSnapshot>("veora://meters", (e) => setMeter(e.payload)).then((u) => (unlistenMeter = u));
    listen<StageProgressEvent>("veora://pipeline-progress", (e) => {
      const evt = e.payload;
      setStageStates((prev) => ({ ...prev, [evt.stage]: evt }));
    }).then((u) => (unlistenProg = u));

    getCurrentWebview()
      .onDragDropEvent(async (event) => {
        if (event.payload.type === "drop" && event.payload.paths.length > 0) {
          const path = event.payload.paths[0];
          const lower = path.toLowerCase();
          if (lower.endsWith(".pth") || lower.endsWith(".onnx")) {
            showToast("检测到权重文件，请在目标音色或模型仓库中导入。");
            return;
          }
          try {
            const p = await invoke<ProjectSummary>("load_source_song", { path });
            syncProject(p);
            showToast(`已载入并完成前级体检: ${p.source_name}`);
          } catch (err) {
            showToast(`导入失败: ${err}`, true);
          }
        }
      })
      .then((u) => (unlistenDrop = u))
      .catch(() => undefined);

    return () => {
      unlistenMeter?.();
      unlistenProg?.();
      unlistenDrop?.();
    };
  }, [showToast, syncProject]);

  // DAW keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.code === "Space") {
        e.preventDefault();
        invoke(meter.is_playing ? "transport_pause" : "transport_play").catch(() => undefined);
      } else if (e.key === "1") {
        handleMonitorChange("original");
      } else if (e.key === "2") {
        handleMonitorChange("cover");
      } else if (e.key === "3") {
        handleMonitorChange("vocal_only");
      } else if (e.key === "4") {
        handleMonitorChange("backing_only");
      } else if (e.key === "p" || e.key === "P") {
        setDrawerOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const handleMonitorChange = (mode: MonitorMode) => {
    setConfig((prev) => ({
      ...prev,
      mix_params: { ...prev.mix_params, monitor_mode: mode },
    }));
    invoke("set_monitor_mode", { mode }).catch(() => undefined);
  };

  const handleMixChange = (mix_params: MixRackParams) => {
    setConfig((prev) => ({ ...prev, mix_params }));
    invoke("update_mix_params", { params: mix_params }).catch(() => undefined);
  };

  const pickSong = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "Audio", extensions: ["wav", "flac", "mp3", "ogg", "m4a", "aac"] }],
    });
    if (typeof sel !== "string") return;
    try {
      const p = await invoke<ProjectSummary>("load_source_song", { path: sel });
      syncProject(p);
      setStageStates({
        ingest: undefined,
        separate: undefined,
        de_reverb: undefined,
        pitch_extract: undefined,
        voice_convert: undefined,
        mix_master: undefined,
      });
      showToast(`已导入并完成 48 kHz Sinc 前级体检`);
    } catch (e) {
      showToast(`导入失败: ${e}`, true);
    }
  };

  const loadDemo = async () => {
    try {
      const p = await invoke<ProjectSummary>("load_demo_studio_song");
      syncProject(p);
      showToast("已载入内置声学测试工程（含歌曲 + 参考干声）");
    } catch (e) {
      showToast(`载入测试工程失败: ${e}`, true);
    }
  };

  const pickReference = async () => {
    const sel = await open({
      multiple: false,
      filters: [{ name: "Dry Vocal", extensions: ["wav", "flac", "mp3", "ogg", "m4a"] }],
    });
    if (typeof sel !== "string") return;
    try {
      const p = await invoke<ProjectSummary>("load_reference_vocal", { path: sel });
      syncProject(p);
      showToast("参考干声已分析并锁定最佳 10 秒音色窗");
    } catch (e) {
      showToast(`参考干声加载失败: ${e}`, true);
    }
  };

  const importModel = async () => {
    const weight = await open({
      multiple: false,
      filters: [{ name: "Model Weight", extensions: ["pth", "onnx", "safetensors"] }],
    });
    if (typeof weight !== "string") return;
    const baseName = weight.split(/[\\/]/).pop() ?? "Model";
    const kind = baseName.toLowerCase().includes("roformer") || baseName.toLowerCase().includes("mdx")
      ? "separator"
      : baseName.toLowerCase().includes("rmvpe")
        ? "f0"
        : "rvc_v2";
    try {
      const rec = await invoke<ModelRecord>("import_voice_model", {
        name: baseName.replace(/\.[^.]+$/, ""),
        kind,
        weightPath: weight,
        indexPath: null,
      });
      setModels((prev) => [rec, ...prev]);
      showToast(`已导入模型: ${rec.name}`);
    } catch (e) {
      showToast(`导入模型失败: ${e}`, true);
    }
  };

  const handleResolveCharacter = async (query: string) => {
    showToast(`正在检索并下载角色模型「${query}」...`);
    try {
      const rec = await invoke<ModelRecord>("resolve_character_model", { query });
      setModels((prev) => [rec, ...prev.filter((m) => m.model_id !== rec.model_id)]);
      setConfig((prev) => ({
        ...prev,
        pitch_method: "rmvpe",
        voice_target: {
          kind: "rvc_model",
          model_id: rec.model_id,
          index_rate: prev.index_rate,
          protect: prev.protect,
        },
      }));
      showToast(`已挂载 48 kHz 角色模型: ${rec.name}`);
    } catch (e) {
      showToast(`角色模型获取失败: ${e}`, true);
    }
  };

  const runPipeline = async () => {
    if (!project) return;
    setIsRunning(true);
    try {
      const updated = await invoke<ProjectSummary>("run_cover_pipeline", { config });
      syncProject(updated);
      const b = await invoke<BootstrapState>("get_bootstrap_state");
      setHardware(b.hardware);
      setCacheStats(b.cache_stats);
      showToast(
        `母带生成完成 · ${updated.artifacts.master_loudness?.integrated_lufs.toFixed(1) ?? "--"} LUFS · ${updated.artifacts.master_true_peak_dbtp?.toFixed(2) ?? "--"} dBTP`
      );
    } catch (e) {
      showToast(`管线执行中断: ${e}`, true);
    } finally {
      setIsRunning(false);
    }
  };

  const handleExport = async (
    outputPath: string,
    format: ExportBitDepth,
    targetSampleRate: number,
    exportStems: boolean
  ): Promise<ExportResult> => {
    return invoke<ExportResult>("export_master_audio", {
      req: { outputPath, format, targetSampleRate, exportStems },
    });
  };

  return (
    <div className="veora-shell">
      <TransportBar
        title={project?.title ?? ""}
        meter={meter}
        monitorMode={config.mix_params.monitor_mode}
        loopEnabled={loopEnabled}
        hardware={hardware}
        drawerOpen={drawerOpen}
        canExport={Boolean(project?.artifacts.master_blob)}
        onPlayToggle={() =>
          invoke(meter.is_playing ? "transport_pause" : "transport_play").catch(() => undefined)
        }
        onStop={() => invoke("transport_stop").catch(() => undefined)}
        onLoopToggle={() => {
          const next = !loopEnabled;
          setLoopEnabled(next);
          invoke("transport_set_loop", {
            enabled: next,
            startSec: 0,
            endSec: meter.duration_seconds,
          }).catch(() => undefined);
        }}
        onMonitorChange={handleMonitorChange}
        onToggleDrawer={() => setDrawerOpen((o) => !o)}
        onOpenExport={() => setExportOpen(true)}
      />

      {recoveries.map((rec) => (
        <div key={rec.job_id} className="recovery-banner">
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <RotateCcw size={14} color="#e89b3c" />
            <span>
              检测到上次异常中断任务 <strong>{rec.project_title}</strong>（已提交检查点:{" "}
              {rec.completed_stages.join(", ") || "无"}）
            </span>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button
              className="primary"
              onClick={async () => {
                setIsRunning(true);
                try {
                  const p = await invoke<ProjectSummary>("resume_interrupted_job", {
                    jobId: rec.job_id,
                    projectId: rec.project_id,
                  });
                  syncProject(p);
                  setRecoveries((prev) => prev.filter((r) => r.job_id !== rec.job_id));
                  showToast("已从 SQLite WAL 检查点无损续算完成");
                } catch (e) {
                  showToast(`恢复失败: ${e}`, true);
                } finally {
                  setIsRunning(false);
                }
              }}
            >
              一键断点续算
            </button>
            <button
              className="ghost"
              onClick={() => {
                invoke("dismiss_recovery", { jobId: rec.job_id }).catch(() => undefined);
                setRecoveries((prev) => prev.filter((r) => r.job_id !== rec.job_id));
              }}
            >
              忽略
            </button>
          </div>
        </div>
      ))}

      <main className="workspace-body">
        <div className="main-stage">
          <WaveformStage
            project={project}
            playheadSeconds={meter.playhead_seconds}
            monitorMode={config.mix_params.monitor_mode}
            onSeek={(sec) => invoke("transport_seek", { seconds: sec }).catch(() => undefined)}
            onPickSong={pickSong}
            onLoadDemo={loadDemo}
          />
          <VoiceTargetDock
            project={project}
            models={models}
            config={config}
            isRunning={isRunning}
            stageStates={stageStates}
            onConfigChange={setConfig}
            onPickReference={pickReference}
            onImportModel={importModel}
            onResolveCharacter={handleResolveCharacter}
            onRunPipeline={runPipeline}
            onCancelPipeline={() => invoke("cancel_pipeline").catch(() => undefined)}
          />
        </div>
      </main>

      {drawerOpen && (
        <section className="pro-drawer">
          <div className="pro-tabs">
            <div className="segmented">
              <button className={proTab === "pitch" ? "active" : ""} onClick={() => setProTab("pitch")}>
                <AudioLines size={12} />
                音高精修台 (F0)
              </button>
              <button className={proTab === "mix" ? "active" : ""} onClick={() => setProTab("mix")}>
                <Sliders size={12} />
                混音母带台 (R128)
              </button>
              <button className={proTab === "models" ? "active" : ""} onClick={() => setProTab("models")}>
                <Cpu size={12} />
                模型 / 显存 / 缓存
              </button>
            </div>
            <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
              按 P 折叠 · Space 播放/暂停 · 1-4 瞬切原唱/翻唱/干声/伴奏
            </span>
          </div>
          <div className="pro-content">
            {proTab === "pitch" && (
              <PitchEditorCanvas
                project={project}
                config={config}
                isRunning={isRunning}
                onConfigChange={setConfig}
                onCommitPitchEdits={(edits) => {
                  invoke<ProjectSummary>("update_pitch_edits", { edits })
                    .then(syncProject)
                    .catch((e) => showToast(`音高保存失败: ${e}`, true));
                }}
                onResetPitch={(semitones) => {
                  invoke<ProjectSummary>("reset_pitch_edits", { semitones })
                    .then(syncProject)
                    .catch((e) => showToast(`音高重置失败: ${e}`, true));
                }}
                onRerenderVc={runPipeline}
              />
            )}
            {proTab === "mix" && (
              <MixMasterConsole
                params={config.mix_params}
                meter={meter}
                onChange={handleMixChange}
              />
            )}
            {proTab === "models" && (
              <ModelsPipelinePanel
                project={project}
                models={models}
                hardware={hardware}
                cacheStats={cacheStats}
                onImportModel={importModel}
                onSetVramBudget={(mb) => {
                  invoke<HardwareStatus>("set_vram_budget", { maxVramMb: mb })
                    .then(setHardware)
                    .catch(() => undefined);
                }}
                onPurgeVram={() => {
                  invoke<HardwareStatus>("purge_vram")
                    .then((h) => {
                      setHardware(h);
                      showToast("已释放推理显存缓存");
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
              />
            )}
          </div>
        </section>
      )}

      {exportOpen && project && (
        <ExportModal
          project={project}
          onClose={() => setExportOpen(false)}
          onExport={handleExport}
        />
      )}

      {toast && <div className={`toast ${toast.err ? "err" : ""}`}>{toast.msg}</div>}
    </div>
  );
}
export default App;
