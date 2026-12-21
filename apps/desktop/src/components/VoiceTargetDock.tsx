import { useEffect, useRef } from "react";
import {
  CheckCircle2,
  DatabaseZap,
  Mic2,
  Play,
  Square,
  Upload,
  Wand2,
} from "lucide-react";
import type {
  ModelRecord,
  PipelineConfig,
  ProjectSummary,
  StageId,
  StageProgressEvent,
} from "../types";

const STAGE_ORDER: Array<{ id: StageId; label: string }> = [
  { id: "ingest", label: "前级洁癖" },
  { id: "separate", label: "人声分离" },
  { id: "de_reverb", label: "去混响/门" },
  { id: "pitch_extract", label: "音高提取" },
  { id: "voice_convert", label: "歌声转换" },
  { id: "mix_master", label: "母带限幅" },
];

interface Props {
  project: ProjectSummary | null;
  models: ModelRecord[];
  config: PipelineConfig;
  isRunning: boolean;
  stageStates: Record<StageId, StageProgressEvent | undefined>;
  onConfigChange: (next: PipelineConfig) => void;
  onPickReference: () => void;
  onImportModel: () => void;
  onResolveCharacter: (query: string) => void;
  onRunPipeline: () => void;
  onCancelPipeline: () => void;
}

export function VoiceTargetDock({
  project,
  models,
  config,
  isRunning,
  stageStates,
  onConfigChange,
  onPickReference,
  onImportModel,
  onResolveCharacter,
  onRunPipeline,
  onCancelPipeline,
}: Props) {
  const refCanvas = useRef<HTMLCanvasElement | null>(null);
  const charInputRef = useRef<HTMLInputElement | null>(null);
  const mode = config.voice_target.kind;
  const rvcModels = models.filter((m) => m.kind === "rvc_v2");
  const refInfo = project?.reference_vocal ?? null;

  useEffect(() => {
    const c = refCanvas.current;
    if (!c || !refInfo) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const w = c.width;
    const h = c.height;
    ctx.fillStyle = "#0e0f11";
    ctx.fillRect(0, 0, w, h);

    // Highlight optimal 10-second reference window
    const dur = Math.max(0.1, refInfo.duration_seconds);
    const sx = (refInfo.best_start_sec / dur) * w;
    const ex = (refInfo.best_end_sec / dur) * w;
    ctx.fillStyle = "rgba(59, 169, 156, 0.16)";
    ctx.fillRect(sx, 0, Math.max(4, ex - sx), h);

    ctx.fillStyle = "#3ba99c";
    const bins = refInfo.peaks.num_bins;
    const mid = h * 0.5;
    for (let i = 0; i < bins; i++) {
      const mn = refInfo.peaks.min_max[i * 2] ?? 0;
      const mx = refInfo.peaks.min_max[i * 2 + 1] ?? 0;
      const x = (i / bins) * w;
      const top = mid - mx * (h * 0.44);
      const bot = mid - mn * (h * 0.44);
      ctx.fillRect(x, top, Math.max(1, w / bins), Math.max(1, bot - top));
    }
  }, [refInfo]);

  const setTargetKind = (kind: "seed_vc_reference" | "rvc_model" | "acoustic_morph") => {
    if (kind === "seed_vc_reference") {
      onConfigChange({
        ...config,
        voice_target: {
          kind: "seed_vc_reference",
          reference_blob: refInfo?.blob_hash ?? "",
          diffusion_steps: 24,
          cfg_rate: 0.7,
        },
      });
    } else if (kind === "rvc_model") {
      onConfigChange({
        ...config,
        voice_target: {
          kind: "rvc_model",
          model_id: rvcModels[0]?.model_id ?? "",
          index_rate: config.index_rate,
          protect: config.protect,
        },
      });
    } else {
      onConfigChange({
        ...config,
        voice_target: {
          kind: "acoustic_morph",
          reference_blob: refInfo?.blob_hash ?? null,
          formant_shift: config.formant_shift,
        },
      });
    }
  };

  return (
    <div className="dock-row">
      {/* Left: Voice Target Dual-Mode Dock */}
      <div className="panel dock-card">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, fontSize: 12 }}>
            <Mic2 size={14} color="#3ba99c" />
            <span>目标音色</span>
          </div>
          <div className="segmented">
            <button
              className={mode === "seed_vc_reference" ? "active" : ""}
              onClick={() => setTargetKind("seed_vc_reference")}
            >
              10秒参考干声
            </button>
            <button
              className={mode === "rvc_model" ? "active" : ""}
              onClick={() => setTargetKind("rvc_model")}
            >
              RVC v2 模型
            </button>
            <button
              className={mode === "acoustic_morph" ? "active" : ""}
              onClick={() => setTargetKind("acoustic_morph")}
            >
              声学迁移
            </button>
          </div>
        </div>

        {mode === "rvc_model" ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input
                ref={charInputRef}
                type="text"
                placeholder="输入角色名自动拉取 48k 模型（如：弦卷心 / KKR / kasumi / hf://...）"
                defaultValue="弦卷心"
                style={{ flex: 1 }}
              />
              <button
                className="teal-active"
                disabled={isRunning}
                onClick={() => {
                  const q = charInputRef.current?.value.trim();
                  if (q) onResolveCharacter(q);
                }}
              >
                拉取角色
              </button>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <select
                style={{ flex: 1 }}
                value={config.voice_target.kind === "rvc_model" ? config.voice_target.model_id : ""}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    voice_target: {
                      kind: "rvc_model",
                      model_id: e.target.value,
                      index_rate: config.index_rate,
                      protect: config.protect,
                    },
                  })
                }
              >
                {rvcModels.length === 0 ? (
                  <option value="">点击「拉取角色」或导入本地 .pth/.index</option>
                ) : (
                  rvcModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>
                      {m.name} ({m.version ?? "v2"})
                    </option>
                  ))
                )}
              </select>
              <button onClick={onImportModel}>
                <Upload size={13} />
                导入本地
              </button>
            </div>
          </div>
        ) : (
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ flex: 1, minWidth: 0 }}>
              {refInfo ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11 }}>
                    <span style={{ color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {refInfo.source_name}
                    </span>
                    <span className="tabular" style={{ color: "var(--accent-teal)" }}>
                      {refInfo.duration_seconds.toFixed(1)}s · SNR {refInfo.snr_db.toFixed(0)} dB
                    </span>
                  </div>
                  <canvas
                    ref={refCanvas}
                    width={360}
                    height={36}
                    className="well"
                    style={{ width: "100%", height: 36, display: "block" }}
                  />
                </div>
              ) : (
                <div className="well" style={{ padding: "10px 12px", fontSize: 11, color: "var(--text-secondary)" }}>
                  导入 5–15 秒无伴奏参考干声，系统将自动 VAD 裁剪最佳音色窗口。
                </div>
              )}
            </div>
            <button disabled={!project} onClick={onPickReference}>
              <Upload size={13} />
              {refInfo ? "更换干声" : "载入干声"}
            </button>
          </div>
        )}
      </div>

      {/* Right: One-Click Master Action & 6-Stage Pipeline Rail */}
      <div className="panel dock-card">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 1 }}>
            <div style={{ fontWeight: 600, fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
              <Wand2 size={14} color="#e89b3c" />
              <span>端到端母带渲染管线</span>
            </div>
            <span style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              SHA-256 阶段增量缓存 · 改参数仅局部重算
            </span>
          </div>

          {isRunning ? (
            <button className="danger" onClick={onCancelPipeline}>
              <Square size={12} />
              取消任务
            </button>
          ) : (
            <button className="primary" disabled={!project} onClick={onRunPipeline}>
              <Play size={13} />
              一键生成母带成品
            </button>
          )}
        </div>

        <div className="pipeline-rail">
          {STAGE_ORDER.map(({ id, label }) => {
            const st = stageStates[id];
            const cp = project?.checkpoints.find((c) => c.stage_id === id);
            const status = st?.status ?? (cp ? "completed" : "pending");
            const pct = st ? Math.round(st.fraction * 100) : cp ? 100 : 0;
            const cacheHit = st?.cache_hit ?? false;
            const elapsed = st?.elapsed_ms ?? cp?.elapsed_ms;

            return (
              <div key={id} className={`stage-cell ${status}`}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 2 }}>
                  <span style={{ fontSize: 10, fontWeight: 600, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                    {label}
                  </span>
                  {cacheHit ? (
                    <DatabaseZap size={10} color="#3ba99c" />
                  ) : status === "completed" ? (
                    <CheckCircle2 size={10} color="#4caf7a" />
                  ) : null}
                </div>
                <div className="stage-bar">
                  <div style={{ width: `${pct}%` }} />
                </div>
                <span className="tabular" style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  {cacheHit
                    ? "缓存命中"
                    : status === "running"
                      ? `${pct}%`
                      : elapsed !== undefined
                        ? `${elapsed} ms`
                        : "待执行"}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
