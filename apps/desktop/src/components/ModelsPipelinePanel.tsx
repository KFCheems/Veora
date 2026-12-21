import { Trash2, Upload, Cpu, Database } from "lucide-react";
import type { CacheStats, HardwareStatus, ModelRecord, ProjectSummary } from "../types";

interface Props {
  project: ProjectSummary | null;
  models: ModelRecord[];
  hardware: HardwareStatus | null;
  cacheStats: CacheStats;
  onImportModel: () => void;
  onSetVramBudget: (mb: number) => void;
  onPurgeVram: () => void;
  onGcCache: () => void;
}

export function ModelsPipelinePanel({
  project,
  models,
  hardware,
  cacheStats,
  onImportModel,
  onSetVramBudget,
  onPurgeVram,
  onGcCache,
}: Props) {
  const usedPct =
    hardware && hardware.vram_total_mb > 0
      ? Math.min(100, (hardware.vram_used_mb / hardware.vram_total_mb) * 100)
      : 0;

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1.1fr 0.9fr 1.1fr", gap: 10, height: "100%", minHeight: 240 }}>
      {/* Models */}
      <div className="strip-box">
        <div className="strip-title">
          <span>本地权重仓库 (.pth / .index / .onnx)</span>
          <button onClick={onImportModel} style={{ padding: "2px 7px", fontSize: 11 }}>
            <Upload size={11} />
            导入
          </button>
        </div>
        {models.length === 0 ? (
          <div style={{ fontSize: 11, color: "var(--text-secondary)", lineHeight: 1.6 }}>
            尚未导入外部权重。当前系统已内置零权重声学管线（Mid-Side Wiener 分离、频谱去混响、
            YIN-FFT 100 Hz、倒谱共振峰声学迁移），导入 RVC v2 / ONNX 权重后将自动挂载 GPU 推理。
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {models.map((m) => (
              <div key={m.model_id} className="well" style={{ padding: "6px 8px", fontSize: 11 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                  <span>{m.name}</span>
                  <span className={`badge ${m.valid ? "ok" : "warn"}`}>{m.kind}</span>
                </div>
                <div style={{ color: "var(--text-muted)", marginTop: 2 }}>{m.note}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* VRAM Governor */}
      <div className="strip-box">
        <div className="strip-title">
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <Cpu size={12} color="#3ba99c" />
            显存治理器 (VRAM Governor)
          </span>
        </div>
        {hardware && (
          <>
            <div style={{ fontSize: 11, color: "var(--text-primary)", fontWeight: 600 }}>
              {hardware.device_name}
            </div>
            <div className="well" style={{ height: 10, overflow: "hidden", padding: 0 }}>
              <div
                style={{
                  height: "100%",
                  width: `${usedPct}%`,
                  background: usedPct > 85 ? "var(--meter-clip)" : "var(--accent-teal)",
                }}
              />
            </div>
            <div className="tabular" style={{ fontSize: 11, color: "var(--text-secondary)", display: "flex", justifyContent: "space-between" }}>
              <span>已用 {hardware.vram_used_mb} MB</span>
              <span>总量 {hardware.vram_total_mb} MB</span>
            </div>
            <div className="ctrl-row" style={{ marginTop: 4 }}>
              <div className="ctrl-label">
                <span>安全预算上限</span>
                <span className="tabular">{hardware.vram_budget_mb} MB</span>
              </div>
              <input
                type="range"
                min={2048}
                max={Math.max(4096, hardware.vram_total_mb)}
                step={512}
                value={hardware.vram_budget_mb || 4096}
                onChange={(e) => onSetVramBudget(Number(e.target.value))}
              />
            </div>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
              运行时: PyTorch={hardware.has_torch ? "Yes" : "No"} · ONNX={hardware.has_onnxruntime ? "Yes" : "No"} · FAISS={hardware.has_faiss ? "Yes" : "No"}
            </div>
            <button onClick={onPurgeVram} style={{ marginTop: "auto", justifyContent: "center" }}>
              主动释放显存与模型缓存
            </button>
          </>
        )}
      </div>

      {/* SQLite WAL Checkpoints & .vblob Store */}
      <div className="strip-box">
        <div className="strip-title">
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <Database size={12} color="#e89b3c" />
            WAL 检查点 & .vblob 仓库
          </span>
          <button onClick={onGcCache} style={{ padding: "2px 7px", fontSize: 11 }}>
            <Trash2 size={11} />
            清理孤儿块
          </button>
        </div>
        <div className="well tabular" style={{ padding: "6px 8px", fontSize: 11, display: "flex", justifyContent: "space-between" }}>
          <span>内容寻址块数: {cacheStats.blob_count}</span>
          <span>占用 {(cacheStats.total_bytes / (1024 * 1024)).toFixed(2)} MB</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 11 }}>
          {(project?.checkpoints ?? []).map((cp) => (
            <div
              key={cp.stage_id}
              className="well"
              style={{ padding: "4px 7px", display: "flex", justifyContent: "space-between", gap: 6 }}
            >
              <span style={{ fontWeight: 600 }}>{cp.stage_id}</span>
              <span className="tabular" style={{ color: "var(--text-muted)" }}>
                {cp.backend_used} · {cp.elapsed_ms} ms · {cp.input_fingerprint.slice(0, 8)}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
