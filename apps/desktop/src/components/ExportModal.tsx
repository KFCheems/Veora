import { useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";
import { Download, Film, X, CheckCircle2 } from "lucide-react";
import type { ExportBitDepth, ExportResult, ProjectSummary } from "../types";

interface VideoExportResult {
  mp4_path: string;
  duration_seconds: number;
  width: number;
  height: number;
  file_size_bytes: number;
}

interface Props {
  project: ProjectSummary;
  onClose: () => void;
  onExport: (outputPath: string, format: ExportBitDepth, sr: number, exportStems: boolean) => Promise<ExportResult>;
}

export function ExportModal({ project, onClose, onExport }: Props) {
  const [format, setFormat] = useState<ExportBitDepth>("flac24");
  const [sr, setSr] = useState<number>(48000);
  const [exportStems, setExportStems] = useState(false);
  const [aspect, setAspect] = useState<"9:16" | "16:9">("9:16");
  const [characterName, setCharacterName] = useState("弦卷心 (KKR)");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ExportResult | null>(null);
  const [videoResult, setVideoResult] = useState<VideoExportResult | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const runVideoExport = async () => {
    setErr(null);
    setVideoResult(null);
    const outPath = await save({
      defaultPath: `${project.title}_${characterName.replace(/\s+/g, "_")}.mp4`,
      filters: [{ name: "MP4 Video", extensions: ["mp4"] }],
    });
    if (!outPath) return;
    const coverSel = await open({
      multiple: false,
      filters: [{ name: "Cover Image (Optional)", extensions: ["png", "jpg", "jpeg", "webp"] }],
    });
    setBusy(true);
    try {
      const res = await invoke<VideoExportResult>("export_music_video", {
        outputMp4Path: outPath,
        aspectRatio: aspect,
        coverImagePath: typeof coverSel === "string" ? coverSel : null,
        characterName,
      });
      setVideoResult(res);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  const run = async () => {
    setErr(null);
    const ext = format === "flac24" ? "flac" : "wav";
    const outPath = await save({
      defaultPath: `${project.title}_VeoraMaster.${ext}`,
      filters: [{ name: ext.toUpperCase(), extensions: [ext] }],
    });
    if (!outPath) return;
    setBusy(true);
    try {
      const res = await onExport(outPath, format, sr, exportStems);
      setResult(res);
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontWeight: 600, fontSize: 14 }}>无损母带导出</span>
          <button className="ghost" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="well" style={{ padding: 10, display: "flex", justifyContent: "space-between", fontSize: 12 }}>
          <span>预检响度与真峰值</span>
          <span className="tabular" style={{ color: "var(--meter-ok)" }}>
            {project.artifacts.master_loudness?.integrated_lufs.toFixed(1) ?? "--"} LUFS ·{" "}
            {project.artifacts.master_true_peak_dbtp?.toFixed(2) ?? "--"} dBTP
          </span>
        </div>

        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>导出编码格式</span>
          </div>
          <div className="segmented" style={{ width: "100%" }}>
            {(
              [
                ["flac24", "FLAC 24-bit 无损"],
                ["wav24", "WAV 24-bit (TPDF)"],
                ["wav32f", "WAV 32-bit 浮点"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                style={{ flex: 1, justifyContent: "center" }}
                className={format === k ? "active" : ""}
                onClick={() => setFormat(k)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>目标采样率</span>
          </div>
          <div className="segmented">
            <button className={sr === 48000 ? "active" : ""} onClick={() => setSr(48000)}>
              48 kHz 原生
            </button>
            <button className={sr === 44100 ? "active" : ""} onClick={() => setSr(44100)}>
              44.1 kHz (Sinc 128-tap)
            </button>
          </div>
        </div>

        <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={exportStems}
            onChange={(e) => setExportStems(e.target.checked)}
          />
          <span>同时导出分轨包（转换干声 / 伴奏 / 和声床）</span>
        </label>

        {err && (
          <div style={{ color: "var(--meter-clip)", fontSize: 12 }}>{err}</div>
        )}

        {result && (
          <div className="well" style={{ padding: 10, fontSize: 11, color: "var(--meter-ok)", display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
              <CheckCircle2 size={14} />
              导出成功 ({(result.file_size_bytes / (1024 * 1024)).toFixed(2)} MB)
            </div>
            <div className="tabular" style={{ color: "var(--text-secondary)", wordBreak: "break-all" }}>
              {result.master_path}
            </div>
            <div className="tabular">
              终检: {result.integrated_lufs.toFixed(1)} LUFS · {result.true_peak_dbtp.toFixed(2)} dBTP
              {result.stem_paths.length > 0 ? ` · 含 ${result.stem_paths.length} 条分轨` : ""}
            </div>
          </div>
        )}

        <div style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: 8, alignItems: "center", borderTop: "1px solid var(--border-hairline)", paddingTop: 10 }}>
          <input
            type="text"
            value={characterName}
            onChange={(e) => setCharacterName(e.target.value)}
            placeholder="视频署名角色名"
          />
          <div className="segmented">
            <button className={aspect === "9:16" ? "active" : ""} onClick={() => setAspect("9:16")}>
              9:16 竖屏
            </button>
            <button className={aspect === "16:9" ? "active" : ""} onClick={() => setAspect("16:9")}>
              16:9 横屏
            </button>
          </div>
        </div>

        {videoResult && (
          <div className="well" style={{ padding: 10, fontSize: 11, color: "var(--accent-teal)", display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
              <Film size={14} />
              MP4 音乐视频导出成功 ({videoResult.width}×{videoResult.height}, {(videoResult.file_size_bytes / (1024 * 1024)).toFixed(2)} MB)
            </div>
            <div className="tabular" style={{ color: "var(--text-secondary)", wordBreak: "break-all" }}>
              {videoResult.mp4_path}
            </div>
          </div>
        )}

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <button onClick={onClose}>关闭</button>
          <button disabled={busy} onClick={runVideoExport}>
            <Film size={13} />
            {busy ? "渲染中..." : "导出 MP4 视频"}
          </button>
          <button className="primary" disabled={busy} onClick={run}>
            <Download size={13} />
            {busy ? "正在母带渲染..." : "导出无损音频"}
          </button>
        </div>
      </div>
    </div>
  );
}
