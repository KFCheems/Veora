import { useEffect, useRef, useState } from "react";
import { save } from "@tauri-apps/plugin-dialog";
import { Cpu, Download, FileJson, Film, X } from "lucide-react";
import type {
  CacheStats,
  ExportBitDepth,
  HardwareStatus,
  LivingScene,
  SceneMeterSnapshot,
} from "../types";

interface Props {
  scene: LivingScene;
  meter: SceneMeterSnapshot;
  hardware: HardwareStatus | null;
  cacheStats: CacheStats;
  onClose: () => void;
  onUpdateMaster: (settings: {
    backing_gain_db?: number;
    harmony_bed_gain_db?: number;
    master_target_lufs?: number;
    true_peak_ceiling_dbtp?: number;
  }) => void;
  onGcCache: () => void;
  onExportAudio: (path: string, format: ExportBitDepth, sampleRate: number, stems: boolean) => Promise<void>;
  onExportCapsuleJson: (path: string) => Promise<void>;
  onExportVideo: (path: string, aspect: "9:16" | "16:9") => Promise<void>;
}

export function AcousticsLabDrawer({
  scene,
  meter,
  hardware,
  cacheStats,
  onClose,
  onUpdateMaster,
  onGcCache,
  onExportAudio,
  onExportCapsuleJson,
  onExportVideo,
}: Props) {
  const fftRef = useRef<HTMLCanvasElement | null>(null);
  const [fmt, setFmt] = useState<ExportBitDepth>("wav24");
  const [sr, setSr] = useState(48000);
  const [exportStems, setExportStems] = useState(true);
  const [aspect, setAspect] = useState<"9:16" | "16:9">("9:16");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    const canvas = fftRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = rect.width;
    const h = rect.height;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "rgba(6, 8, 12, 0.9)";
    ctx.fillRect(0, 0, w, h);

    const bands = meter.spectrum_db;
    const bw = w / Math.max(1, bands.length);
    for (let i = 0; i < bands.length; i++) {
      const norm = Math.max(0, Math.min(1, (bands[i] + 90) / 90));
      const bh = norm * h;
      ctx.fillStyle = norm > 0.85 ? "#e8647c" : "#46d6c9";
      ctx.fillRect(i * bw + 1, h - bh, Math.max(1, bw - 2), bh);
    }
  }, [meter.spectrum_db]);

  const triggerAudioExport = async () => {
    const ext = fmt === "flac24" ? "flac" : "wav";
    const dest = await save({
      defaultPath: `${scene.title}_living_master.${ext}`,
      filters: [{ name: "Audio", extensions: [ext] }],
    });
    if (!dest) return;
    setBusy(true);
    try {
      await onExportAudio(dest, fmt, sr, exportStems);
    } finally {
      setBusy(false);
    }
  };

  const triggerCapsuleExport = async () => {
    const dest = await save({
      defaultPath: `${scene.title}.veora.json`,
      filters: [{ name: "Veora Scene Capsule", extensions: ["json"] }],
    });
    if (!dest) return;
    setBusy(true);
    try {
      await onExportCapsuleJson(dest);
    } finally {
      setBusy(false);
    }
  };

  const triggerVideoExport = async () => {
    const dest = await save({
      defaultPath: `${scene.title}_living_stage.mp4`,
      filters: [{ name: "MP4 Video", extensions: ["mp4"] }],
    });
    if (!dest) return;
    setBusy(true);
    try {
      await onExportVideo(dest, aspect);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="lab-backdrop" onClick={onClose}>
      <aside className="lab-drawer" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>Acoustics Lab & Mastering Vault</div>
            <div style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
              100% Pure-Native Rust · Zero Python · EBU R128 · 4× True Peak
            </div>
          </div>
          <button onClick={onClose}>
            <X size={14} />
          </button>
        </div>

        <div className="lab-section">
          <div className="lab-section-title">
            <span>Live 64-Band FFT & R128</span>
            <span className="mono">{meter.backend_name.split(" ")[0]}</span>
          </div>
          <canvas ref={fftRef} style={{ width: "100%", height: 92, borderRadius: 6, border: "1px solid var(--hairline)" }} />
          <div className="meter-grid">
            <div className="meter-box">
              <div className="lbl">Integrated LUFS</div>
              <div className="val mono" style={{ color: "#46d6c9" }}>
                {meter.integrated_lufs > -100 ? meter.integrated_lufs.toFixed(1) : "--"}
              </div>
            </div>
            <div className="meter-box">
              <div className="lbl">True Peak dBTP</div>
              <div className="val mono" style={{ color: meter.true_peak_dbtp > -0.9 ? "#ef5b5b" : "#f0a34b" }}>
                {meter.true_peak_dbtp > -100 ? meter.true_peak_dbtp.toFixed(2) : "--"}
              </div>
            </div>
            <div className="meter-box">
              <div className="lbl">Correlation</div>
              <div className="val mono">{meter.stereo_correlation.toFixed(2)}</div>
            </div>
          </div>
        </div>

        <div className="lab-section">
          <div className="lab-section-title">World & Mastering Bus</div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
            <span>Accompaniment Gain</span>
            <span className="mono">{scene.backing_gain_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-18}
            max={6}
            step={0.5}
            value={scene.backing_gain_db}
            onChange={(e) => onUpdateMaster({ backing_gain_db: Number(e.target.value) })}
          />
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
            <span>Harmony Bed Gain</span>
            <span className="mono">{scene.harmony_bed_gain_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-24}
            max={3}
            step={0.5}
            value={scene.harmony_bed_gain_db}
            onChange={(e) => onUpdateMaster({ harmony_bed_gain_db: Number(e.target.value) })}
          />
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
            <span>Target Loudness (Export)</span>
            <span className="mono">{scene.master_target_lufs.toFixed(1)} LUFS</span>
          </div>
          <input
            type="range"
            min={-18}
            max={-8}
            step={0.5}
            value={scene.master_target_lufs}
            onChange={(e) => onUpdateMaster({ master_target_lufs: Number(e.target.value) })}
          />
        </div>

        <div className="lab-section">
          <div className="lab-section-title">
            <span>
              <Cpu size={11} style={{ marginRight: 4 }} />
              Native Neural Engine
            </span>
            <span className="obs-tag cyan" style={{ fontSize: 9.5 }}>Zero Python</span>
          </div>
          <div style={{ fontSize: 11, color: "var(--ink-secondary)" }}>
            {hardware?.device_name ?? "Native CPU"}
          </div>
          <div className="mono" style={{ fontSize: 10.5, color: "var(--ink-muted)" }}>
            .vvoice 胶囊库: {hardware?.capsule_count ?? 0} 个 · {((hardware?.capsule_total_bytes ?? 0) / 1024).toFixed(1)} KB
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button onClick={onGcCache}>
              清理音频缓存 ({cacheStats.blob_count} · {(cacheStats.total_bytes / 1_048_576).toFixed(1)} MB)
            </button>
          </div>
        </div>

        <div className="lab-section">
          <div className="lab-section-title">Lossless Master & Portable Capsules</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <select value={fmt} onChange={(e) => setFmt(e.target.value as ExportBitDepth)}>
              <option value="wav24">WAV 24-bit TPDF</option>
              <option value="wav32f">WAV 32-bit Float</option>
              <option value="flac24">FLAC 24-bit Lossless</option>
            </select>
            <select value={sr} onChange={(e) => setSr(Number(e.target.value))}>
              <option value={48000}>48,000 Hz</option>
              <option value={44100}>44,100 Hz</option>
            </select>
          </div>
          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11.5, color: "var(--ink-secondary)" }}>
            <input type="checkbox" checked={exportStems} onChange={(e) => setExportStems(e.target.checked)} />
            同步导出每个声部的 3D 空间分轨 + 伴奏世界
          </label>
          <button className="cta-cyan" onClick={triggerAudioExport} disabled={busy}>
            <Download size={12} /> {busy ? "正在母带渲染..." : "导出无损母带"}
          </button>
          <button onClick={triggerCapsuleExport} disabled={busy}>
            <FileJson size={12} /> 导出便携场景胶囊 (.veora.json)
          </button>
          <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
            <select value={aspect} onChange={(e) => setAspect(e.target.value as "9:16" | "16:9")} style={{ flex: 1 }}>
              <option value="9:16">9:16 竖屏 MV</option>
              <option value="16:9">16:9 横屏 MV</option>
            </select>
            <button className="cta-amber" onClick={triggerVideoExport} disabled={busy}>
              <Film size={12} /> 导出 MP4
            </button>
          </div>
        </div>
      </aside>
    </div>
  );
}
