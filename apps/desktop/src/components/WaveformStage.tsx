import { useEffect, useRef, useState } from "react";
import { UploadCloud, Sparkles, ShieldCheck, AudioWaveform } from "lucide-react";
import type { MonitorMode, ProjectSummary, WaveformPeaks } from "../types";

interface Props {
  project: ProjectSummary | null;
  playheadSeconds: number;
  monitorMode: MonitorMode;
  onSeek: (seconds: number) => void;
  onPickSong: () => void;
  onLoadDemo: () => void;
  onDropFilePath?: (path: string) => void;
}

function drawPeaks(
  ctx: CanvasRenderingContext2D,
  peaks: WaveformPeaks,
  x0: number,
  y0: number,
  w: number,
  h: number,
  color: string,
  alpha: number
) {
  const bins = peaks.num_bins;
  const mid = y0 + h * 0.5;
  const amp = h * 0.44;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  const barW = Math.max(1, w / bins);
  for (let i = 0; i < bins; i++) {
    const mn = peaks.min_max[i * 2] ?? 0;
    const mx = peaks.min_max[i * 2 + 1] ?? 0;
    const top = mid - mx * amp;
    const bot = mid - mn * amp;
    const x = x0 + (i / bins) * w;
    ctx.fillRect(x, top, Math.max(1, barW - 0.5), Math.max(1, bot - top));
  }
  ctx.restore();
}

export function WaveformStage({
  project,
  playheadSeconds,
  monitorMode,
  onSeek,
  onPickSong,
  onLoadDemo,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const activePeaks: WaveformPeaks | null = project
    ? monitorMode === "original"
      ? project.artifacts.original_peaks
      : monitorMode === "vocal_only"
        ? project.artifacts.vocal_peaks ?? project.artifacts.original_peaks
        : monitorMode === "backing_only"
          ? project.artifacts.backing_peaks ?? project.artifacts.original_peaks
          : project.artifacts.master_peaks ?? project.artifacts.original_peaks
    : null;

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container || !activePeaks) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = container.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(120, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Recessed studio meter well background
    ctx.fillStyle = "#0e0f11";
    ctx.fillRect(0, 0, w, h);

    // Grid lines
    ctx.strokeStyle = "#1b1e24";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.moveTo(0, h * 0.25);
    ctx.lineTo(w, h * 0.25);
    ctx.moveTo(0, h * 0.75);
    ctx.lineTo(w, h * 0.75);
    ctx.stroke();

    // Time ticks
    const dur = Math.max(0.01, activePeaks.duration_seconds);
    const tickStep = dur > 120 ? 15 : dur > 30 ? 5 : 1;
    ctx.fillStyle = "#626875";
    ctx.font = "10px 'JetBrains Mono', monospace";
    for (let t = 0; t <= dur; t += tickStep) {
      const tx = (t / dur) * w;
      ctx.strokeStyle = "#1a1d23";
      ctx.beginPath();
      ctx.moveTo(tx, 0);
      ctx.lineTo(tx, h);
      ctx.stroke();
      ctx.fillText(`${t.toFixed(0)}s`, tx + 4, 13);
    }

    // Layered stems: subtle backing teal beneath primary amber cover/vocal waveform
    const hasSplit =
      monitorMode === "cover" &&
      project?.artifacts.backing_peaks &&
      project?.artifacts.vocal_peaks;
    if (hasSplit && project?.artifacts.backing_peaks && project?.artifacts.vocal_peaks) {
      drawPeaks(ctx, project.artifacts.backing_peaks, 0, 18, w, h - 22, "#3ba99c", 0.36);
      drawPeaks(ctx, project.artifacts.vocal_peaks, 0, 18, w, h - 22, "#e89b3c", 0.85);
    } else {
      const color =
        monitorMode === "backing_only"
          ? "#3ba99c"
          : monitorMode === "original"
            ? "#8c95a6"
            : "#e89b3c";
      drawPeaks(ctx, activePeaks, 0, 18, w, h - 22, color, 0.85);
    }

    // Playhead cursor
    const px = Math.min(w, Math.max(0, (playheadSeconds / dur) * w));
    ctx.strokeStyle = "#f4c27c";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
    ctx.fillStyle = "#e89b3c";
    ctx.fillRect(px - 4, 0, 8, 5);
  }, [activePeaks, monitorMode, playheadSeconds, project]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!activePeaks || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    onSeek(frac * activePeaks.duration_seconds);
  };

  const hygiene = project?.artifacts.hygiene;
  const align = project?.artifacts.alignment;

  return (
    <section
      className="panel waveform-stage"
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
      }}
    >
      <div className="waveform-header">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <AudioWaveform size={14} color="#e89b3c" />
          <span style={{ fontWeight: 600, fontSize: 12 }}>
            {project ? project.source_name : "主音轨工作台"}
          </span>
          {project && (
            <button className="ghost" style={{ padding: "2px 7px", fontSize: 11 }} onClick={onPickSong}>
              更换歌曲
            </button>
          )}
        </div>

        <div className="hygiene-strip">
          {hygiene ? (
            <>
              <span className="badge ok">
                <ShieldCheck size={11} />
                {hygiene.original_sample_rate / 1000}→48 kHz Sinc
              </span>
              <span className="badge tabular">
                原曲 {hygiene.integrated_lufs.toFixed(1)} LUFS
              </span>
              <span
                className={`badge tabular ${hygiene.clipped_sample_count > 0 ? "warn" : "ok"}`}
              >
                {hygiene.clipped_sample_count > 0
                  ? `削波修复 ${hygiene.clipped_sample_count}`
                  : "零削波"}
              </span>
              <span className="badge tabular">
                DC {(hygiene.dc_offset_after * 1000).toFixed(2)}m
              </span>
              {align && (
                <span className="badge teal tabular">
                  相位对齐 {align.lag_ms.toFixed(2)} ms
                </span>
              )}
              {project.artifacts.master_true_peak_dbtp !== null && (
                <span className="badge amber tabular">
                  母带 {project.artifacts.master_true_peak_dbtp.toFixed(2)} dBTP
                </span>
              )}
            </>
          ) : (
            <span className="badge">内部统一 48 kHz / 32f · f64 滤波累加</span>
          )}
        </div>
      </div>

      {!project ? (
        <div className={`drop-empty ${dragOver ? "drag-over" : ""}`}>
          <UploadCloud size={30} color="#e89b3c" />
          <div style={{ fontSize: 14, fontWeight: 600 }}>拖入一首歌曲，开始母带级 AI 翻唱</div>
          <div style={{ color: "var(--text-secondary)", fontSize: 12, maxWidth: 420 }}>
            支持 WAV / FLAC / MP3 / OGG / M4A。导入时自动执行 NaN 清洗、15 Hz 去直流与 128-tap
            Kaiser Sinc 统一至 48 kHz。
          </div>
          <div style={{ display: "flex", gap: 10, marginTop: 6 }}>
            <button className="primary" onClick={onPickSong}>
              选择音频文件
            </button>
            <button onClick={onLoadDemo}>
              <Sparkles size={13} color="#e89b3c" />
              载入内置声学测试工程
            </button>
          </div>
        </div>
      ) : (
        <div ref={containerRef} style={{ flex: 1, minHeight: 130, position: "relative" }}>
          <canvas
            ref={canvasRef}
            onClick={handleCanvasClick}
            style={{ display: "block", width: "100%", height: "100%", cursor: "pointer" }}
          />
        </div>
      )}
    </section>
  );
}
