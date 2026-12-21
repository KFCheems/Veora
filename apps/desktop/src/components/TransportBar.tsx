import {
  Download,
  Pause,
  Play,
  Repeat,
  SlidersHorizontal,
  Square,
  Cpu,
} from "lucide-react";
import type { HardwareStatus, MeterSnapshot, MonitorMode } from "../types";

interface Props {
  title: string;
  meter: MeterSnapshot;
  monitorMode: MonitorMode;
  loopEnabled: boolean;
  hardware: HardwareStatus | null;
  drawerOpen: boolean;
  canExport: boolean;
  onPlayToggle: () => void;
  onStop: () => void;
  onLoopToggle: () => void;
  onMonitorChange: (mode: MonitorMode) => void;
  onToggleDrawer: () => void;
  onOpenExport: () => void;
}

function formatTime(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${String(m).padStart(2, "0")}:${rem.toFixed(2).padStart(5, "0")}`;
}

export function TransportBar({
  title,
  meter,
  monitorMode,
  loopEnabled,
  hardware,
  drawerOpen,
  canExport,
  onPlayToggle,
  onStop,
  onLoopToggle,
  onMonitorChange,
  onToggleDrawer,
  onOpenExport,
}: Props) {
  const lufsText =
    meter.short_term_lufs > -70 ? `${meter.short_term_lufs.toFixed(1)} LUFS` : "--.- LUFS";
  const tpText =
    meter.true_peak_dbtp > -90 ? `${meter.true_peak_dbtp.toFixed(2)} dBTP` : "--.-- dBTP";
  const tpHot = meter.true_peak_dbtp > -1.0;

  return (
    <header className="transport-bar">
      <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0 }}>
        <div className="brand-mark">
          <div className="brand-glyph">V</div>
          <span>Veora</span>
        </div>
        <span
          style={{
            color: "var(--text-secondary)",
            fontSize: 12,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
            maxWidth: 180,
          }}
          title={title}
        >
          {title || "未载入工程"}
        </span>
      </div>

      {/* Center Transport + Timecode + Instant A/B */}
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <button
            className={meter.is_playing ? "active" : ""}
            onClick={onPlayToggle}
            title="播放 / 暂停 (Space)"
          >
            {meter.is_playing ? <Pause size={14} /> : <Play size={14} />}
          </button>
          <button onClick={onStop} title="停止并归零">
            <Square size={12} />
          </button>
          <button
            className={loopEnabled ? "teal-active" : ""}
            onClick={onLoopToggle}
            title="循环播放"
          >
            <Repeat size={13} />
          </button>
        </div>

        <div
          className="well tabular"
          style={{
            padding: "4px 10px",
            fontSize: 12,
            color: "var(--text-primary)",
            minWidth: 128,
            textAlign: "center",
          }}
        >
          {formatTime(meter.playhead_seconds)}
          <span style={{ color: "var(--text-muted)" }}>
            {" / "}
            {formatTime(meter.duration_seconds)}
          </span>
        </div>

        <div className="segmented" title="零延迟 A/B 实时切换 (1/2/3/4)">
          {(
            [
              ["original", "原唱"],
              ["cover", "翻唱"],
              ["vocal_only", "纯干声"],
              ["backing_only", "伴奏"],
            ] as const
          ).map(([mode, label]) => (
            <button
              key={mode}
              className={monitorMode === mode ? "active" : ""}
              onClick={() => onMonitorChange(mode)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Right Metering, Hardware, Drawer & Export */}
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <div className="well tabular" style={{ padding: "3px 8px", fontSize: 11, display: "flex", gap: 8 }}>
          <span style={{ color: "var(--text-secondary)" }}>{lufsText}</span>
          <span style={{ color: tpHot ? "var(--meter-clip)" : "var(--meter-ok)" }}>
            {tpText}
          </span>
        </div>

        {hardware && (
          <div
            className="badge"
            title={`${hardware.device_name} | 音频: ${hardware.audio_backend}`}
          >
            <Cpu size={12} color={hardware.worker_connected ? "#3ba99c" : "#6f7582"} />
            <span className="tabular">
              {hardware.vram_total_mb > 0
                ? `${hardware.backend.toUpperCase()} ${(hardware.vram_used_mb / 1024).toFixed(1)}/${(hardware.vram_total_mb / 1024).toFixed(0)}G`
                : "Rust DSP"}
            </span>
          </div>
        )}

        <button
          className={drawerOpen ? "active" : ""}
          onClick={onToggleDrawer}
          title="展开/折叠专业工作台 (P)"
        >
          <SlidersHorizontal size={13} />
          <span>专业工作台</span>
        </button>

        <button className="primary" disabled={!canExport} onClick={onOpenExport}>
          <Download size={13} />
          <span>导出母带</span>
        </button>
      </div>
    </header>
  );
}
