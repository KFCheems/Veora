import { useEffect, useRef, useState } from "react";
import { Pencil, RotateCcw, Sparkles, Wand2 } from "lucide-react";
import type { PipelineConfig, ProjectSummary } from "../types";

interface Props {
  project: ProjectSummary | null;
  config: PipelineConfig;
  isRunning: boolean;
  onConfigChange: (next: PipelineConfig) => void;
  onCommitPitchEdits: (edits: Array<{ frame_idx: number; f0_hz: number }>) => void;
  onResetPitch: (semitones: number) => void;
  onRerenderVc: () => void;
}

const MIDI_MIN = 36; // C2
const MIDI_MAX = 84; // C6
const KEY_WIDTH = 44;

function hzToMidi(hz: number): number {
  return 69 + 12 * Math.log2(Math.max(20, hz) / 440);
}

function midiToHz(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function isBlackKey(midi: number): boolean {
  const n = midi % 12;
  return n === 1 || n === 3 || n === 6 || n === 8 || n === 10;
}

export function PitchEditorCanvas({
  project,
  config,
  isRunning,
  onConfigChange,
  onCommitPitchEdits,
  onResetPitch,
  onRerenderVc,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [tool, setTool] = useState<"brush" | "smooth">("brush");
  const [localF0, setLocalF0] = useState<number[]>([]);
  const draggingRef = useRef(false);
  const dirtyEditsRef = useRef<Map<number, number>>(new Map());

  const pitch = project?.artifacts.pitch ?? null;

  useEffect(() => {
    if (pitch) {
      setLocalF0([...pitch.edited_f0_hz]);
    } else {
      setLocalF0([]);
    }
  }, [pitch]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = wrap.getBoundingClientRect();
    const w = Math.max(400, Math.floor(rect.width));
    const h = Math.max(190, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const midiSpan = MIDI_MAX - MIDI_MIN;
    const rowH = h / midiSpan;
    const plotW = w - KEY_WIDTH;

    ctx.fillStyle = "#0e0f11";
    ctx.fillRect(0, 0, w, h);

    // Draw horizontal piano roll rows and left keyboard
    for (let m = MIDI_MIN; m < MIDI_MAX; m++) {
      const y = h - (m - MIDI_MIN + 1) * rowH;
      const black = isBlackKey(m);
      ctx.fillStyle = black ? "#121418" : "#15181d";
      ctx.fillRect(KEY_WIDTH, y, plotW, rowH);
      if (m % 12 === 0) {
        ctx.strokeStyle = "#2b303a";
        ctx.beginPath();
        ctx.moveTo(KEY_WIDTH, y + rowH);
        ctx.lineTo(w, y + rowH);
        ctx.stroke();
      }
      // Piano key
      ctx.fillStyle = black ? "#1a1c22" : "#cfd3da";
      ctx.fillRect(0, y + 0.5, KEY_WIDTH - 2, Math.max(1, rowH - 0.8));
      if (m % 12 === 0) {
        ctx.fillStyle = "#141517";
        ctx.font = "9px 'JetBrains Mono', monospace";
        ctx.fillText(`C${Math.floor(m / 12) - 1}`, 4, y + rowH - 1);
      }
    }

    if (!pitch || pitch.original_f0_hz.length === 0) {
      ctx.fillStyle = "#6f7582";
      ctx.font = "12px 'Inter', sans-serif";
      ctx.fillText("请先运行一次生成管线以提取 100 Hz 音高曲线（随后可在此逐帧画笔精修）", KEY_WIDTH + 24, h * 0.5);
      return;
    }

    const n = pitch.original_f0_hz.length;
    const xOf = (i: number) => KEY_WIDTH + (i / Math.max(1, n - 1)) * plotW;
    const yOfHz = (hz: number) => {
      const m = hzToMidi(hz);
      return h - ((m - MIDI_MIN) / midiSpan) * h;
    };

    // Original F0 reference curve (muted teal)
    ctx.strokeStyle = "rgba(59, 169, 156, 0.55)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const f = pitch.original_f0_hz[i];
      if (f > 40) {
        const x = xOf(i);
        const y = yOfHz(f);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      } else {
        started = false;
      }
    }
    ctx.stroke();

    // Editable target F0 curve (warm tungsten amber)
    ctx.strokeStyle = "#e89b3c";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    started = false;
    for (let i = 0; i < localF0.length; i++) {
      const f = localF0[i];
      if (f > 40) {
        const x = xOf(i);
        const y = yOfHz(f);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      } else {
        started = false;
      }
    }
    ctx.stroke();
  }, [localF0, pitch]);

  const paintAt = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!pitch || !canvasRef.current || localF0.length === 0) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (x < KEY_WIDTH) return;
    const n = localF0.length;
    const idx = Math.round(((x - KEY_WIDTH) / Math.max(1, rect.width - KEY_WIDTH)) * (n - 1));
    const midi = MIDI_MIN + (1 - y / rect.height) * (MIDI_MAX - MIDI_MIN);
    const hz = midiToHz(Math.min(MIDI_MAX, Math.max(MIDI_MIN, midi)));

    setLocalF0((prev) => {
      const next = [...prev];
      const radius = tool === "smooth" ? 6 : 3;
      for (let k = Math.max(0, idx - radius); k <= Math.min(n - 1, idx + radius); k++) {
        if (tool === "brush") {
          const w = 1 - Math.abs(k - idx) / (radius + 1);
          const cur = next[k] > 40 ? next[k] : hz;
          const v = cur * (1 - w * 0.75) + hz * (w * 0.75);
          next[k] = v;
          dirtyEditsRef.current.set(k, v);
        } else {
          let sum = 0;
          let cnt = 0;
          for (let j = Math.max(0, k - 2); j <= Math.min(n - 1, k + 2); j++) {
            if (next[j] > 40) {
              sum += next[j];
              cnt += 1;
            }
          }
          if (cnt > 0) {
            next[k] = sum / cnt;
            dirtyEditsRef.current.set(k, next[k]);
          }
        }
      }
      return next;
    });
  };

  const finishPaint = () => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    if (dirtyEditsRef.current.size > 0) {
      const edits = Array.from(dirtyEditsRef.current.entries()).map(([frame_idx, f0_hz]) => ({
        frame_idx,
        f0_hz,
      }));
      dirtyEditsRef.current.clear();
      onCommitPitchEdits(edits);
    }
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 270px", gap: 10, height: "100%", minHeight: 250 }}>
      {/* Piano-Roll Canvas */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6, minWidth: 0 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <div className="segmented">
              <button className={tool === "brush" ? "active" : ""} onClick={() => setTool("brush")}>
                <Pencil size={12} />
                画笔精修
              </button>
              <button className={tool === "smooth" ? "active" : ""} onClick={() => setTool("smooth")}>
                <Wand2 size={12} />
                平滑颤音
              </button>
            </div>
            <button disabled={!pitch} onClick={() => onResetPitch(config.semitones)}>
              <RotateCcw size={12} />
              重置曲线
            </button>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 11, color: "var(--text-secondary)" }}>
            <span style={{ color: "#3ba99c" }}>— 原始音高</span>
            <span style={{ color: "#e89b3c" }}>— 目标音高</span>
          </div>
        </div>
        <div ref={wrapRef} className="well" style={{ flex: 1, minHeight: 195, overflow: "hidden" }}>
          <canvas
            ref={canvasRef}
            onPointerDown={(e) => {
              draggingRef.current = true;
              paintAt(e);
            }}
            onPointerMove={(e) => {
              if (draggingRef.current) paintAt(e);
            }}
            onPointerUp={finishPaint}
            onPointerLeave={finishPaint}
            style={{ display: "block", width: "100%", height: "100%", cursor: "crosshair" }}
          />
        </div>
      </div>

      {/* Conversion Parameter Side Panel */}
      <div className="strip-box">
        <div className="strip-title">
          <span>音高与转换参数</span>
          {pitch && pitch.recommended_semitones !== 0 && (
            <button
              className="ghost"
              style={{ padding: "1px 5px", fontSize: 10, color: "#3ba99c" }}
              onClick={() => onResetPitch(pitch.recommended_semitones)}
              title="按源曲与参考干声中位音高自动推荐升降调"
            >
              <Sparkles size={10} />
              推荐 {pitch.recommended_semitones > 0 ? `+${pitch.recommended_semitones}` : pitch.recommended_semitones}st
            </button>
          )}
        </div>

        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>升降调 (Semitones)</span>
            <span className="tabular">{config.semitones > 0 ? `+${config.semitones}` : config.semitones} st</span>
          </div>
          <input
            type="range"
            min={-12}
            max={12}
            step={1}
            value={config.semitones}
            onChange={(e) => {
              const s = Number(e.target.value);
              onConfigChange({ ...config, semitones: s });
              if (pitch) onResetPitch(s);
            }}
          />
        </div>

        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>F0 提取算法</span>
          </div>
          <select
            value={config.pitch_method}
            onChange={(e) => onConfigChange({ ...config, pitch_method: e.target.value })}
          >
            <option value="yin_fft">YIN-FFT (100 Hz 内置精准)</option>
            <option value="rmvpe">RMVPE (ONNX 权重自动挂载)</option>
            <option value="fcpe">FCPE (ONNX 低延迟)</option>
          </select>
        </div>

        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>FAISS 索引率</span>
            <span className="tabular">{config.index_rate.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={config.index_rate}
            onChange={(e) => onConfigChange({ ...config, index_rate: Number(e.target.value) })}
          />
        </div>

        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>清辅音保护 (Protect)</span>
            <span className="tabular">{config.protect.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.5}
            step={0.01}
            value={config.protect}
            onChange={(e) => onConfigChange({ ...config, protect: Number(e.target.value) })}
          />
        </div>

        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>共振峰偏移 (Formant)</span>
            <span className="tabular">{config.formant_shift.toFixed(2)}×</span>
          </div>
          <input
            type="range"
            min={0.75}
            max={1.35}
            step={0.01}
            value={config.formant_shift}
            onChange={(e) => onConfigChange({ ...config, formant_shift: Number(e.target.value) })}
          />
        </div>

        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={config.gate_enabled}
            onChange={(e) => onConfigChange({ ...config, gate_enabled: e.target.checked })}
          />
          <span>进模型前双阈值静音门限 (换气保护)</span>
        </label>

        <button className="primary" style={{ marginTop: "auto", justifyContent: "center" }} disabled={!project || isRunning} onClick={onRerenderVc}>
          仅重渲染人声转换 (复用分离缓存)
        </button>
      </div>
    </div>
  );
}
