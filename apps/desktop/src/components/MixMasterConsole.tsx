import { useEffect, useRef } from "react";
import type { MeterSnapshot, MixRackParams } from "../types";

interface Props {
  params: MixRackParams;
  meter: MeterSnapshot;
  onChange: (next: MixRackParams) => void;
}

const LOG_FREQS = Array.from({ length: 64 }, (_, i) =>
  24 * Math.pow(20000 / 24, i / 63)
);

export function MixMasterConsole({ params, meter, onChange }: Props) {
  const eqCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const c = eqCanvasRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const w = c.width;
    const h = c.height;

    ctx.fillStyle = "#0e0f11";
    ctx.fillRect(0, 0, w, h);

    // Subtle dB grid
    ctx.strokeStyle = "#1c1f26";
    ctx.lineWidth = 1;
    for (const db of [-12, -6, 0, 6, 12]) {
      const y = h * 0.5 - (db / 18) * (h * 0.45);
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    // 64-band live FFT spectrum bars
    const spec = meter.spectrum_db;
    if (spec.length > 0) {
      const bw = w / spec.length;
      ctx.fillStyle = "rgba(59, 169, 156, 0.25)";
      for (let i = 0; i < spec.length; i++) {
        const db = Math.max(-90, Math.min(6, spec[i] ?? -90));
        const frac = (db + 90) / 96;
        const bh = frac * h;
        ctx.fillRect(i * bw, h - bh, Math.max(1, bw - 1), bh);
      }
    }

    // Approximate EQ composite magnitude overlay for zero-latency responsive visuals
    ctx.strokeStyle = "#e89b3c";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < LOG_FREQS.length; i++) {
      const f = LOG_FREQS[i];
      let sumDb = 0;
      for (const band of params.eq_bands) {
        if (!band.enabled) continue;
        if (band.band_type === "high_pass24") {
          const r = f / Math.max(20, band.freq_hz);
          if (r < 1.5) sumDb += -24 * Math.max(0, Math.log2(1 / Math.max(0.05, r)));
        } else if (band.band_type === "high_shelf") {
          const x = Math.log2(f / Math.max(20, band.freq_hz));
          sumDb += band.gain_db * (1 / (1 + Math.exp(-x * 2.4)));
        } else {
          const oct = Math.log2(f / Math.max(20, band.freq_hz));
          const bwOct = 1 / Math.max(0.25, band.q);
          sumDb += band.gain_db * Math.exp(-(oct * oct) / (bwOct * bwOct * 0.55));
        }
      }
      const x = (i / (LOG_FREQS.length - 1)) * w;
      const y = h * 0.5 - (Math.max(-18, Math.min(18, sumDb)) / 18) * (h * 0.45);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Band node markers
    params.eq_bands.forEach((b, idx) => {
      if (!b.enabled) return;
      const x =
        ((Math.log(Math.max(24, b.freq_hz) / 24) / Math.log(20000 / 24)) * w);
      const y = h * 0.5 - (b.gain_db / 18) * (h * 0.45);
      ctx.fillStyle = "#e89b3c";
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#141517";
      ctx.font = "8px 'JetBrains Mono', monospace";
      ctx.fillText(String(idx + 1), x - 2.3, y + 2.8);
    });
  }, [meter.spectrum_db, params.eq_bands]);

  const updateBand = (i: number, patch: Partial<MixRackParams["eq_bands"][number]>) => {
    const nextBands = params.eq_bands.map((b, idx) => (idx === i ? { ...b, ...patch } : b));
    onChange({ ...params, eq_bands: nextBands });
  };

  const grPct = (db: number) => `${Math.min(100, Math.max(0, Math.abs(db) * 7.5))}%`;

  return (
    <div className="mix-grid">
      {/* Column 1: 4-Band EQ + Live 64-band FFT */}
      <div className="strip-box">
        <div className="strip-title">
          <span>4 段参数 EQ + 实时 FFT</span>
          <span className="tabular" style={{ color: "var(--accent-amber)" }}>0 ms 热更新</span>
        </div>
        <canvas
          ref={eqCanvasRef}
          width={320}
          height={96}
          className="well"
          style={{ width: "100%", height: 96, display: "block" }}
        />
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
          {params.eq_bands.map((b, idx) => (
            <div key={idx} className="well" style={{ padding: "5px 6px", display: "flex", flexDirection: "column", gap: 2 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10 }}>
                <span>
                  B{idx + 1} {b.band_type === "high_pass24" ? "HPF" : b.band_type === "high_shelf" ? "Air" : "Peak"}
                </span>
                <span className="tabular">{Math.round(b.freq_hz)}Hz</span>
              </div>
              {b.band_type === "high_pass24" ? (
                <input
                  type="range"
                  min={40}
                  max={200}
                  step={1}
                  value={b.freq_hz}
                  onChange={(e) => updateBand(idx, { freq_hz: Number(e.target.value) })}
                />
              ) : (
                <input
                  type="range"
                  min={-9}
                  max={9}
                  step={0.1}
                  value={b.gain_db}
                  onChange={(e) => updateBand(idx, { gain_db: Number(e.target.value) })}
                />
              )}
              <div style={{ fontSize: 9, color: "var(--text-muted)", textAlign: "right" }} className="tabular">
                {b.band_type === "high_pass24" ? "24 dB/oct" : `${b.gain_db > 0 ? "+" : ""}${b.gain_db.toFixed(1)} dB`}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Column 2: De-Esser & Compressor */}
      <div className="strip-box">
        <div className="strip-title">
          <span>齿音消除 & 压缩</span>
          <span className="tabular" style={{ color: "var(--accent-amber)" }}>
            GR {meter.compressor_gr_db.toFixed(1)} dB
          </span>
        </div>
        <div className="gr-meter" title="Compressor Gain Reduction">
          <div className="gr-meter-fill" style={{ width: grPct(meter.compressor_gr_db) }} />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>压缩阈值</span>
            <span className="tabular">{params.compressor.threshold_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-36}
            max={-2}
            step={0.5}
            value={params.compressor.threshold_db}
            onChange={(e) =>
              onChange({
                ...params,
                compressor: { ...params.compressor, threshold_db: Number(e.target.value) },
              })
            }
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>压缩比</span>
            <span className="tabular">{params.compressor.ratio.toFixed(1)}:1</span>
          </div>
          <input
            type="range"
            min={1}
            max={10}
            step={0.1}
            value={params.compressor.ratio}
            onChange={(e) =>
              onChange({
                ...params,
                compressor: { ...params.compressor, ratio: Number(e.target.value) },
              })
            }
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>补偿增益</span>
            <span className="tabular">+{params.compressor.makeup_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-6}
            max={12}
            step={0.5}
            value={params.compressor.makeup_db}
            onChange={(e) =>
              onChange({
                ...params,
                compressor: { ...params.compressor, makeup_db: Number(e.target.value) },
              })
            }
          />
        </div>
        <div className="ctrl-row" style={{ marginTop: 4 }}>
          <div className="ctrl-label">
            <span>De-Esser 阈值 ({Math.round(params.deesser.freq_hz)} Hz)</span>
            <span className="tabular">{meter.deesser_gr_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-42}
            max={-6}
            step={0.5}
            value={params.deesser.threshold_db}
            onChange={(e) =>
              onChange({
                ...params,
                deesser: { ...params.deesser, threshold_db: Number(e.target.value) },
              })
            }
          />
        </div>
      </div>

      {/* Column 3: FDN Space Reverb & Pocket Sidechain */}
      <div className="strip-box">
        <div className="strip-title">
          <span>8ch FDN 混响 & 融合让位</span>
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>混响混合 (Mix)</span>
            <span className="tabular">{Math.round(params.reverb.mix * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.6}
            step={0.01}
            value={params.reverb.mix}
            onChange={(e) =>
              onChange({ ...params, reverb: { ...params.reverb, mix: Number(e.target.value) } })
            }
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>预延迟 (Pre-Delay)</span>
            <span className="tabular">{params.reverb.pre_delay_ms.toFixed(0)} ms</span>
          </div>
          <input
            type="range"
            min={0}
            max={80}
            step={1}
            value={params.reverb.pre_delay_ms}
            onChange={(e) =>
              onChange({
                ...params,
                reverb: { ...params.reverb, pre_delay_ms: Number(e.target.value) },
              })
            }
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>混响衰变 (RT60)</span>
            <span className="tabular">{params.reverb.decay_seconds.toFixed(2)} s</span>
          </div>
          <input
            type="range"
            min={0.3}
            max={4.5}
            step={0.05}
            value={params.reverb.decay_seconds}
            onChange={(e) =>
              onChange({
                ...params,
                reverb: { ...params.reverb, decay_seconds: Number(e.target.value) },
              })
            }
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>伴奏侧链让位 (2.8 kHz)</span>
            <span className="tabular">{params.pocket_ducker.depth_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={0}
            max={6}
            step={0.1}
            value={params.pocket_ducker.depth_db}
            onChange={(e) =>
              onChange({
                ...params,
                pocket_ducker: { ...params.pocket_ducker, depth_db: Number(e.target.value) },
              })
            }
          />
        </div>
      </div>

      {/* Column 4: Stem Balance & Auto-LUFS */}
      <div className="strip-box">
        <div className="strip-title">
          <span>分轨平衡 & 干湿比</span>
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={params.auto_lufs_match}
            onChange={(e) => onChange({ ...params, auto_lufs_match: e.target.checked })}
          />
          <span>自动响度匹配 ({params.auto_vocal_match_gain_db > 0 ? "+" : ""}{params.auto_vocal_match_gain_db.toFixed(1)} dB)</span>
        </label>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>AI 人声干湿比 (Dry/Wet)</span>
            <span className="tabular">{Math.round(params.dry_wet * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={params.dry_wet}
            onChange={(e) => onChange({ ...params, dry_wet: Number(e.target.value) })}
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>人声微调</span>
            <span className="tabular">{params.vocal_gain_db > 0 ? "+" : ""}{params.vocal_gain_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-12}
            max={12}
            step={0.2}
            value={params.vocal_gain_db}
            onChange={(e) => onChange({ ...params, vocal_gain_db: Number(e.target.value) })}
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>伴奏微调</span>
            <span className="tabular">{params.backing_gain_db > 0 ? "+" : ""}{params.backing_gain_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-12}
            max={12}
            step={0.2}
            value={params.backing_gain_db}
            onChange={(e) => onChange({ ...params, backing_gain_db: Number(e.target.value) })}
          />
        </div>
        <div className="ctrl-row">
          <div className="ctrl-label">
            <span>和声床电平</span>
            <span className="tabular">{params.harmony_gain_db.toFixed(1)} dB</span>
          </div>
          <input
            type="range"
            min={-24}
            max={6}
            step={0.5}
            value={params.harmony_gain_db}
            onChange={(e) => onChange({ ...params, harmony_gain_db: Number(e.target.value) })}
          />
        </div>
      </div>

      {/* Column 5: EBU R128 Master Meter Bay */}
      <div className="strip-box">
        <div className="strip-title">
          <span>EBU R128 母带计量</span>
        </div>
        <div className="segmented" style={{ width: "100%" }}>
          {[-14, -11, -9].map((t) => (
            <button
              key={t}
              style={{ flex: 1, justifyContent: "center" }}
              className={Math.round(params.master_target_lufs) === t ? "active" : ""}
              onClick={() => onChange({ ...params, master_target_lufs: t })}
            >
              {t}
            </button>
          ))}
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, fontSize: 11 }}>
          <div className="well" style={{ padding: 6 }}>
            <div style={{ color: "var(--text-muted)", fontSize: 10 }}>瞬时 M</div>
            <div className="tabular" style={{ fontSize: 13 }}>
              {meter.momentary_lufs > -70 ? meter.momentary_lufs.toFixed(1) : "--.-"}
            </div>
          </div>
          <div className="well" style={{ padding: 6 }}>
            <div style={{ color: "var(--text-muted)", fontSize: 10 }}>积分 I</div>
            <div className="tabular" style={{ fontSize: 13, color: "var(--accent-amber)" }}>
              {meter.integrated_lufs > -70 ? meter.integrated_lufs.toFixed(1) : "--.-"}
            </div>
          </div>
          <div className="well" style={{ padding: 6 }}>
            <div style={{ color: "var(--text-muted)", fontSize: 10 }}>真峰值</div>
            <div
              className="tabular"
              style={{
                fontSize: 13,
                color: meter.true_peak_dbtp > -1.0 ? "var(--meter-clip)" : "var(--meter-ok)",
              }}
            >
              {meter.true_peak_dbtp > -90 ? meter.true_peak_dbtp.toFixed(2) : "--.--"}
            </div>
          </div>
          <div className="well" style={{ padding: 6 }}>
            <div style={{ color: "var(--text-muted)", fontSize: 10 }}>相位相关</div>
            <div className="tabular" style={{ fontSize: 13, color: "var(--accent-teal)" }}>
              {meter.stereo_correlation >= 0 ? "+" : ""}
              {meter.stereo_correlation.toFixed(2)}
            </div>
          </div>
        </div>
        <div className="ctrl-row" style={{ marginTop: "auto" }}>
          <div className="ctrl-label">
            <span>真峰值上限 (4x ISP)</span>
            <span className="tabular">{params.true_peak_ceiling_dbtp.toFixed(1)} dBTP</span>
          </div>
          <input
            type="range"
            min={-3.0}
            max={-0.3}
            step={0.1}
            value={params.true_peak_ceiling_dbtp}
            onChange={(e) => onChange({ ...params, true_peak_ceiling_dbtp: Number(e.target.value) })}
          />
        </div>
      </div>
    </div>
  );
}
