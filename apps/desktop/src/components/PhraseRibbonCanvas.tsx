import { useEffect, useRef, useState } from "react";
import { Waves } from "lucide-react";
import type { LivingScene, SceneActor, SceneMeterSnapshot } from "../types";

type BrushTool = "scrub" | "pitch" | "tension" | "breath";

interface Props {
  scene: LivingScene;
  actor: SceneActor;
  meter: SceneMeterSnapshot;
  onSeek: (sec: number) => void;
  onPrioritizePhrase: (phraseIdx: number) => void;
  onSculptRibbon: (layer: "pitch" | "tension" | "breath", points: { frame_idx: number; value: number }[], commit: boolean) => void;
}

export function PhraseRibbonCanvas({
  scene,
  actor,
  meter,
  onSeek,
  onPrioritizePhrase,
  onSculptRibbon,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [tool, setTool] = useState<BrushTool>("scrub");
  const paintingRef = useRef(false);
  const pendingPtsRef = useRef<{ frame_idx: number; value: number }[]>([]);

  const midiFromHz = (hz: number) => 69 + 12 * Math.log2(hz / 440);
  const hzFromMidi = (midi: number) => 440 * Math.pow(2, (midi - 69) / 12);

  useEffect(() => {
    const canvas = canvasRef.current;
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
    ctx.clearRect(0, 0, w, h);

    const dur = Math.max(0.1, scene.duration_seconds);
    const tileRailH = 22;
    const stageH = h - tileRailH - 4;

    // Breath-bounded phrase tiles along the bottom rail
    for (const p of scene.phrases) {
      const x0 = (p.start_sec / dur) * w;
      const x1 = (p.end_sec / dur) * w;
      const tile = actor.tiles[p.id];
      const isNeural = tile?.status === "neural_crystallized";
      const isCryst = tile?.status === "crystallizing";

      // Subtle vertical breath boundary inside ribbon
      ctx.strokeStyle = "rgba(154,178,214,0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, stageH);
      ctx.stroke();

      // Chorus intensity blush
      if (p.energy_rank > 0.55) {
        ctx.fillStyle = `rgba(232, 100, 124, ${(p.energy_rank - 0.55) * 0.14})`;
        ctx.fillRect(x0, 0, x1 - x0, stageH);
      }

      // Tile reality chip
      ctx.fillStyle = isNeural
        ? "rgba(70, 214, 201, 0.24)"
        : isCryst
          ? "rgba(155, 123, 247, 0.30)"
          : "rgba(240, 163, 75, 0.16)";
      ctx.fillRect(x0 + 1, stageH + 4, Math.max(2, x1 - x0 - 2), tileRailH - 4);
      ctx.strokeStyle = isNeural ? "#46d6c9" : isCryst ? "#9b7bf7" : "rgba(240,163,75,0.65)";
      ctx.strokeRect(x0 + 1, stageH + 4, Math.max(2, x1 - x0 - 2), tileRailH - 4);
      if (x1 - x0 > 34) {
        ctx.fillStyle = isNeural ? "#a8faf1" : isCryst ? "#ddd0ff" : "#f7cb92";
        ctx.font = "9px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(
          isNeural ? `P${p.id + 1} ✓` : isCryst ? `P${p.id + 1} ◌` : `P${p.id + 1} DSP`,
          (x0 + x1) * 0.5,
          stageH + 16
        );
      }
    }

    // Backing waveform silhouette in deep slate
    if (scene.artifacts.vocal_peaks?.min_max.length) {
      const mm = scene.artifacts.vocal_peaks.min_max;
      const bins = mm.length / 2;
      ctx.fillStyle = "rgba(112, 165, 250, 0.12)";
      for (let i = 0; i < bins; i++) {
        const bx = (i / bins) * w;
        const bw = Math.max(1, w / bins);
        const lo = mm[i * 2];
        const hi = mm[i * 2 + 1];
        const cy = stageH * 0.5;
        ctx.fillRect(bx, cy - hi * stageH * 0.42, bw, Math.max(1, (hi - lo) * stageH * 0.42));
      }
    }

    const totalF = Math.max(1, scene.target_f0_hz.length);
    const minMidi = 40;
    const maxMidi = 80;

    // Tension / Cry glowing ribbon (rose-crimson)
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < scene.tension_curve.length; i++) {
      const x = (i / totalF) * w;
      const y = stageH * 0.5 - scene.tension_curve[i] * (stageH * 0.36);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = "rgba(232, 100, 124, 0.65)";
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Breath air envelope (translucent ice-blue)
    ctx.beginPath();
    ctx.moveTo(0, stageH);
    for (let i = 0; i < scene.breath_curve.length; i++) {
      const x = (i / totalF) * w;
      const y = stageH - scene.breath_curve[i] * (stageH * 0.48);
      ctx.lineTo(x, y);
    }
    ctx.lineTo(w, stageH);
    ctx.closePath();
    ctx.fillStyle = "rgba(112, 165, 250, 0.14)";
    ctx.fill();

    // Original ghost F0 curve
    ctx.beginPath();
    let drawSeg = false;
    for (let i = 0; i < scene.source_f0_hz.length; i++) {
      const hz = scene.source_f0_hz[i];
      if (hz > 45) {
        const x = (i / totalF) * w;
        const m = midiFromHz(hz);
        const y = stageH - ((m - minMidi) / (maxMidi - minMidi)) * (stageH - 12) - 6;
        if (!drawSeg) {
          ctx.moveTo(x, y);
          drawSeg = true;
        } else {
          ctx.lineTo(x, y);
        }
      } else {
        drawSeg = false;
      }
    }
    ctx.strokeStyle = "rgba(154,167,189,0.28)";
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Living sculpted target F0 curve (bioluminescent cyan)
    ctx.beginPath();
    drawSeg = false;
    for (let i = 0; i < scene.target_f0_hz.length; i++) {
      const hz = scene.target_f0_hz[i];
      if (hz > 45) {
        const x = (i / totalF) * w;
        const m = midiFromHz(hz);
        const y = stageH - ((m - minMidi) / (maxMidi - minMidi)) * (stageH - 12) - 6;
        if (!drawSeg) {
          ctx.moveTo(x, y);
          drawSeg = true;
        } else {
          ctx.lineTo(x, y);
        }
      } else {
        drawSeg = false;
      }
    }
    ctx.strokeStyle = "#46d6c9";
    ctx.lineWidth = 2.1;
    ctx.stroke();

    // Playhead laser beam
    const px = (meter.playhead_seconds / dur) * w;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
  }, [scene, actor.tiles, meter.playhead_seconds]);

  const paintAt = (e: React.PointerEvent<HTMLCanvasElement>, commit: boolean) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const y = Math.max(0, Math.min(rect.height - 26, e.clientY - rect.top));
    const stageH = Math.max(1, rect.height - 26);
    const ratio = x / Math.max(1, rect.width);

    if (tool === "scrub") {
      // Clicking bottom tile rail prioritizes crystallizing that breath-bounded phrase immediately!
      if (e.clientY - rect.top > stageH) {
        const sec = ratio * scene.duration_seconds;
        const p = scene.phrases.find((ph) => sec >= ph.start_sec && sec <= ph.end_sec);
        if (p) onPrioritizePhrase(p.id);
      }
      onSeek(ratio * scene.duration_seconds);
      return;
    }

    const totalF = scene.target_f0_hz.length;
    const centerIdx = Math.min(totalF - 1, Math.max(0, Math.floor(ratio * totalF)));
    const val =
      tool === "pitch"
        ? hzFromMidi(40 + (1 - y / stageH) * 40)
        : tool === "tension"
          ? (0.5 - y / stageH) * 2.4
          : Math.max(0, Math.min(1, 1 - y / stageH));

    const brush: { frame_idx: number; value: number }[] = [];
    for (let d = -4; d <= 4; d++) {
      const idx = centerIdx + d;
      if (idx >= 0 && idx < totalF) {
        brush.push({ frame_idx: idx, value: val });
      }
    }
    pendingPtsRef.current.push(...brush);
    if (commit) {
      const pts = pendingPtsRef.current;
      pendingPtsRef.current = [];
      if (pts.length > 0) {
        onSculptRibbon(tool, pts, true);
      }
    }
  };

  const neuralCount = actor.tiles.filter((t) => t.status === "neural_crystallized").length;

  return (
    <section className="ribbon-card">
      <div className="obs-card-head">
        <div className="obs-card-title">
          <Waves size={12} color="#46d6c9" />
          Living Phrase Ribbon · {scene.phrases.length} Breath Atoms
          <span className="obs-tag cyan">
            {neuralCount}/{actor.tiles.length} Neural
          </span>
        </div>
        <div className="obs-seg">
          <button className={tool === "scrub" ? "active" : ""} onClick={() => setTool("scrub")}>
            Scrub / Prioritize
          </button>
          <button className={tool === "pitch" ? "active" : ""} onClick={() => setTool("pitch")}>
            Pitch Sculpt
          </button>
          <button className={tool === "tension" ? "active" : ""} onClick={() => setTool("tension")}>
            Cry / Tension
          </button>
          <button className={tool === "breath" ? "active" : ""} onClick={() => setTool("breath")}>
            Breath / Air
          </button>
        </div>
      </div>

      <div className="canvas-fill">
        <canvas
          ref={canvasRef}
          style={{ cursor: tool === "scrub" ? "pointer" : "crosshair" }}
          onPointerDown={(e) => {
            paintingRef.current = true;
            paintAt(e, tool === "scrub");
            if (tool !== "scrub") e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!paintingRef.current || tool === "scrub") return;
            paintAt(e, false);
          }}
          onPointerUp={(e) => {
            if (!paintingRef.current) return;
            paintingRef.current = false;
            if (tool !== "scrub") paintAt(e, true);
          }}
        />
      </div>
    </section>
  );
}
