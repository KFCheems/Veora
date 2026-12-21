import { useEffect, useRef } from "react";
import { Flame } from "lucide-react";
import type { DetectedScale, ExpressionParams, HarmonyRole, SceneActor } from "../types";

interface Props {
  actor: SceneActor;
  scale: DetectedScale;
  onUpdateExpression: (actorId: string, expr: ExpressionParams, commit: boolean) => void;
  onUpdateHarmony: (actorId: string, harmony: HarmonyRole, gainDb?: number) => void;
  onTriggerNote: (freqHz: number | null) => void;
}

const SYNTH_KEYS: { note: string; key: string; hz: number }[] = [
  { note: "C", key: "A", hz: 261.63 },
  { note: "D", key: "S", hz: 293.66 },
  { note: "E", key: "D", hz: 329.63 },
  { note: "F", key: "F", hz: 349.23 },
  { note: "G", key: "G", hz: 392.0 },
  { note: "A", key: "H", hz: 440.0 },
  { note: "B", key: "J", hz: 493.88 },
  { note: "C5", key: "K", hz: 523.25 },
];

const HARMONY_CHIPS: { label: string; role: HarmonyRole }[] = [
  { label: "Lead", role: { kind: "lead" } },
  { label: "+3rd", role: { kind: "diatonic_third_up" } },
  { label: "-3rd", role: { kind: "diatonic_third_down" } },
  { label: "+5th", role: { kind: "diatonic_fifth_up" } },
  { label: "-8va", role: { kind: "octave_down" } },
  { label: "+8va", role: { kind: "octave_up" } },
  { label: "Whisper", role: { kind: "whisper_double" } },
];

export function GlottalExpressionPad({
  actor,
  scale,
  onUpdateExpression,
  onUpdateHarmony,
  onTriggerNote,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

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

    // 4-quadrant glottal atmosphere map
    const grad = ctx.createLinearGradient(0, h, w, 0);
    grad.addColorStop(0, "rgba(112, 165, 250, 0.16)");
    grad.addColorStop(0.5, "rgba(12, 16, 24, 0.88)");
    grad.addColorStop(1, "rgba(232, 100, 124, 0.24)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(154,178,214,0.12)";
    ctx.beginPath();
    ctx.moveTo(w * 0.5, 0);
    ctx.lineTo(w * 0.5, h);
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    ctx.fillStyle = "rgba(170,185,208,0.6)";
    ctx.font = "9px JetBrains Mono, monospace";
    ctx.textAlign = "center";
    ctx.fillText("BELT / CRY", w * 0.5, 11);
    ctx.fillText("WHISPER / SOFT", w * 0.5, h - 5);
    ctx.textAlign = "left";
    ctx.fillText("CHEST", 5, h * 0.5 - 4);
    ctx.textAlign = "right";
    ctx.fillText("BRIGHT", w - 5, h * 0.5 - 4);

    // Map body (-1..1 => right..left) -> x, tension (-1..1 => bottom..top) -> y
    const px = ((1 - actor.expression.body) * 0.5) * (w - 20) + 10;
    const py = ((1 - actor.expression.tension) * 0.5) * (h - 20) + 10;

    ctx.beginPath();
    ctx.arc(px, py, 14, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(232, 100, 124, 0.24)";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(px, py, 6, 0, Math.PI * 2);
    ctx.fillStyle = actor.color;
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }, [actor.expression, actor.color]);

  const applyPtr = (e: React.PointerEvent<HTMLCanvasElement>, commit: boolean) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = Math.max(0, Math.min(1, (e.clientX - rect.left - 10) / Math.max(1, rect.width - 20)));
    const ny = Math.max(0, Math.min(1, (e.clientY - rect.top - 10) / Math.max(1, rect.height - 20)));
    const body = 1 - nx * 2; // left=+1 chest, right=-1 bright
    const tension = 1 - ny * 2; // top=+1 cry/belt, bottom=-1 whisper
    onUpdateExpression(actor.actor_id, { ...actor.expression, body, tension }, commit);
  };

  return (
    <section className="obs-card">
      <div className="obs-card-head">
        <div className="obs-card-title">
          <Flame size={12} color="#e8647c" />
          Glottal Sculpture · {actor.name}
        </div>
        <span className="obs-tag amber">Key {scale.label}</span>
      </div>

      <div className="expr-row">
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "100%", borderRadius: 6, border: "1px solid var(--hairline)", cursor: "crosshair" }}
          onPointerDown={(e) => {
            draggingRef.current = true;
            applyPtr(e, false);
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) return;
            applyPtr(e, false);
          }}
          onPointerUp={(e) => {
            if (!draggingRef.current) return;
            draggingRef.current = false;
            applyPtr(e, true);
          }}
        />

        <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 6, overflow: "hidden" }}>
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, color: "var(--ink-secondary)" }}>
              <span>Breath / Air</span>
              <span className="mono">{Math.round(actor.expression.breath * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={actor.expression.breath}
              onChange={(e) =>
                onUpdateExpression(actor.actor_id, { ...actor.expression, breath: Number(e.target.value) }, false)
              }
            />
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, color: "var(--ink-secondary)" }}>
              <span>Warmth</span>
              <span className="mono">{Math.round(actor.expression.warmth * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={actor.expression.warmth}
              onChange={(e) =>
                onUpdateExpression(actor.actor_id, { ...actor.expression, warmth: Number(e.target.value) }, false)
              }
            />
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, color: "var(--ink-secondary)" }}>
              <span>Presence Gain</span>
              <span className="mono">{actor.gain_db.toFixed(1)} dB</span>
            </div>
            <input
              type="range"
              min={-18}
              max={6}
              step={0.5}
              value={actor.gain_db}
              onChange={(e) =>
                onUpdateHarmony(actor.actor_id, actor.harmony, Number(e.target.value))
              }
            />
          </div>

          <div className="harmony-grid">
            {HARMONY_CHIPS.map((c) => {
              const active = c.role.kind === actor.harmony.kind;
              return (
                <button
                  key={c.label}
                  className={active ? "pill-active" : ""}
                  style={{ padding: "2px 6px", fontSize: 10 }}
                  onClick={() => onUpdateHarmony(actor.actor_id, c.role)}
                >
                  {c.label}
                </button>
              );
            })}
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(8, 1fr)", gap: 2 }}>
            {SYNTH_KEYS.map((sk) => (
              <button
                key={sk.key}
                style={{ padding: "3px 0", justifyContent: "center", fontSize: 9.5 }}
                title={`实时发声 ${sk.note} (键盘 ${sk.key})`}
                onPointerDown={() => onTriggerNote(sk.hz)}
                onPointerUp={() => onTriggerNote(null)}
                onPointerLeave={() => onTriggerNote(null)}
              >
                {sk.note}
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
