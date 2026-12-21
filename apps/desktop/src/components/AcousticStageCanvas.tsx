import { useEffect, useRef, useState } from "react";
import { Orbit, Plus, Trash2, Volume2, VolumeX } from "lucide-react";
import {
  harmonyLabel,
  VENUE_PRESETS,
  type AcousticVenueParams,
  type ChoreographyMode,
  type HarmonyRole,
  type LivingScene,
  type SceneActor,
  type SceneMeterSnapshot,
  type StagePosition,
  type VenuePreset,
} from "../types";

interface Props {
  scene: LivingScene;
  meter: SceneMeterSnapshot;
  selectedActorId: string;
  onSelectActor: (id: string) => void;
  onMoveActor: (id: string, pos: StagePosition, commit: boolean) => void;
  onCycleChoreography: (id: string, mode: ChoreographyMode) => void;
  onChangeVenue: (venue: AcousticVenueParams) => void;
  onSummonActor: (harmony: HarmonyRole, name: string) => void;
  onRemoveActor: (id: string) => void;
  onToggleMute: (id: string, muted: boolean) => void;
}

const CHOREO_CYCLE: ChoreographyMode[] = ["static", "slow_orbit", "breathing_sway", "chorus_surge"];
const CHOREO_LABELS: Record<ChoreographyMode, string> = {
  static: "Static",
  slow_orbit: "Orbit",
  breathing_sway: "Sway",
  chorus_surge: "Surge",
};

const SUMMON_OPTIONS: { label: string; harmony: HarmonyRole }[] = [
  { label: "+3rd 和声", harmony: { kind: "diatonic_third_up" } },
  { label: "-3rd 和声", harmony: { kind: "diatonic_third_down" } },
  { label: "+5th 和声", harmony: { kind: "diatonic_fifth_up" } },
  { label: "-8va 低影", harmony: { kind: "octave_down" } },
  { label: "+8va 空灵", harmony: { kind: "octave_up" } },
  { label: "气声贴耳影", harmony: { kind: "whisper_double" } },
];

export function AcousticStageCanvas({
  scene,
  meter,
  selectedActorId,
  onSelectActor,
  onMoveActor,
  onCycleChoreography,
  onChangeVenue,
  onSummonActor,
  onRemoveActor,
  onToggleMute,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef<string | null>(null);
  const [popoverOpen, setPopoverOpen] = useState(false);

  const stageToCanvas = (pos: StagePosition, w: number, h: number) => {
    // Listener at bottom-center; forward stage depth (y: 0.35..6.0 m) stretches upward with perspective.
    const cx = w * 0.5;
    const listenerY = h * 0.87;
    const maxY = 5.5;
    const depthNorm = Math.min(1, Math.max(0, (pos.y - 0.2) / maxY));
    const py = listenerY - depthNorm * (h * 0.72);
    const persp = 1.0 - depthNorm * 0.28;
    const px = cx + (pos.x / 4.2) * (w * 0.42) * persp;
    return { x: px, y: py - pos.z * 14, persp };
  };

  const canvasToStage = (px: number, py: number, w: number, h: number, zKeep: number): StagePosition => {
    const cx = w * 0.5;
    const listenerY = h * 0.87;
    const depthNorm = Math.min(1, Math.max(0, (listenerY - (py + zKeep * 14)) / (h * 0.72)));
    const y = 0.2 + depthNorm * 5.5;
    const persp = 1.0 - depthNorm * 0.28;
    const x = ((px - cx) / ((w * 0.42) * persp)) * 4.2;
    return {
      x: Math.max(-5.5, Math.min(5.5, x)),
      y: Math.max(0.35, Math.min(7.5, y)),
      z: zKeep,
    };
  };

  useEffect(() => {
    let raf = 0;
    const draw = (time: number) => {
      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const rect = canvas.getBoundingClientRect();
        if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
          canvas.width = Math.round(rect.width * dpr);
          canvas.height = Math.round(rect.height * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          const w = rect.width;
          const h = rect.height;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.clearRect(0, 0, w, h);

          // Venue architectural atmosphere gradient
          const refl = 1 - scene.venue.wall_absorption;
          const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.55, Math.max(w, h) * 0.7);
          bg.addColorStop(0, `rgba(70, 214, 201, ${0.04 + refl * 0.08})`);
          bg.addColorStop(0.55, "rgba(18, 25, 39, 0.35)");
          bg.addColorStop(1, "rgba(6, 8, 13, 0.92)");
          ctx.fillStyle = bg;
          ctx.fillRect(0, 0, w, h);

          // Perspective room walls
          const padX = Math.max(24, w * 0.08);
          const backW = w * 0.52 * (0.75 + Math.min(0.4, scene.venue.room_width_m / 60));
          const topY = h * 0.11;
          const botY = h * 0.93;
          ctx.strokeStyle = `rgba(140, 175, 225, ${0.14 + refl * 0.2})`;
          ctx.lineWidth = 1;
          ctx.beginPath();
          // Floor trapezoid
          ctx.moveTo(w * 0.5 - backW * 0.5, topY);
          ctx.lineTo(w * 0.5 + backW * 0.5, topY);
          ctx.lineTo(w - padX, botY);
          ctx.lineTo(padX, botY);
          ctx.closePath();
          ctx.stroke();

          // Concentric acoustic distance rings around listener
          const listenerX = w * 0.5;
          const listenerY = h * 0.87;
          ctx.strokeStyle = "rgba(140, 175, 225, 0.09)";
          ctx.setLineDash([4, 6]);
          for (let r = 1; r <= 4; r++) {
            const ry = r * (h * 0.17);
            const rx = ry * 1.45;
            ctx.beginPath();
            ctx.ellipse(listenerX, listenerY, rx, ry * 0.88, 0, Math.PI, Math.PI * 2);
            ctx.stroke();
          }
          ctx.setLineDash([]);

          // Listener Binaural Head Icon
          ctx.fillStyle = "#162030";
          ctx.strokeStyle = "rgba(70, 214, 201, 0.55)";
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(listenerX, listenerY, 10, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          // Binaural ears
          ctx.beginPath();
          ctx.arc(listenerX - 11, listenerY, 3, 0, Math.PI * 2);
          ctx.arc(listenerX + 11, listenerY, 3, 0, Math.PI * 2);
          ctx.fillStyle = "#46d6c9";
          ctx.fill();
          ctx.fillStyle = "rgba(154, 167, 189, 0.72)";
          ctx.font = "10px JetBrains Mono, monospace";
          ctx.textAlign = "center";
          ctx.fillText("YOU · BINAURAL", listenerX, listenerY + 21);

          // Image-source early reflection beams from selected actor
          const sel = scene.actors.find((a) => a.actor_id === selectedActorId) ?? scene.actors[0];
          if (sel) {
            const sp = stageToCanvas(sel.position, w, h);
            const wallHits = [
              { x: padX + (w * 0.5 - backW * 0.5 - padX) * 0.55, y: (topY + botY) * 0.45 },
              { x: w - padX - (w - padX - (w * 0.5 + backW * 0.5)) * 0.55, y: (topY + botY) * 0.45 },
              { x: sp.x * 0.65 + w * 0.175, y: topY },
            ];
            ctx.strokeStyle = `rgba(70, 214, 201, ${0.08 + refl * 0.22})`;
            ctx.lineWidth = 1;
            ctx.setLineDash([3, 4]);
            for (const hit of wallHits) {
              ctx.beginPath();
              ctx.moveTo(sp.x, sp.y);
              ctx.lineTo(hit.x, hit.y);
              ctx.lineTo(listenerX, listenerY);
              ctx.stroke();
            }
            ctx.setLineDash([]);
          }

          // Render every Vocal Actor Orb at live choreographed coordinates + expanding wavefront rings
          const pulseBase = (time * 0.001) % 1;
          for (const actor of scene.actors) {
            const tel = meter.actors.find((t) => t.actor_id === actor.actor_id);
            const rms = tel?.rms_level ?? 0;
            const isNeural = tel?.is_neural_active ?? false;
            const livePos: StagePosition =
              tel && meter.is_playing
                ? { x: tel.live_x, y: tel.live_y, z: tel.live_z }
                : actor.position;
            const pt = stageToCanvas(livePos, w, h);
            const anchorPt = stageToCanvas(actor.position, w, h);
            const isSelected = actor.actor_id === selectedActorId;
            const baseR = (15 + (isSelected ? 4 : 0)) * (0.78 + 0.22 * pt.persp);

            // Subtle orbital trajectory dashed ring when autonomous choreography is active
            if (actor.choreography !== "static") {
              ctx.save();
              ctx.strokeStyle = actor.color;
              ctx.globalAlpha = 0.22;
              ctx.setLineDash([2, 4]);
              ctx.beginPath();
              ctx.ellipse(anchorPt.x, anchorPt.y, 26, 14, 0, 0, Math.PI * 2);
              ctx.stroke();
              ctx.restore();
            }

            // Live expanding acoustic wavefront ripples
            if (!actor.muted && rms > 0.006) {
              for (let k = 0; k < 2; k++) {
                const ph = (pulseBase + k * 0.5) % 1;
                const wr = baseR + ph * (28 + rms * 90);
                ctx.beginPath();
                ctx.arc(pt.x, pt.y, wr, 0, Math.PI * 2);
                ctx.strokeStyle = actor.color;
                ctx.globalAlpha = (1 - ph) * Math.min(0.65, rms * 2.2);
                ctx.lineWidth = 1.6;
                ctx.stroke();
                ctx.globalAlpha = 1;
              }
            }

            // Direct line to listener
            ctx.beginPath();
            ctx.moveTo(pt.x, pt.y);
            ctx.lineTo(listenerX, listenerY);
            ctx.strokeStyle = isSelected ? "rgba(255,255,255,0.18)" : "rgba(255,255,255,0.06)";
            ctx.lineWidth = isSelected ? 1.2 : 0.8;
            ctx.stroke();

            // Crystallization ring (% of neural tiles ready)
            const totalTiles = Math.max(1, actor.tiles.length);
            const doneTiles = actor.tiles.filter((t) => t.status === "neural_crystallized").length;
            const pct = doneTiles / totalTiles;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, baseR + 5, -Math.PI / 2, -Math.PI / 2 + pct * Math.PI * 2);
            ctx.strokeStyle = isNeural ? "#46d6c9" : "#f0a34b";
            ctx.lineWidth = 2.4;
            ctx.stroke();

            // Orb glow body
            const grad = ctx.createRadialGradient(
              pt.x - baseR * 0.25,
              pt.y - baseR * 0.3,
              2,
              pt.x,
              pt.y,
              baseR * 1.4
            );
            grad.addColorStop(0, actor.muted ? "#4a5363" : "#ffffff");
            grad.addColorStop(0.38, actor.muted ? "#2f3745" : actor.color);
            grad.addColorStop(1, "rgba(7,9,13,0.1)");
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, baseR, 0, Math.PI * 2);
            ctx.fill();

            if (isSelected) {
              ctx.strokeStyle = "#ffffff";
              ctx.lineWidth = 1.6;
              ctx.stroke();
            }

            // Label & distance readout
            const dist = Math.hypot(actor.position.x, actor.position.y, actor.position.z);
            ctx.fillStyle = actor.muted ? "#687386" : "#eef2f8";
            ctx.font = "600 11px Inter, sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(`${actor.name} · ${harmonyLabel(actor.harmony)}`, pt.x, pt.y - baseR - 11);
            ctx.fillStyle = "rgba(154,167,189,0.75)";
            ctx.font = "10px JetBrains Mono, monospace";
            ctx.fillText(
              `${dist.toFixed(1)}m · ${isNeural ? "NEURAL" : "LIVE"}`,
              pt.x,
              pt.y + baseR + 15
            );
          }

          // Venue spec overlay
          ctx.textAlign = "left";
          ctx.fillStyle = "rgba(154, 167, 189, 0.72)";
          ctx.font = "10.5px JetBrains Mono, monospace";
          ctx.fillText(
            `${scene.venue.room_width_m.toFixed(0)}×${scene.venue.room_depth_m.toFixed(0)}×${scene.venue.room_height_m.toFixed(0)}m  ·  RT60 ${scene.venue.decay_seconds.toFixed(2)}s  ·  6-Wall Raytraced`,
            12,
            20
          );
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [scene, meter, selectedActorId]);

  const hitTestActor = (clientX: number, clientY: number): SceneActor | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    for (let i = scene.actors.length - 1; i >= 0; i--) {
      const a = scene.actors[i];
      const pt = stageToCanvas(a.position, rect.width, rect.height);
      if (Math.hypot(px - pt.x, py - pt.y) <= 26) {
        return a;
      }
    }
    return null;
  };

  return (
    <section className="obs-card">
      <div className="obs-card-head">
        <div className="obs-card-title">
          3D Acoustic Stage
          <span className="obs-tag cyan">{scene.scale.label}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div className="obs-seg">
            {(Object.keys(VENUE_PRESETS) as VenuePreset[]).map((key) => (
              <button
                key={key}
                className={scene.venue.preset === key ? "active" : ""}
                title={VENUE_PRESETS[key].desc}
                onClick={() => onChangeVenue(VENUE_PRESETS[key].params)}
              >
                {VENUE_PRESETS[key].label}
              </button>
            ))}
          </div>
          <button
            className="cta-cyan"
            onClick={() => setPopoverOpen((v) => !v)}
            disabled={scene.actors.length >= 8}
          >
            <Plus size={12} /> 召唤声部
          </button>
        </div>
      </div>

      {popoverOpen && (
        <div className="summon-popover">
          {SUMMON_OPTIONS.map((opt) => (
            <button
              key={opt.label}
              onClick={() => {
                onSummonActor(opt.harmony, opt.label);
                setPopoverOpen(false);
              }}
            >
              {opt.label}
            </button>
          ))}
        </div>
      )}

      <div className="canvas-fill">
        <canvas
          ref={canvasRef}
          style={{ cursor: draggingRef.current ? "grabbing" : "grab" }}
          onPointerDown={(e) => {
            const hit = hitTestActor(e.clientX, e.clientY);
            if (hit) {
              draggingRef.current = hit.actor_id;
              onSelectActor(hit.actor_id);
              e.currentTarget.setPointerCapture(e.pointerId);
            }
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const actor = scene.actors.find((a) => a.actor_id === draggingRef.current);
            if (!actor) return;
            const pos = canvasToStage(
              e.clientX - rect.left,
              e.clientY - rect.top,
              rect.width,
              rect.height,
              actor.position.z
            );
            onMoveActor(actor.actor_id, pos, false);
          }}
          onPointerUp={(e) => {
            if (!draggingRef.current) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const actor = scene.actors.find((a) => a.actor_id === draggingRef.current);
            if (actor) {
              const pos = canvasToStage(
                e.clientX - rect.left,
                e.clientY - rect.top,
                rect.width,
                rect.height,
                actor.position.z
              );
              onMoveActor(actor.actor_id, pos, true);
            }
            draggingRef.current = null;
          }}
          onWheel={(e) => {
            const actor = scene.actors.find((a) => a.actor_id === selectedActorId);
            if (!actor) return;
            e.preventDefault();
            const nz = Math.max(-1.5, Math.min(4.0, actor.position.z - Math.sign(e.deltaY) * 0.2));
            onMoveActor(actor.actor_id, { ...actor.position, z: nz }, true);
          }}
        />
      </div>

      <div className="actor-strip">
        {scene.actors.map((a) => (
          <div
            key={a.actor_id}
            className={`actor-chip ${a.actor_id === selectedActorId ? "selected" : ""}`}
            onClick={() => onSelectActor(a.actor_id)}
          >
            <span className="actor-dot" style={{ background: a.color }} />
            <span>{a.name}</span>
            <span className="mono" style={{ color: "var(--ink-muted)", fontSize: 10 }}>
              {harmonyLabel(a.harmony)}
            </span>
            <button
              style={{ padding: "1px 4px", border: "1px solid var(--hairline)", borderRadius: 4, background: "transparent", fontSize: 9.5 }}
              onClick={(ev) => {
                ev.stopPropagation();
                const idx = CHOREO_CYCLE.indexOf(a.choreography ?? "static");
                onCycleChoreography(a.actor_id, CHOREO_CYCLE[(idx + 1) % CHOREO_CYCLE.length]);
              }}
              title="切换舞台自动走位编排 (Static / Orbit / Sway / Surge)"
            >
              <Orbit size={10} color={a.choreography !== "static" ? "#46d6c9" : "#7c889c"} />
              {CHOREO_LABELS[a.choreography ?? "static"]}
            </button>
            <button
              style={{ padding: "1px 3px", border: "none", background: "transparent" }}
              onClick={(ev) => {
                ev.stopPropagation();
                onToggleMute(a.actor_id, !a.muted);
              }}
              title={a.muted ? "取消静音" : "静音"}
            >
              {a.muted ? <VolumeX size={11} color="#ef5b5b" /> : <Volume2 size={11} />}
            </button>
            {scene.actors.length > 1 && (
              <button
                style={{ padding: "1px 3px", border: "none", background: "transparent" }}
                onClick={(ev) => {
                  ev.stopPropagation();
                  onRemoveActor(a.actor_id);
                }}
                title="移除声部"
              >
                <Trash2 size={10} color="#6d788b" />
              </button>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
