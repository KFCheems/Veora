import { useEffect, useRef } from "react";
import { Download, Sparkles, Upload } from "lucide-react";
import type { LivingScene, SceneActor } from "../types";

interface Props {
  scene: LivingScene;
  actor: SceneActor;
  onMoveTimbre: (actorId: string, x: number, y: number, commit: boolean) => void;
  onForgeVoiceStar: () => void;
  onImportVvoiceStar: () => void;
  onExportVvoiceStar: (starId: string, starName: string) => void;
}

export function VoiceConstellationCanvas({
  scene,
  actor,
  onMoveTimbre,
  onForgeVoiceStar,
  onImportVvoiceStar,
  onExportVvoiceStar,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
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

          const g = ctx.createRadialGradient(w * 0.65, h * 0.35, 10, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
          g.addColorStop(0, "rgba(155, 123, 247, 0.14)");
          g.addColorStop(0.55, "rgba(12, 18, 29, 0.6)");
          g.addColorStop(1, "rgba(6, 8, 13, 0.96)");
          ctx.fillStyle = g;
          ctx.fillRect(0, 0, w, h);

          ctx.strokeStyle = "rgba(154,178,214,0.08)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(w * 0.5, 12);
          ctx.lineTo(w * 0.5, h - 14);
          ctx.moveTo(12, h * 0.5);
          ctx.lineTo(w - 12, h * 0.5);
          ctx.stroke();

          ctx.fillStyle = "rgba(154,167,189,0.5)";
          ctx.font = "9.5px JetBrains Mono, monospace";
          ctx.textAlign = "left";
          ctx.fillText("DARK", 10, h * 0.5 - 5);
          ctx.textAlign = "right";
          ctx.fillText("CRYSTAL", w - 10, h * 0.5 - 5);
          ctx.textAlign = "center";
          ctx.fillText("HIGH REGISTER", w * 0.5, 14);
          ctx.fillText("LOW REGISTER", w * 0.5, h - 6);

          const toPx = (nx: number, ny: number) => ({
            x: 22 + nx * (w - 44),
            y: h - 22 - ny * (h - 44),
          });
          const orbPt = toPx(actor.timbre_x, actor.timbre_y);

          for (const sw of actor.star_weights) {
            const star = scene.stars.find((s) => s.star_id === sw.star_id);
            if (!star) continue;
            const sp = toPx(star.x, star.y);
            ctx.beginPath();
            ctx.moveTo(orbPt.x, orbPt.y);
            ctx.lineTo(sp.x, sp.y);
            ctx.strokeStyle = star.color;
            ctx.globalAlpha = Math.min(0.9, 0.16 + sw.weight * 0.8);
            ctx.lineWidth = 1 + sw.weight * 3.8;
            ctx.stroke();
            ctx.globalAlpha = 1;
          }

          for (const star of scene.stars) {
            const sp = toPx(star.x, star.y);
            const wt = actor.star_weights.find((wItem) => wItem.star_id === star.star_id)?.weight ?? 0;
            const r = star.kind === "distilled_neural" ? 9 : star.kind === "imported_capsule" ? 8.5 : 6;
            const halo = ctx.createRadialGradient(sp.x, sp.y, 1, sp.x, sp.y, r * 3.2);
            halo.addColorStop(0, star.color);
            halo.addColorStop(1, "rgba(0,0,0,0)");
            ctx.globalAlpha = 0.25 + wt * 0.55;
            ctx.fillStyle = halo;
            ctx.beginPath();
            ctx.arc(sp.x, sp.y, r * 3.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.globalAlpha = 1;

            ctx.fillStyle = star.color;
            ctx.beginPath();
            ctx.arc(sp.x, sp.y, r, 0, Math.PI * 2);
            ctx.fill();
            if (star.kind !== "archetype") {
              ctx.strokeStyle = "#ffffff";
              ctx.lineWidth = 1.4;
              ctx.stroke();
            }

            ctx.fillStyle = wt > 0.12 ? "#f2f6fc" : "rgba(170,185,208,0.72)";
            ctx.font = wt > 0.12 ? "600 10.5px Inter, sans-serif" : "10px Inter, sans-serif";
            ctx.textAlign = "center";
            const pct = wt >= 0.04 ? ` ${Math.round(wt * 100)}%` : "";
            ctx.fillText(`${star.name}${pct}`, sp.x, sp.y - r - 5);
          }

          ctx.beginPath();
          ctx.arc(orbPt.x, orbPt.y, 11, 0, Math.PI * 2);
          ctx.fillStyle = actor.color;
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.fillStyle = "#06090d";
          ctx.font = "700 8px JetBrains Mono, monospace";
          ctx.textAlign = "center";
          ctx.fillText("DNA", orbPt.x, orbPt.y + 3);
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [scene.stars, actor]);

  const ptrToNorm = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0.02, Math.min(0.98, (e.clientX - rect.left - 22) / Math.max(1, rect.width - 44))),
      y: Math.max(0.02, Math.min(0.98, 1 - (e.clientY - rect.top - 22) / Math.max(1, rect.height - 44))),
    };
  };

  const primaryStar =
    scene.stars.find((s) => s.star_id === actor.star_weights[0]?.star_id) ?? scene.stars[0];

  return (
    <section className="obs-card">
      <div className="obs-card-head">
        <div className="obs-card-title">
          <Sparkles size={12} color="#9b7bf7" />
          Voice DNA Constellation
        </div>
        <div style={{ display: "flex", gap: 4 }}>
          <button className="pill-active" onClick={onForgeVoiceStar} title="用任意干声/音频在 1 秒内纯原生蒸馏训练 ~62KB .vvoice 神经音色 DNA">
            <Sparkles size={11} /> 锻造 DNA
          </button>
          <button onClick={onImportVvoiceStar} title="导入便携 .vvoice 神经音色胶囊">
            <Upload size={11} /> .vvoice
          </button>
        </div>
      </div>

      <div className="canvas-fill">
        <canvas
          ref={canvasRef}
          style={{ cursor: "crosshair" }}
          onPointerDown={(e) => {
            draggingRef.current = true;
            const p = ptrToNorm(e);
            onMoveTimbre(actor.actor_id, p.x, p.y, false);
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!draggingRef.current) return;
            const p = ptrToNorm(e);
            onMoveTimbre(actor.actor_id, p.x, p.y, false);
          }}
          onPointerUp={(e) => {
            if (!draggingRef.current) return;
            draggingRef.current = false;
            const p = ptrToNorm(e);
            onMoveTimbre(actor.actor_id, p.x, p.y, true);
          }}
        />
      </div>

      <div className="const-footer" style={{ justifyContent: "space-between" }}>
        <span className="mono" style={{ fontSize: 10, color: "var(--ink-secondary)" }}>
          {primaryStar
            ? `${primaryStar.name} · ${(primaryStar.capsule_bytes / 1024).toFixed(0)} KB · vib ${primaryStar.natural_vibrato_hz.toFixed(1)}Hz`
            : "拖拽光球融合多重声线"}
        </span>
        {primaryStar && (
          <button
            onClick={() => onExportVvoiceStar(primaryStar.star_id, primaryStar.name)}
            title="导出当前主导星为便携 .vvoice 神经胶囊"
          >
            <Download size={10} /> 导出胶囊
          </button>
        )}
      </div>
    </section>
  );
}
