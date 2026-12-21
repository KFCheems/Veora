import { useEffect, useRef, useState } from "react";
import { Search, Sparkles, Upload } from "lucide-react";
import type { LivingScene, SceneActor } from "../types";

interface Props {
  scene: LivingScene;
  actor: SceneActor;
  onMoveTimbre: (actorId: string, x: number, y: number, commit: boolean) => void;
  onAddReferenceStar: () => void;
  onImportModelStar: () => void;
  onResolveCharacterStar: (query: string) => void;
}

export function VoiceConstellationCanvas({
  scene,
  actor,
  onMoveTimbre,
  onAddReferenceStar,
  onImportModelStar,
  onResolveCharacterStar,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);
  const [query, setQuery] = useState("");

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

          // Deep nebula backdrop
          const g = ctx.createRadialGradient(w * 0.65, h * 0.35, 10, w * 0.5, h * 0.5, Math.max(w, h) * 0.72);
          g.addColorStop(0, "rgba(155, 123, 247, 0.14)");
          g.addColorStop(0.55, "rgba(12, 18, 29, 0.6)");
          g.addColorStop(1, "rgba(6, 8, 13, 0.96)");
          ctx.fillStyle = g;
          ctx.fillRect(0, 0, w, h);

          // Subtle coordinate axes (Brightness X / Register Y)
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

          // Weighted gravitational energy tethers from Actor Orb to active Stars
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

          // Render every Voice Star node
          for (const star of scene.stars) {
            const sp = toPx(star.x, star.y);
            const wt = actor.star_weights.find((wItem) => wItem.star_id === star.star_id)?.weight ?? 0;
            const r = star.kind === "rvc_model" ? 9 : star.kind === "reference" ? 8 : 6;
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
            if (star.kind === "rvc_model") {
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

          // Render draggable Actor Identity Orb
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
          ctx.fillText("ID", orbPt.x, orbPt.y + 3);
        }
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [scene.stars, actor]);

  const ptrToNorm = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const nx = (e.clientX - rect.left - 22) / Math.max(1, rect.width - 44);
    const ny = 1 - (e.clientY - rect.top - 22) / Math.max(1, rect.height - 44);
    return {
      x: Math.max(0.02, Math.min(0.98, nx)),
      y: Math.max(0.02, Math.min(0.98, ny)),
    };
  };

  return (
    <section className="obs-card">
      <div className="obs-card-head">
        <div className="obs-card-title">
          <Sparkles size={12} color="#9b7bf7" />
          Voice Constellation
        </div>
        <div style={{ display: "flex", gap: 4 }}>
          <button onClick={onAddReferenceStar} title="导入参考干声为星节点">
            <Upload size={11} /> 干声星
          </button>
          <button onClick={onImportModelStar} title="导入 RVC v2 .pth 为神经星">
            <Upload size={11} /> .pth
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

      <div className="const-footer">
        <input
          type="text"
          style={{ flex: 1 }}
          placeholder="召唤角色星 (kkr / kasumi / hf://...)"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && query.trim()) {
              onResolveCharacterStar(query.trim());
              setQuery("");
            }
          }}
        />
        <button
          className="pill-active"
          onClick={() => {
            if (query.trim()) {
              onResolveCharacterStar(query.trim());
              setQuery("");
            }
          }}
        >
          <Search size={11} /> 召唤
        </button>
      </div>
    </section>
  );
}
