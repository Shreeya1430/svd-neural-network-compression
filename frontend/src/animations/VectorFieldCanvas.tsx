import { useEffect, useRef } from 'react';

/**
 * Full-bleed generative singular-vector field canvas:
 * - 'truncated': strictly symmetric, ordered emerald harmonic ribbons (deterministic).
 *   Outer ribbons gently dim/fade past the rank cutoff when step >= 1.
 * - 'randomized': Gaussian-scattered silver probe rays & drifting dots that funnel
 *   into a compact sketched subspace (Y = WΩ) and snap orthogonal at QR (Q = qr(Y)).
 */
export function VectorFieldCanvas({
  mode,
  sharedPointer,
  step = 0,
  keepRatio = 0.5,
  seed = 42,
}: {
  mode: 'truncated' | 'randomized';
  sharedPointer?: { x: number; y: number; active: boolean };
  step?: number;
  keepRatio?: number;
  seed?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const pointerRef = useRef(sharedPointer);
  const stepRef = useRef(step);
  const keepRef = useRef(keepRatio);
  const seedRef = useRef(seed);

  useEffect(() => { pointerRef.current = sharedPointer; }, [sharedPointer]);
  useEffect(() => { stepRef.current = step; }, [step]);
  useEffect(() => { keepRef.current = keepRatio; }, [keepRatio]);
  useEffect(() => { seedRef.current = seed; }, [seed]);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    let w = (canvas.width = canvas.clientWidth || 640);
    let h = (canvas.height = canvas.clientHeight || 500);
    const resize = () => {
      w = canvas.width = canvas.clientWidth || 640;
      h = canvas.height = canvas.clientHeight || 500;
      ctx.fillStyle = '#09090B';
      ctx.fillRect(0, 0, w, h);
    };
    window.addEventListener('resize', resize);
    ctx.fillStyle = '#09090B';
    ctx.fillRect(0, 0, w, h);

    let t = 0;
    let raf = 0;
    const draw = () => {
      raf = requestAnimationFrame(draw);
      t += 0.013;
      ctx.fillStyle = 'rgba(9, 9, 11, 0.055)';
      ctx.fillRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.48;
      const ptr = pointerRef.current;
      const px = ptr?.active ? ptr.x * w : cx + Math.cos(t * 0.48) * (w * 0.28);
      const py = ptr?.active ? ptr.y * h : cy + Math.sin(t * 0.68) * (h * 0.23);
      const st = stepRef.current;
      const kr = Math.max(0.18, Math.min(1, keepRef.current));
      const sd = seedRef.current * 0.17;

      if (mode === 'truncated') {
        // Rigid, perfectly symmetric ordered emerald harmonic ribbons
        const strands = 10;
        const kept = st >= 1 ? Math.max(2, Math.round(strands * kr)) : strands;

        // Subtle concentric reference ring at truncation boundary
        if (st >= 1) {
          ctx.beginPath();
          ctx.arc(cx, cy, Math.min(w, h) * (0.14 + kr * 0.18), 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(16, 185, 129, 0.06)';
          ctx.setLineDash([4, 6]);
          ctx.stroke();
          ctx.setLineDash([]);
        }

        for (let i = 0; i < strands; i++) {
          const isKept = i < kept;
          const ang = (i / strands) * Math.PI * 2; // Strictly exact equal spacing!
          const scale = st >= 2 ? 0.62 + (isKept ? 0.16 : 0) : 0.62 + i * 0.045;
          const rx = (px - cx) * scale;
          const ry = (py - cy) * scale;
          const sx = cx + (rx * Math.cos(ang) - ry * Math.sin(ang));
          const sy = cy + (rx * Math.sin(ang) + ry * Math.cos(ang));

          ctx.beginPath();
          ctx.moveTo(cx, cy);
          const mx = cx + (sx - cx) * 0.5 + Math.sin(t * 0.9 + ang) * (st >= 2 ? 14 : 26);
          const my = cy + (sy - cy) * 0.5 + Math.cos(t * 0.9 + ang) * (st >= 2 ? 14 : 26);
          ctx.quadraticCurveTo(mx, my, sx, sy);
          ctx.strokeStyle = isKept
            ? i % 3 === 0
              ? 'rgba(250, 250, 250, 0.16)'
              : 'rgba(16, 185, 129, 0.36)'
            : 'rgba(113, 113, 122, 0.08)';
          ctx.lineWidth = isKept ? (i < 2 ? 1.8 : 1.05) : 0.6;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(sx, sy, isKept ? 2.0 : 1.0, 0, Math.PI * 2);
          ctx.fillStyle = isKept ? '#10B981' : 'rgba(113, 113, 122, 0.25)';
          ctx.fill();
        }
      } else {
        // Probabilistic Gaussian sketch field: drifting random probes -> converging funnel -> orthogonal QR rays
        const strands = 9;
        const funnel = st === 1 ? 0.65 : st >= 2 ? 0.85 : 1.0;

        // Faint random Gaussian probe dots Ω ~ N(0,1)
        const probeCount = st === 0 ? 10 : 5;
        for (let p = 0; p < probeCount; p++) {
          const pa = Math.sin(t * 0.8 + p * 2.13 + sd) * Math.PI * 2;
          const pr = Math.min(w, h) * (0.18 + Math.abs(Math.cos(p * 1.7 + sd + t * 0.35)) * 0.24) * funnel;
          const gx = cx + Math.cos(pa) * pr;
          const gy = cy + Math.sin(pa) * pr;
          ctx.beginPath();
          ctx.arc(gx, gy, 1.5, 0, Math.PI * 2);
          ctx.fillStyle = st === 0 ? 'rgba(250, 250, 250, 0.35)' : 'rgba(161, 161, 170, 0.2)';
          ctx.fill();
        }

        for (let i = 0; i < strands; i++) {
          // On step 2 (QR), snap cleanly toward orthogonal angles; otherwise Gaussian-jittered!
          const baseAng =
            st === 2
              ? Math.round((i / strands) * 4) * (Math.PI / 2) + t * 0.22
              : (i / strands) * Math.PI * 2 + Math.sin(t * 1.6 + i * 1.37 + sd) * 0.55;
          const rx = (px - cx) * (0.55 + (i % 3) * 0.14) * funnel;
          const ry = (py - cy) * 0.58 * funnel;
          const sx = cx + (rx * Math.cos(baseAng) - ry * Math.sin(baseAng));
          const sy = cy + (rx * Math.sin(baseAng) + ry * Math.cos(baseAng));

          ctx.beginPath();
          ctx.moveTo(cx, cy);
          const wobble = st === 2 ? 18 : 62;
          const mx = cx + (sx - cx) * 0.5 + Math.sin(t * 1.15 + i + sd) * wobble;
          const my = cy + (sy - cy) * 0.5 + Math.cos(t * 1.35 + i * 1.2 + sd) * wobble;
          ctx.quadraticCurveTo(mx, my, sx, sy);
          ctx.strokeStyle =
            st === 3 && i < 3
              ? 'rgba(16, 185, 129, 0.32)'
              : i % 3 === 0
              ? 'rgba(250, 250, 250, 0.18)'
              : 'rgba(212, 212, 216, 0.28)';
          ctx.lineWidth = i === 0 ? 1.55 : 0.9;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(sx, sy, 1.75, 0, Math.PI * 2);
          ctx.fillStyle = st === 3 && i < 3 ? '#10B981' : '#E4E4E7';
          ctx.fill();
        }
      }
    };

    if (!reduced) draw();
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', resize);
    };
  }, [mode]);

  return <canvas ref={ref} className="w-full h-full block" aria-hidden="true" />;
}
