import { useEffect, useRef } from 'react';

/**
 * Smooth generative singular-vector field canvas in Burgundy (Truncated) and
 * Oxford Slate Blue (Randomized) with gilded bronze harmonic threads.
 */
export function VectorFieldCanvas({
  mode,
  sharedPointer,
}: {
  mode: 'truncated' | 'randomized';
  sharedPointer?: { x: number; y: number; active: boolean };
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const pointerRef = useRef(sharedPointer);

  useEffect(() => {
    pointerRef.current = sharedPointer;
  }, [sharedPointer]);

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
      ctx.fillStyle = 'rgba(9, 9, 11, 0.05)';
      ctx.fillRect(0, 0, w, h);

      const cx = w * 0.5;
      const cy = h * 0.48;
      const ptr = pointerRef.current;
      const px = ptr?.active ? ptr.x * w : cx + Math.cos(t * 0.52) * (w * 0.27);
      const py = ptr?.active ? ptr.y * h : cy + Math.sin(t * 0.78) * (h * 0.24);

      const main = mode === 'truncated' ? 'rgba(16, 185, 129, 0.34)' : 'rgba(228, 228, 231, 0.3)';
      const gold = 'rgba(250, 250, 250, 0.14)';
      const strands = mode === 'truncated' ? 6 : 8;

      for (let i = 0; i < strands; i++) {
        const ang =
          (i / strands) * Math.PI * 2 +
          (mode === 'randomized' ? Math.sin(t * 1.7 + i * 1.3) * 0.48 : 0);
        const rx = px - cx;
        const ry = py - cy;
        const sx = cx + (rx * Math.cos(ang) - ry * Math.sin(ang)) * (0.58 + i * 0.075);
        const sy = cy + (rx * Math.sin(ang) + ry * Math.cos(ang)) * 0.58;

        ctx.beginPath();
        ctx.moveTo(cx, cy);
        const mx = cx + (sx - cx) * 0.5 + Math.sin(t * 1.05 + i) * (mode === 'randomized' ? 60 : 26);
        const my = cy + (sy - cy) * 0.5 + Math.cos(t * 1.25 + i) * (mode === 'randomized' ? 50 : 22);
        ctx.quadraticCurveTo(mx, my, sx, sy);
        ctx.strokeStyle = i % 3 === 0 ? gold : main;
        ctx.lineWidth = i === 0 ? 1.6 : 0.95;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(sx, sy, 1.7, 0, Math.PI * 2);
        ctx.fillStyle = mode === 'truncated' ? '#10B981' : '#D4D4D8';
        ctx.fill();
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
