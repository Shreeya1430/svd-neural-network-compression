import { useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { VectorFieldCanvas } from '../animations/VectorFieldCanvas';
import type { LayerMatrixResponse } from '../types/api';
import type { SceneId } from '../lib/scenes';

const ROLES = {
  U: {
    sym: 'U',
    title: 'Left Singular Vectors',
    color: '#10B981',
    text: 'Orthonormal basis spanning output directions. Each column captures an independent feature pattern emitted by the layer.',
  },
  S: {
    sym: 'Σ',
    title: 'Singular Values',
    color: '#E4E4E7',
    text: 'Ordered diagonal energy weights σ₁ ≥ σ₂ ≥ … ≥ σᵣ ≥ 0. Large entries dominate the layer; tiny tail entries can be discarded.',
  },
  VT: {
    sym: 'Vᵀ',
    title: 'Right Singular Vectors',
    color: '#A1A1AA',
    text: 'Orthonormal basis spanning input directions. Each row specifies which combination of incoming activations excites mode i.',
  },
} as const;

export function Scene03Decomposition({
  matrixData,
  onNavigate,
}: {
  matrixData: LayerMatrixResponse | null;
  onNavigate: (id: SceneId) => void;
}) {
  const [split, setSplit] = useState(0.92);
  const [focus, setFocus] = useState<'U' | 'S' | 'VT'>('S');
  const [ptr, setPtr] = useState({ x: 0.5, y: 0.5, active: false });

  const m = matrixData?.matrix_shape[0] ?? 128;
  const n = matrixData?.matrix_shape[1] ?? 3136;
  const r = Math.min(m, n);
  const dx = split * (typeof window !== 'undefined' && window.innerWidth < 640 ? 64 : 155);
  const info = ROLES[focus];

  return (
    <div
      className="relative w-full h-full bg-[#09090B] overflow-hidden flex flex-col justify-between pt-16 pb-20 px-6 sm:px-10"
      onPointerMove={(e) =>
        setPtr({ x: e.clientX / window.innerWidth, y: e.clientY / window.innerHeight, active: true })
      }
      onPointerLeave={() => setPtr((p) => ({ ...p, active: false }))}
    >
      {/* Full-screen Weave-Silk generative field behind slabs */}
      <div className="pointer-events-none absolute inset-0 opacity-50">
        <VectorFieldCanvas mode="truncated" sharedPointer={ptr} />
      </div>

      {/* Minimal top caption */}
      <div className="relative z-10 flex flex-wrap items-baseline justify-between gap-4">
        <div>
          <span className="font-azeret text-[9px] tracking-[0.22em] text-[#E4E4E7] uppercase">
            05 — Algebraic Separation
          </span>
          <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA] mt-1">
            W <span className="font-bodoni italic font-normal text-[#A1A1AA]">=</span>{' '}
            <span className="font-bodoni italic font-normal text-[#10B981]">U</span>{' '}
            <span className="font-bodoni font-normal text-[#E4E4E7]">Σ</span>{' '}
            <span className="font-bodoni italic font-normal text-[#A1A1AA]">Vᵀ</span>
          </h2>
        </div>

        <div className="w-64 sm:w-80 flex items-center gap-4 text-[#FAFAFA]">
          <button
            type="button"
            onClick={() => setSplit((v) => (v > 0.4 ? 0 : 1))}
            className="font-azeret text-[9px] tracking-[0.16em] uppercase border border-[#FAFAFA]/25 px-2.5 py-1.5 hover:border-[#10B981] cursor-pointer shrink-0"
          >
            {split > 0.4 ? 'MERGE' : 'SPLIT'}
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={split}
            onChange={(e) => setSplit(Number(e.target.value))}
            className="inst-slider"
            aria-label="Factor separation amount"
          />
        </div>
      </div>

      {/* Monumental centered interactive factor slabs */}
      <div className="relative z-10 flex-1 flex items-center justify-center">
        <div className="relative flex items-center justify-center">
          <button
            type="button"
            onClick={() => setFocus('U')}
            style={{ transform: `translateX(${-dx}px)` }}
            className={`transition-all duration-200 cursor-pointer flex flex-col items-center justify-center border-2 w-24 sm:w-36 h-48 sm:h-72 bg-[#09090B]/80 backdrop-blur-[2px] ${
              focus === 'U' ? 'border-[#10B981] opacity-100' : 'border-[#10B981]/40 opacity-65 hover:opacity-100'
            }`}
          >
            <span className="font-bodoni italic text-5xl sm:text-7xl text-[#10B981]">U</span>
            <span className="font-azeret text-[10px] text-[#FAFAFA] mt-3">{m} × {r}</span>
          </button>

          <button
            type="button"
            onClick={() => setFocus('S')}
            className={`z-10 transition-all duration-200 cursor-pointer flex flex-col items-center justify-center border-2 w-28 sm:w-44 h-28 sm:h-44 bg-[#09090B]/92 mx-2 ${
              focus === 'S' ? 'border-[#E4E4E7] opacity-100' : 'border-[#E4E4E7]/40 opacity-65 hover:opacity-100'
            }`}
          >
            <span className="font-bodoni text-5xl sm:text-7xl text-[#E4E4E7]">Σ</span>
            <span className="font-azeret text-[10px] text-[#FAFAFA] mt-2">{r} × {r}</span>
            <svg viewBox="0 0 60 16" className="w-14 h-4 mt-1.5">
              <line x1="6" y1="2" x2="54" y2="14" stroke="#E4E4E7" strokeWidth="2" strokeDasharray="4 3" />
            </svg>
          </button>

          <button
            type="button"
            onClick={() => setFocus('VT')}
            style={{ transform: `translateX(${dx}px)` }}
            className={`transition-all duration-200 cursor-pointer flex flex-col items-center justify-center border-2 w-36 sm:w-60 h-24 sm:h-36 bg-[#09090B]/80 backdrop-blur-[2px] ${
              focus === 'VT' ? 'border-[#A1A1AA] opacity-100' : 'border-[#A1A1AA]/40 opacity-65 hover:opacity-100'
            }`}
          >
            <span className="font-bodoni italic text-5xl sm:text-7xl text-[#A1A1AA]">Vᵀ</span>
            <span className="font-azeret text-[10px] text-[#FAFAFA] mt-2">{r} × {n}</span>
          </button>
        </div>
      </div>

      {/* Bottom single architectural commentary line */}
      <div className="relative z-10 flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-t border-[#FAFAFA]/14 pt-4">
        <div className="max-w-2xl">
          <div className="font-azeret text-[10px] uppercase tracking-[0.18em]" style={{ color: info.color }}>
            {info.sym} — {info.title} · click any slab to inspect
          </div>
          <p className="font-bodoni italic text-lg sm:text-xl text-[#FAFAFA] mt-1 leading-snug">
            {info.text}
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('compression')}
          className="inline-flex items-center gap-2 px-4 py-2 bg-[#E4E4E7] hover:bg-[#FAFAFA] text-[#09090B] font-azeret text-[10px] tracking-[0.18em] uppercase cursor-pointer transition-colors shrink-0"
        >
          <span>COMPRESS RANK k</span>
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
