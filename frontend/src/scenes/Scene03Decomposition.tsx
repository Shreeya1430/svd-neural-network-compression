import { useEffect, useState } from 'react';
import { ArrowRight, Pause, Play } from 'lucide-react';
import { VectorFieldCanvas } from '../animations/VectorFieldCanvas';
import { useLabState } from '../context/LabStateContext';
import type { LayerMatrixResponse } from '../types/api';
import type { SceneId } from '../lib/scenes';

const ROLES = {
  U: {
    sym: 'U',
    title: 'Left Singular Vectors',
    color: '#10B981',
    text: 'Orthonormal basis spanning output directions. Keeping only k columns trims every row projection to the top-k learned output features.',
  },
  S: {
    sym: 'Σ',
    title: 'Singular Values',
    color: '#E4E4E7',
    text: 'Ordered diagonal weights σ₁ ≥ σ₂ ≥ … ≥ σᵣ ≥ 0. Truncating the tail drops tiny low-energy modes while preserving dominant structure.',
  },
  VT: {
    sym: 'Vᵀ',
    title: 'Right Singular Vectors',
    color: '#A1A1AA',
    text: 'Orthonormal basis spanning input directions. Each retained row maps incoming activations onto its matching latent mode.',
  },
  AB: {
    sym: 'A·B',
    title: 'Deployed Low-Rank Factors',
    color: '#10B981',
    text: 'PyTorch absorbs Σₖ into A = UₖΣₖ and stores B = Vₖᵀ, replacing one dense m×n layer with two thin matrices totaling k(m + n) parameters.',
  },
} as const;

export function Scene03Decomposition({
  matrixData,
  onNavigate,
}: {
  matrixData: LayerMatrixResponse | null;
  onNavigate: (id: SceneId) => void;
}) {
  const { selectedLayer, setSelectedLayer } = useLabState();
  const [split, setSplit] = useState(0.92);
  const [focus, setFocus] = useState<'U' | 'S' | 'VT' | 'AB'>('S');
  const [factorMode, setFactorMode] = useState<'triple' | 'ab'>('triple');
  const [rank, setRank] = useState(20);
  const [animating, setAnimating] = useState(false);
  const [ptr, setPtr] = useState({ x: 0.5, y: 0.5, active: false });

  const m = matrixData?.matrix_shape[0] ?? (selectedLayer === 'conv2' ? 64 : 128);
  const n = matrixData?.matrix_shape[1] ?? (selectedLayer === 'conv2' ? 288 : 3136);
  const r = Math.min(m, n);
  const k = Math.min(rank, r);

  useEffect(() => {
    if (rank > r) setRank(Math.min(20, r));
  }, [r, rank]);

  useEffect(() => {
    if (!animating) return;
    let dir = split > 0.5 ? -1 : 1;
    let cur = split;
    const id = window.setInterval(() => {
      cur += dir * 0.04;
      if (cur >= 1) { cur = 1; dir = -1; }
      if (cur <= 0) { cur = 0; dir = 1; }
      setSplit(cur);
    }, 30);
    return () => window.clearInterval(id);
  }, [animating]); // eslint-disable-line react-hooks/exhaustive-deps

  const dx = split * (typeof window !== 'undefined' && window.innerWidth < 640 ? 54 : 145);
  const info = ROLES[focus];

  const origP = m * n;
  const compP = k * (m + n);
  const cr = compP > 0 ? origP / compP : Infinity;
  const breakEven = origP / (m + n);
  const keepPct = (k / r) * 100;

  return (
    <div
      className="relative w-full h-full bg-[#09090B] overflow-hidden flex flex-col justify-between pt-16 pb-20 px-6 sm:px-10"
      onPointerMove={(e) =>
        setPtr({ x: e.clientX / window.innerWidth, y: e.clientY / window.innerHeight, active: true })
      }
      onPointerLeave={() => setPtr((p) => ({ ...p, active: false }))}
    >
      {/* Full-screen Weave-Silk generative field behind slabs */}
      <div className="pointer-events-none absolute inset-0 opacity-45">
        <VectorFieldCanvas mode="truncated" sharedPointer={ptr} />
      </div>

      {/* Top control header */}
      <div className="relative z-10 flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="font-azeret text-[9px] tracking-[0.22em] text-[#10B981] uppercase">
            05 — Algebraic Separation
          </span>
          <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA] mt-0.5">
            {factorMode === 'triple' ? (
              <>
                W <span className="font-bodoni italic font-normal text-[#A1A1AA]">≈</span>{' '}
                <span className="font-bodoni italic font-normal text-[#10B981]">U<sub>k</sub></span>{' '}
                <span className="font-bodoni font-normal text-[#E4E4E7]">Σ<sub>k</sub></span>{' '}
                <span className="font-bodoni italic font-normal text-[#A1A1AA]">V<sub>k</sub>ᵀ</span>
              </>
            ) : (
              <>
                W<sub>k</sub> <span className="font-bodoni italic font-normal text-[#A1A1AA]">=</span>{' '}
                <span className="font-bodoni italic font-normal text-[#10B981]">A</span>{' '}
                <span className="font-bodoni italic font-normal text-[#E4E4E7]">B</span>
              </>
            )}
          </h2>
        </div>

        {/* Interactive controls bar */}
        <div className="flex flex-wrap items-center gap-2 text-xs text-[#FAFAFA]">
          <div className="flex border border-[#FAFAFA]/20 bg-[#09090B]/85">
            {(['conv2', 'fc1'] as const).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => setSelectedLayer(l)}
                className={`px-2.5 py-1.5 cursor-pointer transition-colors ${
                  selectedLayer === l ? 'bg-[#10B981] text-[#09090B] font-semibold' : 'text-[#D4D4D8]'
                }`}
              >
                {l}
              </button>
            ))}
          </div>

          <div className="flex border border-[#FAFAFA]/20 bg-[#09090B]/85">
            <button
              type="button"
              onClick={() => { setFactorMode('triple'); setFocus('S'); }}
              className={`px-2.5 py-1.5 cursor-pointer transition-colors ${
                factorMode === 'triple' ? 'bg-[#FAFAFA] text-[#09090B] font-medium' : 'text-[#D4D4D8]'
              }`}
            >
              U Σ Vᵀ
            </button>
            <button
              type="button"
              onClick={() => { setFactorMode('ab'); setFocus('AB'); }}
              className={`px-2.5 py-1.5 cursor-pointer transition-colors ${
                factorMode === 'ab' ? 'bg-[#FAFAFA] text-[#09090B] font-medium' : 'text-[#D4D4D8]'
              }`}
            >
              Fold A · B
            </button>
          </div>

          <button
            type="button"
            onClick={() => setAnimating((a) => !a)}
            className="inline-flex items-center gap-1.5 border border-[#FAFAFA]/25 bg-[#09090B]/85 px-3 py-1.5 hover:border-[#10B981] cursor-pointer text-[11px]"
          >
            {animating ? <Pause className="h-3 w-3 text-[#10B981]" /> : <Play className="h-3 w-3 text-[#10B981]" />}
            {animating ? 'Pause' : 'Animate'}
          </button>
        </div>
      </div>

      {/* Center interactive factor slabs showing LIVE rank-k slicing! */}
      <div className="relative z-10 flex-1 flex flex-col items-center justify-center gap-6">
        {factorMode === 'triple' ? (
          <div className="relative flex items-center justify-center">
            {/* U slab (vertical slice shows kept k columns!) */}
            <button
              type="button"
              onClick={() => setFocus('U')}
              style={{ transform: `translateX(${-dx}px)` }}
              className={`relative overflow-hidden transition-all duration-200 cursor-pointer flex flex-col items-center justify-center border-2 w-24 sm:w-40 h-44 sm:h-68 bg-[#09090B]/85 ${
                focus === 'U' ? 'border-[#10B981]' : 'border-[#10B981]/40 opacity-75 hover:opacity-100'
              }`}
            >
              <div
                className="absolute inset-y-0 left-0 bg-[#10B981]/24 border-r border-[#10B981]"
                style={{ width: `${keepPct}%` }}
              />
              <span className="relative font-bodoni italic text-5xl sm:text-7xl text-[#10B981]">U</span>
              <span className="relative font-azeret text-[10px] text-[#FAFAFA] mt-2">
                {m} × <strong className="text-[#10B981]">{k}</strong>
                <span className="text-[#71717A]">/{r}</span>
              </span>
            </button>

            {/* Σ slab (diagonal corner shows kept k×k energy!) */}
            <button
              type="button"
              onClick={() => setFocus('S')}
              className={`relative overflow-hidden z-10 transition-all duration-200 cursor-pointer flex flex-col items-center justify-center border-2 w-28 sm:w-44 h-28 sm:h-44 bg-[#09090B]/92 mx-2 ${
                focus === 'S' ? 'border-[#E4E4E7]' : 'border-[#E4E4E7]/40 opacity-75 hover:opacity-100'
              }`}
            >
              <div
                className="absolute top-0 left-0 bg-[#E4E4E7]/18 border-r border-b border-[#E4E4E7]/70"
                style={{ width: `${keepPct}%`, height: `${keepPct}%` }}
              />
              <span className="relative font-bodoni text-5xl sm:text-7xl text-[#E4E4E7]">Σ</span>
              <span className="relative font-azeret text-[10px] text-[#FAFAFA] mt-1">
                <strong className="text-[#10B981]">{k}</strong> × <strong className="text-[#10B981]">{k}</strong>
              </span>
            </button>

            {/* Vᵀ slab (horizontal slice shows kept k rows!) */}
            <button
              type="button"
              onClick={() => setFocus('VT')}
              style={{ transform: `translateX(${dx}px)` }}
              className={`relative overflow-hidden transition-all duration-200 cursor-pointer flex flex-col items-center justify-center border-2 w-36 sm:w-64 h-24 sm:h-36 bg-[#09090B]/85 ${
                focus === 'VT' ? 'border-[#A1A1AA]' : 'border-[#A1A1AA]/40 opacity-75 hover:opacity-100'
              }`}
            >
              <div
                className="absolute inset-x-0 top-0 bg-[#A1A1AA]/24 border-b border-[#FAFAFA]/70"
                style={{ height: `${keepPct}%` }}
              />
              <span className="relative font-bodoni italic text-5xl sm:text-7xl text-[#E4E4E7]">Vᵀ</span>
              <span className="relative font-azeret text-[10px] text-[#FAFAFA] mt-1">
                <strong className="text-[#10B981]">{k}</strong>
                <span className="text-[#71717A]">/{r}</span> × {n}
              </span>
            </button>
          </div>
        ) : (
          /* Folded A = UₖΣₖ and B = Vₖᵀ deployed two-matrix form */
          <div className="relative flex items-center justify-center gap-4 sm:gap-8">
            <button
              type="button"
              onClick={() => setFocus('AB')}
              style={{ transform: `translateX(${-dx * 0.45}px)` }}
              className="border-2 border-[#10B981] bg-[#10B981]/16 w-28 sm:w-44 h-44 sm:h-64 flex flex-col items-center justify-center cursor-pointer"
            >
              <span className="font-bodoni italic text-6xl text-[#10B981]">A</span>
              <span className="text-[11px] text-[#D4D4D8] mt-1">UₖΣₖ</span>
              <span className="text-xs text-white mt-2 font-medium">{m} × {k}</span>
              <span className="text-[10px] text-[#A1A1AA]">{(m * k).toLocaleString()} params</span>
            </button>
            <span className="text-3xl text-[#A1A1AA]">×</span>
            <button
              type="button"
              onClick={() => setFocus('AB')}
              style={{ transform: `translateX(${dx * 0.45}px)` }}
              className="border-2 border-[#E4E4E7] bg-[#E4E4E7]/12 w-40 sm:w-72 h-24 sm:h-36 flex flex-col items-center justify-center cursor-pointer"
            >
              <span className="font-bodoni italic text-6xl text-[#FAFAFA]">B</span>
              <span className="text-[11px] text-[#D4D4D8] mt-0.5">Vₖᵀ</span>
              <span className="text-xs text-white mt-1.5 font-medium">{k} × {n}</span>
              <span className="text-[10px] text-[#A1A1AA]">{(k * n).toLocaleString()} params</span>
            </button>
          </div>
        )}

        {/* Dual interactive scrubbers: Rank k slice + Separation */}
        <div className="w-full max-w-2xl grid grid-cols-1 sm:grid-cols-2 gap-4 bg-[#09090B]/85 border border-[#FAFAFA]/16 p-3.5 text-xs">
          <div>
            <div className="flex justify-between mb-1">
              <span className="text-[#A1A1AA] uppercase text-[10px]">Retained Rank k</span>
              <span className="text-white">
                <strong className="text-[#10B981]">k = {k}</strong> / {r} ({cr.toFixed(2)}×)
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={r}
              value={k}
              onChange={(e) => setRank(Number(e.target.value))}
              className="w-full accent-[#10B981] cursor-pointer"
            />
            <div className="flex justify-between text-[9px] text-[#71717A] mt-1">
              <span>{compP.toLocaleString()} params</span>
              <span>Break-even k* = {breakEven.toFixed(1)}</span>
            </div>
          </div>
          <div>
            <div className="flex justify-between mb-1">
              <span className="text-[#A1A1AA] uppercase text-[10px]">Factor Separation</span>
              <span className="text-[#D4D4D8]">{Math.round(split * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={split}
              onChange={(e) => {
                setAnimating(false);
                setSplit(Number(e.target.value));
              }}
              className="w-full accent-[#E4E4E7] cursor-pointer"
            />
            <div className="flex justify-between text-[9px] text-[#71717A] mt-1">
              <span>Merged W</span>
              <span>Original: {origP.toLocaleString()} params</span>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom commentary line */}
      <div className="relative z-10 flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-t border-[#FAFAFA]/14 pt-3.5">
        <div className="max-w-2xl">
          <div className="font-azeret text-[10px] uppercase tracking-[0.18em]" style={{ color: info.color }}>
            {info.sym} — {info.title} · click any slab to inspect
          </div>
          <p className="font-bodoni italic text-base sm:text-lg text-[#FAFAFA] mt-0.5 leading-snug">
            {info.text}
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('compression')}
          className="inline-flex items-center gap-2 px-4 py-2 bg-[#059669] hover:bg-white hover:text-[#09090B] text-white font-azeret text-[10px] tracking-[0.18em] uppercase cursor-pointer transition-colors shrink-0"
        >
          <span>06 · Compress Rank k</span>
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
