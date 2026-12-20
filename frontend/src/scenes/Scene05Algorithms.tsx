import { useState } from 'react';
import { ArrowRight, Loader2, Play } from 'lucide-react';
import { VectorFieldCanvas } from '../animations/VectorFieldCanvas';
import { api } from '../services/api';
import { useBackend } from '../context/BackendContext';
import type { ExperimentResponse } from '../types/api';
import type { SceneId } from '../lib/scenes';

const TRUNC = [
  { n: '01', t: 'Thin SVD', eq: 'U, Σ, Vᵀ = svd(W)' },
  { n: '02', t: 'Truncate k', eq: 'Uₖ, Σₖ, Vₖᵀ' },
  { n: '03', t: 'Factorize', eq: 'A = UₖΣₖ,  B = Vₖᵀ' },
  { n: '04', t: 'Reconstruct', eq: 'Wₖ = A·B  (exact optimal)' },
];

const RAND = [
  { n: '01', t: 'Sketch Ω', eq: 'Ω ~ N(0,1),  l = k+p' },
  { n: '02', t: 'Project', eq: 'Y = W·Ω ∈ ℝᵐˣˡ' },
  { n: '03', t: 'QR + Power', eq: 'Q = qr(Y) · q iter' },
  { n: '04', t: 'Small SVD', eq: 'svd(QᵀW) → U = QÛ' },
];

export function Scene05Algorithms({
  onNavigate,
}: {
  onNavigate: (id: SceneId) => void;
}) {
  const { online } = useBackend();
  const [ptr, setPtr] = useState({ x: 0.5, y: 0.5, active: false });
  const [tIdx, setTIdx] = useState(0);
  const [rIdx, setRIdx] = useState(0);

  const [comparing, setComparing] = useState(false);
  const [pair, setPair] = useState<{ t: ExperimentResponse; r: ExperimentResponse } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  // Genuine side-by-side Python comparison on conv2+fc1 at k=20
  const compareLive = async () => {
    setComparing(true);
    setErr(null);
    try {
      const t = await api.runExperiment({
        method: 'truncated',
        target_rank: 20,
        selected_layers: ['conv2', 'fc1'],
        oversampling: 10,
        power_iterations: 2,
        seed: 42,
        timing_repeats: 3,
      });
      const r = await api.runExperiment({
        method: 'randomized',
        target_rank: 20,
        selected_layers: ['conv2', 'fc1'],
        oversampling: 10,
        power_iterations: 2,
        seed: 42,
        timing_repeats: 3,
      });
      setPair({ t, r });
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Comparison failed.');
    } finally {
      setComparing(false);
    }
  };

  return (
    <div
      className="relative w-full h-full bg-[#09090B] overflow-hidden grid grid-cols-1 md:grid-cols-2"
      onPointerMove={(e) => {
        const halfW = window.innerWidth / 2;
        const localX = e.clientX < halfW ? e.clientX / halfW : (e.clientX - halfW) / halfW;
        setPtr({ x: localX, y: e.clientY / window.innerHeight, active: true });
      }}
      onPointerLeave={() => setPtr((p) => ({ ...p, active: false }))}
    >
      {/* LEFT — TRUNCATED SVD */}
      <div className="relative h-full border-b md:border-b-0 md:border-r border-[#FAFAFA]/14 overflow-hidden flex flex-col justify-between px-6 sm:px-10 pt-16 pb-20">
        <div className="pointer-events-none absolute inset-0 opacity-60">
          <VectorFieldCanvas mode="truncated" sharedPointer={ptr} />
        </div>
        <div className="relative z-10">
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#10B981] uppercase mb-1.5">
            07A — Deterministic · Exact Optimal
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA]">
            TRUNCATED
            <span className="font-bodoni italic font-normal text-[#10B981] ml-2">svd</span>
          </h2>
          {pair && (
            <div className="mt-3 font-azeret text-[11px] bg-[#09090B]/85 border border-[#10B981]/50 px-3 py-2 inline-flex gap-4">
              <span>ACC <strong className="text-[#FAFAFA]">{pair.t.test_accuracy_pct.toFixed(2)}%</strong></span>
              <span>‖E‖ <strong className="text-[#10B981]">{pair.t.frobenius_error.toFixed(4)}</strong></span>
              <span>{(pair.t.decomposition_time_s * 1000).toFixed(1)} ms</span>
            </div>
          )}
        </div>

        <div className="relative z-10 space-y-1.5 max-w-md">
          {TRUNC.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => setTIdx(i)}
              className={`w-full flex items-baseline justify-between px-3 py-2 border text-left font-azeret text-[10px] sm:text-[11px] transition-colors cursor-pointer bg-[#09090B]/70 backdrop-blur-[2px] ${
                tIdx === i ? 'border-[#10B981] text-[#FAFAFA]' : 'border-[#FAFAFA]/14 text-[#A1A1AA]'
              }`}
            >
              <span><span className="text-[#10B981] mr-2">{s.n}</span>{s.t}</span>
              <span className="opacity-85 hidden sm:inline">{s.eq}</span>
            </button>
          ))}
        </div>
      </div>

      {/* RIGHT — RANDOMIZED SVD */}
      <div className="relative h-full overflow-hidden flex flex-col justify-between px-6 sm:px-10 pt-16 pb-20">
        <div className="pointer-events-none absolute inset-0 opacity-60">
          <VectorFieldCanvas mode="randomized" sharedPointer={ptr} />
        </div>
        <div className="relative z-10">
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#A1A1AA] uppercase mb-1.5">
            07B — Probabilistic · Sketched Subspace
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA]">
            RANDOMIZED
            <span className="font-bodoni italic font-normal text-[#A1A1AA] ml-2">svd</span>
          </h2>
          {pair && (
            <div className="mt-3 font-azeret text-[11px] bg-[#09090B]/85 border border-[#3F3F46]/70 px-3 py-2 inline-flex gap-4">
              <span>ACC <strong className="text-[#FAFAFA]">{pair.r.test_accuracy_pct.toFixed(2)}%</strong></span>
              <span>‖E‖ <strong className="text-[#A1A1AA]">{pair.r.frobenius_error.toFixed(4)}</strong></span>
              <span>{(pair.r.decomposition_time_s * 1000).toFixed(1)} ms</span>
            </div>
          )}
        </div>

        <div className="relative z-10 space-y-1.5 max-w-md">
          {RAND.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => setRIdx(i)}
              className={`w-full flex items-baseline justify-between px-3 py-2 border text-left font-azeret text-[10px] sm:text-[11px] transition-colors cursor-pointer bg-[#09090B]/70 backdrop-blur-[2px] ${
                rIdx === i ? 'border-[#3F3F46] text-[#FAFAFA]' : 'border-[#FAFAFA]/14 text-[#A1A1AA]'
              }`}
            >
              <span><span className="text-[#A1A1AA] mr-2">{s.n}</span>{s.t}</span>
              <span className="opacity-85 hidden sm:inline">{s.eq}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Center meridian live-compare & jump controls */}
      <div className="fixed left-1/2 -translate-x-1/2 bottom-16 z-30 flex items-center gap-2 whitespace-nowrap">
        <button
          type="button"
          disabled={!online || comparing}
          onClick={compareLive}
          className="inline-flex items-center gap-2 px-4 py-2 bg-[#10B981] hover:bg-[#FAFAFA] hover:text-[#09090B] text-[#FAFAFA] font-azeret text-[9px] sm:text-[10px] tracking-[0.16em] uppercase cursor-pointer transition-colors disabled:opacity-45"
        >
          {comparing ? <Loader2 className="h-3 w-3 animate-spin" /> : <Play className="h-3 w-3" />}
          {comparing ? 'RUNNING BOTH…' : 'COMPARE LIVE (k=20)'}
        </button>
        <button
          type="button"
          onClick={() => onNavigate('experiments')}
          className="hidden sm:inline-flex items-center gap-1.5 px-4 py-2 border border-[#FAFAFA]/30 bg-[#09090B]/85 hover:border-[#FAFAFA] text-[#FAFAFA] font-azeret text-[10px] tracking-[0.16em] uppercase cursor-pointer transition-colors"
        >
          FULL LAB <ArrowRight className="h-3 w-3" />
        </button>
      </div>
      {err && (
        <div className="fixed left-1/2 -translate-x-1/2 top-16 z-30 bg-[#09090B] border border-[#10B981] px-3 py-1.5 font-azeret text-[10px] text-[#10B981]">
          {err}
        </div>
      )}
    </div>
  );
}
