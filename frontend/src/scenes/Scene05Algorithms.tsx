import { useEffect, useState } from 'react';
import { ArrowRight, Loader2, Pause, Play } from 'lucide-react';
import { VectorFieldCanvas } from '../animations/VectorFieldCanvas';
import { api } from '../services/api';
import { useBackend } from '../context/BackendContext';
import type { ExperimentResponse } from '../types/api';
import type { SceneId } from '../lib/scenes';

export function Scene05Algorithms({
  onNavigate,
}: {
  onNavigate: (id: SceneId) => void;
}) {
  const { online } = useBackend();
  const [ptr, setPtr] = useState({ x: 0.5, y: 0.5, active: false });
  const [step, setStep] = useState(0);
  const [autoWalk, setAutoWalk] = useState(false);

  const [layer, setLayer] = useState<'conv2' | 'fc1' | 'both'>('both');
  const [rank, setRank] = useState(20);
  const [oversampling, setOversampling] = useState(10);
  const [powerIter, setPowerIter] = useState(2);
  const [seed, setSeed] = useState(42);

  const [comparing, setComparing] = useState(false);
  const [pair, setPair] = useState<{ t: ExperimentResponse; r: ExperimentResponse } | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!autoWalk) return;
    const id = window.setInterval(() => setStep((s) => (s + 1) % 4), 1400);
    return () => window.clearInterval(id);
  }, [autoWalk]);

  const m = layer === 'conv2' ? 64 : 128;
  const n = layer === 'conv2' ? 288 : 3136;
  const lDim = Math.min(n, rank + oversampling);
  const layersPayload: ('conv2' | 'fc1')[] = layer === 'both' ? ['conv2', 'fc1'] : [layer];

  // Theoretical relative FLOP counts (deterministic thin SVD vs sketched randomized SVD)
  const truncFlops = m * n * Math.min(m, n);
  const randFlops = (2 * powerIter + 2) * m * n * lDim;
  const theoSpeed = randFlops > 0 ? truncFlops / randFlops : 1;

  const TRUNC = [
    { n: '01', t: 'Thin SVD', eq: `svd(W ∈ ℝ^${m}×${n})` },
    { n: '02', t: 'Truncate k', eq: `Keep top ${rank} triplets` },
    { n: '03', t: 'Factorize', eq: `A(${m}×${rank}), B(${rank}×${n})` },
    { n: '04', t: 'Reconstruct', eq: 'Wₖ = A·B (optimal ‖E‖_F)' },
  ];

  const RAND = [
    { n: '01', t: 'Sketch Ω', eq: `Ω ∈ ℝ^${n}×${lDim} ~ N(0,1)` },
    { n: '02', t: 'Project', eq: `Y = WΩ ∈ ℝ^${m}×${lDim}` },
    { n: '03', t: 'QR + Power', eq: `Q = qr(Y) · q=${powerIter} iters` },
    { n: '04', t: 'Small SVD', eq: `svd(QᵀW ∈ ℝ^${lDim}×${n})` },
  ];

  const compareLive = async () => {
    setComparing(true);
    setErr(null);
    try {
      const t = await api.runExperiment({
        method: 'truncated',
        target_rank: rank,
        selected_layers: layersPayload,
        oversampling,
        power_iterations: powerIter,
        seed,
        timing_repeats: 3,
      });
      const r = await api.runExperiment({
        method: 'randomized',
        target_rank: rank,
        selected_layers: layersPayload,
        oversampling,
        power_iterations: powerIter,
        seed,
        timing_repeats: 3,
      });
      setPair({ t, r });
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Comparison failed.');
    } finally {
      setComparing(false);
    }
  };

  const tMs = pair ? pair.t.decomposition_time_s * 1000 : 0;
  const rMs = pair ? pair.r.decomposition_time_s * 1000 : 0;
  const speedRatio = pair && rMs > 0 ? tMs / rMs : 0;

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
      <div className="relative h-full border-b md:border-b-0 md:border-r border-[#FAFAFA]/14 overflow-hidden flex flex-col justify-between px-6 sm:px-10 pt-16 pb-28">
        <div className="pointer-events-none absolute inset-0 opacity-50">
          <VectorFieldCanvas mode="truncated" sharedPointer={ptr} />
        </div>
        <div className="relative z-10">
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#10B981] uppercase mb-1">
            07A — Deterministic · Exact Optimal
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA]">
            TRUNCATED
            <span className="font-bodoni italic font-normal text-[#10B981] ml-2">svd</span>
          </h2>
          {pair && (
            <div className="mt-3 font-azeret text-[11px] bg-[#09090B]/90 border border-[#10B981]/50 px-3 py-2 inline-flex flex-wrap gap-3.5">
              <span>ACC <strong className="text-white">{pair.t.test_accuracy_pct.toFixed(2)}%</strong></span>
              <span>‖E‖ <strong className="text-[#10B981]">{pair.t.frobenius_error.toFixed(4)}</strong></span>
              <span>{tMs.toFixed(1)} ms</span>
            </div>
          )}
        </div>

        <div className="relative z-10 space-y-1.5 max-w-md">
          {TRUNC.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => { setAutoWalk(false); setStep(i); }}
              className={`w-full flex items-baseline justify-between px-3 py-2 border text-left font-azeret text-[10px] sm:text-[11px] transition-colors cursor-pointer bg-[#09090B]/78 backdrop-blur-[2px] ${
                step === i ? 'border-[#10B981] text-[#FAFAFA]' : 'border-[#FAFAFA]/14 text-[#A1A1AA]'
              }`}
            >
              <span><span className="text-[#10B981] mr-2">{s.n}</span>{s.t}</span>
              <span className="opacity-85 hidden sm:inline">{s.eq}</span>
            </button>
          ))}
        </div>
      </div>

      {/* RIGHT — RANDOMIZED SVD */}
      <div className="relative h-full overflow-hidden flex flex-col justify-between px-6 sm:px-10 pt-16 pb-28">
        <div className="pointer-events-none absolute inset-0 opacity-50">
          <VectorFieldCanvas mode="randomized" sharedPointer={ptr} />
        </div>
        <div className="relative z-10">
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#A1A1AA] uppercase mb-1">
            07B — Probabilistic · Sketched Subspace
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA]">
            RANDOMIZED
            <span className="font-bodoni italic font-normal text-[#A1A1AA] ml-2">svd</span>
          </h2>
          {pair && (
            <div className="mt-3 font-azeret text-[11px] bg-[#09090B]/90 border border-[#FAFAFA]/28 px-3 py-2 inline-flex flex-wrap gap-3.5">
              <span>ACC <strong className="text-white">{pair.r.test_accuracy_pct.toFixed(2)}%</strong></span>
              <span>‖E‖ <strong className="text-[#E4E4E7]">{pair.r.frobenius_error.toFixed(4)}</strong></span>
              <span>{rMs.toFixed(1)} ms</span>
            </div>
          )}
        </div>

        <div className="relative z-10 space-y-1.5 max-w-md">
          {RAND.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => { setAutoWalk(false); setStep(i); }}
              className={`w-full flex items-baseline justify-between px-3 py-2 border text-left font-azeret text-[10px] sm:text-[11px] transition-colors cursor-pointer bg-[#09090B]/78 backdrop-blur-[2px] ${
                step === i ? 'border-[#FAFAFA] text-[#FAFAFA]' : 'border-[#FAFAFA]/14 text-[#A1A1AA]'
              }`}
            >
              <span><span className="text-[#E4E4E7] mr-2">{s.n}</span>{s.t}</span>
              <span className="opacity-85 hidden sm:inline">{s.eq}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Bottom interactive hyperparameter & compare console */}
      <div className="fixed left-1/2 -translate-x-1/2 bottom-16 z-30 w-[94vw] max-w-4xl bg-[#09090B]/92 backdrop-blur-md border border-[#FAFAFA]/18 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2.5 text-[10px]">
        <div className="flex flex-wrap items-center gap-2 text-[#D4D4D8]">
          <select
            value={layer}
            onChange={(e) => setLayer(e.target.value as 'conv2' | 'fc1' | 'both')}
            className="bg-[#18181B] border border-[#FAFAFA]/20 px-2 py-1 text-[#FAFAFA] cursor-pointer"
          >
            <option value="both">conv2 + fc1</option>
            <option value="conv2">conv2 only</option>
            <option value="fc1">fc1 only</option>
          </select>
          <select
            value={rank}
            onChange={(e) => setRank(Number(e.target.value))}
            className="bg-[#18181B] border border-[#FAFAFA]/20 px-2 py-1 text-[#FAFAFA] cursor-pointer"
          >
            {[5, 10, 20, 30, 50].map((k) => <option key={k} value={k}>k = {k}</option>)}
          </select>
          <label className="inline-flex items-center gap-1">
            p={oversampling}
            <input type="range" min={0} max={25} value={oversampling} onChange={(e) => setOversampling(Number(e.target.value))} className="w-14 accent-[#10B981] cursor-pointer" />
          </label>
          <label className="inline-flex items-center gap-1">
            q={powerIter}
            <input type="range" min={0} max={5} value={powerIter} onChange={(e) => setPowerIter(Number(e.target.value))} className="w-12 accent-[#10B981] cursor-pointer" />
          </label>
          <label className="inline-flex items-center gap-1 hidden sm:inline-flex">
            seed
            <input type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))} className="w-12 bg-[#18181B] border border-[#FAFAFA]/20 px-1 py-0.5 text-white" />
          </label>
          <span className="text-[#71717A] hidden lg:inline">
            {pair
              ? `Measured: Rand ${speedRatio >= 1 ? `${speedRatio.toFixed(2)}× faster` : `${(1 / speedRatio).toFixed(2)}× slower`}`
              : `Est. sketch factor: ${theoSpeed.toFixed(2)}×`}
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setAutoWalk((w) => !w)}
            className="px-2.5 py-1.5 border border-[#FAFAFA]/22 hover:border-[#10B981] text-[#FAFAFA] inline-flex items-center gap-1 cursor-pointer"
          >
            {autoWalk ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />} Steps
          </button>
          <button
            type="button"
            disabled={!online || comparing}
            onClick={compareLive}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 bg-[#10B981] hover:bg-white text-[#09090B] font-semibold uppercase tracking-[0.1em] cursor-pointer transition-colors disabled:opacity-45"
          >
            {comparing ? <Loader2 className="h-3 w-3 animate-spin" /> : <Play className="h-3 w-3" />}
            {comparing ? 'Running…' : `Compare (k=${rank})`}
          </button>
          <button
            type="button"
            onClick={() => onNavigate('experiments')}
            className="hidden sm:inline-flex items-center gap-1 px-2.5 py-1.5 border border-[#FAFAFA]/25 hover:border-white text-[#FAFAFA] cursor-pointer"
          >
            08 · Lab <ArrowRight className="h-3 w-3" />
          </button>
        </div>
      </div>

      {err && (
        <div className="fixed left-1/2 -translate-x-1/2 top-16 z-30 bg-[#09090B] border border-[#10B981] px-3 py-1.5 font-azeret text-[10px] text-[#10B981]">
          {err}
        </div>
      )}
    </div>
  );
}
