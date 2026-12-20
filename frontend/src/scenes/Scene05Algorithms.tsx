import { useEffect, useState } from 'react';
import { ArrowRight, Dices, Loader2, Pause, Play } from 'lucide-react';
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
    const id = window.setInterval(() => setStep((s) => (s + 1) % 4), 2200);
    return () => window.clearInterval(id);
  }, [autoWalk]);

  const m = layer === 'conv2' ? 64 : 128;
  const n = layer === 'conv2' ? 288 : 3136;
  const maxR = Math.min(m, n);
  const lDim = Math.min(n, rank + oversampling);
  const keepRatio = rank / maxR;
  const layersPayload: ('conv2' | 'fc1')[] = layer === 'both' ? ['conv2', 'fc1'] : [layer];

  const truncFlops = m * n * maxR;
  const randFlops = (2 * powerIter + 2) * m * n * lDim;
  const theoSpeed = randFlops > 0 ? truncFlops / randFlops : 1;

  const TRUNC = [
    {
      n: '01',
      t: 'Full Thin SVD',
      eq: `U, Σ, Vᵀ = svd(W)`,
      big: `W (${m}×${n}) → U · Σ · Vᵀ`,
      why: `Decomposes the entire ${m}×${n} matrix deterministically to discover all ${maxR} ordered singular modes.`,
    },
    {
      n: '02',
      t: 'Truncate at k',
      eq: `Slice top ${rank} of ${maxR}`,
      big: `Uₖ (${m}×${rank}) · Σₖ · Vₖᵀ`,
      why: `Slices cleanly after mode σ${rank}, discarding the ${maxR - rank} smallest outer ribbons (watch them dim behind).`,
    },
    {
      n: '03',
      t: 'Factorize A · B',
      eq: `A = UₖΣₖ,  B = Vₖᵀ`,
      big: `A (${m}×${rank})  ×  B (${rank}×${n})`,
      why: `Absorbs Σₖ into A so the layer only needs ${(rank * (m + n)).toLocaleString()} weights instead of ${(m * n).toLocaleString()}.`,
    },
    {
      n: '04',
      t: 'Reconstruct Wₖ',
      eq: `Wₖ = A · B`,
      big: `Optimal ‖W − Wₖ‖F`,
      why: `Exact same result every run — mathematically guaranteed smallest possible Frobenius error at rank k=${rank}.`,
    },
  ];

  const RAND = [
    {
      n: '01',
      t: 'Random Sketch Ω',
      eq: `Ω ~ N(0,1)  (${n}×${lDim})`,
      big: `Ω ∈ ℝ^${n}×${lDim}  (seed ${seed})`,
      why: `Generates random Gaussian probe vectors (drifting dots) with oversampling buffer p=${oversampling} — no SVD yet.`,
    },
    {
      n: '02',
      t: 'Project Subspace',
      eq: `Y = W · Ω  (${m}×${lDim})`,
      big: `W (${m}×${n}) → Y (${m}×${lDim})`,
      why: `Compresses W into a narrow ${m}×${lDim} sketch capturing its dominant range (watch the field funnel inward).`,
    },
    {
      n: '03',
      t: 'QR + Power Iters',
      eq: `Q = qr(Y) · q=${powerIter}`,
      big: `Q ∈ ℝ^${m}×${lDim}  (orthonormal)`,
      why: `Orthogonalizes Y into clean right-angle basis rays Q and runs q=${powerIter} power iterations to sharpen singular decay.`,
    },
    {
      n: '04',
      t: 'Small Reduced SVD',
      eq: `svd(QᵀW) → U = QÛ`,
      big: `svd(${lDim}×${n}) → top k=${rank}`,
      why: `Only decomposes a tiny ${lDim}×${n} matrix, projects back via U = QÛ, and trims the ${oversampling} buffer columns.`,
    },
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
      {/* LEFT — TRUNCATED SVD (Full-bleed ordered emerald Weave-Silk canvas) */}
      <div className="relative h-full border-b md:border-b-0 md:border-r border-[#FAFAFA]/16 overflow-hidden flex flex-col justify-between px-6 sm:px-10 pt-16 pb-28">
        <div className="pointer-events-none absolute inset-0 opacity-75">
          <VectorFieldCanvas
            mode="truncated"
            sharedPointer={ptr}
            step={step}
            keepRatio={keepRatio}
          />
        </div>
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-[#09090B]/55 via-transparent to-[#09090B]/75" />

        <div className="relative z-10">
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#10B981] uppercase mb-1">
            07A — Deterministic · Exact Optimal
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA]">
            TRUNCATED
            <span className="font-bodoni italic font-normal text-[#10B981] ml-2">svd</span>
          </h2>
          {pair && (
            <div className="mt-3 font-azeret text-[11px] bg-[#09090B]/85 border border-[#10B981]/50 px-3 py-1.5 inline-flex gap-4">
              <span>ACC <strong className="text-white">{pair.t.test_accuracy_pct.toFixed(2)}%</strong></span>
              <span>‖E‖ <strong className="text-[#10B981]">{pair.t.frobenius_error.toFixed(4)}</strong></span>
              <span>{tMs.toFixed(1)} ms</span>
            </div>
          )}
        </div>

        {/* Open floating active-step spotlight — NO generic box! */}
        <div className="relative z-10 my-auto max-w-md py-4">
          <div className="text-[10px] uppercase tracking-[0.18em] text-[#10B981] mb-1.5">
            Step {TRUNC[step].n} · {TRUNC[step].t}
          </div>
          <div className="font-heading text-2xl sm:text-4xl text-[#FAFAFA] tracking-tight leading-tight drop-shadow-[0_2px_12px_rgba(9,9,11,0.95)]">
            {TRUNC[step].big}
          </div>
          <p className="mt-2.5 text-xs sm:text-sm text-[#E4E4E7] leading-relaxed drop-shadow-[0_2px_10px_rgba(9,9,11,0.95)]">
            {TRUNC[step].why}
          </p>
        </div>

        <div className="relative z-10 space-y-1.5 max-w-md">
          {TRUNC.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => { setAutoWalk(false); setStep(i); }}
              className={`w-full flex items-baseline justify-between px-3 py-1.5 border text-left font-azeret text-[10px] sm:text-[11px] transition-colors cursor-pointer bg-[#09090B]/70 backdrop-blur-[2px] ${
                step === i ? 'border-[#10B981] text-[#FAFAFA]' : 'border-[#FAFAFA]/14 text-[#A1A1AA] hover:border-[#10B981]/50'
              }`}
            >
              <span><span className="text-[#10B981] mr-2">{s.n}</span>{s.t}</span>
              <span className="opacity-85 hidden sm:inline">{s.eq}</span>
            </button>
          ))}
        </div>
      </div>

      {/* RIGHT — RANDOMIZED SVD (Full-bleed Gaussian-scattered silver Weave-Silk canvas) */}
      <div className="relative h-full overflow-hidden flex flex-col justify-between px-6 sm:px-10 pt-16 pb-28">
        <div className="pointer-events-none absolute inset-0 opacity-75">
          <VectorFieldCanvas
            mode="randomized"
            sharedPointer={ptr}
            step={step}
            keepRatio={keepRatio}
            seed={seed}
          />
        </div>
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-[#09090B]/55 via-transparent to-[#09090B]/75" />

        <div className="relative z-10 flex items-start justify-between gap-3">
          <div>
            <div className="font-azeret text-[9px] tracking-[0.22em] text-[#D4D4D8] uppercase mb-1">
              07B — Probabilistic · Sketched Subspace
            </div>
            <h2 className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.04em] text-[#FAFAFA]">
              RANDOMIZED
              <span className="font-bodoni italic font-normal text-[#A1A1AA] ml-2">svd</span>
            </h2>
            {pair && (
              <div className="mt-3 font-azeret text-[11px] bg-[#09090B]/85 border border-[#FAFAFA]/30 px-3 py-1.5 inline-flex gap-4">
                <span>ACC <strong className="text-white">{pair.r.test_accuracy_pct.toFixed(2)}%</strong></span>
                <span>‖E‖ <strong className="text-[#E4E4E7]">{pair.r.frobenius_error.toFixed(4)}</strong></span>
                <span>{rMs.toFixed(1)} ms</span>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => setSeed((s) => (s + 17) % 9999)}
            className="mt-1 px-2.5 py-1.5 border border-[#FAFAFA]/25 bg-[#09090B]/75 hover:border-[#FAFAFA] text-[#E4E4E7] text-[10px] inline-flex items-center gap-1.5 cursor-pointer shrink-0 transition-colors"
            title="Reshuffle random Gaussian matrix Ω"
          >
            <Dices className="h-3 w-3" /> Re-roll Ω
          </button>
        </div>

        {/* Open floating active-step spotlight — NO generic box! */}
        <div className="relative z-10 my-auto max-w-md py-4">
          <div className="text-[10px] uppercase tracking-[0.18em] text-[#D4D4D8] mb-1.5">
            Step {RAND[step].n} · {RAND[step].t}
          </div>
          <div className="font-heading text-2xl sm:text-4xl text-[#FAFAFA] tracking-tight leading-tight drop-shadow-[0_2px_12px_rgba(9,9,11,0.95)]">
            {RAND[step].big}
          </div>
          <p className="mt-2.5 text-xs sm:text-sm text-[#D4D4D8] leading-relaxed drop-shadow-[0_2px_10px_rgba(9,9,11,0.95)]">
            {RAND[step].why}
          </p>
        </div>

        <div className="relative z-10 space-y-1.5 max-w-md">
          {RAND.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => { setAutoWalk(false); setStep(i); }}
              className={`w-full flex items-baseline justify-between px-3 py-1.5 border text-left font-azeret text-[10px] sm:text-[11px] transition-colors cursor-pointer bg-[#09090B]/70 backdrop-blur-[2px] ${
                step === i ? 'border-[#FAFAFA] text-[#FAFAFA]' : 'border-[#FAFAFA]/14 text-[#A1A1AA] hover:border-[#FAFAFA]/45'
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
          <span className="text-[#A1A1AA] hidden lg:inline">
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
