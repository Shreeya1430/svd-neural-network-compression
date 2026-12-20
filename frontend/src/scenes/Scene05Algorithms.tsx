import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Dices, Loader2, Lock, Pause, Play } from 'lucide-react';
import { api } from '../services/api';
import { useBackend } from '../context/BackendContext';
import type { ExperimentResponse } from '../types/api';
import type { SceneId } from '../lib/scenes';

/** Deterministic PRNG strictly for visualizing Gaussian sketch Ω pattern from seed */
function seededRand(seed: number): () => number {
  let s = (seed * 1664525 + 1013904223) >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/** Custom visual diagram for 07A: Deterministic Full-Matrix Truncated SVD */
function TruncatedDiagram({
  step,
  m,
  n,
  rank,
}: {
  step: number;
  m: number;
  n: number;
  rank: number;
}) {
  const maxR = Math.min(m, n);
  const keepRatio = Math.max(0.14, Math.min(0.92, rank / maxR));
  const bars = 12;
  const keptBars = Math.max(1, Math.min(bars, Math.round(keepRatio * bars)));

  return (
    <div className="w-full h-44 sm:h-52 border border-[#10B981]/30 bg-[#0D1412]/80 p-4 flex flex-col justify-between">
      <div className="flex items-center justify-between text-[10px] uppercase tracking-[0.12em]">
        <span className="text-[#10B981] inline-flex items-center gap-1.5">
          <Lock className="h-3 w-3" /> Exact Ordered Pipeline
        </span>
        <span className="text-[#71717A]">
          {step === 0 && `Full SVD on ${m}×${n}`}
          {step === 1 && `Laser-cut at k=${rank} (drop ${maxR - rank})`}
          {step === 2 && `Fold Σₖ into A(${m}×${rank}) · B(${rank}×${n})`}
          {step === 3 && `Optimal Wₖ = A·B`}
        </span>
      </div>

      {/* Distinct Rigid Geometric Grid Visual */}
      <div className="flex-1 flex items-center justify-center gap-2 sm:gap-3.5 py-2">
        {/* Matrix U (ordered vertical columns) */}
        <div className="flex flex-col items-center gap-1">
          <div className="relative flex gap-[2px] p-1 border border-[#10B981]/50 bg-[#09090B]">
            {Array.from({ length: 8 }).map((_, c) => {
              const kept = step === 0 || c < Math.max(1, Math.round(keepRatio * 8));
              return (
                <div key={c} className="flex flex-col gap-[2px]">
                  {Array.from({ length: 7 }).map((__, r) => (
                    <div
                      key={r}
                      className="w-2 h-2 sm:w-2.5 sm:h-2.5 transition-all duration-300"
                      style={{
                        backgroundColor: kept ? '#10B981' : '#27272A',
                        opacity: kept ? 0.35 + ((7 - r) / 7) * 0.65 : 0.25,
                      }}
                    />
                  ))}
                </div>
              );
            })}
            {step >= 1 && (
              <div
                className="absolute inset-y-0 border-r-2 border-dashed border-[#FAFAFA] pointer-events-none transition-all duration-300"
                style={{ left: `${Math.max(12, Math.min(92, keepRatio * 100))}%` }}
              />
            )}
          </div>
          <span className="text-[10px] text-[#10B981]">
            {step >= 2 ? `A (${m}×${rank})` : `U (${m}×${maxR})`}
          </span>
        </div>

        {/* Ordered Singular Spectrum Σ (rigid descending staircase!) */}
        {step < 2 ? (
          <div className="flex flex-col items-center gap-1">
            <div className="flex items-end gap-[2px] h-[74px] sm:h-[88px] px-1.5 pb-1 border border-[#FAFAFA]/20 bg-[#09090B]">
              {Array.from({ length: bars }).map((_, i) => {
                const kept = step === 0 || i < keptBars;
                const hPct = Math.round(Math.pow(0.76, i) * 96);
                return (
                  <div
                    key={i}
                    className="w-1.5 sm:w-2 transition-all duration-300"
                    style={{
                      height: `${Math.max(8, hPct)}%`,
                      backgroundColor: kept ? (step === 1 ? '#10B981' : '#FAFAFA') : '#27272A',
                      opacity: kept ? 1 : 0.35,
                    }}
                  />
                );
              })}
            </div>
            <span className="text-[10px] text-[#D4D4D8]">
              {step === 1 ? `Σₖ (top ${rank})` : `Σ (ordered)`}
            </span>
          </div>
        ) : (
          <span className="text-xl text-[#10B981]">×</span>
        )}

        {/* Matrix Vᵀ (ordered horizontal rows) */}
        <div className="flex flex-col items-center gap-1">
          <div className="relative flex flex-col gap-[2px] p-1 border border-[#FAFAFA]/30 bg-[#09090B]">
            {Array.from({ length: 6 }).map((_, r) => {
              const kept = step === 0 || r < Math.max(1, Math.round(keepRatio * 6));
              return (
                <div key={r} className="flex gap-[2px]">
                  {Array.from({ length: 10 }).map((__, c) => (
                    <div
                      key={c}
                      className="w-2 h-2 sm:w-2.5 sm:h-2.5 transition-all duration-300"
                      style={{
                        backgroundColor: kept ? '#10B981' : '#27272A',
                        opacity: kept ? 0.3 + (1 - Math.abs(c - 4.5) / 6) * 0.65 : 0.2,
                      }}
                    />
                  ))}
                </div>
              );
            })}
            {step >= 1 && (
              <div
                className="absolute inset-x-0 border-b-2 border-dashed border-[#FAFAFA] pointer-events-none transition-all duration-300"
                style={{ top: `${Math.max(16, Math.min(92, keepRatio * 100))}%` }}
              />
            )}
          </div>
          <span className="text-[10px] text-[#D4D4D8]">
            {step >= 2 ? `B (${rank}×${n})` : `Vᵀ (${maxR}×${n})`}
          </span>
        </div>
      </div>

      <div className="flex items-center justify-between text-[9px] text-[#71717A] border-t border-[#FAFAFA]/10 pt-2">
        <span>Same input → identical output every run</span>
        <span className="text-[#10B981]">Guaranteed minimal ‖W − Wₖ‖F</span>
      </div>
    </div>
  );
}

/** Custom visual diagram for 07B: Probabilistic Sketch-Project-QR Randomized SVD */
function RandomizedDiagram({
  step,
  m,
  n,
  rank,
  oversampling,
  powerIter,
  seed,
  onReroll,
}: {
  step: number;
  m: number;
  n: number;
  rank: number;
  oversampling: number;
  powerIter: number;
  seed: number;
  onReroll: () => void;
}) {
  const lDim = Math.min(n, rank + oversampling);
  const noiseCells = useMemo(() => {
    const rng = seededRand(seed + 13);
    return Array.from({ length: 42 }, () => rng());
  }, [seed]);

  const sketchCols = Math.max(2, Math.min(7, Math.round((lDim / Math.min(m, n)) * 7) + 1));

  return (
    <div className="w-full h-44 sm:h-52 border border-[#E4E4E7]/28 bg-[#18181B]/90 p-4 flex flex-col justify-between">
      <div className="flex items-center justify-between text-[10px] uppercase tracking-[0.12em]">
        <span className="text-[#FAFAFA] inline-flex items-center gap-1.5">
          <Dices className="h-3 w-3 text-[#E4E4E7]" /> Random Subspace Sketch
        </span>
        <button
          type="button"
          onClick={onReroll}
          className="px-2 py-0.5 border border-[#FAFAFA]/28 hover:border-[#10B981] hover:text-[#10B981] text-[#D4D4D8] cursor-pointer text-[9px] inline-flex items-center gap-1 transition-colors"
          title="Generate a new random Gaussian matrix Ω"
        >
          <Dices className="h-2.5 w-2.5" /> Re-roll Ω (seed {seed})
        </button>
      </div>

      {/* Distinct Funnel / Sketch Visual */}
      <div className="flex-1 flex items-center justify-center gap-2 sm:gap-3 py-2">
        {/* Big input matrix W */}
        <div className="flex flex-col items-center gap-1">
          <div className="grid grid-cols-6 gap-[2px] p-1 border border-[#FAFAFA]/22 bg-[#09090B]">
            {Array.from({ length: 30 }).map((_, i) => (
              <div
                key={i}
                className="w-2 h-2 sm:w-2.5 sm:h-2.5 bg-[#71717A]"
                style={{ opacity: 0.25 + ((i * 7) % 10) * 0.06 }}
              />
            ))}
          </div>
          <span className="text-[10px] text-[#A1A1AA]">W ({m}×{n})</span>
        </div>

        <span className="text-sm text-[#A1A1AA]">×</span>

        {/* Random Gaussian noise matrix Ω ~ N(0,1) */}
        <div className="flex flex-col items-center gap-1">
          <div
            className={`grid gap-[2px] p-1 border bg-[#09090B] transition-all duration-300 ${
              step === 0 ? 'border-[#FAFAFA] ring-1 ring-[#FAFAFA]/50' : 'border-[#FAFAFA]/25'
            }`}
            style={{ gridTemplateColumns: `repeat(${Math.min(5, sketchCols)}, minmax(0, 1fr))` }}
          >
            {noiseCells.slice(0, Math.min(5, sketchCols) * 6).map((v, i) => (
              <div
                key={i}
                className="w-2 h-2 sm:w-2.5 sm:h-2.5 rounded-full transition-all duration-300"
                style={{
                  backgroundColor: v > 0.5 ? '#FAFAFA' : '#71717A',
                  opacity: 0.2 + Math.abs(v - 0.5) * 1.6,
                }}
              />
            ))}
          </div>
          <span className="text-[10px] text-[#FAFAFA]">Ω ({n}×{lDim})</span>
        </div>

        {/* Funnel Arrow */}
        <div className="flex flex-col items-center text-[10px] text-[#A1A1AA]">
          <span>→</span>
          {step === 2 && (
            <span className="text-[8px] text-[#10B981] whitespace-nowrap">×{powerIter} q</span>
          )}
        </div>

        {/* Compact Sketch Y -> Orthonormal Q -> Small SVD */}
        <div className="flex flex-col items-center gap-1">
          <div
            className={`flex gap-[3px] p-1.5 border bg-[#09090B] transition-all duration-300 ${
              step >= 1 ? 'border-[#FAFAFA]' : 'border-[#FAFAFA]/25 opacity-60'
            }`}
          >
            {Array.from({ length: Math.min(5, sketchCols) }).map((_, c) => {
              const isOversample = step >= 3 && c === Math.min(5, sketchCols) - 1;
              return (
                <div
                  key={c}
                  className="w-2 sm:w-2.5 h-14 sm:h-16 transition-all duration-300"
                  style={{
                    background:
                      step >= 2
                        ? isOversample
                          ? 'repeating-linear-gradient(45deg,#3f3f46,#3f3f46 2px,#18181b 2px,#18181b 4px)'
                          : 'linear-gradient(180deg, #FAFAFA 0%, #10B981 100%)'
                        : 'linear-gradient(180deg, #D4D4D8 0%, #52525B 100%)',
                    opacity: isOversample ? 0.5 : 0.9,
                  }}
                  title={isOversample ? `Oversampling buffer p=${oversampling} (trimmed)` : 'Orthonormal basis vector'}
                />
              );
            })}
          </div>
          <span className="text-[10px] text-[#FAFAFA]">
            {step === 0 && `Y (${m}×${lDim})`}
            {step === 1 && `Y = WΩ`}
            {step === 2 && `Q = qr(Y)`}
            {step === 3 && `svd(QᵀW)`}
          </span>
        </div>
      </div>

      <div className="flex items-center justify-between text-[9px] text-[#A1A1AA] border-t border-[#FAFAFA]/10 pt-2">
        <span>Oversampling p={oversampling} · Power iters q={powerIter}</span>
        <span className="text-[#E4E4E7]">Never computes full SVD(W)</span>
      </div>
    </div>
  );
}

export function Scene05Algorithms({
  onNavigate,
}: {
  onNavigate: (id: SceneId) => void;
}) {
  const { online } = useBackend();
  const [step, setStep] = useState(1);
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
    const id = window.setInterval(() => setStep((s) => (s + 1) % 4), 1700);
    return () => window.clearInterval(id);
  }, [autoWalk]);

  const m = layer === 'conv2' ? 64 : 128;
  const n = layer === 'conv2' ? 288 : 3136;
  const lDim = Math.min(n, rank + oversampling);
  const layersPayload: ('conv2' | 'fc1')[] = layer === 'both' ? ['conv2', 'fc1'] : [layer];

  const truncFlops = m * n * Math.min(m, n);
  const randFlops = (2 * powerIter + 2) * m * n * lDim;
  const theoSpeed = randFlops > 0 ? truncFlops / randFlops : 1;

  const TRUNC = [
    { n: '01', t: 'Thin SVD', eq: `svd(W ∈ ℝ^${m}×${n})` },
    { n: '02', t: 'Truncate k', eq: `Slice top ${rank} triplets` },
    { n: '03', t: 'Factorize', eq: `A(${m}×${rank}), B(${rank}×${n})` },
    { n: '04', t: 'Reconstruct', eq: 'Wₖ = A·B (exact optimal)' },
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
  const maxMs = Math.max(1, tMs, rMs);
  const speedRatio = pair && rMs > 0 ? tMs / rMs : 0;

  return (
    <div className="relative w-full h-full bg-[#09090B] overflow-y-auto inner-scroll md:overflow-hidden grid grid-cols-1 md:grid-cols-2">
      {/* LEFT HALF — 07A TRUNCATED SVD (Obsidian #09090B + Rigid Emerald Grids) */}
      <div className="relative h-full bg-[#09090B] border-b md:border-b-0 md:border-r-2 border-[#FAFAFA]/16 flex flex-col justify-between gap-4 px-6 sm:px-9 pt-16 pb-32 md:pb-28">
        <div>
          <div className="flex items-center justify-between">
            <div className="font-azeret text-[9px] tracking-[0.22em] text-[#10B981] uppercase">
              07A — Deterministic · Exact Optimal
            </div>
            <span className="text-[9px] px-2 py-0.5 border border-[#10B981]/50 text-[#10B981] uppercase">
              Matrix-Slice
            </span>
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-4xl tracking-[-0.03em] text-[#FAFAFA] mt-1">
            Truncated <em className="font-bodoni italic font-normal text-[#10B981]">SVD</em>
          </h2>
        </div>

        {/* Distinct Visual Diagram */}
        <TruncatedDiagram step={step} m={m} n={n} rank={rank} />

        {/* Live Result Bar when compared */}
        {pair && (
          <div className="border border-[#10B981]/45 bg-[#0D1412] p-3 text-[11px] space-y-1.5">
            <div className="flex justify-between">
              <span className="text-[#D4D4D8]">ACC <strong className="text-white">{pair.t.test_accuracy_pct.toFixed(2)}%</strong></span>
              <span className="text-[#D4D4D8]">‖E‖_F <strong className="text-[#10B981]">{pair.t.frobenius_error.toFixed(4)}</strong></span>
              <span className="text-white font-semibold">{tMs.toFixed(1)} ms</span>
            </div>
            <div className="h-1.5 bg-[#09090B]">
              <div className="h-full bg-[#10B981] transition-all duration-300" style={{ width: `${(tMs / maxMs) * 100}%` }} />
            </div>
          </div>
        )}

        {/* 4 Step Buttons */}
        <div className="space-y-1.5">
          {TRUNC.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => { setAutoWalk(false); setStep(i); }}
              className={`w-full flex items-baseline justify-between px-3 py-1.5 border text-left text-[10px] sm:text-[11px] transition-colors cursor-pointer ${
                step === i
                  ? 'border-[#10B981] bg-[#10B981]/14 text-[#FAFAFA]'
                  : 'border-[#FAFAFA]/12 bg-[#121215] text-[#A1A1AA] hover:border-[#10B981]/50'
              }`}
            >
              <span><span className="text-[#10B981] mr-2 font-semibold">{s.n}</span>{s.t}</span>
              <span className="opacity-85 hidden sm:inline">{s.eq}</span>
            </button>
          ))}
        </div>
      </div>

      {/* RIGHT HALF — 07B RANDOMIZED SVD (Matte Pewter #222226 + Organic Silver Sketch Funnel) */}
      <div className="relative h-full bg-[#222226] flex flex-col justify-between gap-4 px-6 sm:px-9 pt-16 pb-32 md:pb-28">
        <div>
          <div className="flex items-center justify-between">
            <div className="font-azeret text-[9px] tracking-[0.22em] text-[#E4E4E7] uppercase">
              07B — Probabilistic · Sketched Subspace
            </div>
            <span className="text-[9px] px-2 py-0.5 border border-[#FAFAFA]/40 text-[#FAFAFA] uppercase">
              Random-Sketch
            </span>
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-4xl tracking-[-0.03em] text-[#FAFAFA] mt-1">
            Randomized <em className="font-bodoni italic font-normal text-[#D4D4D8]">SVD</em>
          </h2>
        </div>

        {/* Distinct Visual Diagram */}
        <RandomizedDiagram
          step={step}
          m={m}
          n={n}
          rank={rank}
          oversampling={oversampling}
          powerIter={powerIter}
          seed={seed}
          onReroll={() => setSeed((s) => (s + 17) % 9999)}
        />

        {/* Live Result Bar when compared */}
        {pair && (
          <div className="border border-[#FAFAFA]/30 bg-[#18181B] p-3 text-[11px] space-y-1.5">
            <div className="flex justify-between">
              <span className="text-[#D4D4D8]">ACC <strong className="text-white">{pair.r.test_accuracy_pct.toFixed(2)}%</strong></span>
              <span className="text-[#D4D4D8]">‖E‖_F <strong className="text-[#FAFAFA]">{pair.r.frobenius_error.toFixed(4)}</strong></span>
              <span className="text-white font-semibold">{rMs.toFixed(1)} ms</span>
            </div>
            <div className="h-1.5 bg-[#09090B]">
              <div className="h-full bg-[#FAFAFA] transition-all duration-300" style={{ width: `${(rMs / maxMs) * 100}%` }} />
            </div>
          </div>
        )}

        {/* 4 Step Buttons */}
        <div className="space-y-1.5">
          {RAND.map((s, i) => (
            <button
              key={s.n}
              type="button"
              onClick={() => { setAutoWalk(false); setStep(i); }}
              className={`w-full flex items-baseline justify-between px-3 py-1.5 border text-left text-[10px] sm:text-[11px] transition-colors cursor-pointer ${
                step === i
                  ? 'border-[#FAFAFA] bg-[#FAFAFA]/14 text-[#FAFAFA]'
                  : 'border-[#FAFAFA]/14 bg-[#1A1A1E] text-[#B4B4BC] hover:border-[#FAFAFA]/45'
              }`}
            >
              <span><span className="text-[#FAFAFA] mr-2 font-semibold">{s.n}</span>{s.t}</span>
              <span className="opacity-85 hidden sm:inline">{s.eq}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Bottom interactive hyperparameter & compare console */}
      <div className="fixed left-1/2 -translate-x-1/2 bottom-16 z-30 w-[94vw] max-w-4xl bg-[#09090B]/94 backdrop-blur-md border border-[#FAFAFA]/20 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2.5 text-[10px]">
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
