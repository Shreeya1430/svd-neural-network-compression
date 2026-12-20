import { useEffect, useState } from 'react';
import { Loader2, Play, AlertTriangle } from 'lucide-react';
import { useBackend } from '../context/BackendContext';
import { api } from '../services/api';
import type { ExperimentResponse } from '../types/api';

export function Scene06Experiments({
  selectedLayer,
}: {
  selectedLayer: 'conv2' | 'fc1';
}) {
  const { online } = useBackend();
  const [method, setMethod] = useState<'truncated' | 'randomized'>('truncated');
  const [layers, setLayers] = useState<('conv2' | 'fc1')[]>(['conv2', 'fc1']);
  const [rank, setRank] = useState(20);
  const [oversampling, setOversampling] = useState(10);
  const [powerIter, setPowerIter] = useState(2);
  const [seed, setSeed] = useState(42);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [runs, setRuns] = useState<ExperimentResponse[]>([]);
  const [shownIdx, setShownIdx] = useState(0);

  const maxRank = layers.includes('conv2') ? 64 : 128;
  useEffect(() => {
    if (rank > maxRank) setRank(maxRank);
  }, [maxRank, rank]);

  useEffect(() => {
    if (runs.length === 0 && !layers.includes(selectedLayer)) {
      setLayers(['conv2', 'fc1']);
    }
  }, [selectedLayer, layers, runs.length]);

  const toggleLayer = (l: 'conv2' | 'fc1') => {
    setLayers((prev) =>
      prev.includes(l) ? (prev.length === 1 ? prev : prev.filter((x) => x !== l)) : [...prev, l]
    );
  };

  const execute = async () => {
    setRunning(true);
    setErr(null);
    try {
      const res = await api.runExperiment({
        method,
        target_rank: rank,
        selected_layers: layers,
        oversampling,
        power_iterations: powerIter,
        seed,
        timing_repeats: 3,
      });
      setRuns((prev) => [res, ...prev].slice(0, 8));
      setShownIdx(0);
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Experiment failed.');
    } finally {
      setRunning(false);
    }
  };

  const active = runs[shownIdx] ?? null;

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#09090B] overflow-hidden grid grid-cols-1 lg:grid-cols-12 pt-16 pb-16 px-6 sm:px-10 gap-8 items-center">
      {/* Left 4 cols: Physical control desk */}
      <div className="lg:col-span-4 flex flex-col justify-center gap-5 lg:border-r border-[#18181B]/18 lg:pr-8">
        <div>
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#047857] font-semibold uppercase mb-1.5">
            08 — Live FastAPI + PyTorch
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-4xl tracking-[-0.03em] leading-[0.95] text-[#09090B]">
            EXPERIMENT
            <br />
            <span className="font-bodoni italic font-normal text-[#18181B]">Console</span>
          </h2>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          {(['truncated', 'randomized'] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMethod(m)}
              className={`py-2.5 border font-azeret text-[10px] uppercase tracking-wider cursor-pointer transition-colors ${
                method === m
                  ? m === 'truncated'
                    ? 'bg-[#047857] text-[#FAFAFA] border-[#047857]'
                    : 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                  : 'bg-[#E4E4E7] border-[#18181B]/22 text-[#18181B] hover:border-[#047857]'
              }`}
            >
              {m}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          {(['conv2', 'fc1'] as const).map((l) => (
            <button
              key={l}
              type="button"
              onClick={() => toggleLayer(l)}
              className={`py-2 border font-azeret text-[10px] flex justify-between px-3 cursor-pointer transition-colors ${
                layers.includes(l)
                  ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                  : 'bg-[#E4E4E7] border-[#18181B]/20 text-[#52525B]'
              }`}
            >
              <span>{l}</span>
              <span className="opacity-70">{l === 'conv2' ? '64' : '128'}</span>
            </button>
          ))}
        </div>

        <div>
          <div className="flex justify-between items-baseline mb-1.5">
            <span className="font-azeret text-[10px] text-[#52525B] uppercase">Target Rank k</span>
            <span className="font-bodoni italic text-3xl leading-none text-[#09090B]">{rank}</span>
          </div>
          <input
            type="range"
            min={1}
            max={maxRank}
            value={rank}
            onChange={(e) => setRank(Number(e.target.value))}
            className="w-full accent-[#047857] cursor-pointer"
          />
          <div className="flex gap-1.5 mt-2">
            {[5, 10, 20, 30, 50].filter((k) => k <= maxRank).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setRank(k)}
                className={`px-2 py-0.5 border font-azeret text-[9px] cursor-pointer transition-colors ${
                  rank === k
                    ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                    : 'bg-[#E4E4E7] border-[#18181B]/20 text-[#18181B] hover:border-[#047857]'
                }`}
              >
                {k}
              </button>
            ))}
          </div>
        </div>

        {method === 'randomized' && (
          <div className="grid grid-cols-3 gap-2 font-azeret text-[10px] border-t border-[#18181B]/16 pt-3">
            <label>
              <span className="text-[#52525B] block mb-1">p</span>
              <input
                type="number"
                min={0}
                max={30}
                value={oversampling}
                onChange={(e) => setOversampling(Math.max(0, Math.min(30, Number(e.target.value))))}
                className="w-full border border-[#18181B]/25 bg-[#E4E4E7] text-[#09090B] px-2 py-1"
              />
            </label>
            <label>
              <span className="text-[#52525B] block mb-1">q iter</span>
              <input
                type="number"
                min={0}
                max={10}
                value={powerIter}
                onChange={(e) => setPowerIter(Math.max(0, Math.min(10, Number(e.target.value))))}
                className="w-full border border-[#18181B]/25 bg-[#E4E4E7] text-[#09090B] px-2 py-1"
              />
            </label>
            <label>
              <span className="text-[#52525B] block mb-1">seed</span>
              <input
                type="number"
                min={0}
                value={seed}
                onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))}
                className="w-full border border-[#18181B]/25 bg-[#E4E4E7] text-[#09090B] px-2 py-1"
              />
            </label>
          </div>
        )}

        <button
          type="button"
          disabled={!online || running}
          onClick={execute}
          className="py-3.5 bg-[#18181B] hover:bg-[#047857] text-[#FAFAFA] font-azeret text-[10px] tracking-[0.2em] uppercase flex items-center justify-center gap-2 transition-colors disabled:opacity-40 cursor-pointer"
        >
          {running ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Evaluating 10,000 Digits…
            </>
          ) : (
            <>
              <Play className="h-3 w-3" />
              Run on PyTorch
            </>
          )}
        </button>

        {err && (
          <div className="font-azeret text-[10px] text-[#047857] flex items-center gap-1.5">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" /> {err}
          </div>
        )}
      </div>

      {/* Right 8 cols: Monumental clean readout */}
      <div className="lg:col-span-8 flex flex-col justify-center h-full max-h-[calc(100vh-8rem)]">
        {!active && !running && (
          <div className="border-t border-b border-[#18181B]/20 bg-[#E4E4E7]/55 px-6 py-12">
            <div className="font-azeret text-[10px] tracking-[0.2em] text-[#52525B] uppercase mb-3">
              {online ? 'Status — Not Yet Executed' : 'Status — Backend Offline'}
            </div>
            <div className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.03em] text-[#09090B]">
              {method === 'truncated' ? 'Truncated SVD' : 'Randomized SVD'} ·{' '}
              <span className="font-bodoni italic font-normal text-[#047857]">k = {rank}</span>
            </div>
            <div className="font-azeret text-xs text-[#3F3F46] mt-3">
              Queued layers: [{layers.join(', ')}] · Will factorize baseline_cnn.pth and score all 10,000 MNIST test images.
            </div>
          </div>
        )}

        {running && (
          <div className="border-t border-b border-[#18181B]/20 bg-[#E4E4E7]/55 px-6 py-12">
            <Loader2 className="h-6 w-6 animate-spin text-[#047857] mb-4" />
            <div className="font-syne font-bold text-3xl text-[#09090B]">Computing real factorization…</div>
            <div className="font-azeret text-xs text-[#52525B] mt-2">
              {method} · [{layers.join(', ')}] · k={rank}
            </div>
          </div>
        )}

        {active && !running && (
          <div className="space-y-6">
            <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-[#18181B]/22 pb-4">
              <div>
                <div className="font-azeret text-[9px] tracking-[0.2em] text-[#3F3F46] uppercase">
                  Completed · {active.method} · [{active.selected_layers.join(' + ')}] · k={active.target_rank}
                </div>
                <div className="font-bodoni italic text-6xl sm:text-7xl leading-none text-[#09090B] mt-1">
                  {active.test_accuracy_pct.toFixed(2)}%
                  <span className="font-azeret not-italic text-xs text-[#52525B] ml-3">
                    (Δ {active.accuracy_drop_pct > 0 ? `−${active.accuracy_drop_pct.toFixed(2)}` : `+${Math.abs(active.accuracy_drop_pct).toFixed(2)}`}% vs base)
                  </span>
                </div>
              </div>
              <div className="text-right font-azeret">
                <div className="text-[9px] text-[#52525B] uppercase">Compression</div>
                <div className="font-syne font-bold text-4xl text-[#047857]">
                  {active.compression_ratio.toFixed(2)}×
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-6 font-azeret text-xs">
              <div>
                <div className="text-[9px] text-[#52525B] uppercase">Parameters</div>
                <div className="text-lg font-medium text-[#09090B] mt-1">
                  {active.compressed_total_params.toLocaleString()}
                </div>
                <div className="text-[9px] text-[#52525B]">of {active.original_total_params.toLocaleString()}</div>
              </div>
              <div>
                <div className="text-[9px] text-[#52525B] uppercase">Reduction</div>
                <div className="text-lg font-medium text-[#18181B] mt-1">
                  {active.parameter_reduction_pct.toFixed(2)}%
                </div>
              </div>
              <div>
                <div className="text-[9px] text-[#52525B] uppercase">Frobenius ‖E‖_F</div>
                <div className="text-lg font-medium text-[#047857] mt-1">
                  {active.frobenius_error.toFixed(4)}
                </div>
              </div>
              <div>
                <div className="text-[9px] text-[#52525B] uppercase">Decomp / Infer</div>
                <div className="text-lg font-medium text-[#09090B] mt-1">
                  {(active.decomposition_time_s * 1000).toFixed(1)}
                  <span className="text-[10px] text-[#52525B]">ms</span> / {active.inference_time_s.toFixed(1)}
                  <span className="text-[10px] text-[#52525B]">s</span>
                </div>
              </div>
            </div>

            {/* Per-layer compact ledger */}
            <div className="border-t border-[#18181B]/16 pt-3 font-azeret text-[10px]">
              {active.layer_results.map((lr) => (
                <div key={lr.layer_name} className="flex flex-wrap justify-between py-1.5 border-b border-[#18181B]/12">
                  <span className="font-semibold text-[#09090B]">{lr.layer_name} ({lr.matrix_shape[0]}×{lr.matrix_shape[1]})</span>
                  <span className="text-[#27272A]">{lr.original_params.toLocaleString()} → {lr.compressed_params.toLocaleString()} ({lr.compression_ratio.toFixed(2)}×)</span>
                  <span className="text-[#047857] font-semibold">‖E‖_F = {lr.frobenius_error.toFixed(4)}</span>
                  <span className="text-[#52525B]">{(lr.decomposition_time_s * 1000).toFixed(2)} ms</span>
                </div>
              ))}
            </div>

            {/* Clickable history strip */}
            {runs.length > 1 && (
              <div className="flex flex-wrap gap-1.5 pt-2">
                {runs.map((r, i) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => setShownIdx(i)}
                    className={`px-2.5 py-1 border font-azeret text-[9px] uppercase cursor-pointer transition-colors ${
                      shownIdx === i
                        ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                        : 'bg-[#E4E4E7] border-[#18181B]/22 text-[#18181B] hover:border-[#047857]'
                    }`}
                  >
                    {r.method_key === 'truncated' ? 'T' : 'R'}·k{r.target_rank} ({r.test_accuracy_pct.toFixed(1)}%)
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
