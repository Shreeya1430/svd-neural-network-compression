import { useEffect, useState } from 'react';
import { Download, Loader2, Play, Trash2, AlertTriangle, GitCompare } from 'lucide-react';
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import { useBackend } from '../context/BackendContext';
import { api } from '../services/api';
import type { ExperimentResponse } from '../types/api';

const TOTAL_BASE_PARAMS = 421642;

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

  // Live pre-run parameter breakdown math
  const fixedP =
    TOTAL_BASE_PARAMS -
    (layers.includes('conv2') ? 18432 : 0) -
    (layers.includes('fc1') ? 401408 : 0);
  const conv2P = layers.includes('conv2') ? rank * (64 + 288) : 0;
  const fc1P = layers.includes('fc1') ? rank * (128 + 3136) : 0;
  const estTotal = fixedP + conv2P + fc1P;
  const estCR = TOTAL_BASE_PARAMS / estTotal;
  const conv2Exceeds = layers.includes('conv2') && conv2P > 18432;

  const execute = async (which: 'single' | 'both') => {
    setRunning(true);
    setErr(null);
    try {
      if (which === 'single') {
        const res = await api.runExperiment({
          method,
          target_rank: rank,
          selected_layers: layers,
          oversampling,
          power_iterations: powerIter,
          seed,
          timing_repeats: 3,
        });
        setRuns((prev) => [res, ...prev].slice(0, 12));
        setShownIdx(0);
      } else {
        const t = await api.runExperiment({
          method: 'truncated',
          target_rank: rank,
          selected_layers: layers,
          oversampling,
          power_iterations: powerIter,
          seed,
          timing_repeats: 3,
        });
        const r = await api.runExperiment({
          method: 'randomized',
          target_rank: rank,
          selected_layers: layers,
          oversampling,
          power_iterations: powerIter,
          seed,
          timing_repeats: 3,
        });
        setRuns((prev) => [t, r, ...prev].slice(0, 12));
        setShownIdx(0);
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Experiment failed.');
    } finally {
      setRunning(false);
    }
  };

  const exportCsv = () => {
    if (!runs.length) return;
    const headers = ['Method', 'Layers', 'Target Rank', 'Accuracy (%)', 'Params', 'CR', 'Reduction (%)', 'Frobenius Error', 'Decomp (ms)', 'Infer (s)'];
    const rows = runs.map((r) => [
      r.method,
      r.selected_layers.join('+'),
      r.target_rank,
      r.test_accuracy_pct.toFixed(4),
      r.compressed_total_params,
      r.compression_ratio.toFixed(4),
      r.parameter_reduction_pct.toFixed(4),
      r.frobenius_error.toFixed(6),
      (r.decomposition_time_s * 1000).toFixed(3),
      r.inference_time_s.toFixed(4),
    ]);
    const csv = [headers.join(','), ...rows.map((x) => x.join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'live_session_experiments.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const active = runs[shownIdx] ?? null;
  const chartPts = runs.map((r) => ({
    name: `${r.method_key === 'truncated' ? 'Trunc' : 'Rand'} k=${r.target_rank}`,
    cr: Number(r.compression_ratio.toFixed(2)),
    acc: Number(r.test_accuracy_pct.toFixed(2)),
    method: r.method_key,
  }));

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#F4F4F5] overflow-y-auto inner-scroll lg:overflow-hidden grid grid-cols-1 lg:grid-cols-12 pt-16 pb-16 px-6 sm:px-10 gap-7 items-center">
      {/* Left 4 cols: Physical control desk */}
      <div className="lg:col-span-4 flex flex-col justify-center gap-4 lg:border-r border-[#FAFAFA]/18 lg:pr-7">
        <div>
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#34D399] font-semibold uppercase mb-1">
            08 — Live FastAPI + PyTorch
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-4xl tracking-[-0.03em] leading-[0.95] text-[#F4F4F5]">
            EXPERIMENT <span className="font-bodoni italic font-normal text-[#F4F4F5]">Console</span>
          </h2>
        </div>

        <div className="grid grid-cols-2 gap-1.5">
          {(['truncated', 'randomized'] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMethod(m)}
              className={`py-2 border font-azeret text-[10px] uppercase tracking-wider cursor-pointer transition-colors ${
                method === m
                  ? m === 'truncated'
                    ? 'bg-[#059669] text-[#FAFAFA] border-[#10B981]'
                    : 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                  : 'bg-[#323237] border-[#FAFAFA]/22 text-[#F4F4F5] hover:border-[#34D399]'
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
                  : 'bg-[#323237] border-[#FAFAFA]/20 text-[#B4B4BC]'
              }`}
            >
              <span>{l}</span>
              <span className="opacity-70">{l === 'conv2' ? '64' : '128'}</span>
            </button>
          ))}
        </div>

        <div>
          <div className="flex justify-between items-baseline mb-1">
            <span className="font-azeret text-[10px] text-[#B4B4BC] uppercase">Target Rank k</span>
            <span className="font-bodoni italic text-3xl leading-none text-[#F4F4F5]">{rank}</span>
          </div>
          <input
            type="range"
            min={1}
            max={maxRank}
            value={rank}
            onChange={(e) => setRank(Number(e.target.value))}
            className="w-full accent-[#10B981] cursor-pointer"
          />
          <div className="flex gap-1.5 mt-1.5">
            {[5, 10, 20, 30, 50].filter((k) => k <= maxRank).map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setRank(k)}
                className={`px-2 py-0.5 border font-azeret text-[9px] cursor-pointer transition-colors ${
                  rank === k
                    ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                    : 'bg-[#323237] border-[#FAFAFA]/20 text-[#F4F4F5] hover:border-[#34D399]'
                }`}
              >
                {k}
              </button>
            ))}
          </div>
        </div>

        {/* Live pre-run parameter budget bar */}
        <div className="bg-[#323237] border border-[#FAFAFA]/14 p-2.5 text-[10px] space-y-1.5">
          <div className="flex justify-between">
            <span className="text-[#D4D4D8]">Predicted total params</span>
            <strong className="text-[#34D399]">{estTotal.toLocaleString()} ({estCR.toFixed(2)}×)</strong>
          </div>
          <div className="h-2 bg-[#1F1F23] flex overflow-hidden">
            <div className="bg-[#52525B]" style={{ width: `${(fixedP / TOTAL_BASE_PARAMS) * 100}%` }} title={`Unchanged: ${fixedP}`} />
            <div className="bg-[#18181B]" style={{ width: `${Math.min(100, (conv2P / TOTAL_BASE_PARAMS) * 100)}%` }} title={`conv2: ${conv2P}`} />
            <div className="bg-[#059669]" style={{ width: `${Math.min(100, (fc1P / TOTAL_BASE_PARAMS) * 100)}%` }} title={`fc1: ${fc1P}`} />
          </div>
          {conv2Exceeds && (
            <div className="text-[9px] text-[#F4F4F5] bg-[#1F1F23] px-2 py-1 border-l-2 border-[#10B981]">
              Note: k={rank} exceeds conv2 break-even (52.4), so conv2 grows ({conv2P.toLocaleString()} vs 18,432).
            </div>
          )}
        </div>

        {method === 'randomized' && (
          <div className="grid grid-cols-3 gap-2 font-azeret text-[10px] border-t border-[#FAFAFA]/16 pt-2.5">
            <label>
              <span className="text-[#B4B4BC] block mb-0.5">p</span>
              <input type="number" min={0} max={30} value={oversampling} onChange={(e) => setOversampling(Math.max(0, Math.min(30, Number(e.target.value))))} className="w-full border border-[#FAFAFA]/25 bg-[#323237] px-2 py-1" />
            </label>
            <label>
              <span className="text-[#B4B4BC] block mb-0.5">q iter</span>
              <input type="number" min={0} max={10} value={powerIter} onChange={(e) => setPowerIter(Math.max(0, Math.min(10, Number(e.target.value))))} className="w-full border border-[#FAFAFA]/25 bg-[#323237] px-2 py-1" />
            </label>
            <label>
              <span className="text-[#B4B4BC] block mb-0.5">seed</span>
              <input type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))} className="w-full border border-[#FAFAFA]/25 bg-[#323237] px-2 py-1" />
            </label>
          </div>
        )}

        <div className="grid grid-cols-2 gap-2">
          <button
            type="button"
            disabled={!online || running}
            onClick={() => execute('single')}
            className="py-3 bg-[#18181B] hover:bg-[#059669] text-[#FAFAFA] font-azeret text-[10px] tracking-[0.14em] uppercase flex items-center justify-center gap-1.5 transition-colors disabled:opacity-40 cursor-pointer"
          >
            {running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3 w-3" />}
            Run {method === 'truncated' ? 'Trunc' : 'Rand'}
          </button>
          <button
            type="button"
            disabled={!online || running}
            onClick={() => execute('both')}
            className="py-3 bg-[#059669] hover:bg-[#18181B] text-[#FAFAFA] font-azeret text-[10px] tracking-[0.14em] uppercase flex items-center justify-center gap-1.5 transition-colors disabled:opacity-40 cursor-pointer"
          >
            <GitCompare className="h-3.5 w-3.5" /> Run Both
          </button>
        </div>

        {err && (
          <div className="font-azeret text-[10px] text-[#34D399] flex items-center gap-1.5">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" /> {err}
          </div>
        )}
      </div>

      {/* Right 8 cols: Monumental clean readout + session scatter plot */}
      <div className="lg:col-span-8 flex flex-col justify-center gap-5 h-full max-h-[calc(100vh-8rem)] overflow-y-auto inner-scroll pr-1">
        {!active && !running && (
          <div className="border-t border-b border-[#FAFAFA]/20 bg-[#323237]/60 px-6 py-12">
            <div className="font-azeret text-[10px] tracking-[0.2em] text-[#B4B4BC] uppercase mb-3">
              {online ? 'Status — Ready to Run' : 'Status — Backend Offline'}
            </div>
            <div className="font-syne font-bold text-3xl sm:text-5xl tracking-[-0.03em] text-[#F4F4F5]">
              {method === 'truncated' ? 'Truncated SVD' : 'Randomized SVD'} ·{' '}
              <span className="font-bodoni italic font-normal text-[#34D399]">k = {rank}</span>
            </div>
            <div className="font-azeret text-xs text-[#D4D4D8] mt-3">
              Queued layers: [{layers.join(', ')}] · Click <strong>Run</strong> or <strong>Run Both</strong> to factorize baseline_cnn.pth and score all 10,000 MNIST test images live.
            </div>
          </div>
        )}

        {running && (
          <div className="border-t border-b border-[#FAFAFA]/20 bg-[#323237]/60 px-6 py-12">
            <Loader2 className="h-6 w-6 animate-spin text-[#34D399] mb-4" />
            <div className="font-syne font-bold text-3xl text-[#F4F4F5]">Computing real factorization…</div>
            <div className="font-azeret text-xs text-[#B4B4BC] mt-2">
              [{layers.join(', ')}] · k={rank} · scoring 10,000 MNIST test images
            </div>
          </div>
        )}

        {active && !running && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-[#FAFAFA]/22 pb-3">
              <div>
                <div className="font-azeret text-[9px] tracking-[0.2em] text-[#D4D4D8] uppercase">
                  Completed · {active.method} · [{active.selected_layers.join(' + ')}] · k={active.target_rank}
                </div>
                <div className="font-bodoni italic text-5xl sm:text-6xl leading-none text-[#F4F4F5] mt-1">
                  {active.test_accuracy_pct.toFixed(2)}%
                  <span className="font-azeret not-italic text-xs text-[#B4B4BC] ml-3">
                    (Δ {active.accuracy_drop_pct > 0 ? `−${active.accuracy_drop_pct.toFixed(2)}` : `+${Math.abs(active.accuracy_drop_pct).toFixed(2)}`}% vs base)
                  </span>
                </div>
              </div>
              <div className="text-right font-azeret">
                <div className="text-[9px] text-[#B4B4BC] uppercase">Compression</div>
                <div className="font-syne font-bold text-3xl text-[#34D399]">
                  {active.compression_ratio.toFixed(2)}×
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 font-azeret text-xs">
              <div>
                <div className="text-[9px] text-[#B4B4BC] uppercase">Parameters</div>
                <div className="text-lg font-medium text-[#F4F4F5]">{active.compressed_total_params.toLocaleString()}</div>
                <div className="text-[9px] text-[#B4B4BC]">of {active.original_total_params.toLocaleString()}</div>
              </div>
              <div>
                <div className="text-[9px] text-[#B4B4BC] uppercase">Reduction</div>
                <div className="text-lg font-medium text-[#F4F4F5]">{active.parameter_reduction_pct.toFixed(2)}%</div>
              </div>
              <div>
                <div className="text-[9px] text-[#B4B4BC] uppercase">Frobenius ‖E‖_F</div>
                <div className="text-lg font-medium text-[#34D399]">{active.frobenius_error.toFixed(4)}</div>
              </div>
              <div>
                <div className="text-[9px] text-[#B4B4BC] uppercase">Decomp / Infer</div>
                <div className="text-lg font-medium text-[#F4F4F5]">
                  {(active.decomposition_time_s * 1000).toFixed(1)}<span className="text-[10px] text-[#B4B4BC]">ms</span> / {active.inference_time_s.toFixed(1)}<span className="text-[10px] text-[#B4B4BC]">s</span>
                </div>
              </div>
            </div>

            {/* Per-layer compact ledger */}
            <div className="border-t border-[#FAFAFA]/16 pt-2 font-azeret text-[10px]">
              {active.layer_results.map((lr) => (
                <div key={lr.layer_name} className="flex flex-wrap justify-between py-1.5 border-b border-[#FAFAFA]/12">
                  <span className="font-semibold text-[#F4F4F5]">{lr.layer_name} ({lr.matrix_shape[0]}×{lr.matrix_shape[1]})</span>
                  <span className="text-[#E4E4E7]">{lr.original_params.toLocaleString()} → {lr.compressed_params.toLocaleString()} ({lr.compression_ratio.toFixed(2)}×)</span>
                  <span className="text-[#34D399] font-semibold">‖E‖_F = {lr.frobenius_error.toFixed(4)}</span>
                  <span className="text-[#B4B4BC]">{(lr.decomposition_time_s * 1000).toFixed(2)} ms</span>
                </div>
              ))}
            </div>

            {/* Session History Strip + Export + Live Scatter Chart */}
            <div className="bg-[#323237] border border-[#FAFAFA]/14 p-3.5 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[10px]">
                <div className="flex flex-wrap gap-1">
                  {runs.map((r, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() => setShownIdx(i)}
                      className={`px-2 py-0.5 border cursor-pointer ${
                        shownIdx === i
                          ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                          : 'bg-[#1F1F23] border-[#FAFAFA]/20 text-[#F4F4F5]'
                      }`}
                    >
                      {r.method_key === 'truncated' ? 'T' : 'R'}·k{r.target_rank} ({r.test_accuracy_pct.toFixed(1)}%)
                    </button>
                  ))}
                </div>
                <div className="flex gap-1.5">
                  <button type="button" onClick={exportCsv} className="px-2 py-0.5 border border-[#FAFAFA]/25 inline-flex items-center gap-1 cursor-pointer hover:border-[#34D399]">
                    <Download className="h-3 w-3" /> CSV
                  </button>
                  <button type="button" onClick={() => { setRuns([]); setShownIdx(0); }} className="px-2 py-0.5 border border-[#FAFAFA]/25 inline-flex items-center gap-1 cursor-pointer hover:border-[#34D399]">
                    <Trash2 className="h-3 w-3" /> Clear
                  </button>
                </div>
              </div>
              {chartPts.length >= 2 && (
                <div className="h-36">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(250,250,250,0.1)" />
                      <XAxis type="number" dataKey="cr" name="CR" unit="×" stroke="#D4D4D8" fontSize={10} />
                      <YAxis type="number" dataKey="acc" name="Acc" unit="%" domain={['auto', 100]} stroke="#D4D4D8" fontSize={10} />
                      <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ backgroundColor: '#18181B', border: '1px solid #3F3F46', color: '#FAFAFA', fontSize: 11 }} />
                      <Scatter name="Truncated" data={chartPts.filter((p) => p.method === 'truncated')} fill="#10B981" />
                      <Scatter name="Randomized" data={chartPts.filter((p) => p.method === 'randomized')} fill="#E4E4E7" />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
