import { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Box,
  Layers,
  LineChart as ChartIcon,
  Pause,
  Play,
  SlidersHorizontal,
  X,
  Zap,
} from 'lucide-react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { useLabState } from '../context/LabStateContext';
import { api } from '../services/api';
import type { ArchitectureResponse } from '../types/api';
import type { SceneId } from '../lib/scenes';

const NeuralEarthNet3D = lazy(() => import('../animations/NeuralEarthNet3D'));

const MEASURED_RANKS = [5, 10, 20, 30, 50] as const;
const SWEEP_SEQUENCE = [64, 50, 30, 20, 10, 5, 10, 20, 30, 50];

const TOTAL_BASE_PARAMS = 421642;
const FIXED_PARAMS = 421642 - (18432 + 401408); // conv1 + fc2 + all biases = 1,802

export function Scene01Network({
  selectedLayer,
  onSelectLayer,
  onNavigate,
}: {
  selectedLayer: 'conv2' | 'fc1';
  onSelectLayer: (l: 'conv2' | 'fc1') => void;
  onNavigate: (id: SceneId) => void;
}) {
  const { results } = useLabState();
  const [view, setView] = useState<'3d' | 'layers' | 'training'>('3d');
  const [panelOpen, setPanelOpen] = useState(true);

  // Interactive 3D compression controls
  const [rank, setRank] = useState<number>(20); // 5..64 (64 = Full uncompressed)
  const [splitView, setSplitView] = useState<boolean>(false);
  const [method, setMethod] = useState<'Truncated SVD' | 'Randomized SVD'>('Truncated SVD');
  const [showConduits, setShowConduits] = useState<boolean>(true);
  const [autoRotate, setAutoRotate] = useState<boolean>(true);
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [activeDigit, setActiveDigit] = useState<number | null>(null);
  const [pulseCount, setPulseCount] = useState<number>(0);
  const [sweeping, setSweeping] = useState<boolean>(false);

  // Architecture specs for Layer Specs tab
  const [arch, setArch] = useState<ArchitectureResponse | null>(null);
  const [archErr, setArchErr] = useState<string | null>(null);

  useEffect(() => {
    if (view !== 'layers' || arch) return;
    api
      .architecture()
      .then((a) => setArch(a))
      .catch((e) => setArchErr(e instanceof Error ? e.message : 'Unable to load layer specs.'));
  }, [view, arch]);

  // Animated compression sweep
  useEffect(() => {
    if (!sweeping) return;
    let i = SWEEP_SEQUENCE.indexOf(rank);
    if (i < 0) i = 0;
    const id = window.setInterval(() => {
      i = (i + 1) % SWEEP_SEQUENCE.length;
      setRank(SWEEP_SEQUENCE[i]);
      setPulseCount((c) => c + 1);
    }, 1500);
    return () => window.clearInterval(id);
  }, [sweeping]); // eslint-disable-line react-hooks/exhaustive-deps

  const history = results?.history ?? [];
  const base = results?.baseline;
  const isFull = rank >= 64;

  // Exact matching CSV row when k is one of the measured experimental ranks
  const csvRow = useMemo(() => {
    if (isFull || !results?.comparison) return null;
    return results.comparison.find((r) => r.Method === method && r['Target Rank'] === rank) ?? null;
  }, [isFull, results, method, rank]);

  // Exact mathematical parameter counts (matches CSV to 4 decimals when k ∈ {5,10,20,30,50})
  const conv2Comp = isFull ? 18432 : rank * (64 + 288);
  const fc1Comp = isFull ? 401408 : rank * (128 + 3136);
  const totalParams = isFull ? TOTAL_BASE_PARAMS : FIXED_PARAMS + conv2Comp + fc1Comp;
  const compressionRatio = TOTAL_BASE_PARAMS / totalParams;
  const reductionPct = ((TOTAL_BASE_PARAMS - totalParams) / TOTAL_BASE_PARAMS) * 100;
  const barWidthPct = Math.max(4, Math.min(100, (totalParams / TOTAL_BASE_PARAMS) * 100));

  const layerMeta =
    selectedLayer === 'conv2'
      ? {
          tensor: '(64, 32, 3, 3)',
          matrix: '64 × 288',
          orig: 18432,
          comp: conv2Comp,
          breakEven: 52.4,
          mPlusN: 352,
        }
      : {
          tensor: '(128, 3136)',
          matrix: '128 × 3136',
          orig: 401408,
          comp: fc1Comp,
          breakEven: 123.0,
          mPlusN: 3264,
        };
  const layerReducedPct = ((layerMeta.orig - layerMeta.comp) / layerMeta.orig) * 100;

  return (
    <div className="relative w-full h-full bg-[#09090B] overflow-hidden">
      {/* MAIN CONTENT AREA */}
      {view === '3d' && (
        <div className="absolute inset-0">
          <Suspense
            fallback={
              <div className="w-full h-full flex items-center justify-center text-sm text-[#10B981]">
                Loading Hybrid Neural-Earth CNN…
              </div>
            }
          >
            <NeuralEarthNet3D
              rank={rank}
              splitView={splitView}
              method={method}
              showConduits={showConduits}
              activeDigit={activeDigit}
              autoRotate={autoRotate}
              showLabels={showLabels}
              selectedLayer={selectedLayer}
              onSelectLayer={onSelectLayer}
              pulseTrigger={pulseCount}
            />
          </Suspense>
        </div>
      )}

      {view === 'layers' && (
        <div className="w-full h-full pt-28 pb-20 px-6 sm:px-10 overflow-y-auto inner-scroll">
          <div className="mx-auto max-w-6xl space-y-5">
            {archErr && (
              <div className="border border-[#E4E4E7]/25 bg-[#18181B] p-4 text-sm text-[#D4D4D8]">
                {archErr} — make sure the FastAPI backend is running on port 8000.
              </div>
            )}
            {arch && (
              <>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                    <div className="text-[#A1A1AA] text-[10px] uppercase">Model</div>
                    <div className="text-xl text-white mt-1">{arch.model_name}</div>
                  </div>
                  <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                    <div className="text-[#A1A1AA] text-[10px] uppercase">Total Parameters</div>
                    <div className="text-xl text-white mt-1">{arch.total_params.toLocaleString()}</div>
                  </div>
                  <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                    <div className="text-[#A1A1AA] text-[10px] uppercase">Compressed Layers</div>
                    <div className="text-xl text-[#10B981] mt-1">{arch.selected_layers.join(' + ')}</div>
                  </div>
                  <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                    <div className="text-[#A1A1AA] text-[10px] uppercase">Share in conv2 + fc1</div>
                    <div className="text-xl text-[#10B981] mt-1">
                      {arch.selected_weight_share_pct.toFixed(2)}%
                    </div>
                  </div>
                </div>

                <div className="border border-[#E4E4E7]/15 bg-[#18181B] overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-[#09090B] text-[#A1A1AA] uppercase text-[10px] tracking-[0.08em]">
                      <tr>
                        <th className="py-3 px-4">Layer</th>
                        <th className="py-3 px-3">Type</th>
                        <th className="py-3 px-3">Output Shape</th>
                        <th className="py-3 px-3">Matrix W</th>
                        <th className="py-3 px-3 text-right">Params</th>
                        <th className="py-3 px-3 w-36">Share</th>
                        <th className="py-3 px-3 text-right">Break-Even k*</th>
                        <th className="py-3 px-4 text-right">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#FAFAFA]/10">
                      {arch.layers.map((l) => {
                        const share = arch.total_params > 0 ? (l.params / arch.total_params) * 100 : 0;
                        const isTarget = l.name === 'conv2' || l.name === 'fc1';
                        return (
                          <tr
                            key={l.id}
                            className={`transition-colors ${
                              isTarget ? 'hover:bg-[#10B981]/[0.08] cursor-pointer' : 'hover:bg-white/[0.03]'
                            }`}
                            onClick={() => {
                              if (l.name === 'conv2' || l.name === 'fc1') {
                                onSelectLayer(l.name);
                                onNavigate('matrix');
                              }
                            }}
                          >
                            <td className="py-2.5 px-4 font-medium text-white">{l.name}</td>
                            <td className="py-2.5 px-3 text-[#A1A1AA]">{l.type}</td>
                            <td className="py-2.5 px-3 text-[#D4D4D8]">{l.output_shape}</td>
                            <td className="py-2.5 px-3 text-[#D4D4D8]">{l.matrix_shape ?? '—'}</td>
                            <td className="py-2.5 px-3 text-right text-white">
                              {l.params > 0 ? l.params.toLocaleString() : '0'}
                            </td>
                            <td className="py-2.5 px-3">
                              <div className="flex items-center gap-2">
                                <div className="flex-1 h-1.5 bg-[#09090B]">
                                  <div
                                    className="h-full"
                                    style={{
                                      width: `${Math.min(100, Math.max(share > 0 ? 1.5 : 0, share))}%`,
                                      backgroundColor: isTarget ? '#10B981' : '#71717A',
                                    }}
                                  />
                                </div>
                                <span className="text-[10px] text-[#A1A1AA] w-11 text-right">
                                  {share.toFixed(1)}%
                                </span>
                              </div>
                            </td>
                            <td className="py-2.5 px-3 text-right text-[#D4D4D8]">
                              {l.break_even_rank != null ? l.break_even_rank : '—'}
                            </td>
                            <td className="py-2.5 px-4 text-right">
                              {isTarget ? (
                                <span className="inline-flex items-center gap-1 text-[10px] uppercase tracking-[0.08em] text-[#10B981] border border-[#10B981]/40 px-2 py-0.5">
                                  SVD Target →
                                </span>
                              ) : (
                                <span className="text-[10px] text-[#71717A]">Unchanged</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <p className="text-xs text-[#A1A1AA]">
                  Click <strong className="text-[#10B981]">conv2</strong> or{' '}
                  <strong className="text-[#10B981]">fc1</strong> above to inspect its real flattened weight matrix in{' '}
                  <button
                    type="button"
                    onClick={() => onNavigate('matrix')}
                    className="underline text-[#FAFAFA] hover:text-[#10B981] cursor-pointer"
                  >
                    04 · Weight Matrices
                  </button>
                  .
                </p>
              </>
            )}
          </div>
        </div>
      )}

      {view === 'training' && (
        <div className="w-full h-full pt-28 pb-20 px-6 sm:px-10 overflow-y-auto inner-scroll">
          <div className="mx-auto max-w-6xl space-y-6">
            {base && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                  <div className="text-[#A1A1AA] text-[10px] uppercase">Baseline Test Acc</div>
                  <div className="text-2xl text-[#10B981] mt-1">
                    {Number(base['Test Accuracy (%)']).toFixed(2)}%
                  </div>
                </div>
                <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                  <div className="text-[#A1A1AA] text-[10px] uppercase">Total Parameters</div>
                  <div className="text-2xl text-white mt-1">
                    {Number(base['Total Parameters']).toLocaleString()}
                  </div>
                </div>
                <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                  <div className="text-[#A1A1AA] text-[10px] uppercase">Training Time</div>
                  <div className="text-2xl text-white mt-1">
                    {Number(base['Training Time (s)']).toFixed(1)} s
                  </div>
                </div>
                <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-4">
                  <div className="text-[#A1A1AA] text-[10px] uppercase">Epochs / LR</div>
                  <div className="text-2xl text-white mt-1">
                    {base.Epochs} · {base['Learning Rate']}
                  </div>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-5">
                <h2 className="text-xl text-white mb-3">Loss per Epoch (Real CSV)</h2>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={history}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis dataKey="Epoch" stroke="#A1A1AA" fontSize={11} />
                      <YAxis stroke="#A1A1AA" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#09090B',
                          border: '1px solid #3F3F46',
                          color: '#FAFAFA',
                        }}
                      />
                      <Legend />
                      <Line type="monotone" dataKey="Train Loss" stroke="#10B981" strokeWidth={2.5} />
                      <Line
                        type="monotone"
                        dataKey="Test Loss"
                        stroke="#E4E4E7"
                        strokeWidth={2}
                        strokeDasharray="5 4"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
              <div className="border border-[#E4E4E7]/15 bg-[#18181B] p-5">
                <h2 className="text-xl text-white mb-3">Accuracy per Epoch (Real CSV)</h2>
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={history}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
                      <XAxis dataKey="Epoch" stroke="#A1A1AA" fontSize={11} />
                      <YAxis domain={['auto', 100]} stroke="#A1A1AA" fontSize={11} unit="%" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#09090B',
                          border: '1px solid #3F3F46',
                          color: '#FAFAFA',
                        }}
                      />
                      <Legend />
                      <Line
                        type="monotone"
                        dataKey="Train Accuracy (%)"
                        stroke="#10B981"
                        strokeWidth={2.5}
                      />
                      <Line
                        type="monotone"
                        dataKey="Test Accuracy (%)"
                        stroke="#E4E4E7"
                        strokeWidth={2}
                        strokeDasharray="5 4"
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TOP-LEFT HEADER + VIEW SWITCHER */}
      <div className="fixed left-5 sm:left-8 top-14 z-30 flex flex-wrap items-center gap-3">
        <div className="pointer-events-none mr-1">
          <div className="text-[10px] tracking-[0.12em] uppercase text-[#10B981]">
            01 — CNN Architecture &amp; Training
          </div>
          <h1 className="text-2xl sm:text-3xl font-normal text-white leading-tight">
            MNISTCNN Explorer
          </h1>
        </div>
        <div className="flex border border-[#FAFAFA]/20 bg-[#09090B]/88 backdrop-blur-sm text-xs">
          <button
            type="button"
            onClick={() => setView('3d')}
            className={`px-3 py-1.5 inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
              view === '3d' ? 'bg-[#10B981] text-[#09090B] font-medium' : 'text-[#D4D4D8] hover:text-white'
            }`}
          >
            <Box className="h-3.5 w-3.5" /> 3D Network
          </button>
          <button
            type="button"
            onClick={() => setView('layers')}
            className={`px-3 py-1.5 inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
              view === 'layers' ? 'bg-[#10B981] text-[#09090B] font-medium' : 'text-[#D4D4D8] hover:text-white'
            }`}
          >
            <Layers className="h-3.5 w-3.5" /> Layer Specs
          </button>
          <button
            type="button"
            onClick={() => setView('training')}
            className={`px-3 py-1.5 inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
              view === 'training' ? 'bg-[#10B981] text-[#09090B] font-medium' : 'text-[#D4D4D8] hover:text-white'
            }`}
          >
            <ChartIcon className="h-3.5 w-3.5" /> Training Curves
          </button>
        </div>

        {view === '3d' && !panelOpen && (
          <button
            type="button"
            onClick={() => setPanelOpen(true)}
            className="px-3 py-1.5 border border-[#10B981]/60 bg-[#09090B]/88 text-[#10B981] hover:bg-[#10B981] hover:text-[#09090B] text-xs inline-flex items-center gap-1.5 cursor-pointer transition-colors"
          >
            <SlidersHorizontal className="h-3.5 w-3.5" /> Controls
          </button>
        )}
      </div>

      {/* INTERACTIVE 3D WORKBENCH CONTROLS */}
      {view === '3d' && (
        <>
          {/* Left collapsible control rail */}
          {panelOpen && (
            <aside className="fixed left-5 sm:left-8 top-32 bottom-20 z-20 w-[264px] max-w-[85vw] border border-[#FAFAFA]/16 bg-[#09090B]/86 backdrop-blur-md p-3.5 flex flex-col gap-3.5 overflow-y-auto inner-scroll text-xs">
              <div className="flex items-center justify-between border-b border-[#FAFAFA]/12 pb-2">
                <span className="text-[10px] uppercase tracking-[0.14em] text-[#10B981] inline-flex items-center gap-1.5">
                  <SlidersHorizontal className="h-3 w-3" /> Compression Lab
                </span>
                <button
                  type="button"
                  onClick={() => setPanelOpen(false)}
                  className="text-[#A1A1AA] hover:text-white cursor-pointer"
                  aria-label="Hide controls"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>

              {/* 1. Target Rank Slider + Presets */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-[#A1A1AA] text-[10px] uppercase tracking-[0.1em]">Target Rank k</span>
                  <span className="text-sm font-medium text-white">
                    {isFull ? 'Full (Uncompressed)' : `k = ${rank}`}
                  </span>
                </div>
                <input
                  type="range"
                  min={5}
                  max={64}
                  step={1}
                  value={rank}
                  onChange={(e) => {
                    setSweeping(false);
                    setRank(Number(e.target.value));
                  }}
                  className="w-full accent-[#10B981] cursor-pointer"
                />
                <div className="grid grid-cols-6 gap-1">
                  {[...MEASURED_RANKS, 64].map((k) => {
                    const active = rank === k;
                    return (
                      <button
                        key={k}
                        type="button"
                        onClick={() => {
                          setSweeping(false);
                          setRank(k);
                        }}
                        className={`py-1 text-[10px] border cursor-pointer transition-colors ${
                          active
                            ? 'bg-[#10B981] border-[#10B981] text-[#09090B] font-semibold'
                            : 'border-[#FAFAFA]/16 text-[#D4D4D8] hover:border-[#10B981]/60'
                        }`}
                      >
                        {k === 64 ? 'Full' : k}
                      </button>
                    );
                  })}
                </div>
                <button
                  type="button"
                  onClick={() => setSweeping((s) => !s)}
                  className={`w-full py-1.5 border text-[11px] inline-flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                    sweeping
                      ? 'border-[#10B981] bg-[#10B981]/18 text-[#10B981]'
                      : 'border-[#FAFAFA]/20 text-[#FAFAFA] hover:border-[#10B981]'
                  }`}
                >
                  {sweeping ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                  {sweeping ? 'Pause Rank Sweep' : 'Animate Compression Sweep'}
                </button>
              </div>

              {/* 2. Representation Mode: Contracting Sphere vs Split A·B */}
              <div className="space-y-1.5">
                <div className="text-[#A1A1AA] text-[10px] uppercase tracking-[0.1em]">3D Representation</div>
                <div className="grid grid-cols-2 border border-[#FAFAFA]/18">
                  <button
                    type="button"
                    onClick={() => setSplitView(false)}
                    className={`py-1.5 text-[11px] cursor-pointer transition-colors ${
                      !splitView ? 'bg-[#10B981] text-[#09090B] font-medium' : 'text-[#D4D4D8] hover:text-white'
                    }`}
                  >
                    Sphere Core
                  </button>
                  <button
                    type="button"
                    onClick={() => setSplitView(true)}
                    className={`py-1.5 text-[11px] cursor-pointer transition-colors ${
                      splitView ? 'bg-[#10B981] text-[#09090B] font-medium' : 'text-[#D4D4D8] hover:text-white'
                    }`}
                  >
                    Split A · B
                  </button>
                </div>
                <div className="text-[10px] text-[#71717A] leading-snug">
                  {splitView
                    ? 'Splits the latent layer into A = UₖΣₖ and B = Vₖᵀ linked by k bottleneck modes.'
                    : 'Core contracts with rank k; outer wireframe marks original uncompressed size.'}
                </div>
              </div>

              {/* 3. Method Toggle */}
              <div className="space-y-1.5">
                <div className="text-[#A1A1AA] text-[10px] uppercase tracking-[0.1em]">SVD Algorithm</div>
                <div className="grid grid-cols-2 border border-[#FAFAFA]/18">
                  {(['Truncated SVD', 'Randomized SVD'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setMethod(m)}
                      className={`py-1.5 text-[10px] cursor-pointer transition-colors ${
                        method === m ? 'bg-[#FAFAFA] text-[#09090B] font-medium' : 'text-[#D4D4D8] hover:text-white'
                      }`}
                    >
                      {m === 'Truncated SVD' ? 'Truncated' : 'Randomized'}
                    </button>
                  ))}
                </div>
              </div>

              {/* 4. Layer Focus */}
              <div className="space-y-1.5">
                <div className="text-[#A1A1AA] text-[10px] uppercase tracking-[0.1em]">Highlight Layer</div>
                <div className="grid grid-cols-2 gap-1.5">
                  {(['conv2', 'fc1'] as const).map((l) => (
                    <button
                      key={l}
                      type="button"
                      onClick={() => onSelectLayer(l)}
                      className={`py-1.5 border text-[11px] cursor-pointer transition-colors ${
                        selectedLayer === l
                          ? 'border-[#10B981] bg-[#10B981]/15 text-white'
                          : 'border-[#FAFAFA]/16 text-[#A1A1AA] hover:text-white'
                      }`}
                    >
                      {l} <span className="opacity-60 text-[9px]">{l === 'conv2' ? '64×288' : '128×3136'}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* 5. Input Digit Selector */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-[#A1A1AA] text-[10px] uppercase tracking-[0.1em]">Feed Input Digit</span>
                  <button
                    type="button"
                    onClick={() => setActiveDigit(null)}
                    className={`text-[10px] cursor-pointer ${
                      activeDigit === null ? 'text-[#10B981] underline' : 'text-[#A1A1AA] hover:text-white'
                    }`}
                  >
                    Auto Cycle
                  </button>
                </div>
                <div className="grid grid-cols-5 gap-1">
                  {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((d) => (
                    <button
                      key={d}
                      type="button"
                      onClick={() => {
                        setActiveDigit(d);
                        setPulseCount((c) => c + 1);
                      }}
                      className={`py-1 border text-[11px] cursor-pointer transition-colors ${
                        activeDigit === d
                          ? 'bg-[#FAFAFA] border-[#FAFAFA] text-[#09090B] font-semibold'
                          : 'border-[#FAFAFA]/15 text-[#D4D4D8] hover:border-[#10B981]'
                      }`}
                    >
                      {d}
                    </button>
                  ))}
                </div>
              </div>

              {/* 6. Visual Toggles */}
              <div className="grid grid-cols-3 gap-1 pt-1 border-t border-[#FAFAFA]/12">
                {[
                  { label: 'Streams', val: showConduits, flip: () => setShowConduits((v) => !v) },
                  { label: 'Orbit', val: autoRotate, flip: () => setAutoRotate((v) => !v) },
                  { label: 'Labels', val: showLabels, flip: () => setShowLabels((v) => !v) },
                ].map((tg) => (
                  <button
                    key={tg.label}
                    type="button"
                    onClick={tg.flip}
                    className={`py-1 border text-[10px] cursor-pointer transition-colors ${
                      tg.val
                        ? 'border-[#10B981]/60 bg-[#10B981]/12 text-[#10B981]'
                        : 'border-[#FAFAFA]/14 text-[#71717A]'
                    }`}
                  >
                    {tg.label}
                  </button>
                ))}
              </div>
            </aside>
          )}

          {/* Right Live Compression Telemetry Card */}
          <div className="fixed right-5 sm:right-8 bottom-20 z-20 w-[268px] max-w-[85vw] flex flex-col gap-2">
            <div className="border border-[#FAFAFA]/16 bg-[#09090B]/88 backdrop-blur-md p-3.5 text-xs space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[10px] uppercase tracking-[0.12em] text-[#A1A1AA]">
                  {isFull ? 'Uncompressed Baseline' : method}
                </span>
                <span
                  className={`text-[9px] uppercase px-1.5 py-0.5 border ${
                    csvRow || isFull
                      ? 'border-[#10B981]/45 text-[#10B981]'
                      : 'border-[#FAFAFA]/20 text-[#A1A1AA]'
                  }`}
                >
                  {isFull ? 'Baseline' : csvRow ? 'Measured CSV' : 'Exact Math'}
                </span>
              </div>

              {/* Visual parameter shrinkage bar */}
              <div>
                <div className="flex justify-between text-[11px] mb-1">
                  <span className="text-[#D4D4D8]">
                    <strong className="text-white">{totalParams.toLocaleString()}</strong> / 421,642
                  </span>
                  <span className="text-[#10B981] font-medium">
                    {compressionRatio.toFixed(2)}× ({reductionPct.toFixed(1)}% ↓)
                  </span>
                </div>
                <div className="relative h-2 w-full bg-[#27272A] overflow-hidden">
                  <div
                    className="h-full bg-[#10B981] transition-all duration-300"
                    style={{ width: `${barWidthPct}%` }}
                  />
                </div>
              </div>

              {/* Measured Accuracy / Error / Time when k is tested */}
              <div className="grid grid-cols-3 gap-2 pt-2 border-t border-[#FAFAFA]/12 text-[10px]">
                <div>
                  <div className="text-[#71717A] uppercase">Test Acc</div>
                  <div className="text-sm text-white mt-0.5">
                    {isFull
                      ? base
                        ? `${Number(base['Test Accuracy (%)']).toFixed(2)}%`
                        : '—'
                      : csvRow
                      ? `${csvRow['Test Accuracy (%)'].toFixed(2)}%`
                      : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[#71717A] uppercase">‖W−Wₖ‖F</div>
                  <div className="text-sm text-[#D4D4D8] mt-0.5">
                    {isFull ? '0.00' : csvRow ? csvRow['Reconstruction Error'].toFixed(2) : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[#71717A] uppercase">Decomp</div>
                  <div className="text-sm text-[#D4D4D8] mt-0.5">
                    {isFull
                      ? '—'
                      : csvRow
                      ? `${(csvRow['Decomposition Time (s)'] * 1000).toFixed(1)} ms`
                      : '—'}
                  </div>
                </div>
              </div>

              {/* Selected layer factor math */}
              <div className="pt-2 border-t border-[#FAFAFA]/12 text-[10px] text-[#A1A1AA] flex justify-between">
                <span>
                  <strong className="text-white">{layerMeta.matrix}</strong> ({selectedLayer})
                </span>
                <span className={layerReducedPct >= 0 ? 'text-[#10B981]' : 'text-[#E4E4E7]'}>
                  {layerMeta.comp.toLocaleString()} params ({layerReducedPct >= 0 ? `${layerReducedPct.toFixed(0)}% ↓` : `+${Math.abs(layerReducedPct).toFixed(0)}%`})
                </span>
              </div>
              {!isFull && !csvRow && (
                <div className="text-[9px] text-[#71717A] leading-snug">
                  Exact param math shown. Real accuracy/error measured at k = 5, 10, 20, 30, 50.
                </div>
              )}
            </div>

            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => setPulseCount((c) => c + 1)}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 border border-[#10B981]/60 bg-[#09090B]/88 hover:bg-[#10B981] hover:text-[#09090B] text-white text-xs cursor-pointer transition-colors"
              >
                <Zap className="h-3.5 w-3.5" /> Fire Wave
              </button>
              <button
                type="button"
                onClick={() => onNavigate('dataset')}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 bg-[#059669] hover:bg-white hover:text-[#09090B] text-white text-xs cursor-pointer transition-colors"
              >
                02 · Dataset <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
