import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Loader2, RotateCcw } from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';
import { api } from '../services/api';
import type { SceneId } from '../lib/scenes';

interface PrepData {
  dataset_name: string;
  train_size: number;
  test_size: number;
  total_images: number;
  image_shape: number[];
  num_classes: number;
  train_batch_size: number;
  test_batch_size: number;
  train_batches: number;
  test_batches: number;
  random_seed: number;
  normalization_mean: number;
  normalization_std: number;
  raw_stats: { min: number; max: number; mean: number; std: number };
  normalized_stats: { min: number; max: number; mean: number; std: number };
  class_distribution: { digit: number; train_count: number; test_count: number }[];
  sample_comparison: {
    index: number;
    label: number;
    image_url: string;
    raw_patch_7x7: number[][];
    norm_patch_7x7: number[][];
  };
  isolation_note: string;
}

const PIPELINE_STEPS = [
  { id: 0, title: '01 · Load', desc: 'uint8 [0..255] grayscale image (28×28)' },
  { id: 1, title: '02 · Scale', desc: 'ToTensor() divides by 255 → float [0, 1]' },
  { id: 2, title: '03 · Normalize', desc: 'x̂ = (x − μ) / σ for stable gradients' },
  { id: 3, title: '04 · Batch', desc: 'DataLoader stacks into (B, 1, 28, 28)' },
] as const;

export function SceneDataPrep({ onNavigate }: { onNavigate: (id: SceneId) => void }) {
  const [data, setData] = useState<PrepData | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const [step, setStep] = useState<number>(2);
  const [cellMode, setCellMode] = useState<'both' | 'values' | 'heat'>('both');
  const [customMu, setCustomMu] = useState<number>(0.1307);
  const [customSigma, setCustomSigma] = useState<number>(0.3081);
  const [simBatch, setSimBatch] = useState<number>(64);

  useEffect(() => {
    api
      .dataPreparation()
      .then((res: PrepData) => {
        setData(res);
        setCustomMu(res.normalization_mean);
        setCustomSigma(res.normalization_std);
        setSimBatch(res.train_batch_size);
      })
      .catch((e) => setErr(e instanceof Error ? e.message : 'Unable to load preparation metrics.'))
      .finally(() => setLoading(false));
  }, []);

  const transformedPatch = useMemo(() => {
    if (!data) return null;
    const raw = data.sample_comparison.raw_patch_7x7;
    return raw.map((row) =>
      row.map((px) => {
        if (step === 0) return px;
        const unit = px / 255;
        if (step === 1) return unit;
        return (unit - customMu) / Math.max(0.05, customSigma);
      })
    );
  }, [data, step, customMu, customSigma]);

  const patchStats = useMemo(() => {
    if (!transformedPatch) return null;
    const vals = transformedPatch.flat();
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const variance = vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / vals.length;
    return {
      min: Math.min(...vals),
      max: Math.max(...vals),
      mean,
      std: Math.sqrt(variance),
    };
  }, [transformedPatch]);

  const trainPct = data ? (data.train_size / data.total_images) * 100 : 85.7;
  const simTrainBatches = data ? Math.ceil(data.train_size / simBatch) : 938;
  const simTestBatches = data ? Math.ceil(data.test_size / simBatch) : 157;

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#F4F4F5] overflow-y-auto inner-scroll pt-16 pb-20 px-6 sm:px-10">
      <div className="mx-auto max-w-6xl space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#FAFAFA]/18">
          <div>
            <div className="text-[10px] tracking-[0.14em] uppercase text-[#34D399] font-semibold">
              03 — Preprocessing Pipeline
            </div>
            <h1 className="text-3xl sm:text-5xl font-normal text-[#F4F4F5]">Data Preparation</h1>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('matrix')}
            className="inline-flex items-center gap-2 px-4 py-2 bg-[#18181B] hover:bg-[#059669] text-[#FAFAFA] text-xs cursor-pointer transition-colors"
          >
            Next: 04 · Weight Matrices <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {loading && (
          <div className="py-20 text-center text-sm text-[#B4B4BC] flex justify-center gap-2">
            <Loader2 className="h-4 w-4 animate-spin text-[#34D399]" /> Loading real MNIST preprocessing statistics…
          </div>
        )}
        {err && <div className="border border-[#FAFAFA]/30 p-4 text-sm text-[#F4F4F5] bg-[#323237]">{err}</div>}

        {data && transformedPatch && patchStats && (
          <>
            {/* Interactive 4-Step Pipeline Stepper */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
              {PIPELINE_STEPS.map((ps) => {
                const active = step === ps.id;
                return (
                  <button
                    key={ps.id}
                    type="button"
                    onClick={() => setStep(ps.id)}
                    className={`p-3 border text-left cursor-pointer transition-all ${
                      active
                        ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                        : 'bg-[#323237] text-[#F4F4F5] border-[#FAFAFA]/16 hover:border-[#34D399]'
                    }`}
                  >
                    <div className={`text-xs font-semibold ${active ? 'text-[#10B981]' : 'text-[#34D399]'}`}>
                      {ps.title}
                    </div>
                    <div className={`text-[10px] mt-1 ${active ? 'text-[#D4D4D8]' : 'text-[#B4B4BC]'}`}>
                      {ps.desc}
                    </div>
                  </button>
                );
              })}
            </div>

            {/* Train/Test Split Ratio Bar */}
            <div className="bg-[#323237] border border-[#FAFAFA]/14 p-4 space-y-2">
              <div className="flex flex-wrap justify-between text-xs">
                <span>
                  <strong className="text-[#F4F4F5]">Train:</strong> {data.train_size.toLocaleString()} ({trainPct.toFixed(1)}%) ·{' '}
                  <strong className="text-[#34D399]">Held-out Test:</strong> {data.test_size.toLocaleString()} ({(100 - trainPct).toFixed(1)}%)
                </span>
                <span className="text-[#B4B4BC]">Seed {data.random_seed} · {data.num_classes} classes · ({data.image_shape.join(', ')})</span>
              </div>
              <div className="h-3 w-full flex overflow-hidden border border-[#FAFAFA]/16">
                <div className="h-full bg-[#18181B]" style={{ width: `${trainPct}%` }} />
                <div className="h-full bg-[#059669]" style={{ width: `${100 - trainPct}%` }} />
              </div>
              <div className="text-[11px] text-[#D4D4D8]">{data.isolation_note}</div>
            </div>

            {/* Interactive Transform Sandbox + Real Class Distribution */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              <div className="lg:col-span-6 bg-[#323237] border border-[#FAFAFA]/14 p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-xl text-[#F4F4F5]">
                      Sample #{data.sample_comparison.index} (Label {data.sample_comparison.label})
                    </h2>
                    <div className="text-[10px] text-[#B4B4BC]">
                      Live 7×7 center patch · {PIPELINE_STEPS[step].title}
                    </div>
                  </div>
                  <div className="flex border border-[#FAFAFA]/22 text-[10px]">
                    {(['both', 'values', 'heat'] as const).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => setCellMode(m)}
                        className={`px-2.5 py-1 capitalize cursor-pointer ${
                          cellMode === m ? 'bg-[#059669] text-[#FAFAFA]' : 'text-[#D4D4D8]'
                        }`}
                      >
                        {m}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="flex flex-col sm:flex-row gap-4 items-start">
                  <img
                    src={data.sample_comparison.image_url}
                    alt="Real MNIST sample"
                    className="h-28 w-28 bg-black border border-[#FAFAFA]/25 shrink-0"
                    style={{ imageRendering: 'pixelated' }}
                  />
                  <div className="flex-1 w-full grid grid-cols-7 gap-1 text-[9px] text-center">
                    {transformedPatch.map((row, ri) =>
                      row.map((v, ci) => {
                        const span = Math.max(0.01, patchStats.max - patchStats.min);
                        const norm = (v - patchStats.min) / span;
                        const bg =
                          cellMode === 'values'
                            ? '#1F1F23'
                            : `rgba(16, 185, 129, ${0.08 + norm * 0.78})`;
                        const textColor =
                          cellMode !== 'values' && norm > 0.62 ? '#09090B' : '#F4F4F5';
                        return (
                          <div
                            key={`${ri}-${ci}`}
                            className="py-2 border border-[#FAFAFA]/12 transition-colors"
                            style={{ backgroundColor: bg, color: textColor }}
                            title={`Patch[${ri},${ci}] = ${v.toFixed(3)}`}
                          >
                            {cellMode === 'heat'
                              ? ' '
                              : step === 0
                              ? Math.round(v)
                              : v.toFixed(step === 1 ? 2 : 1)}
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>

                {/* Live μ / σ normalization simulator */}
                <div className="pt-3 border-t border-[#FAFAFA]/14 space-y-2.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] uppercase tracking-[0.08em] text-[#34D399] font-semibold">
                      Interactive Normalization Formula: (x − μ) / σ
                    </span>
                    <button
                      type="button"
                      onClick={() => {
                        setCustomMu(data.normalization_mean);
                        setCustomSigma(data.normalization_std);
                        setStep(2);
                      }}
                      className="text-[10px] text-[#D4D4D8] hover:text-[#34D399] inline-flex items-center gap-1 cursor-pointer"
                    >
                      <RotateCcw className="h-3 w-3" /> Reset MNIST
                    </button>
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <label className="text-[10px] text-[#D4D4D8]">
                      Mean μ = <strong className="text-[#F4F4F5]">{customMu.toFixed(4)}</strong>
                      <input
                        type="range"
                        min={0}
                        max={0.5}
                        step={0.005}
                        value={customMu}
                        onChange={(e) => {
                          setStep(2);
                          setCustomMu(Number(e.target.value));
                        }}
                        className="w-full accent-[#10B981] mt-1 cursor-pointer"
                      />
                    </label>
                    <label className="text-[10px] text-[#D4D4D8]">
                      Std σ = <strong className="text-[#F4F4F5]">{customSigma.toFixed(4)}</strong>
                      <input
                        type="range"
                        min={0.1}
                        max={0.8}
                        step={0.005}
                        value={customSigma}
                        onChange={(e) => {
                          setStep(2);
                          setCustomSigma(Number(e.target.value));
                        }}
                        className="w-full accent-[#10B981] mt-1 cursor-pointer"
                      />
                    </label>
                  </div>
                  <div className="grid grid-cols-4 gap-2 text-[10px] bg-[#1F1F23] p-2.5 border border-[#FAFAFA]/12">
                    <div>Min: <strong>{patchStats.min.toFixed(2)}</strong></div>
                    <div>Max: <strong>{patchStats.max.toFixed(2)}</strong></div>
                    <div>Patch μ: <strong>{patchStats.mean.toFixed(2)}</strong></div>
                    <div>Patch σ: <strong>{patchStats.std.toFixed(2)}</strong></div>
                  </div>
                </div>
              </div>

              {/* Right: Class Balance + Interactive Batch Calculator */}
              <div className="lg:col-span-6 space-y-5">
                <div className="bg-[#323237] border border-[#FAFAFA]/14 p-5">
                  <h2 className="text-xl text-[#F4F4F5] mb-3">Train &amp; Test Class Distribution</h2>
                  <div className="h-48">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={data.class_distribution}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(250,250,250,0.1)" />
                        <XAxis dataKey="digit" stroke="#D4D4D8" fontSize={11} />
                        <YAxis stroke="#D4D4D8" fontSize={11} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#18181B',
                            border: '1px solid #3F3F46',
                            color: '#FAFAFA',
                          }}
                        />
                        <Bar dataKey="train_count" name="Train" fill="#E4E4E7" />
                        <Bar dataKey="test_count" name="Test" fill="#10B981" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Batch Size Calculator */}
                <div className="bg-[#323237] border border-[#FAFAFA]/14 p-5 space-y-3 text-xs">
                  <div className="flex items-center justify-between">
                    <h3 className="text-lg text-[#F4F4F5]">DataLoader Batch Simulator</h3>
                    <span className="text-[#34D399] font-semibold">Tensor: ({simBatch}, 1, 28, 28)</span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {[16, 32, 64, 128, 256, 512].map((b) => (
                      <button
                        key={b}
                        type="button"
                        onClick={() => {
                          setSimBatch(b);
                          setStep(3);
                        }}
                        className={`px-3 py-1 border cursor-pointer transition-colors ${
                          simBatch === b
                            ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                            : 'bg-[#1F1F23] border-[#FAFAFA]/20 text-[#F4F4F5] hover:border-[#34D399]'
                        }`}
                      >
                        B={b}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-[11px] bg-[#1F1F23] border border-[#FAFAFA]/12 p-3">
                    <div>
                      <div className="text-[#B4B4BC] text-[9px] uppercase">Train Batches / Epoch</div>
                      <div className="text-lg font-medium text-[#F4F4F5]">{simTrainBatches.toLocaleString()}</div>
                    </div>
                    <div>
                      <div className="text-[#B4B4BC] text-[9px] uppercase">Test Batches / Eval</div>
                      <div className="text-lg font-medium text-[#34D399]">{simTestBatches.toLocaleString()}</div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
