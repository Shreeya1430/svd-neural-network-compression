import { useEffect, useState } from 'react';
import { Loader2, ArrowRight } from 'lucide-react';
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

export function SceneDataPrep({ onNavigate }: { onNavigate: (id: SceneId) => void }) {
  const [data, setData] = useState<PrepData | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [showNorm, setShowNorm] = useState(true);

  useEffect(() => {
    api
      .dataPreparation()
      .then(setData)
      .catch((e) => setErr(e instanceof Error ? e.message : 'Unable to load preparation metrics.'))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#09090B] overflow-y-auto inner-scroll pt-16 pb-20 px-6 sm:px-10">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#18181B]/18">
          <div>
            <div className="text-[10px] tracking-[0.14em] uppercase text-[#047857] font-semibold">
              03 — Preprocessing Pipeline
            </div>
            <h1 className="text-3xl sm:text-5xl font-normal text-[#09090B]">Data Preparation</h1>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('matrix')}
            className="inline-flex items-center gap-2 px-4 py-2 bg-[#18181B] hover:bg-[#047857] text-[#FAFAFA] text-xs cursor-pointer transition-colors"
          >
            Next: 04 · Weight Matrices <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {loading && (
          <div className="py-20 text-center text-sm text-[#52525B] flex justify-center gap-2">
            <Loader2 className="h-4 w-4 animate-spin text-[#047857]" /> Loading real MNIST preprocessing statistics…
          </div>
        )}
        {err && <div className="border border-[#18181B]/30 p-4 text-sm text-[#09090B] bg-[#E4E4E7]">{err}</div>}

        {data && (
          <>
            {/* Key Pipeline KPIs */}
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              {[
                { k: 'Train / Test Split', v: `${data.train_size.toLocaleString()} / ${data.test_size.toLocaleString()}` },
                { k: 'Input Tensor', v: `(${data.image_shape.join(', ')})` },
                { k: 'Batch Size (Tr / Te)', v: `${data.train_batch_size} / ${data.test_batch_size}` },
                { k: 'Normalization', v: `μ=${data.normalization_mean}, σ=${data.normalization_std}` },
                { k: 'Fixed Seed', v: `${data.random_seed}` },
              ].map((s) => (
                <div key={s.k} className="bg-[#E4E4E7] border border-[#18181B]/14 p-4">
                  <div className="text-[10px] text-[#52525B] uppercase">{s.k}</div>
                  <div className="text-lg font-medium mt-1 text-[#09090B]">{s.v}</div>
                </div>
              ))}
            </div>

            <div className="bg-[#E4E4E7] border-l-4 border-[#047857] p-4 text-xs text-[#27272A]">
              <strong>Strict Holdout Policy:</strong> {data.isolation_note}
            </div>

            {/* Raw vs Normalized Comparison + Interactive 7x7 Pixel Inspector */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-6 bg-[#E4E4E7] border border-[#18181B]/14 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <h2 className="text-xl text-[#09090B]">Sample #{data.sample_comparison.index} (Label {data.sample_comparison.label})</h2>
                  <div className="flex border border-[#18181B]/22 text-xs">
                    <button
                      type="button"
                      onClick={() => setShowNorm(false)}
                      className={`px-3 py-1 cursor-pointer transition-colors ${!showNorm ? 'bg-[#18181B] text-[#FAFAFA]' : 'text-[#3F3F46]'}`}
                    >
                      Raw [0–255]
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowNorm(true)}
                      className={`px-3 py-1 cursor-pointer transition-colors ${showNorm ? 'bg-[#047857] text-[#FAFAFA]' : 'text-[#3F3F46]'}`}
                    >
                      Normalized
                    </button>
                  </div>
                </div>

                <div className="flex flex-col sm:flex-row gap-4 items-start">
                  <img
                    src={data.sample_comparison.image_url}
                    alt="Real MNIST sample"
                    className="h-28 w-28 bg-black border border-[#18181B]/25 shrink-0"
                    style={{ imageRendering: 'pixelated' }}
                  />
                  <div className="flex-1 w-full grid grid-cols-7 gap-1 text-[9px] text-center">
                    {(showNorm
                      ? data.sample_comparison.norm_patch_7x7
                      : data.sample_comparison.raw_patch_7x7
                    ).map((row, ri) =>
                      row.map((v, ci) => {
                        const active = showNorm ? v > 0.0 : v > 30;
                        return (
                          <div
                            key={`${ri}-${ci}`}
                            className="py-1.5 border border-[#18181B]/12"
                            style={{
                              backgroundColor: active ? 'rgba(4, 120, 87, 0.22)' : '#D4D4D8',
                              color: '#09090B',
                            }}
                          >
                            {showNorm ? v.toFixed(1) : Math.round(v)}
                          </div>
                        );
                      })
                    )}
                  </div>
                </div>

                <div className="mt-4 pt-3 border-t border-[#18181B]/14 grid grid-cols-2 gap-4 text-xs text-[#27272A]">
                  <div>
                    <div className="text-[#52525B] text-[10px] uppercase">Raw Tensor [0, 1]</div>
                    <div>min {data.raw_stats.min} · max {data.raw_stats.max}</div>
                    <div>μ {data.raw_stats.mean} · σ {data.raw_stats.std}</div>
                  </div>
                  <div>
                    <div className="text-[#047857] text-[10px] uppercase">Normalized (x − 0.1307) / 0.3081</div>
                    <div>min {data.normalized_stats.min} · max {data.normalized_stats.max}</div>
                    <div>μ {data.normalized_stats.mean} · σ {data.normalized_stats.std}</div>
                  </div>
                </div>
              </div>

              {/* Real Class Balance Chart */}
              <div className="lg:col-span-6 bg-[#E4E4E7] border border-[#18181B]/14 p-5">
                <h2 className="text-xl text-[#09090B] mb-3">Train &amp; Test Class Distribution</h2>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={data.class_distribution}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(9,9,11,0.1)" />
                      <XAxis dataKey="digit" stroke="#3F3F46" fontSize={11} />
                      <YAxis stroke="#3F3F46" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#18181B',
                          border: '1px solid #3F3F46',
                          color: '#FAFAFA',
                        }}
                      />
                      <Bar dataKey="train_count" name="Train" fill="#18181B" />
                      <Bar dataKey="test_count" name="Test" fill="#047857" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
