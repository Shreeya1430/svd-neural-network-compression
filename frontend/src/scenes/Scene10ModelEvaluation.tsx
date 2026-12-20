import { useState } from 'react';
import { Loader2, Play } from 'lucide-react';
import { api } from '../services/api';
import type { SingleModelEvalDTO, ThreeModelEvalResponse } from '../types/api';

function ConfusionMatrix({
  matrix,
  title,
}: {
  matrix: number[][];
  title: string;
}) {
  const maxVal = Math.max(1, ...matrix.flat());
  return (
    <div className="bg-[#E4E4E7] border border-[#18181B]/16 p-4">
      <div className="text-xs font-semibold text-[#047857] mb-2">{title}</div>
      <div className="grid grid-cols-11 gap-[2px] text-[9px] text-center">
        <div />
        {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((c) => (
          <div key={c} className="text-[#52525B] font-semibold">
            {c}
          </div>
        ))}
        {matrix.map((row, r) => (
          <>
            <div key={`rl-${r}`} className="flex items-center justify-center text-[#52525B] font-semibold">
              {r}
            </div>
            {row.map((val, c) => {
              const norm = Math.sqrt(val / maxVal);
              const isDiag = r === c;
              const bg =
                val === 0
                  ? '#D4D4D8'
                  : isDiag
                  ? `rgba(4, 120, 87, ${0.22 + norm * 0.78})`
                  : `rgba(24, 24, 27, ${0.18 + norm * 0.72})`;
              return (
                <div
                  key={`${r}-${c}`}
                  title={`True ${r} → Pred ${c}: ${val}`}
                  className="aspect-square flex items-center justify-center text-[8px]"
                  style={{
                    backgroundColor: bg,
                    color: val > 0 && norm > 0.5 ? '#FAFAFA' : '#09090B',
                  }}
                >
                  {val > 0 ? val : ''}
                </div>
              );
            })}
          </>
        ))}
      </div>
      <div className="mt-2 flex justify-between text-[9px] text-[#52525B]">
        <span>Rows: True label · Cols: Predicted</span>
        <span>Emerald: Correct · Charcoal: Errors</span>
      </div>
    </div>
  );
}

export function Scene10ModelEvaluation() {
  const [rank, setRank] = useState(20);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [data, setData] = useState<ThreeModelEvalResponse | null>(null);
  const [miscTab, setMiscTab] = useState<'baseline' | 'truncated' | 'randomized'>('truncated');

  const runEval = async (targetRank = rank) => {
    setLoading(true);
    setErr(null);
    try {
      const res = await api.mnistEvaluation({ rank: targetRank });
      setData(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Evaluation failed.');
    } finally {
      setLoading(false);
    }
  };

  const modelList: SingleModelEvalDTO[] = data
    ? [data.models.baseline, data.models.truncated, data.models.randomized]
    : [];

  const activeMisc = data ? data.models[miscTab].misclassified : [];

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#18181B] overflow-y-auto inner-scroll pt-16 pb-20 px-6 sm:px-10">
      <div className="mx-auto max-w-6xl space-y-7">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#18181B]/18">
          <div>
            <div className="text-[10px] tracking-[0.14em] uppercase text-[#047857] font-semibold">
              09 — Held-Out 10,000-Image Test Set
            </div>
            <h1 className="text-3xl sm:text-5xl font-normal text-[#09090B]">
              3-Model Evaluation
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-[#52525B]">SVD Rank:</span>
            {[5, 10, 20, 30, 50].map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setRank(k)}
                className={`px-2.5 py-1.5 border cursor-pointer transition-colors ${
                  rank === k
                    ? 'bg-[#047857] text-[#FAFAFA] border-[#047857]'
                    : 'bg-[#E4E4E7] border-[#18181B]/22 text-[#18181B] hover:border-[#047857]'
                }`}
              >
                k={k}
              </button>
            ))}
            <button
              type="button"
              disabled={loading}
              onClick={() => runEval(rank)}
              className="px-4 py-1.5 bg-[#18181B] hover:bg-[#047857] text-[#FAFAFA] inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45 transition-colors"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3 w-3" />}
              Evaluate All 3 Models
            </button>
          </div>
        </div>

        {err && (
          <div className="p-4 border border-[#18181B]/30 bg-[#E4E4E7] text-sm text-[#09090B]">{err}</div>
        )}

        {!data && !loading && (
          <div className="border border-dashed border-[#18181B]/30 bg-[#E4E4E7] p-12 text-center">
            <h2 className="text-2xl text-[#09090B]">Ready to Evaluate on 10,000 Test Digits</h2>
            <p className="text-sm text-[#3F3F46] mt-2 max-w-lg mx-auto">
              Runs the exact same held-out MNIST test set through the Original Baseline CNN,
              Truncated SVD (k={rank}), and Randomized SVD (k={rank}) to produce real accuracies,
              10×10 confusion matrices, and misclassified examples.
            </p>
            <button
              type="button"
              onClick={() => runEval(rank)}
              className="mt-5 px-6 py-2.5 bg-[#047857] hover:bg-[#18181B] text-[#FAFAFA] text-xs cursor-pointer transition-colors"
            >
              Run Evaluation (k={rank})
            </button>
          </div>
        )}

        {loading && (
          <div className="bg-[#E4E4E7] border border-[#18181B]/16 p-12 text-center text-sm text-[#3F3F46] flex flex-col items-center gap-3">
            <Loader2 className="h-7 w-7 animate-spin text-[#047857]" />
            <span>Evaluating Baseline, Truncated SVD (k={rank}), and Randomized SVD (k={rank}) on 10,000 MNIST images…</span>
          </div>
        )}

        {data && !loading && (
          <>
            {/* Summary Comparison Table */}
            <div className="bg-[#E4E4E7] border border-[#18181B]/16 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#18181B] text-[#FAFAFA]">
                  <tr>
                    <th className="py-3 px-4">Model</th>
                    <th className="py-3 px-3">Accuracy</th>
                    <th className="py-3 px-3">Errors / 10k</th>
                    <th className="py-3 px-3">Parameters</th>
                    <th className="py-3 px-3">CR</th>
                    <th className="py-3 px-3">Reduction</th>
                    <th className="py-3 px-3">‖E‖_F</th>
                    <th className="py-3 px-4">Inference (s)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#18181B]/12">
                  {modelList.map((m) => (
                    <tr key={m.name} className="hover:bg-[#D4D4D8]/60">
                      <td className="py-3 px-4 font-semibold text-[#047857]">{m.name}</td>
                      <td className="py-3 px-3 font-semibold text-[#09090B]">{m.accuracy_pct.toFixed(2)}%</td>
                      <td className="py-3 px-3">{m.error_count}</td>
                      <td className="py-3 px-3">{m.parameters.toLocaleString()}</td>
                      <td className="py-3 px-3">{m.compression_ratio.toFixed(2)}×</td>
                      <td className="py-3 px-3">{m.parameter_reduction_pct.toFixed(2)}%</td>
                      <td className="py-3 px-3">{m.frobenius_error.toFixed(4)}</td>
                      <td className="py-3 px-4">{m.inference_time_s.toFixed(2)} s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* 3 Real 10×10 Confusion Matrices */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <ConfusionMatrix title="Baseline CNN" matrix={data.models.baseline.confusion_matrix} />
              <ConfusionMatrix title={`Truncated SVD (k=${data.rank})`} matrix={data.models.truncated.confusion_matrix} />
              <ConfusionMatrix title={`Randomized SVD (k=${data.rank})`} matrix={data.models.randomized.confusion_matrix} />
            </div>

            {/* Real Misclassified Examples */}
            <div className="bg-[#E4E4E7] border border-[#18181B]/16 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <h2 className="text-xl text-[#09090B]">Misclassified Examples</h2>
                <div className="flex gap-1.5 text-xs">
                  {(['baseline', 'truncated', 'randomized'] as const).map((t) => (
                    <button
                      key={t}
                      type="button"
                      onClick={() => setMiscTab(t)}
                      className={`px-3 py-1 border cursor-pointer capitalize transition-colors ${
                        miscTab === t
                          ? 'bg-[#047857] text-[#FAFAFA] border-[#047857]'
                          : 'bg-[#D4D4D8] border-[#18181B]/22 text-[#18181B] hover:border-[#047857]'
                      }`}
                    >
                      {t} ({data.models[t].error_count})
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-3 sm:grid-cols-6 gap-3">
                {activeMisc.map((item) => (
                  <div key={item.index} className="border border-[#18181B]/16 p-2 bg-[#D4D4D8]">
                    <img
                      src={item.image_data_url}
                      alt={`Misclassified digit ${item.true_label}`}
                      className="w-full aspect-square bg-[#09090B]"
                      style={{ imageRendering: 'pixelated' }}
                    />
                    <div className="mt-1.5 text-[11px] flex justify-between text-[#09090B]">
                      <span>T:<strong>{item.true_label}</strong></span>
                      <span className="text-[#3F3F46]">P:<strong>{item.predicted_label}</strong></span>
                    </div>
                    <div className="text-[9px] text-[#52525B]">#{item.index} · {item.confidence_pct.toFixed(1)}%</div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
