import { useMemo, useState } from 'react';
import { Download, Loader2, Play } from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from 'recharts';
import { api } from '../services/api';
import type { SingleModelEvalDTO, ThreeModelEvalResponse } from '../types/api';

function ConfusionMatrix({
  matrix,
  title,
  normalized,
  selectedCell,
  onSelectCell,
}: {
  matrix: number[][];
  title: string;
  normalized: boolean;
  selectedCell: { r: number; c: number } | null;
  onSelectCell: (r: number, c: number) => void;
}) {
  const maxVal = Math.max(1, ...matrix.flat());
  return (
    <div className="bg-[#323237] border border-[#FAFAFA]/16 p-4">
      <div className="text-xs font-semibold text-[#34D399] mb-2">{title}</div>
      <div className="grid grid-cols-11 gap-[2px] text-[9px] text-center">
        <div />
        {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((c) => (
          <div key={c} className="text-[#B4B4BC] font-semibold">
            {c}
          </div>
        ))}
        {matrix.map((row, r) => {
          const rowSum = row.reduce((a, b) => a + b, 0) || 1;
          return (
            <>
              <div key={`rl-${r}`} className="flex items-center justify-center text-[#B4B4BC] font-semibold">
                {r}
              </div>
              {row.map((val, c) => {
                const ratio = normalized ? val / rowSum : val / maxVal;
                const norm = Math.sqrt(ratio);
                const isDiag = r === c;
                const isSel = selectedCell?.r === r && selectedCell?.c === c;
                const bg =
                  val === 0
                    ? '#1F1F23'
                    : isDiag
                    ? `rgba(16, 185, 129, ${0.22 + norm * 0.78})`
                    : `rgba(228, 228, 231, ${0.2 + norm * 0.72})`;
                return (
                  <button
                    key={`${r}-${c}`}
                    type="button"
                    onClick={() => onSelectCell(r, c)}
                    title={`True ${r} → Pred ${c}: ${val} (${((val / rowSum) * 100).toFixed(1)}%)`}
                    className={`aspect-square flex items-center justify-center text-[7px] cursor-pointer transition-transform ${
                      isSel ? 'ring-2 ring-[#FAFAFA] scale-110 z-10 relative' : ''
                    }`}
                    style={{
                      backgroundColor: bg,
                      color: val === 0 ? '#52525B' : norm > 0.5 ? '#09090B' : '#F4F4F5',
                    }}
                  >
                    {val > 0 ? (normalized ? `${Math.round((val / rowSum) * 100)}` : val) : ''}
                  </button>
                );
              })}
            </>
          );
        })}
      </div>
      <div className="mt-2 flex justify-between text-[9px] text-[#B4B4BC]">
        <span>Click any cell to filter errors</span>
        <span>{normalized ? 'Row %' : 'Counts'}</span>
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
  const [normalized, setNormalized] = useState(false);
  const [selectedCell, setSelectedCell] = useState<{ r: number; c: number } | null>(null);

  const runEval = async (targetRank = rank) => {
    setLoading(true);
    setErr(null);
    setSelectedCell(null);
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

  const recallData = useMemo(() => {
    if (!data) return [];
    return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((d) => {
      const getRec = (cm: number[][]) => {
        const s = cm[d].reduce((a, b) => a + b, 0) || 1;
        return Number(((cm[d][d] / s) * 100).toFixed(2));
      };
      return {
        digit: String(d),
        Baseline: getRec(data.models.baseline.confusion_matrix),
        Truncated: getRec(data.models.truncated.confusion_matrix),
        Randomized: getRec(data.models.randomized.confusion_matrix),
      };
    });
  }, [data]);

  const activeMisc = useMemo(() => {
    if (!data) return [];
    const list = data.models[miscTab].misclassified;
    if (!selectedCell) return list;
    if (selectedCell.r === selectedCell.c) {
      return list.filter((it) => it.true_label === selectedCell.r);
    }
    const exact = list.filter(
      (it) => it.true_label === selectedCell.r && it.predicted_label === selectedCell.c
    );
    return exact.length > 0 ? exact : list.filter((it) => it.true_label === selectedCell.r);
  }, [data, miscTab, selectedCell]);

  const downloadJson = () => {
    if (!data) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `mnist_evaluation_k${data.rank}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#F4F4F5] overflow-y-auto inner-scroll pt-16 pb-20 px-6 sm:px-10">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#FAFAFA]/18">
          <div>
            <div className="text-[10px] tracking-[0.14em] uppercase text-[#34D399] font-semibold">
              09 — Held-Out 10,000-Image Test Set
            </div>
            <h1 className="text-3xl sm:text-5xl font-normal text-[#F4F4F5]">
              3-Model Evaluation
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-[#B4B4BC]">Rank:</span>
            {[5, 10, 20, 30, 50].map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setRank(k)}
                className={`px-2.5 py-1.5 border cursor-pointer transition-colors ${
                  rank === k
                    ? 'bg-[#059669] text-[#FAFAFA] border-[#10B981]'
                    : 'bg-[#323237] border-[#FAFAFA]/22 text-[#F4F4F5] hover:border-[#34D399]'
                }`}
              >
                k={k}
              </button>
            ))}
            <button
              type="button"
              disabled={loading}
              onClick={() => runEval(rank)}
              className="px-4 py-1.5 bg-[#18181B] hover:bg-[#059669] text-[#FAFAFA] inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-45 transition-colors"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3 w-3" />}
              Evaluate All 3
            </button>
            {data && (
              <button
                type="button"
                onClick={downloadJson}
                className="px-2.5 py-1.5 border border-[#FAFAFA]/25 bg-[#323237] inline-flex items-center gap-1 cursor-pointer hover:border-[#34D399]"
              >
                <Download className="h-3.5 w-3.5" /> JSON
              </button>
            )}
          </div>
        </div>

        {err && (
          <div className="p-4 border border-[#FAFAFA]/30 bg-[#323237] text-sm text-[#F4F4F5]">{err}</div>
        )}

        {!data && !loading && (
          <div className="border border-dashed border-[#FAFAFA]/30 bg-[#323237] p-12 text-center">
            <h2 className="text-2xl text-[#F4F4F5]">Ready to Evaluate on 10,000 Test Digits</h2>
            <p className="text-sm text-[#D4D4D8] mt-2 max-w-lg mx-auto">
              Runs the exact same held-out MNIST test set through the Original Baseline CNN,
              Truncated SVD (k={rank}), and Randomized SVD (k={rank}) to produce real accuracies,
              per-digit recall bars, clickable 10×10 confusion matrices, and misclassified samples.
            </p>
            <button
              type="button"
              onClick={() => runEval(rank)}
              className="mt-5 px-6 py-2.5 bg-[#059669] hover:bg-[#18181B] text-[#FAFAFA] text-xs cursor-pointer transition-colors"
            >
              Run Evaluation (k={rank})
            </button>
          </div>
        )}

        {loading && (
          <div className="bg-[#323237] border border-[#FAFAFA]/16 p-12 text-center text-sm text-[#D4D4D8] flex flex-col items-center gap-3">
            <Loader2 className="h-7 w-7 animate-spin text-[#34D399]" />
            <span>Evaluating Baseline, Truncated SVD (k={rank}), and Randomized SVD (k={rank}) on 10,000 MNIST images…</span>
          </div>
        )}

        {data && !loading && (
          <>
            {/* Summary Comparison Table */}
            <div className="bg-[#323237] border border-[#FAFAFA]/16 overflow-x-auto">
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
                <tbody className="divide-y divide-[#FAFAFA]/12">
                  {modelList.map((m) => (
                    <tr key={m.name} className="hover:bg-[#1F1F23]/60">
                      <td className="py-3 px-4 font-semibold text-[#34D399]">{m.name}</td>
                      <td className="py-3 px-3 font-semibold text-[#F4F4F5]">{m.accuracy_pct.toFixed(2)}%</td>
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

            {/* Per-Digit Recall Comparison Chart */}
            <div className="bg-[#323237] border border-[#FAFAFA]/16 p-5">
              <div className="flex flex-wrap justify-between items-center gap-2 mb-3">
                <h2 className="text-xl text-[#F4F4F5]">Per-Digit Recall (%) Across All 3 Models</h2>
                <span className="text-[10px] text-[#B4B4BC]">Computed live from the 10×10 confusion matrices</span>
              </div>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={recallData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(250,250,250,0.1)" />
                    <XAxis dataKey="digit" stroke="#D4D4D8" fontSize={11} />
                    <YAxis domain={[90, 100]} stroke="#D4D4D8" fontSize={11} unit="%" />
                    <Tooltip contentStyle={{ backgroundColor: '#18181B', border: '1px solid #3F3F46', color: '#FAFAFA', fontSize: 11 }} />
                    <Legend />
                    <Bar dataKey="Baseline" fill="#FAFAFA" />
                    <Bar dataKey="Truncated" fill="#10B981" />
                    <Bar dataKey="Randomized" fill="#A1A1AA" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Confusion Matrices Controls + 3 Matrices */}
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="text-[#D4D4D8] font-medium">Confusion Matrices</span>
                  {selectedCell && (
                    <button
                      type="button"
                      onClick={() => setSelectedCell(null)}
                      className="text-[10px] px-2 py-0.5 bg-[#18181B] text-[#FAFAFA] cursor-pointer"
                    >
                      Filter: True {selectedCell.r} → Pred {selectedCell.c} ✕
                    </button>
                  )}
                </div>
                <div className="flex border border-[#FAFAFA]/22 text-[10px]">
                  <button
                    type="button"
                    onClick={() => setNormalized(false)}
                    className={`px-2.5 py-1 cursor-pointer ${!normalized ? 'bg-[#18181B] text-[#FAFAFA]' : 'bg-[#323237]'}`}
                  >
                    Raw Counts
                  </button>
                  <button
                    type="button"
                    onClick={() => setNormalized(true)}
                    className={`px-2.5 py-1 cursor-pointer ${normalized ? 'bg-[#059669] text-[#FAFAFA]' : 'bg-[#323237]'}`}
                  >
                    Row %
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
                <ConfusionMatrix title="Baseline CNN" matrix={data.models.baseline.confusion_matrix} normalized={normalized} selectedCell={selectedCell} onSelectCell={(r, c) => setSelectedCell({ r, c })} />
                <ConfusionMatrix title={`Truncated SVD (k=${data.rank})`} matrix={data.models.truncated.confusion_matrix} normalized={normalized} selectedCell={selectedCell} onSelectCell={(r, c) => setSelectedCell({ r, c })} />
                <ConfusionMatrix title={`Randomized SVD (k=${data.rank})`} matrix={data.models.randomized.confusion_matrix} normalized={normalized} selectedCell={selectedCell} onSelectCell={(r, c) => setSelectedCell({ r, c })} />
              </div>
            </div>

            {/* Real Misclassified Examples */}
            <div className="bg-[#323237] border border-[#FAFAFA]/16 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                <h2 className="text-xl text-[#F4F4F5]">
                  Misclassified Examples {selectedCell ? `(filtered near ${selectedCell.r} → ${selectedCell.c})` : ''}
                </h2>
                <div className="flex gap-1.5 text-xs">
                  {(['baseline', 'truncated', 'randomized'] as const).map((t) => (
                    <button
                      key={t}
                      type="button"
                      onClick={() => setMiscTab(t)}
                      className={`px-3 py-1 border cursor-pointer capitalize transition-colors ${
                        miscTab === t
                          ? 'bg-[#059669] text-[#FAFAFA] border-[#10B981]'
                          : 'bg-[#1F1F23] border-[#FAFAFA]/22 text-[#F4F4F5] hover:border-[#34D399]'
                      }`}
                    >
                      {t} ({data.models[t].error_count})
                    </button>
                  ))}
                </div>
              </div>

              {activeMisc.length === 0 ? (
                <div className="text-xs text-[#B4B4BC] py-6 text-center">
                  No matching samples in the returned top-12 misclassified preview.{' '}
                  <button type="button" onClick={() => setSelectedCell(null)} className="underline text-[#34D399] cursor-pointer">
                    Clear filter
                  </button>
                </div>
              ) : (
                <div className="grid grid-cols-3 sm:grid-cols-6 gap-3">
                  {activeMisc.map((item) => (
                    <div key={item.index} className="border border-[#FAFAFA]/16 p-2 bg-[#1F1F23]">
                      <img
                        src={item.image_data_url}
                        alt={`Misclassified digit ${item.true_label}`}
                        className="w-full aspect-square bg-[#09090B]"
                        style={{ imageRendering: 'pixelated' }}
                      />
                      <div className="mt-1.5 text-[11px] flex justify-between text-[#F4F4F5]">
                        <span>T:<strong>{item.true_label}</strong></span>
                        <span className="text-[#D4D4D8]">P:<strong>{item.predicted_label}</strong></span>
                      </div>
                      <div className="text-[9px] text-[#B4B4BC]">#{item.index} · {item.confidence_pct.toFixed(1)}%</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
