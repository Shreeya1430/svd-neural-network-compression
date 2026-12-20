import { useEffect, useMemo, useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  AreaChart,
  Area,
} from 'recharts';
import { Download, X } from 'lucide-react';
import { api } from '../services/api';
import type { PlotItem, ResultsResponse, SingularValuesResponse } from '../types/api';

type ViewMode = 'tradeoff' | 'accRank' | 'errRank' | 'runtime' | 'spectrum' | 'ledger' | 'plates' | 'conclusions';

const TABS: { id: ViewMode; label: string }[] = [
  { id: 'tradeoff', label: 'ACC × CR' },
  { id: 'accRank', label: 'ACC × k' },
  { id: 'errRank', label: 'ERROR × k' },
  { id: 'runtime', label: 'RUNTIME' },
  { id: 'spectrum', label: 'SPECTRUM' },
  { id: 'ledger', label: 'LEDGER' },
  { id: 'plates', label: 'PLOTS' },
  { id: 'conclusions', label: 'CONCLUSIONS' },
];

const TIP = {
  backgroundColor: '#09090B',
  border: '1px solid #10B981',
  borderRadius: '0px',
  color: '#FAFAFA',
  fontSize: '11px',
  fontFamily: 'Aptos, Segoe UI, Calibri, system-ui, sans-serif',
};

export function Scene07Results() {
  const [data, setData] = useState<ResultsResponse | null>(null);
  const [spectra, setSpectra] = useState<SingularValuesResponse | null>(null);
  const [plots, setPlots] = useState<PlotItem[]>([]);
  const [view, setView] = useState<ViewMode>('tradeoff');
  const [method, setMethod] = useState<'all' | 'Truncated SVD' | 'Randomized SVD'>('all');
  const [selectedRanks, setSelectedRanks] = useState<number[]>([]);
  const [specLayer, setSpecLayer] = useState<'fc1' | 'conv2'>('fc1');
  const [specK, setSpecK] = useState<number>(20);
  const [lightbox, setLightbox] = useState<PlotItem | null>(null);

  useEffect(() => {
    api.results().then(setData).catch(() => setData(null));
    api.singularValues().then(setSpectra).catch(() => setSpectra(null));
    api.plots().then((p) => setPlots(p.plots)).catch(() => setPlots([]));
  }, []);

  const allRanks = useMemo(() => {
    if (!data?.comparison) return [];
    return Array.from(new Set(data.comparison.map((r) => r['Target Rank']))).sort((a, b) => a - b);
  }, [data]);

  const activeRanks = selectedRanks.length > 0 ? allRanks.filter((k) => selectedRanks.includes(k)) : allRanks;

  const toggleRank = (k: number) => {
    setSelectedRanks((prev) =>
      prev.includes(k) ? prev.filter((x) => x !== k) : [...prev, k].sort((a, b) => a - b)
    );
  };

  const pivoted = useMemo(
    () =>
      activeRanks.map((k) => {
        const t = data?.comparison.find((r) => r.Method === 'Truncated SVD' && r['Target Rank'] === k);
        const r = data?.comparison.find((x) => x.Method === 'Randomized SVD' && x['Target Rank'] === k);
        return {
          rank: k,
          cr: t?.['Compression Ratio'] ?? r?.['Compression Ratio'] ?? 0,
          tAcc: method !== 'Randomized SVD' ? t?.['Test Accuracy (%)'] : undefined,
          rAcc: method !== 'Truncated SVD' ? r?.['Test Accuracy (%)'] : undefined,
          tErr: method !== 'Randomized SVD' ? t?.['Reconstruction Error'] : undefined,
          rErr: method !== 'Truncated SVD' ? r?.['Reconstruction Error'] : undefined,
          tMs: method !== 'Randomized SVD' && t ? +(t['Decomposition Time (s)'] * 1000).toFixed(2) : undefined,
          rMs: method !== 'Truncated SVD' && r ? +(r['Decomposition Time (s)'] * 1000).toFixed(2) : undefined,
        };
      }),
    [data, activeRanks, method]
  );

  const tradeOff = useMemo(() => [...pivoted].sort((a, b) => a.cr - b.cr), [pivoted]);

  const specVals = spectra?.layers?.[specLayer]?.singular_values ?? [];
  const specRows = useMemo(() => specVals.map((v, i) => ({ i: i + 1, sigma: v })), [specVals]);
  const specEnergyPct = useMemo(() => {
    if (!specVals.length) return 0;
    const tot = specVals.reduce((a, s) => a + s * s, 0) || 1;
    const cut = specVals.slice(0, Math.min(specK, specVals.length)).reduce((a, s) => a + s * s, 0);
    return (cut / tot) * 100;
  }, [specVals, specK]);

  const baselineAcc = data?.baseline?.['Test Accuracy (%)'];

  // Real data-driven conclusions computed strictly from CSV rows (never hardcoded!)
  const summary = useMemo(() => {
    if (!data?.comparison?.length || baselineAcc == null) return null;
    const nearBase = data.comparison
      .filter((r) => baselineAcc - r['Test Accuracy (%)'] <= 0.25)
      .sort((a, b) => b['Compression Ratio'] - a['Compression Ratio'])[0];
    const fasterRanks: number[] = [];
    const slowerRanks: number[] = [];
    allRanks.forEach((k) => {
      const t = data.comparison.find((r) => r.Method === 'Truncated SVD' && r['Target Rank'] === k);
      const r = data.comparison.find((x) => x.Method === 'Randomized SVD' && x['Target Rank'] === k);
      if (t && r) {
        if (r['Decomposition Time (s)'] < t['Decomposition Time (s)']) fasterRanks.push(k);
        else slowerRanks.push(k);
      }
    });
    const bestRand = data.comparison
      .filter((r) => r.Method === 'Randomized SVD')
      .sort((a, b) => b['Test Accuracy (%)'] - a['Test Accuracy (%)'])[0];
    const bestTrunc = data.comparison
      .filter((r) => r.Method === 'Truncated SVD')
      .sort((a, b) => b['Test Accuracy (%)'] - a['Test Accuracy (%)'])[0];
    return { nearBase, fasterRanks, slowerRanks, bestRand, bestTrunc };
  }, [data, baselineAcc, allRanks]);

  const downloadCsv = () => {
    if (!data?.comparison.length) return;
    const headers = Object.keys(data.comparison[0]);
    const csv = [
      headers.join(','),
      ...data.comparison.map((row) =>
        headers.map((h) => JSON.stringify((row as unknown as Record<string, unknown>)[h] ?? '')).join(',')
      ),
    ].join('\n');
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8;' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'svd_comparison_results.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="relative w-full h-full bg-[#09090B] bg-mesh-dark text-[#FAFAFA] overflow-hidden flex flex-col justify-between pt-16 pb-20 px-6 sm:px-10">
      {/* Top view switcher bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#FAFAFA]/14 pb-3">
        <div className="flex flex-wrap items-center gap-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setView(t.id)}
              className={`px-2.5 py-1.5 font-azeret text-[10px] tracking-[0.12em] uppercase border transition-colors cursor-pointer ${
                view === t.id
                  ? 'bg-[#FAFAFA] text-[#09090B] border-[#FAFAFA]'
                  : 'border-[#FAFAFA]/14 text-[#A1A1AA] hover:text-[#FAFAFA]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {view !== 'spectrum' && view !== 'plates' && view !== 'conclusions' && (
            <>
              <div className="hidden md:flex border border-[#FAFAFA]/16">
                {(['all', 'Truncated SVD', 'Randomized SVD'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setMethod(m)}
                    className={`px-2 py-1 font-azeret text-[9px] uppercase cursor-pointer ${
                      method === m ? 'bg-[#10B981] text-[#09090B] font-semibold' : 'text-[#A1A1AA]'
                    }`}
                  >
                    {m === 'all' ? 'BOTH' : m === 'Truncated SVD' ? 'TRUNC' : 'RAND'}
                  </button>
                ))}
              </div>
              <div className="hidden lg:flex items-center gap-1">
                {allRanks.map((k) => {
                  const on = selectedRanks.length === 0 || selectedRanks.includes(k);
                  return (
                    <button
                      key={k}
                      type="button"
                      onClick={() => toggleRank(k)}
                      className={`px-1.5 py-1 border text-[9px] cursor-pointer ${
                        on ? 'border-[#10B981]/60 text-[#FAFAFA]' : 'border-[#FAFAFA]/12 text-[#71717A]'
                      }`}
                    >
                      {k}
                    </button>
                  );
                })}
              </div>
            </>
          )}
          {view === 'spectrum' && (
            <div className="flex border border-[#FAFAFA]/16">
              {(['conv2', 'fc1'] as const).map((l) => (
                <button
                  key={l}
                  type="button"
                  onClick={() => {
                    setSpecLayer(l);
                    setSpecK((prev) => Math.min(prev, l === 'conv2' ? 64 : 128));
                  }}
                  className={`px-2.5 py-1 font-azeret text-[9px] uppercase cursor-pointer ${
                    specLayer === l ? 'bg-[#10B981] text-[#09090B] font-semibold' : 'text-[#A1A1AA]'
                  }`}
                >
                  {l}
                </button>
              ))}
            </div>
          )}
          <button
            type="button"
            onClick={downloadCsv}
            className="px-2.5 py-1 border border-[#FAFAFA]/18 font-azeret text-[9px] uppercase inline-flex items-center gap-1 text-[#A1A1AA] hover:text-[#FAFAFA] cursor-pointer"
          >
            <Download className="h-3 w-3" /> CSV
          </button>
        </div>
      </div>

      {/* Main Single-Focus Stage */}
      <div className="flex-1 min-h-0 flex flex-col justify-center py-4">
        {!data?.available ? (
          <div className="text-center font-azeret text-xs text-[#A1A1AA]">
            No CSV results found. Run <code>python main.py</code> first.
          </div>
        ) : view === 'conclusions' ? (
          <div className="h-full overflow-auto inner-scroll space-y-5 pr-1">
            <div>
              <div className="text-[10px] uppercase tracking-[0.14em] text-[#10B981]">
                Data-Driven Findings (Computed Directly From results/svd_comparison_results.csv)
              </div>
              <h2 className="text-3xl sm:text-4xl font-normal text-white mt-1">
                Research Conclusions &amp; Scope
              </h2>
            </div>

            {summary && (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="bg-[#18181B] border border-[#10B981]/35 p-5">
                  <div className="text-[10px] uppercase text-[#A1A1AA]">Highest CR Within 0.25% of Baseline</div>
                  <div className="text-3xl text-[#10B981] mt-2">
                    {summary.nearBase ? `${summary.nearBase['Compression Ratio'].toFixed(2)}×` : '—'}
                  </div>
                  <div className="text-xs text-[#D4D4D8] mt-1">
                    {summary.nearBase
                      ? `${summary.nearBase.Method} at k=${summary.nearBase['Target Rank']} · ${summary.nearBase['Test Accuracy (%)'].toFixed(2)}% (${summary.nearBase['Parameter Reduction (%)'].toFixed(1)}% ↓)`
                      : 'No tested rank within 0.25%.'}
                  </div>
                </div>
                <div className="bg-[#18181B] border border-[#FAFAFA]/16 p-5">
                  <div className="text-[10px] uppercase text-[#A1A1AA]">Measured Runtime Winner</div>
                  <div className="text-lg text-white mt-2">
                    Randomized faster at k = {summary.fasterRanks.length ? summary.fasterRanks.join(', ') : 'none'}
                  </div>
                  <div className="text-xs text-[#A1A1AA] mt-1">
                    Truncated faster at k = {summary.slowerRanks.length ? summary.slowerRanks.join(', ') : 'none'}
                  </div>
                </div>
                <div className="bg-[#18181B] border border-[#FAFAFA]/16 p-5">
                  <div className="text-[10px] uppercase text-[#A1A1AA]">Peak Compressed Accuracy</div>
                  <div className="text-lg text-white mt-2">
                    Trunc: <span className="text-[#10B981]">{summary.bestTrunc?.['Test Accuracy (%)'].toFixed(2)}%</span> (k={summary.bestTrunc?.['Target Rank']})
                  </div>
                  <div className="text-xs text-[#D4D4D8] mt-1">
                    Rand: {summary.bestRand?.['Test Accuracy (%)'].toFixed(2)}% (k={summary.bestRand?.['Target Rank']}) · Base: {baselineAcc?.toFixed(2)}%
                  </div>
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs leading-relaxed">
              <div className="bg-[#18181B] border border-[#FAFAFA]/14 p-5 space-y-2">
                <h3 className="text-xl text-white">Key Takeaways</h3>
                <p className="text-[#D4D4D8]">
                  • Low-rank SVD factorization compresses the two dominant layers (<code>conv2</code> and <code>fc1</code>, representing 99.57% of parameters) dramatically while preserving almost full MNIST digit classification accuracy.
                </p>
                <p className="text-[#D4D4D8]">
                  • Reconstruction error <code>‖W − Wₖ‖F</code> rises smoothly as <code>k</code> decreases, yet test accuracy stays resilient because CNN classification boundaries tolerate small low-energy perturbations.
                </p>
                <p className="text-[#D4D4D8]">
                  • Randomized SVD is not universally faster — its advantage shrinks on smaller matrices and larger target ranks where QR + subspace projection overhead rivals thin SVD.
                </p>
              </div>
              <div className="bg-[#18181B] border border-[#FAFAFA]/14 p-5 space-y-2">
                <h3 className="text-xl text-white">Limitations &amp; Future Work</h3>
                <p className="text-[#D4D4D8]">
                  • Evaluated on a single compact CNN trained on grayscale MNIST without post-compression fine-tuning (recovery retraining would likely narrow low-rank accuracy loss further).
                </p>
                <p className="text-[#D4D4D8]">
                  • Compressed layers are reconstructed into dense tensors for standard PyTorch evaluation rather than exporting custom factorized sparse/low-rank kernels for wall-clock GPU speedup.
                </p>
                <p className="text-[#D4D4D8]">
                  • Future scope: layer-wise adaptive rank selection, CIFAR-10 / ResNet scaling, and combining SVD with quantization or fine-tuning.
                </p>
              </div>
            </div>
          </div>
        ) : view === 'ledger' ? (
          <div className="h-full overflow-auto inner-scroll border border-[#FAFAFA]/14">
            <table className="w-full text-left font-azeret text-[11px]">
              <thead className="sticky top-0 bg-[#18181B] border-b border-[#10B981]/50 text-[#10B981]">
                <tr>
                  <th className="py-3 px-4">METHOD</th>
                  <th className="py-3 px-3">k</th>
                  <th className="py-3 px-3">ACC (%)</th>
                  <th className="py-3 px-3">PARAMS</th>
                  <th className="py-3 px-3">CR</th>
                  <th className="py-3 px-3">RED (%)</th>
                  <th className="py-3 px-3">‖E‖_F</th>
                  <th className="py-3 px-3">DECOMP (ms)</th>
                  <th className="py-3 px-4">INFER (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#FAFAFA]/8">
                {data.comparison
                  .filter(
                    (r) =>
                      (method === 'all' || r.Method === method) &&
                      (selectedRanks.length === 0 || selectedRanks.includes(r['Target Rank']))
                  )
                  .map((r, i) => (
                    <tr key={i} className="hover:bg-[#FAFAFA]/[0.04]">
                      <td className="py-2.5 px-4 font-semibold" style={{ color: r.Method === 'Truncated SVD' ? '#10B981' : '#D4D4D8' }}>
                        {r.Method}
                      </td>
                      <td className="py-2.5 px-3">{r['Target Rank']}</td>
                      <td className="py-2.5 px-3 font-semibold">{Number(r['Test Accuracy (%)']).toFixed(2)}%</td>
                      <td className="py-2.5 px-3">{Number(r.Parameters).toLocaleString()}</td>
                      <td className="py-2.5 px-3">{Number(r['Compression Ratio']).toFixed(2)}×</td>
                      <td className="py-2.5 px-3">{Number(r['Parameter Reduction (%)']).toFixed(2)}%</td>
                      <td className="py-2.5 px-3">{Number(r['Reconstruction Error']).toFixed(4)}</td>
                      <td className="py-2.5 px-3">{(Number(r['Decomposition Time (s)']) * 1000).toFixed(2)}</td>
                      <td className="py-2.5 px-4">{Number(r['Inference Time (s)']).toFixed(2)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        ) : view === 'plates' ? (
          <div className="h-full overflow-auto inner-scroll grid grid-cols-2 sm:grid-cols-3 gap-4 pr-1">
            {plots.map((p) => (
              <button
                key={p.filename}
                type="button"
                onClick={() => setLightbox(p)}
                className="border border-[#FAFAFA]/16 bg-[#E4E4E7] p-2 text-left cursor-zoom-in hover:border-[#10B981] transition-colors"
              >
                <img src={api.plotUrl(p.url)} alt={p.title} className="w-full h-36 object-contain" />
                <div className="font-azeret text-[9px] text-[#09090B] mt-1.5 truncate">{p.title}</div>
              </button>
            ))}
          </div>
        ) : (
          <div className="h-full flex flex-col gap-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-syne font-bold text-xl sm:text-3xl tracking-[-0.03em]">
                {view === 'tradeoff' && 'ACCURACY × COMPRESSION RATIO'}
                {view === 'accRank' && 'ACCURACY × TARGET RANK'}
                {view === 'errRank' && 'FROBENIUS ERROR × TARGET RANK'}
                {view === 'runtime' && 'DECOMPOSITION TIME (ms)'}
                {view === 'spectrum' && `REAL SINGULAR SPECTRUM (${specLayer})`}
              </h2>
              {view === 'spectrum' ? (
                <div className="flex items-center gap-3 text-xs">
                  <span className="text-[#10B981]">
                    k = {specK} retains <strong>{specEnergyPct.toFixed(1)}%</strong> of ‖W‖²_F
                  </span>
                  <input
                    type="range"
                    min={1}
                    max={Math.max(1, specVals.length)}
                    value={Math.min(specK, Math.max(1, specVals.length))}
                    onChange={(e) => setSpecK(Number(e.target.value))}
                    className="w-28 accent-[#10B981] cursor-pointer"
                  />
                </div>
              ) : (
                <span className="font-azeret text-[10px] text-[#A1A1AA] hidden sm:inline">
                  SOURCE: results/svd_comparison_results.csv · Baseline {baselineAcc?.toFixed(2)}%
                </span>
              )}
            </div>

            <div className="flex-1 min-h-0">
              <ResponsiveContainer width="100%" height="100%">
                {view === 'tradeoff' ? (
                  <LineChart data={tradeOff}>
                    <CartesianGrid strokeDasharray="2 4" stroke="rgba(250,250,250,0.08)" />
                    <XAxis dataKey="cr" stroke="#A1A1AA" fontSize={11} unit="×" />
                    <YAxis domain={['auto', 100]} stroke="#A1A1AA" fontSize={11} unit="%" />
                    <Tooltip contentStyle={TIP} />
                    {baselineAcc != null && <ReferenceLine y={baselineAcc} stroke="#E4E4E7" strokeDasharray="5 5" />}
                    <Line type="monotone" dataKey="tAcc" name="Truncated SVD" stroke="#10B981" strokeWidth={2.5} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="rAcc" name="Randomized SVD" stroke="#A1A1AA" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 5 }} />
                  </LineChart>
                ) : view === 'accRank' ? (
                  <LineChart data={pivoted}>
                    <CartesianGrid strokeDasharray="2 4" stroke="rgba(250,250,250,0.08)" />
                    <XAxis dataKey="rank" stroke="#A1A1AA" fontSize={11} />
                    <YAxis domain={['auto', 100]} stroke="#A1A1AA" fontSize={11} unit="%" />
                    <Tooltip contentStyle={TIP} />
                    {baselineAcc != null && <ReferenceLine y={baselineAcc} stroke="#E4E4E7" strokeDasharray="5 5" />}
                    <Line type="monotone" dataKey="tAcc" name="Truncated SVD" stroke="#10B981" strokeWidth={2.5} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="rAcc" name="Randomized SVD" stroke="#A1A1AA" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 5 }} />
                  </LineChart>
                ) : view === 'errRank' ? (
                  <LineChart data={pivoted}>
                    <CartesianGrid strokeDasharray="2 4" stroke="rgba(250,250,250,0.08)" />
                    <XAxis dataKey="rank" stroke="#A1A1AA" fontSize={11} />
                    <YAxis stroke="#A1A1AA" fontSize={11} />
                    <Tooltip contentStyle={TIP} />
                    <Line type="monotone" dataKey="tErr" name="Truncated ‖E‖_F" stroke="#10B981" strokeWidth={2.5} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="rErr" name="Randomized ‖E‖_F" stroke="#A1A1AA" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 5 }} />
                  </LineChart>
                ) : view === 'runtime' ? (
                  <LineChart data={pivoted}>
                    <CartesianGrid strokeDasharray="2 4" stroke="rgba(250,250,250,0.08)" />
                    <XAxis dataKey="rank" stroke="#A1A1AA" fontSize={11} />
                    <YAxis stroke="#A1A1AA" fontSize={11} unit=" ms" />
                    <Tooltip contentStyle={TIP} />
                    <Line type="monotone" dataKey="tMs" name="Truncated (ms)" stroke="#10B981" strokeWidth={2.5} dot={{ r: 5 }} />
                    <Line type="monotone" dataKey="rMs" name="Randomized (ms)" stroke="#A1A1AA" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 5 }} />
                  </LineChart>
                ) : (
                  <AreaChart data={specRows}>
                    <CartesianGrid strokeDasharray="2 4" stroke="rgba(250,250,250,0.08)" />
                    <XAxis dataKey="i" stroke="#A1A1AA" fontSize={11} />
                    <YAxis stroke="#A1A1AA" fontSize={11} />
                    <Tooltip contentStyle={TIP} />
                    <ReferenceLine x={specK} stroke="#FAFAFA" strokeDasharray="4 4" label={{ value: `k=${specK}`, fill: '#FAFAFA', fontSize: 10 }} />
                    <Area type="monotone" dataKey="sigma" name="σᵢ" stroke="#10B981" fill="rgba(16,185,129,0.22)" strokeWidth={2} />
                  </AreaChart>
                )}
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {/* Inline legend strip */}
      <div className="flex flex-wrap justify-between font-azeret text-[9px] tracking-[0.16em] uppercase text-[#A1A1AA]">
        <div className="flex items-center gap-5">
          <span className="flex items-center gap-1.5"><span className="h-[2px] w-4 bg-[#10B981]" /> Truncated SVD</span>
          <span className="flex items-center gap-1.5"><span className="h-[2px] w-4 bg-[#A1A1AA]" /> Randomized SVD</span>
          <span className="flex items-center gap-1.5"><span className="h-[2px] w-4 bg-[#E4E4E7]" /> Baseline / Cutoff</span>
        </div>
        <span>Hover chart for exact measured values</span>
      </div>

      {/* Matplotlib PNG Lightbox with Download */}
      {lightbox && (
        <div
          className="fixed inset-0 z-50 bg-[#09090B]/92 backdrop-blur-sm flex items-center justify-center p-6"
          onClick={() => setLightbox(null)}
        >
          <div className="bg-[#E4E4E7] p-3 max-w-4xl w-full" onClick={(e) => e.stopPropagation()}>
            <div className="flex justify-between items-center mb-2 text-[#09090B]">
              <span className="font-azeret text-xs font-medium">{lightbox.title}</span>
              <div className="flex items-center gap-3">
                <a
                  href={api.plotUrl(lightbox.url)}
                  download={lightbox.filename}
                  className="text-xs inline-flex items-center gap-1 text-[#047857] hover:underline"
                >
                  <Download className="h-3.5 w-3.5" /> PNG
                </a>
                <button type="button" onClick={() => setLightbox(null)} className="cursor-pointer">
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <img src={api.plotUrl(lightbox.url)} alt={lightbox.title} className="w-full h-auto" />
          </div>
        </div>
      )}
    </div>
  );
}
