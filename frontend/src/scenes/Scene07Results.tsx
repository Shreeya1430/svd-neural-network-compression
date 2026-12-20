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

type ViewMode = 'tradeoff' | 'accRank' | 'errRank' | 'runtime' | 'spectrum' | 'ledger' | 'plates';

const TABS: { id: ViewMode; label: string }[] = [
  { id: 'tradeoff', label: 'ACC × CR' },
  { id: 'accRank', label: 'ACC × k' },
  { id: 'errRank', label: 'ERROR × k' },
  { id: 'runtime', label: 'RUNTIME' },
  { id: 'spectrum', label: 'SPECTRUM' },
  { id: 'ledger', label: 'LEDGER' },
  { id: 'plates', label: 'PLOTS' },
];

const TIP = {
  backgroundColor: '#059669',
  border: '1px solid rgba(250,250,250,0.22)',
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
  const [specLayer, setSpecLayer] = useState<'fc1' | 'conv2'>('fc1');
  const [lightbox, setLightbox] = useState<PlotItem | null>(null);

  useEffect(() => {
    api.results().then(setData).catch(() => setData(null));
    api.singularValues().then(setSpectra).catch(() => setSpectra(null));
    api.plots().then((p) => setPlots(p.plots)).catch(() => setPlots([]));
  }, []);

  const ranks = useMemo(() => {
    if (!data?.comparison) return [];
    return Array.from(new Set(data.comparison.map((r) => r['Target Rank']))).sort((a, b) => a - b);
  }, [data]);

  const pivoted = useMemo(
    () =>
      ranks.map((k) => {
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
    [data, ranks, method]
  );

  const tradeOff = useMemo(() => [...pivoted].sort((a, b) => a.cr - b.cr), [pivoted]);
  const specRows = useMemo(() => {
    const s = spectra?.layers?.[specLayer];
    if (!s) return [];
    return s.singular_values.map((v, i) => ({ i: i + 1, sigma: v }));
  }, [spectra, specLayer]);

  const baselineAcc = data?.baseline?.['Test Accuracy (%)'];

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
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#FAFAFA]/14 pb-3.5">
        <div className="flex flex-wrap items-center gap-1.5">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setView(t.id)}
              className={`px-3 py-1.5 font-azeret text-[10px] tracking-[0.14em] uppercase border transition-colors cursor-pointer ${
                view === t.id
                  ? 'bg-[#FAFAFA] text-[#09090B] border-[#FAFAFA]'
                  : 'border-[#FAFAFA]/14 text-[#A1A1AA] hover:text-[#FAFAFA]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          {view !== 'spectrum' && view !== 'plates' && (
            <div className="hidden sm:flex border border-[#FAFAFA]/16">
              {(['all', 'Truncated SVD', 'Randomized SVD'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setMethod(m)}
                  className={`px-2.5 py-1 font-azeret text-[9px] uppercase cursor-pointer ${
                    method === m ? 'bg-[#10B981] text-[#FAFAFA]' : 'text-[#A1A1AA]'
                  }`}
                >
                  {m === 'all' ? 'BOTH' : m === 'Truncated SVD' ? 'TRUNC' : 'RAND'}
                </button>
              ))}
            </div>
          )}
          {view === 'spectrum' && (
            <div className="flex border border-[#FAFAFA]/16">
              {(['conv2', 'fc1'] as const).map((l) => (
                <button
                  key={l}
                  type="button"
                  onClick={() => setSpecLayer(l)}
                  className={`px-2.5 py-1 font-azeret text-[9px] uppercase cursor-pointer ${
                    specLayer === l ? 'bg-[#E4E4E7] text-[#09090B]' : 'text-[#A1A1AA]'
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

      {/* Monumental Single-Focus Stage */}
      <div className="flex-1 min-h-0 flex flex-col justify-center py-4">
        {!data?.available ? (
          <div className="text-center font-azeret text-xs text-[#A1A1AA]">
            No CSV results found. Run <code>python main.py</code> first.
          </div>
        ) : view === 'ledger' ? (
          <div className="h-full overflow-auto inner-scroll border border-[#FAFAFA]/14">
            <table className="w-full text-left font-azeret text-[11px]">
              <thead className="sticky top-0 bg-[#059669] border-b border-[#FAFAFA]/18 text-[#A1A1AA]">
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
                  .filter((r) => method === 'all' || r.Method === method)
                  .map((r, i) => (
                    <tr key={i} className="hover:bg-[#FAFAFA]/[0.04]">
                      <td className="py-2.5 px-4 font-semibold" style={{ color: r.Method === 'Truncated SVD' ? '#10B981' : '#A1A1AA' }}>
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
                className="border border-[#FAFAFA]/16 bg-[#FAFAFA] p-2 text-left cursor-zoom-in hover:border-[#10B981] transition-colors"
              >
                <img src={api.plotUrl(p.url)} alt={p.title} className="w-full h-36 object-contain" />
                <div className="font-azeret text-[9px] text-[#09090B] mt-1.5 truncate">{p.title}</div>
              </button>
            ))}
          </div>
        ) : (
          <div className="h-full flex flex-col">
            <div className="flex items-baseline justify-between mb-2">
              <h2 className="font-syne font-bold text-xl sm:text-3xl tracking-[-0.03em]">
                {view === 'tradeoff' && 'ACCURACY × COMPRESSION RATIO'}
                {view === 'accRank' && 'ACCURACY × TARGET RANK'}
                {view === 'errRank' && 'FROBENIUS ERROR × TARGET RANK'}
                {view === 'runtime' && 'DECOMPOSITION TIME (ms)'}
                {view === 'spectrum' && `REAL SINGULAR SPECTRUM (${specLayer})`}
              </h2>
              <span className="font-azeret text-[10px] text-[#A1A1AA] hidden sm:inline">
                SOURCE: results/svd_comparison_results.csv · Baseline {baselineAcc?.toFixed(2)}%
              </span>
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
                    <Area type="monotone" dataKey="sigma" name="σᵢ" stroke="#E4E4E7" fill="rgba(192,144,48,0.22)" strokeWidth={2} />
                  </AreaChart>
                )}
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {/* Tiny inline legend strip */}
      <div className="flex flex-wrap justify-between font-azeret text-[9px] tracking-[0.16em] uppercase text-[#A1A1AA]">
        <div className="flex items-center gap-5">
          <span className="flex items-center gap-1.5"><span className="h-[2px] w-4 bg-[#10B981]" /> Truncated SVD</span>
          <span className="flex items-center gap-1.5"><span className="h-[2px] w-4 bg-[#A1A1AA]" /> Randomized SVD</span>
          <span className="flex items-center gap-1.5"><span className="h-[2px] w-4 bg-[#E4E4E7]" /> Baseline / Σ</span>
        </div>
        <span>Hover chart for exact measured values</span>
      </div>

      {/* Matplotlib PNG Lightbox */}
      {lightbox && (
        <div
          className="fixed inset-0 z-50 bg-[#09090B]/92 backdrop-blur-sm flex items-center justify-center p-6"
          onClick={() => setLightbox(null)}
        >
          <div className="bg-[#FAFAFA] p-3 max-w-4xl w-full" onClick={(e) => e.stopPropagation()}>
            <div className="flex justify-between items-center mb-2 text-[#09090B]">
              <span className="font-azeret text-xs">{lightbox.title}</span>
              <button type="button" onClick={() => setLightbox(null)} className="cursor-pointer">
                <X className="h-4 w-4" />
              </button>
            </div>
            <img src={api.plotUrl(lightbox.url)} alt={lightbox.title} className="w-full h-auto" />
          </div>
        </div>
      )}
    </div>
  );
}
