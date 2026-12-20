import { useEffect, useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { api } from '../services/api';
import type { LayerMatrixResponse, MnistSample } from '../types/api';
import type { SceneId } from '../lib/scenes';

type ViewMode = 'signed' | 'abs' | 'mask';

function cellColor(v: number, maxAbs: number, mode: ViewMode, threshold: number): string {
  if (mode === 'mask') {
    return Math.abs(v) < threshold ? '#D4D4D8' : '#047857';
  }
  const n = maxAbs > 0 ? Math.min(1, Math.abs(v) / maxAbs) : 0;
  if (mode === 'abs') {
    return `rgb(${Math.round(218 - n * 214)}, ${Math.round(218 - n * 98)}, ${Math.round(222 - n * 135)})`;
  }
  if (v >= 0) {
    return `rgb(${Math.round(218 - n * 214)}, ${Math.round(218 - n * 98)}, ${Math.round(222 - n * 135)})`;
  }
  return `rgb(${Math.round(218 - n * 194)}, ${Math.round(218 - n * 194)}, ${Math.round(222 - n * 195)})`;
}

export function Scene02Matrix({
  selectedLayer,
  onSelectLayer,
  onMatrixLoaded,
  onNavigate,
}: {
  selectedLayer: 'conv2' | 'fc1';
  onSelectLayer: (l: 'conv2' | 'fc1') => void;
  onMatrixLoaded: (m: LayerMatrixResponse) => void;
  onNavigate: (id: SceneId) => void;
}) {
  const [data, setData] = useState<LayerMatrixResponse | null>(null);
  const [samples, setSamples] = useState<MnistSample[]>([]);
  const [hover, setHover] = useState<{ r: number; c: number; v: number } | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>('signed');
  const [threshold, setThreshold] = useState<number>(0.02);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.samples(4).then((r) => setSamples(r.samples)).catch(() => setSamples([]));
  }, []);

  useEffect(() => {
    setErr(null);
    api
      .layerMatrix(selectedLayer, 14, 24)
      .then((m) => {
        setData(m);
        onMatrixLoaded(m);
      })
      .catch(() => setErr('Backend offline — start FastAPI to load real trained weights.'));
  }, [selectedLayer, onMatrixLoaded]);

  const stats = useMemo(() => {
    if (!data) return { maxAbs: 0.1, belowPct: 0, bins: [] as number[] };
    const flat = data.slice_values.flat();
    let maxAbs = 0;
    let below = 0;
    flat.forEach((v) => {
      if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
      if (Math.abs(v) < threshold) below++;
    });
    maxAbs = maxAbs || 0.1;
    // 13-bin signed histogram from real slice values
    const numBins = 13;
    const bins = Array<number>(numBins).fill(0);
    flat.forEach((v) => {
      const idx = Math.max(0, Math.min(numBins - 1, Math.floor(((v / maxAbs + 1) / 2) * numBins)));
      bins[idx]++;
    });
    return { maxAbs, belowPct: (below / Math.max(1, flat.length)) * 100, bins };
  }, [data, threshold]);

  const maxBin = Math.max(1, ...stats.bins);
  const activeRow = data && hover ? data.slice_values[hover.r] : null;

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#09090B] overflow-hidden grid grid-cols-1 lg:grid-cols-12 pt-16 pb-16 px-6 sm:px-10 gap-6 items-center">
      {/* Left slender architectural rail */}
      <div className="lg:col-span-3 flex flex-col justify-between h-full py-2 max-h-[calc(100vh-8rem)] overflow-y-auto inner-scroll pr-1">
        <div className="space-y-4">
          <div>
            <div className="font-azeret text-[9px] tracking-[0.22em] text-[#047857] font-semibold uppercase mb-1.5">
              04 — Real Trained Weights
            </div>
            <h2 className="font-syne font-bold text-3xl sm:text-4xl tracking-[-0.03em] leading-[0.95] text-[#09090B]">
              LAYER
              <br />
              <span className="font-bodoni italic font-normal text-[#18181B]">Matrix</span>
            </h2>
          </div>

          {/* Layer toggle */}
          <div className="flex gap-2">
            {(['conv2', 'fc1'] as const).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => onSelectLayer(l)}
                className={`flex-1 px-3 py-1.5 border font-azeret text-[10px] uppercase tracking-wider cursor-pointer transition-colors ${
                  selectedLayer === l
                    ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                    : 'bg-[#E4E4E7] border-[#18181B]/25 text-[#18181B] hover:border-[#047857]'
                }`}
              >
                {l}
              </button>
            ))}
          </div>

          {/* View mode switcher */}
          <div className="space-y-1.5">
            <div className="text-[9px] uppercase tracking-[0.14em] text-[#52525B]">Inspection Mode</div>
            <div className="grid grid-cols-3 border border-[#18181B]/22 text-[10px]">
              {(
                [
                  { id: 'signed', label: 'Signed' },
                  { id: 'abs', label: '|W|' },
                  { id: 'mask', label: 'Sparsity' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setViewMode(m.id)}
                  className={`py-1.5 cursor-pointer transition-colors ${
                    viewMode === m.id ? 'bg-[#047857] text-[#FAFAFA]' : 'bg-[#E4E4E7] text-[#18181B]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            {viewMode === 'mask' && (
              <label className="block pt-1 text-[10px] text-[#3F3F46]">
                Threshold τ = <strong>{threshold.toFixed(3)}</strong> ({stats.belowPct.toFixed(1)}% below τ)
                <input
                  type="range"
                  min={0.002}
                  max={0.12}
                  step={0.002}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="w-full accent-[#047857] mt-1 cursor-pointer"
                />
              </label>
            )}
          </div>

          {/* Exact live stats */}
          {data && (
            <dl className="space-y-2 border-t border-[#18181B]/18 pt-3 font-azeret text-[10px]">
              <div className="flex justify-between">
                <dt className="text-[#52525B]">TENSOR</dt>
                <dd>({data.tensor_shape.join(', ')})</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#52525B]">MATRIX W</dt>
                <dd className="text-[#047857] font-semibold">
                  {data.matrix_shape[0]} × {data.matrix_shape[1]}
                </dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#52525B]">WEIGHTS</dt>
                <dd>{data.total_weights.toLocaleString()}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#52525B]">‖W‖_F</dt>
                <dd>{data.frobenius_norm.toFixed(4)}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-[#52525B]">|w| &lt; 0.01</dt>
                <dd className="text-[#18181B] font-semibold">{data.near_zero_pct.toFixed(1)}%</dd>
              </div>
            </dl>
          )}

          {/* Mini live weight distribution histogram */}
          {stats.bins.length > 0 && (
            <div className="border-t border-[#18181B]/16 pt-3">
              <div className="text-[9px] uppercase tracking-[0.12em] text-[#52525B] mb-1.5">
                Slice Weight Histogram (n=336)
              </div>
              <div className="grid grid-cols-13 gap-[2px] items-end h-12 bg-[#E4E4E7] p-1.5 border border-[#18181B]/14">
                {stats.bins.map((count, i) => (
                  <div
                    key={i}
                    style={{
                      height: `${Math.max(4, (count / maxBin) * 100)}%`,
                      backgroundColor: i >= 6 ? '#047857' : '#18181B',
                    }}
                    title={`Bin ${i + 1}: ${count} weights`}
                  />
                ))}
              </div>
              <div className="flex justify-between text-[8px] text-[#52525B] mt-1">
                <span>−{stats.maxAbs.toFixed(2)}</span>
                <span>0</span>
                <span>+{stats.maxAbs.toFixed(2)}</span>
              </div>
            </div>
          )}
        </div>

        <div className="hidden lg:block space-y-3 pt-2">
          {samples.length > 0 && (
            <div className="grid grid-cols-4 gap-1.5">
              {samples.map((s) => (
                <div key={s.index} className="text-center">
                  <img
                    src={s.image_data_url}
                    alt={`Digit ${s.true_label}`}
                    className="w-full aspect-square bg-[#09090B]"
                    style={{ imageRendering: 'pixelated' }}
                  />
                  <span className="font-azeret text-[8px] text-[#52525B]">
                    {s.true_label}/{s.predicted_label}
                  </span>
                </div>
              ))}
            </div>
          )}

          <button
            type="button"
            onClick={() => onNavigate('decomposition')}
            className="w-full inline-flex items-center justify-between px-4 py-2.5 bg-[#18181B] hover:bg-[#047857] text-[#FAFAFA] font-azeret text-[10px] tracking-[0.18em] uppercase cursor-pointer transition-colors"
          >
            <span>05 · DECOMPOSE W</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Center colossal interactive real matrix blueprint */}
      <div className="lg:col-span-9 flex flex-col justify-center h-full max-h-[calc(100vh-8rem)]">
        {/* Live precision crosshair bar */}
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2 font-azeret text-[10px]">
          <span className="uppercase tracking-[0.14em] text-[#52525B]">
            {data
              ? `Top-left ${data.slice_shape[0]}×${data.slice_shape[1]} real slice of ${data.layer_name}.weight (baseline_cnn.pth)`
              : err ?? 'Loading real weight matrix…'}
          </span>
          <span className="font-semibold text-[#09090B]">
            {hover
              ? `W[${String(hover.r).padStart(2, '0')}, ${String(hover.c).padStart(2, '0')}] = ${hover.v >= 0 ? '+' : ''}${hover.v.toFixed(5)}`
              : 'HOVER ANY CELL TO INSPECT ROW PROFILE'}
          </span>
        </div>

        {data && (
          <div className="flex-1 min-h-0 flex flex-col justify-center gap-3">
            <div
              className="grid gap-[2px] w-full max-h-[54vh] border border-[#18181B]/22 bg-[#E4E4E7] p-2"
              style={{
                gridTemplateColumns: `repeat(${data.slice_shape[1]}, minmax(0, 1fr))`,
              }}
              onMouseLeave={() => setHover(null)}
            >
              {data.slice_values.map((row, ri) =>
                row.map((val, ci) => {
                  const active = hover?.r === ri && hover?.c === ci;
                  const cross = hover && (hover.r === ri || hover.c === ci);
                  return (
                    <div
                      key={`${ri}-${ci}`}
                      onMouseEnter={() => setHover({ r: ri, c: ci, v: val })}
                      className={`aspect-square transition-transform duration-75 cursor-crosshair ${
                        active
                          ? 'ring-2 ring-[#09090B] scale-125 z-10 relative'
                          : cross
                          ? 'opacity-100 ring-1 ring-[#09090B]/35'
                          : hover
                          ? 'opacity-65'
                          : ''
                      }`}
                      style={{ backgroundColor: cellColor(val, stats.maxAbs, viewMode, threshold) }}
                    />
                  );
                })
              )}
            </div>

            {/* Live hovered row sparkline */}
            <div className="bg-[#E4E4E7] border border-[#18181B]/16 px-3 py-2 flex items-center gap-3">
              <span className="text-[9px] uppercase tracking-[0.1em] text-[#52525B] w-24 shrink-0">
                {hover ? `Row ${String(hover.r).padStart(2, '0')} Profile` : 'Legend'}
              </span>
              {activeRow ? (
                <div className="flex-1 grid grid-cols-24 gap-[2px] items-center h-8">
                  {activeRow.map((val, ci) => {
                    const pct = Math.max(8, (Math.abs(val) / stats.maxAbs) * 100);
                    return (
                      <div key={ci} className="h-full flex items-center justify-center">
                        <div
                          className="w-full"
                          style={{
                            height: `${pct}%`,
                            backgroundColor: val >= 0 ? '#047857' : '#18181B',
                            opacity: hover?.c === ci ? 1 : 0.6,
                          }}
                        />
                      </div>
                    );
                  })}
                </div>
              ) : viewMode === 'mask' ? (
                <div className="flex-1 flex items-center justify-between text-[10px] text-[#3F3F46]">
                  <span>Gray: |w| &lt; {threshold.toFixed(3)} ({stats.belowPct.toFixed(1)}%)</span>
                  <span className="text-[#047857] font-semibold">Emerald: Retained magnitude</span>
                </div>
              ) : (
                <div className="flex-1 flex items-center justify-between text-[9px] text-[#52525B]">
                  <span>−{stats.maxAbs.toFixed(3)} · inhibitory</span>
                  <div className="h-[6px] w-48 sm:w-72 bg-gradient-to-r from-[#18181B] via-[#D4D4D8] to-[#047857]" />
                  <span>+{stats.maxAbs.toFixed(3)} · excitatory</span>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
