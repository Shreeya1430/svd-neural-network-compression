import { useEffect, useMemo, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { api } from '../services/api';
import type { LayerMatrixResponse, MnistSample } from '../types/api';
import type { SceneId } from '../lib/scenes';

function cellColor(v: number, maxAbs: number): string {
  const n = maxAbs > 0 ? Math.min(1, Math.abs(v) / maxAbs) : 0;
  if (v >= 0) {
    // Stone -> Deep Emerald
    return `rgb(${Math.round(218 - n * 214)}, ${Math.round(218 - n * 98)}, ${Math.round(222 - n * 135)})`;
  }
  // Stone -> Charcoal Obsidian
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

  const maxAbs = useMemo(() => {
    if (!data) return 0.1;
    let mx = 0;
    data.slice_values.forEach((row) => row.forEach((v) => { if (Math.abs(v) > mx) mx = Math.abs(v); }));
    return mx || 0.1;
  }, [data]);

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#09090B] overflow-hidden grid grid-cols-1 lg:grid-cols-12 pt-16 pb-16 px-6 sm:px-10 gap-6 items-center">
      {/* Left slender architectural rail */}
      <div className="lg:col-span-3 flex flex-col justify-between h-full py-2 max-h-[calc(100vh-8rem)]">
        <div>
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#047857] font-semibold uppercase mb-2">
            04 — Real Trained Weights
          </div>
          <h2 className="font-syne font-bold text-3xl sm:text-4xl tracking-[-0.03em] leading-[0.95] text-[#09090B]">
            LAYER
            <br />
            <span className="font-bodoni italic font-normal text-[#18181B]">Matrix</span>
          </h2>

          {/* Layer toggle */}
          <div className="flex gap-2 mt-6">
            {(['conv2', 'fc1'] as const).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => onSelectLayer(l)}
                className={`px-3 py-1.5 border font-azeret text-[10px] uppercase tracking-wider cursor-pointer transition-colors ${
                  selectedLayer === l
                    ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                    : 'bg-[#E4E4E7] border-[#18181B]/25 text-[#18181B] hover:border-[#047857]'
                }`}
              >
                {l}
              </button>
            ))}
          </div>

          {/* Exact live stats */}
          {data && (
            <dl className="mt-7 space-y-2.5 border-t border-[#18181B]/18 pt-4 font-azeret text-[10px]">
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
        </div>

        {/* Live MNIST tiny specimen row + next jump */}
        <div className="hidden lg:block space-y-4">
          {samples.length > 0 && (
            <div>
              <div className="font-azeret text-[9px] text-[#52525B] uppercase tracking-[0.16em] mb-2">
                Test Specimens (True/Pred)
              </div>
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
            </div>
          )}

          <button
            type="button"
            onClick={() => onNavigate('decomposition')}
            className="w-full inline-flex items-center justify-between px-4 py-2.5 bg-[#18181B] hover:bg-[#047857] text-[#FAFAFA] font-azeret text-[10px] tracking-[0.18em] uppercase cursor-pointer transition-colors"
          >
            <span>DECOMPOSE W</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Center colossal interactive real matrix blueprint */}
      <div className="lg:col-span-9 flex flex-col justify-center h-full max-h-[calc(100vh-8rem)]">
        {/* Live precision crosshair bar */}
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2.5 font-azeret text-[10px]">
          <span className="uppercase tracking-[0.14em] text-[#52525B]">
            {data
              ? `Top-left ${data.slice_shape[0]}×${data.slice_shape[1]} real slice of ${data.layer_name}.weight (baseline_cnn.pth)`
              : err ?? 'Loading real weight matrix…'}
          </span>
          <span className="font-semibold text-[#09090B]">
            {hover
              ? `W[${String(hover.r).padStart(2, '0')}, ${String(hover.c).padStart(2, '0')}] = ${hover.v >= 0 ? '+' : ''}${hover.v.toFixed(5)}`
              : 'MOVE OVER MATRIX TO READ'}
          </span>
        </div>

        {data && (
          <div className="flex-1 min-h-0 flex flex-col justify-center">
            <div
              className="grid gap-[2px] w-full max-h-[62vh] border border-[#18181B]/22 bg-[#E4E4E7] p-2"
              style={{
                gridTemplateColumns: `repeat(${data.slice_shape[1]}, minmax(0, 1fr))`,
              }}
              onMouseLeave={() => setHover(null)}
            >
              {data.slice_values.map((row, ri) =>
                row.map((val, ci) => {
                  const active = hover?.r === ri && hover?.c === ci;
                  return (
                    <div
                      key={`${ri}-${ci}`}
                      onMouseEnter={() => setHover({ r: ri, c: ci, v: val })}
                      className={`aspect-square transition-transform duration-75 cursor-crosshair ${
                        active ? 'ring-2 ring-[#09090B] scale-125 z-10 relative' : ''
                      }`}
                      style={{ backgroundColor: cellColor(val, maxAbs) }}
                    />
                  );
                })
              )}
            </div>

            <div className="mt-2.5 flex items-center justify-between font-azeret text-[9px] text-[#52525B]">
              <span>−{maxAbs.toFixed(3)} · inhibitory</span>
              <div className="h-[6px] w-48 sm:w-72 bg-gradient-to-r from-[#18181B] via-[#D4D4D8] to-[#047857]" />
              <span>+{maxAbs.toFixed(3)} · excitatory</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
