import { useEffect, useMemo, useState } from 'react';
import {
  PRESET_MATRICES,
  computeBrowserSVD,
  frobeniusNorm,
  reconstructFromActiveModes,
  subtractMatrices,
  type Matrix,
} from '../lib/svdMath';
import type { LayerMatrixResponse } from '../types/api';

function darkHeat(v: number, maxAbs: number, err = false): string {
  const n = maxAbs > 0 ? Math.min(1, Math.abs(v) / maxAbs) : 0;
  if (err) {
    return `rgb(${Math.round(24 - n * 8)}, ${Math.round(24 + n * 161)}, ${Math.round(27 + n * 102)})`;
  }
  if (v >= 0) {
    return `rgb(${Math.round(24 - n * 8)}, ${Math.round(24 + n * 161)}, ${Math.round(27 + n * 102)})`;
  }
  return `rgb(${Math.round(24 + n * 160)}, ${Math.round(24 + n * 160)}, ${Math.round(27 + n * 160)})`;
}

export function Scene04Compression({
  matrixData,
}: {
  matrixData: LayerMatrixResponse | null;
}) {
  const source: Matrix = useMemo(
    () =>
      matrixData?.block_values && matrixData.block_values.length >= 4
        ? matrixData.block_values
        : PRESET_MATRICES[0].matrix,
    [matrixData]
  );

  const isReal = Boolean(matrixData?.block_values && matrixData.block_values.length >= 4);
  const svd = useMemo(() => computeBrowserSVD(source), [source]);
  const [activeModes, setActiveModes] = useState<boolean[]>([]);

  useEffect(() => {
    setActiveModes(Array.from({ length: svd.r }, (_, i) => i < Math.min(4, svd.r)));
  }, [svd.r, source]);

  const effectiveModes =
    activeModes.length === svd.r
      ? activeModes
      : Array.from({ length: svd.r }, (_, i) => i < 4);

  const kept = effectiveModes.filter(Boolean).length;
  const approx = useMemo(() => reconstructFromActiveModes(svd, effectiveModes), [svd, effectiveModes]);
  const residual = useMemo(() => subtractMatrices(source, approx), [source, approx]);
  const froErr = frobeniusNorm(residual);

  const totalE = svd.S.reduce((a, s) => a + s * s, 0) || 1;
  const keptE = (svd.S.reduce((a, s, i) => a + (effectiveModes[i] ? s * s : 0), 0) / totalE) * 100;

  const origP = svd.m * svd.n;
  const compP = kept * (svd.m + svd.n);
  const cr = compP > 0 ? origP / compP : Infinity;
  const redPct = ((origP - compP) / origP) * 100;

  const maxAbs = useMemo(() => {
    let m = 0;
    source.forEach((row) => row.forEach((v) => { if (Math.abs(v) > m) m = Math.abs(v); }));
    return m || 0.1;
  }, [source]);
  const maxS = svd.S[0] || 1;

  const setK = (k: number) => {
    setActiveModes(Array.from({ length: svd.r }, (_, i) => i < k));
  };
  const toggleMode = (idx: number) => {
    setActiveModes((prev) => prev.map((v, i) => (i === idx ? !v : v)));
  };

  return (
    <div className="relative w-full h-full bg-[#18181B] bg-mesh-dark text-[#FAFAFA] overflow-hidden grid grid-cols-1 lg:grid-cols-12 pt-16 pb-16 px-6 sm:px-10 gap-8 items-center">
      {/* Left/Center 8 cols: Three live matrices + singular skyline */}
      <div className="lg:col-span-8 flex flex-col justify-center gap-5 h-full max-h-[calc(100vh-8rem)]">
        <div className="flex items-baseline justify-between font-azeret text-[9px] tracking-[0.2em] uppercase">
          <span className="text-[#E4E4E7]">
            06 — Live Jacobi SVD · {isReal ? `REAL ${svd.m}×${svd.n} BLOCK (${matrixData!.layer_name}.weight)` : 'ILLUSTRATIVE 8×8 BLOCK'}
          </span>
          <span className="text-[#A1A1AA] hidden sm:inline">Click any σᵢ bar to isolate/remove</span>
        </div>

        <div className="grid grid-cols-3 gap-3 sm:gap-5">
          {[
            { t: 'ORIGINAL W', sub: `${origP} vals`, mat: source, e: false },
            { t: `APPROX Wₖ`, sub: `${compP} vals`, mat: approx, e: false },
            { t: 'RESIDUAL |E|', sub: `‖E‖=${froErr.toFixed(3)}`, mat: residual, e: true },
          ].map((p) => (
            <div key={p.t}>
              <div className="flex justify-between font-azeret text-[9px] text-[#A1A1AA] mb-1.5">
                <span className="text-[#FAFAFA]">{p.t}</span>
                <span>{p.sub}</span>
              </div>
              <div
                className="grid gap-[1.5px] border border-[#FAFAFA]/16 bg-[#09090B] p-1"
                style={{ gridTemplateColumns: `repeat(${svd.n}, minmax(0, 1fr))` }}
              >
                {p.mat.map((row, ri) =>
                  row.map((v, ci) => (
                    <div
                      key={`${ri}-${ci}`}
                      className="aspect-square transition-colors duration-150"
                      style={{ backgroundColor: darkHeat(v, maxAbs, p.e) }}
                    />
                  ))
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Singular Value Skyline (clickable individual modes) */}
        <div className="border-t border-[#FAFAFA]/14 pt-4">
          <div
            className="grid gap-1.5 items-end h-28 sm:h-32"
            style={{ gridTemplateColumns: `repeat(${svd.r}, minmax(0, 1fr))` }}
          >
            {svd.S.map((s, idx) => {
              const on = effectiveModes[idx];
              return (
                <button
                  key={idx}
                  type="button"
                  onClick={() => toggleMode(idx)}
                  className="flex flex-col items-center justify-end h-full cursor-pointer group"
                  title={`Toggle σ${idx + 1} = ${s.toFixed(4)}`}
                >
                  <div
                    className="w-full transition-all duration-200"
                    style={{
                      height: `${Math.max(8, (s / maxS) * 100)}%`,
                      backgroundColor: on ? '#10B981' : 'rgba(250,250,250,0.14)',
                      opacity: on ? 1 : 0.45,
                    }}
                  />
                  <span className="font-azeret text-[8px] text-[#A1A1AA] mt-1">σ{idx + 1}</span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right 4 cols: Sculptural Bodoni k readout + precision scrubber */}
      <div className="lg:col-span-4 lg:border-l border-[#FAFAFA]/14 lg:pl-8 flex flex-col justify-center gap-6">
        <div>
          <div className="font-azeret text-[9px] tracking-[0.22em] text-[#A1A1AA] uppercase">
            Retained Rank
          </div>
          <div className="flex items-baseline gap-3 mt-1">
            <span className="font-bodoni italic text-7xl sm:text-8xl leading-none text-[#10B981]">
              {kept}
            </span>
            <span className="font-azeret text-sm text-[#A1A1AA]">/ {svd.r}</span>
          </div>
        </div>

        <div className="text-[#FAFAFA]">
          <input
            type="range"
            min={0}
            max={svd.r}
            value={kept}
            onChange={(e) => setK(Number(e.target.value))}
            className="inst-slider"
            aria-label="Target rank k"
          />
          <div className="flex justify-between font-azeret text-[9px] text-[#A1A1AA] mt-2">
            <span>0</span>
            <span>break-even {(origP / (svd.m + svd.n)).toFixed(1)}</span>
            <span>{svd.r}</span>
          </div>
        </div>

        <dl className="space-y-3 border-t border-[#FAFAFA]/14 pt-5 font-azeret text-xs">
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">‖W − Wₖ‖_F</dt>
            <dd className="text-[#10B981] font-semibold">{froErr.toFixed(4)}</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">ENERGY KEPT</dt>
            <dd className="text-[#E4E4E7]">{keptE.toFixed(1)}%</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">COMPRESSION</dt>
            <dd>{Number.isFinite(cr) ? `${cr.toFixed(2)}×` : '∞'}</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">PARAM Δ</dt>
            <dd className={redPct >= 0 ? 'text-[#A1A1AA]' : 'text-[#E4E4E7]'}>
              {redPct >= 0 ? `−${redPct.toFixed(1)}%` : `+${Math.abs(redPct).toFixed(1)}%`}
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}
