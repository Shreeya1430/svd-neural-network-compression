import { useEffect, useMemo, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import {
  PRESET_MATRICES,
  computeBrowserSVD,
  frobeniusNorm,
  reconstructFromActiveModes,
  subtractMatrices,
  type Matrix,
} from '../lib/svdMath';
import { useLabState } from '../context/LabStateContext';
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
  const { selectedLayer, setSelectedLayer } = useLabState();
  const [sourceMode, setSourceMode] = useState<'real' | number>('real');
  const [activeModes, setActiveModes] = useState<boolean[]>([]);
  const [sweeping, setSweeping] = useState(false);

  const hasReal = Boolean(matrixData?.block_values && matrixData.block_values.length >= 4);
  const source: Matrix = useMemo(() => {
    if (sourceMode === 'real' && hasReal) return matrixData!.block_values!;
    if (typeof sourceMode === 'number' && PRESET_MATRICES[sourceMode]) {
      return PRESET_MATRICES[sourceMode].matrix;
    }
    return PRESET_MATRICES[0].matrix;
  }, [sourceMode, hasReal, matrixData]);

  const isReal = sourceMode === 'real' && hasReal;
  const svd = useMemo(() => computeBrowserSVD(source), [source]);

  useEffect(() => {
    setActiveModes(Array.from({ length: svd.r }, (_, i) => i < Math.min(4, svd.r)));
    setSweeping(false);
  }, [svd.r, source]);

  useEffect(() => {
    if (!sweeping) return;
    let k = 0;
    const id = window.setInterval(() => {
      k = (k + 1) % (svd.r + 1);
      setActiveModes(Array.from({ length: svd.r }, (_, i) => i < k));
    }, 650);
    return () => window.clearInterval(id);
  }, [sweeping, svd.r]);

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

  // Cumulative energy curve points
  const cumEnergy = useMemo(() => {
    let run = 0;
    return svd.S.map((s) => {
      run += s * s;
      return (run / totalE) * 100;
    });
  }, [svd.S, totalE]);

  const origP = svd.m * svd.n;
  const compP = kept * (svd.m + svd.n);
  const cr = compP > 0 ? origP / compP : Infinity;
  const redPct = ((origP - compP) / origP) * 100;
  const barPct = Math.max(2, Math.min(100, (compP / origP) * 100));

  const maxAbs = useMemo(() => {
    let m = 0;
    source.forEach((row) => row.forEach((v) => { if (Math.abs(v) > m) m = Math.abs(v); }));
    return m || 0.1;
  }, [source]);
  const maxS = svd.S[0] || 1;

  const setK = (k: number) => {
    setSweeping(false);
    setActiveModes(Array.from({ length: svd.r }, (_, i) => i < k));
  };
  const toggleMode = (idx: number) => {
    setSweeping(false);
    setActiveModes((prev) => prev.map((v, i) => (i === idx ? !v : v)));
  };
  const selectEnergyTarget = (pct: number) => {
    setSweeping(false);
    const idx = cumEnergy.findIndex((e) => e >= pct);
    setK(idx >= 0 ? idx + 1 : svd.r);
  };
  const invertModes = () => {
    setSweeping(false);
    setActiveModes(effectiveModes.map((v) => !v));
  };

  return (
    <div className="relative w-full h-full bg-[#18181B] bg-mesh-dark text-[#FAFAFA] overflow-hidden grid grid-cols-1 lg:grid-cols-12 pt-16 pb-16 px-6 sm:px-10 gap-7 items-center">
      {/* Left/Center 8 cols: Source picker + 3 live matrices + clickable σᵢ skyline */}
      <div className="lg:col-span-8 flex flex-col justify-center gap-4 h-full max-h-[calc(100vh-8rem)]">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] uppercase tracking-[0.14em]">
          <span className="text-[#10B981]">
            06 — Live Jacobi SVD · {isReal ? `REAL ${svd.m}×${svd.n} BLOCK (${matrixData!.layer_name}.weight)` : 'ILLUSTRATIVE DEMO MATRIX'}
          </span>
          <div className="flex flex-wrap gap-1">
            {hasReal && (
              <>
                <button
                  type="button"
                  onClick={() => { setSourceMode('real'); setSelectedLayer('conv2'); }}
                  className={`px-2 py-0.5 border cursor-pointer ${
                    isReal && selectedLayer === 'conv2'
                      ? 'bg-[#10B981] border-[#10B981] text-[#09090B] font-semibold'
                      : 'border-[#FAFAFA]/18 text-[#D4D4D8]'
                  }`}
                >
                  conv2
                </button>
                <button
                  type="button"
                  onClick={() => { setSourceMode('real'); setSelectedLayer('fc1'); }}
                  className={`px-2 py-0.5 border cursor-pointer ${
                    isReal && selectedLayer === 'fc1'
                      ? 'bg-[#10B981] border-[#10B981] text-[#09090B] font-semibold'
                      : 'border-[#FAFAFA]/18 text-[#D4D4D8]'
                  }`}
                >
                  fc1
                </button>
              </>
            )}
            {PRESET_MATRICES.slice(0, 2).map((pm, idx) => (
              <button
                key={pm.name}
                type="button"
                onClick={() => setSourceMode(idx)}
                className={`px-2 py-0.5 border cursor-pointer ${
                  sourceMode === idx
                    ? 'bg-[#FAFAFA] border-[#FAFAFA] text-[#09090B] font-semibold'
                    : 'border-[#FAFAFA]/18 text-[#A1A1AA]'
                }`}
              >
                {pm.name}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-3 gap-3 sm:gap-5">
          {[
            { t: 'ORIGINAL W', sub: `${origP} vals`, mat: source, e: false },
            { t: 'APPROX Wₖ', sub: `${compP} vals`, mat: approx, e: false },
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

        {/* Singular Value Skyline + Cumulative Energy Dots */}
        <div className="border-t border-[#FAFAFA]/14 pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2 text-[10px]">
            <span className="text-[#A1A1AA]">Click any σᵢ bar to toggle individual rank-1 modes</span>
            <div className="flex flex-wrap gap-1">
              <button type="button" onClick={() => setK(1)} className="px-2 py-0.5 border border-[#FAFAFA]/18 hover:border-[#10B981] cursor-pointer">Top 1</button>
              <button type="button" onClick={() => selectEnergyTarget(90)} className="px-2 py-0.5 border border-[#FAFAFA]/18 hover:border-[#10B981] cursor-pointer">90% Energy</button>
              <button type="button" onClick={() => selectEnergyTarget(95)} className="px-2 py-0.5 border border-[#FAFAFA]/18 hover:border-[#10B981] cursor-pointer">95% Energy</button>
              <button type="button" onClick={invertModes} className="px-2 py-0.5 border border-[#FAFAFA]/18 hover:border-[#10B981] cursor-pointer">Invert</button>
              <button type="button" onClick={() => setK(svd.r)} className="px-2 py-0.5 border border-[#FAFAFA]/18 hover:border-[#10B981] cursor-pointer inline-flex items-center gap-1">
                <RotateCcw className="h-2.5 w-2.5" /> All
              </button>
            </div>
          </div>

          <div
            className="grid gap-1.5 items-end h-28"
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
                  title={`σ${idx + 1} = ${s.toFixed(4)} (cum energy ${cumEnergy[idx].toFixed(1)}%)`}
                >
                  <span className="text-[8px] text-[#71717A] mb-0.5 hidden sm:inline">
                    {cumEnergy[idx].toFixed(0)}%
                  </span>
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

      {/* Right 4 cols: Sculptural k readout, scrubber, sweep, param bar */}
      <div className="lg:col-span-4 lg:border-l border-[#FAFAFA]/14 lg:pl-8 flex flex-col justify-center gap-5">
        <div className="flex items-end justify-between">
          <div>
            <div className="font-azeret text-[9px] tracking-[0.22em] text-[#A1A1AA] uppercase">
              Active Modes
            </div>
            <div className="flex items-baseline gap-2.5 mt-1">
              <span className="font-bodoni italic text-7xl sm:text-8xl leading-none text-[#10B981]">
                {kept}
              </span>
              <span className="font-azeret text-sm text-[#A1A1AA]">/ {svd.r}</span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSweeping((s) => !s)}
            className="px-3 py-2 border border-[#10B981]/60 bg-[#09090B]/70 hover:bg-[#10B981] hover:text-[#09090B] text-xs inline-flex items-center gap-1.5 cursor-pointer transition-colors"
          >
            {sweeping ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {sweeping ? 'Pause' : 'Sweep'}
          </button>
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

        {/* Visual Parameter Shrinkage Bar */}
        <div className="space-y-1 text-[10px]">
          <div className="flex justify-between text-[#D4D4D8]">
            <span>{compP} / {origP} entries</span>
            <span className={redPct >= 0 ? 'text-[#10B981]' : 'text-[#E4E4E7]'}>
              {redPct >= 0 ? `−${redPct.toFixed(1)}%` : `+${Math.abs(redPct).toFixed(1)}%`}
            </span>
          </div>
          <div className="h-2 bg-[#09090B] overflow-hidden border border-[#FAFAFA]/12">
            <div className="h-full bg-[#10B981] transition-all duration-300" style={{ width: `${barPct}%` }} />
          </div>
        </div>

        <dl className="space-y-2.5 border-t border-[#FAFAFA]/14 pt-4 font-azeret text-xs">
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">‖W − Wₖ‖_F</dt>
            <dd className="text-[#10B981] font-semibold">{froErr.toFixed(4)}</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">SPECTRAL ENERGY</dt>
            <dd className="text-[#E4E4E7]">{keptE.toFixed(1)}%</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">COMPRESSION</dt>
            <dd>{Number.isFinite(cr) ? `${cr.toFixed(2)}×` : '∞'}</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[#A1A1AA]">SOURCE</dt>
            <dd className="text-[#D4D4D8]">{isReal ? 'Real PyTorch' : 'Demo'}</dd>
          </div>
        </dl>
      </div>
    </div>
  );
}
