import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';
import { LAB_MODULES } from '../lib/scenes';
import { useLabState } from '../context/LabStateContext';
import { useBackend } from '../context/BackendContext';

export function LabHubPage() {
  const { selectedLayer, results } = useLabState();
  const { online } = useBackend();

  const baseAcc = results?.baseline?.['Test Accuracy (%)'];

  return (
    <div className="relative w-full h-full bg-[#09090B] bg-mesh-dark text-[#FAFAFA] flex flex-col justify-center px-6 sm:px-14 pt-14 pb-20 overflow-y-auto inner-scroll">
      <div className="mx-auto max-w-6xl w-full">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-10">
          <div>
            <div className="font-azeret text-[10px] tracking-[0.22em] text-[#E4E4E7] uppercase mb-2.5">
              11 Research Modules · Direct Route Access
            </div>
            <h1 className="font-syne font-bold text-4xl sm:text-6xl tracking-[-0.04em] leading-[0.94]">
              THE{' '}
              <span className="font-bodoni italic font-normal text-[#10B981] tracking-normal">
                Laboratory
              </span>
            </h1>
          </div>

          <div className="font-azeret text-[10px] text-[#A1A1AA] md:text-right space-y-1">
            <div>
              Focus layer: <span className="text-[#FAFAFA]">{selectedLayer}</span>
            </div>
            <div>
              Backend:{' '}
              <span className={online ? 'text-[#A1A1AA]' : 'text-[#E4E4E7]'}>
                {online ? 'FastAPI Connected' : 'Offline'}
              </span>
              {baseAcc != null && ` · Baseline ${baseAcc.toFixed(2)}%`}
            </div>
          </div>
        </div>

        <div className="divide-y divide-[#FAFAFA]/14 border-y border-[#FAFAFA]/14">
          {LAB_MODULES.map((m) => (
            <Link
              key={m.id}
              to={m.path}
              className="group flex flex-col sm:flex-row sm:items-center justify-between gap-2 py-3.5 px-2 hover:bg-[#FAFAFA]/[0.035] transition-colors"
            >
              <div className="flex items-baseline gap-5">
                <span className="font-azeret text-xs w-6 shrink-0" style={{ color: m.accent }}>
                  {m.num}
                </span>
                <span className="font-syne font-bold text-xl sm:text-2xl tracking-tight group-hover:translate-x-2 transition-transform">
                  {m.label}
                </span>
              </div>
              <div className="flex items-center gap-5 pl-11 sm:pl-0">
                <span className="font-azeret text-[10px] text-[#A1A1AA] hidden md:inline max-w-md text-right">
                  {m.tagline}
                </span>
                <span className="font-azeret text-[9px] tracking-[0.16em] text-[#A1A1AA] uppercase hidden lg:inline w-24 text-right">
                  {m.scale}
                </span>
                <ArrowRight className="h-4 w-4 text-[#A1A1AA] group-hover:text-[#FAFAFA] transition-colors shrink-0" />
              </div>
            </Link>
          ))}
        </div>

        <div className="mt-6 flex flex-wrap justify-between gap-3 font-azeret text-[9px] tracking-[0.18em] text-[#A1A1AA] uppercase">
          <span>Every module has a dedicated bookmarkable URL (/lab/…)</span>
          <span>Keys 1–9 jump directly · Arrows ← → navigate</span>
        </div>
      </div>
    </div>
  );
}
