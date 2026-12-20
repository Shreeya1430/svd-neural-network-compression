import React, { useEffect } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { ArrowLeft, ChevronLeft, ChevronRight, Home } from 'lucide-react';
import { LAB_MODULES } from '../lib/scenes';
import { useBackend } from '../context/BackendContext';

/**
 * Persistent, unobtrusive shell framing all 11 focused /lab/* modules (01–11).
 * Gives every module full-viewport focus, direct bookmarkable URLs, a clear
 * return-to-home link, and keyboard shortcuts (← / →, 1–9).
 */
export function LabLayout({ children }: { children: React.ReactNode }) {
  const { pathname } = useLocation();
  const navigate = useNavigate();
  const { online, checking } = useBackend();

  const idx = LAB_MODULES.findIndex((m) => m.path === pathname);
  const current = idx >= 0 ? LAB_MODULES[idx] : null;
  const isLight = current?.theme === 'light';

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (idx === -1) return;
      if (e.key === 'ArrowRight') {
        navigate(LAB_MODULES[(idx + 1) % LAB_MODULES.length].path);
      } else if (e.key === 'ArrowLeft') {
        navigate(LAB_MODULES[(idx - 1 + LAB_MODULES.length) % LAB_MODULES.length].path);
      } else {
        const d = Number(e.key);
        if (d >= 1 && d <= LAB_MODULES.length) {
          navigate(LAB_MODULES[d - 1].path);
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [idx, navigate]);

  const ink = isLight ? 'text-[#09090B]' : 'text-[#FAFAFA]';
  const muted = isLight ? 'text-[#71717A]' : 'text-[#A1A1AA]';
  const rule = isLight ? 'border-[#09090B]/18' : 'border-[#FAFAFA]/18';

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-[#09090B]">
      {/* TOP-LEFT: Return to Homepage & Lab Hub */}
      <div className={`fixed top-4 left-5 sm:left-6 z-50 flex items-center gap-3 transition-colors duration-300 ${ink}`}>
        <Link
          to="/"
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 border font-azeret text-[9px] tracking-[0.16em] uppercase hover:border-[#10B981] transition-colors ${rule}`}
          title="Return to Homepage Story"
        >
          <Home className="h-3 w-3" />
          <span className="hidden sm:inline">HOME</span>
        </Link>
        <Link
          to="/lab"
          className={`inline-flex items-center gap-1.5 font-azeret text-[9px] tracking-[0.16em] uppercase hover:text-[#10B981] transition-colors ${muted}`}
        >
          {pathname !== '/lab' && <ArrowLeft className="h-3 w-3" />}
          LAB{current ? ` / ${current.num}` : ' HUB'}
        </Link>
      </div>

      {/* TOP-RIGHT: Backend Status & Prev/Next Module */}
      <div className={`fixed top-4 right-5 sm:right-6 z-50 flex items-center gap-2 transition-colors duration-300 ${ink}`}>
        <span className={`hidden md:inline-flex items-center gap-1.5 mr-2 font-azeret text-[9px] tracking-[0.16em] uppercase ${muted}`}>
          <span className={`h-1.5 w-1.5 rounded-full ${online ? 'bg-[#3F3F46]' : 'bg-[#E4E4E7]'}`} />
          {checking ? 'INIT' : online ? 'LIVE' : 'OFFLINE'}
        </span>
        {idx >= 0 && (
          <>
            <button
              type="button"
              onClick={() => navigate(LAB_MODULES[(idx - 1 + LAB_MODULES.length) % LAB_MODULES.length].path)}
              aria-label="Previous lab module"
              className={`h-7 w-7 border flex items-center justify-center cursor-pointer hover:border-[#10B981] transition-colors ${rule}`}
            >
              <ChevronLeft className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => navigate(LAB_MODULES[(idx + 1) % LAB_MODULES.length].path)}
              aria-label="Next lab module"
              className={`h-7 w-7 border flex items-center justify-center cursor-pointer hover:border-[#10B981] transition-colors ${rule}`}
            >
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </>
        )}
      </div>

      {/* MAIN FULL-VIEWPORT MODULE STAGE */}
      <div className="w-full h-full overflow-hidden">{children}</div>

      {/* BOTTOM-CENTER: Persistent Lab Module Dock */}
      <nav
        aria-label="Laboratory modules"
        className={`fixed bottom-4 left-1/2 -translate-x-1/2 z-50 max-w-[96vw] overflow-x-auto ${ink}`}
      >
        <div
          className={`flex items-center gap-0.5 px-2 py-1.5 border backdrop-blur-md transition-colors duration-300 ${
            isLight
              ? 'bg-[#D4D4D8]/90 border-[#18181B]/22'
              : 'bg-[#09090B]/84 border-[#FAFAFA]/16'
          }`}
        >
          {LAB_MODULES.map((m) => {
            const active = pathname === m.path;
            return (
              <Link
                key={m.id}
                to={m.path}
                className={`relative px-2.5 sm:px-3 py-1 font-azeret text-[9px] sm:text-[10px] tracking-[0.12em] whitespace-nowrap transition-colors ${
                  active
                    ? isLight
                      ? 'text-[#09090B] font-semibold'
                      : 'text-[#FAFAFA] font-semibold'
                    : isLight
                    ? 'text-[#71717A] hover:text-[#09090B]'
                    : 'text-[#A1A1AA] hover:text-[#FAFAFA]'
                }`}
              >
                <span className="opacity-55 mr-1">{m.num}</span>
                <span className="hidden lg:inline">{m.shortLabel}</span>
                <span className="lg:hidden">{m.shortLabel.slice(0, 4)}</span>
                {active && (
                  <motion.span
                    layoutId="lab-dock-line"
                    transition={{ type: 'spring', stiffness: 420, damping: 34 }}
                    className="absolute left-2 right-2 bottom-0 h-[2px] bg-[#10B981]"
                  />
                )}
              </Link>
            );
          })}
        </div>
      </nav>
    </div>
  );
}
