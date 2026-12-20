import { lazy, Suspense, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { ArrowDown, ArrowRight, FlaskConical, Zap, PenTool, Grid, BarChart3 } from 'lucide-react';
import { useLabState } from '../context/LabStateContext';
import { useBackend } from '../context/BackendContext';
import { LAB_MODULES } from '../lib/scenes';
import type { FieldMode } from '../animations/NeuralEarthNet3D';

const NeuralEarthNet3D = lazy(() => import('../animations/NeuralEarthNet3D'));

const HOME_SCENES = [
  { id: 'scene-01', num: 'I', label: 'Network' },
  { id: 'scene-02', num: 'II', label: 'Problem' },
  { id: 'scene-03', num: 'III', label: 'Matrix' },
  { id: 'scene-04', num: 'IV', label: 'Mathematics' },
  { id: 'scene-05', num: 'V', label: 'Algorithms' },
  { id: 'scene-06', num: 'VI', label: 'Methodology' },
  { id: 'scene-07', num: 'VII', label: 'Laboratory' },
];

function miniColor(v: number, maxAbs: number): string {
  const n = maxAbs > 0 ? Math.min(1, Math.abs(v) / maxAbs) : 0;
  if (v >= 0) {
    return `rgba(16, 185, 129, ${0.14 + n * 0.8})`;
  }
  return `rgba(161, 161, 170, ${0.14 + n * 0.8})`;
}

const EASE_SMOOTH: [number, number, number, number] = [0.22, 1, 0.36, 1];

export function Homepage() {
  const { selectedLayer, setSelectedLayer, matrixData, results } = useLabState();
  const { online } = useBackend();
  const [scrollP, setScrollP] = useState(0);
  const [activeScene, setActiveScene] = useState('scene-01');
  const [pulseCount, setPulseCount] = useState(0);
  const [userFieldMode, setUserFieldMode] = useState<FieldMode | null>(null);

  useEffect(() => {
    const onScroll = () => {
      const doc = document.documentElement;
      const total = Math.max(1, doc.scrollHeight - window.innerHeight);
      const p = Math.min(1, Math.max(0, window.scrollY / total));
      setScrollP(p);
      const idx = Math.min(HOME_SCENES.length - 1, Math.floor(p * HOME_SCENES.length));
      setActiveScene(HOME_SCENES[idx].id);
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const fieldMode: FieldMode =
    userFieldMode ?? (scrollP > 0.72 ? 'rank20' : scrollP > 0.5 ? 'rank5' : 'full');
  const baseAcc = results?.baseline?.['Test Accuracy (%)'];
  const baseParams = results?.baseline?.['Total Parameters'];
  const rank20 = results?.comparison?.find(
    (r) => r.Method === 'Truncated SVD' && r['Target Rank'] === 20
  );

  const miniSlice = matrixData?.slice_values?.slice(0, 8).map((r) => r.slice(0, 12)) ?? null;
  let maxMini = 0.1;
  if (miniSlice) {
    miniSlice.forEach((r) => r.forEach((v) => { if (Math.abs(v) > maxMini) maxMini = Math.abs(v); }));
  }

  const scrollTo = (id: string) => {
    document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="relative bg-[#09090B] text-[#FAFAFA]">
      {/* Fixed refined header */}
      <header className="fixed top-0 inset-x-0 z-50 h-16 px-6 sm:px-10 flex items-center justify-between bg-gradient-to-b from-[#09090B]/92 via-[#09090B]/50 to-transparent">
        <button
          type="button"
          onClick={() => scrollTo('scene-01')}
          className="flex items-center gap-3 cursor-pointer"
        >
          <span className="h-2.5 w-2.5 bg-[#E4E4E7] rotate-45 inline-block" />
          <span className="text-sm sm:text-base tracking-[0.06em]">
            The Compression Observatory
          </span>
        </button>

        <div className="flex items-center gap-6">
          <span className="hidden md:inline-flex items-center gap-2 text-xs text-[#A1A1AA]">
            <span className={`h-1.5 w-1.5 rounded-full ${online ? 'bg-[#A1A1AA]' : 'bg-[#E4E4E7]'}`} />
            {online ? 'Python Engine Connected' : 'Offline Mode'}
          </span>
          <Link
            to="/lab"
            className="inline-flex items-center gap-2 px-4 py-1.5 border border-[#E4E4E7]/45 text-[#FAFAFA] hover:bg-[#E4E4E7] hover:text-[#09090B] text-xs tracking-[0.08em] transition-colors duration-300"
          >
            <FlaskConical className="h-3.5 w-3.5" />
            Enter Laboratory
          </Link>
        </div>

        {/* Hairline gilded scroll progress bar */}
        <div
          className="absolute bottom-0 left-0 h-[1.5px] bg-[#E4E4E7] transition-all duration-150"
          style={{ width: `${scrollP * 100}%` }}
        />
      </header>

      {/* Right-edge Roman numeral scene rail */}
      <nav
        aria-label="Homepage scenes"
        className="fixed right-5 top-1/2 -translate-y-1/2 z-40 hidden xl:flex flex-col items-end gap-3"
      >
        {HOME_SCENES.map((s) => {
          const active = activeScene === s.id;
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => scrollTo(s.id)}
              className="group flex items-center gap-2.5 cursor-pointer"
              title={s.label}
            >
              <span
                className={`text-[11px] italic transition-opacity duration-300 ${
                  active ? 'opacity-100 text-[#E4E4E7]' : 'opacity-0 group-hover:opacity-75 text-[#A1A1AA]'
                }`}
              >
                {s.label}
              </span>
              <span
                className={`inline-block h-[1px] transition-all duration-300 ${
                  active ? 'w-7 bg-[#E4E4E7]' : 'w-3 bg-[#FAFAFA]/30 group-hover:w-5 group-hover:bg-[#FAFAFA]/70'
                }`}
              />
              <span
                className={`text-[11px] w-5 text-right transition-colors ${
                  active ? 'text-[#FAFAFA]' : 'text-[#A1A1AA]/60'
                }`}
              >
                {s.num}
              </span>
            </button>
          );
        })}
      </nav>

      {/* CONTINUOUS FIXED HYBRID NEURAL-EARTH CNN */}
      <div className="fixed inset-0 z-0 pointer-events-auto">
        <Suspense fallback={<div className="w-full h-full bg-[#09090B]" />}>
          <NeuralEarthNet3D
            fieldMode={fieldMode}
            selectedLayer={selectedLayer}
            onSelectLayer={setSelectedLayer}
            scrollProgress={scrollP}
            pulseTrigger={pulseCount}
            showLabels={scrollP < 0.14}
          />
        </Suspense>
        <div
          className="pointer-events-none absolute inset-0 transition-opacity duration-700"
          style={{
            background:
              scrollP > 0.82
                ? 'radial-gradient(ellipse at center, rgba(9,9,11,0.72) 0%, rgba(9,9,11,0.92) 100%)'
                : scrollP > 0.14
                ? 'radial-gradient(ellipse at center, rgba(9,9,11,0.44) 0%, rgba(9,9,11,0.86) 100%)'
                : 'radial-gradient(ellipse at center, rgba(9,9,11,0.06) 0%, rgba(9,9,11,0.68) 100%)',
          }}
        />
      </div>

      {/* 7-SCENE SCROLLABLE MONOGRAPH */}
      <div className="relative z-10 pointer-events-none">
        {/* I — OPENING */}
        <section
          id="scene-01"
          className="min-h-screen px-6 sm:px-12 pt-24 pb-12 flex flex-col justify-between"
        >
          <motion.div
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8, ease: EASE_SMOOTH }}
            className="text-xs italic tracking-[0.08em] text-[#E4E4E7] flex items-center gap-3"
          >
            <span className="h-[1px] w-10 bg-[#E4E4E7]/70" />
            22MAT230 · Mathematics for Computing–4
          </motion.div>

          <div className="max-w-3xl">
            <motion.h1
              initial={{ opacity: 0, y: 26 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.9, delay: 0.1, ease: EASE_SMOOTH }}
              className="text-4xl sm:text-6xl xl:text-[4.8rem] font-normal leading-[1.03] tracking-[-0.015em]"
            >
              Accuracy–Compression{' '}
              <em className="italic text-[#10B981]">Trade-offs</em>
              <br />
              in Neural-Network Layers
            </motion.h1>
            <motion.p
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.85, delay: 0.25, ease: EASE_SMOOTH }}
              className="mt-5 text-sm sm:text-base text-[#D4D4D8] max-w-xl leading-relaxed"
            >
              A study comparing exact <em className="text-[#FAFAFA]">Truncated SVD</em> and
              probabilistic <em className="text-[#FAFAFA]">Randomized SVD</em> on a trained MNIST
              Convolutional Neural Network. Click any layer inside the network to fire a signal
              wave, or scroll to glide inward.
            </motion.p>
            <motion.div
              initial={{ opacity: 0, y: 14 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.75, delay: 0.38, ease: EASE_SMOOTH }}
              className="pointer-events-auto mt-8 flex flex-wrap gap-3.5"
            >
              <Link
                to="/lab"
                className="inline-flex items-center gap-2.5 px-6 py-3 bg-[#059669] hover:bg-[#E4E4E7] hover:text-[#09090B] text-[#FAFAFA] text-sm tracking-[0.04em] transition-colors duration-300"
              >
                Open the Laboratory
                <ArrowRight className="h-4 w-4" />
              </Link>
              <button
                type="button"
                onClick={() => setPulseCount((c) => c + 1)}
                className="inline-flex items-center gap-2 px-5 py-3 border border-[#A1A1AA]/55 text-[#FAFAFA] hover:bg-[#A1A1AA] hover:text-[#09090B] text-sm transition-colors duration-300 cursor-pointer"
              >
                <Zap className="h-4 w-4" />
                Fire Signal Wave
              </button>
              <button
                type="button"
                onClick={() => scrollTo('scene-02')}
                className="inline-flex items-center gap-2 px-5 py-3 border border-[#FAFAFA]/25 hover:border-[#FAFAFA] text-sm transition-colors duration-300 cursor-pointer"
              >
                Read the Study
                <ArrowDown className="h-3.5 w-3.5" />
              </button>
            </motion.div>
          </div>

          <div className="pointer-events-auto flex flex-wrap justify-between items-end gap-4 text-xs text-[#A1A1AA]">
            <div className="flex items-center border border-[#10B981]/30 bg-[#09090B]/80 backdrop-blur-md">
              {(
                [
                  { id: 'full', label: 'Full Spectrum' },
                  { id: 'rank20', label: 'Rank k=20' },
                  { id: 'rank5', label: 'Rank k=5' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setUserFieldMode(m.id)}
                  className={`px-3.5 py-1.5 text-[11px] cursor-pointer transition-colors ${
                    fieldMode === m.id
                      ? 'bg-[#059669] text-white font-medium'
                      : 'text-[#10B981] hover:text-white'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {/* Direct quick links to the 3 real MNIST features! */}
            <div className="flex flex-wrap gap-2">
              <Link
                to="/lab/dataset"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#10B981]/30 bg-[#09090B]/80 hover:border-[#E4E4E7] text-[#FAFAFA] text-[11px] transition-colors"
              >
                <Grid className="h-3 w-3 text-[#E4E4E7]" /> Dataset Explorer
              </Link>
              <Link
                to="/lab/draw"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#10B981]/30 bg-[#09090B]/80 hover:border-[#E4E4E7] text-[#FAFAFA] text-[11px] transition-colors"
              >
                <PenTool className="h-3 w-3 text-[#10B981]" /> Draw a Digit
              </Link>
              <Link
                to="/lab/evaluation"
                className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-[#10B981]/30 bg-[#09090B]/80 hover:border-[#E4E4E7] text-[#FAFAFA] text-[11px] transition-colors"
              >
                <BarChart3 className="h-3 w-3 text-[#E4E4E7]" /> 3-Model Eval
              </Link>
            </div>
          </div>
        </section>

        {/* II — THE PROBLEM */}
        <section id="scene-02" className="min-h-screen px-6 sm:px-12 py-28 flex items-center">
          <motion.div
            initial={{ opacity: 0, y: 36 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.35 }}
            transition={{ duration: 0.85, ease: EASE_SMOOTH }}
            className="max-w-2xl border-l border-[#10B981] pl-7 sm:pl-10"
          >
            <div className="text-xs italic text-[#10B981] tracking-[0.08em] mb-4">
              II — The Problem of Model Scale
            </div>
            <h2 className="text-3xl sm:text-5xl font-normal leading-[1.08]">
              Two layers contain <em className="italic text-[#E4E4E7]">99.57%</em> of all learned
              parameters.
            </h2>
            <p className="mt-6 text-sm sm:text-base text-[#D4D4D8] leading-relaxed">
              Even in a compact MNIST network ({baseParams ? baseParams.toLocaleString() : '421,642'} parameters),
              nearly every byte resides inside the dense projection{' '}
              <em className="text-[#FAFAFA]">fc1 (128 × 3136)</em> and wide convolution{' '}
              <em className="text-[#FAFAFA]">conv2 (64 × 288)</em>. Much of that matrix structure
              is linearly redundant—and therefore compressible.
            </p>
            <div className="mt-9 grid grid-cols-3 gap-6 max-w-md border-t border-[#FAFAFA]/18 pt-6">
              <div>
                <div className="text-xs italic text-[#A1A1AA]">conv2</div>
                <div className="text-2xl text-[#10B981] mt-1">18,432</div>
              </div>
              <div>
                <div className="text-xs italic text-[#A1A1AA]">fc1</div>
                <div className="text-2xl text-[#E4E4E7] mt-1">401,408</div>
              </div>
              <div>
                <div className="text-xs italic text-[#A1A1AA]">Total</div>
                <div className="text-2xl text-[#FAFAFA] mt-1">421,642</div>
              </div>
            </div>
          </motion.div>
        </section>

        {/* III — INSIDE A LAYER */}
        <section id="scene-03" className="min-h-screen px-6 sm:px-12 py-28 flex items-center justify-end">
          <motion.div
            initial={{ opacity: 0, y: 36 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.35 }}
            transition={{ duration: 0.85, ease: EASE_SMOOTH }}
            className="max-w-2xl w-full border-r border-[#E4E4E7] pr-7 sm:pr-10 text-right flex flex-col items-end"
          >
            <div className="text-xs italic text-[#E4E4E7] tracking-[0.08em] mb-4">
              III — Inside a Layer
            </div>
            <h2 className="text-3xl sm:text-5xl font-normal leading-[1.08]">
              Trained weights become a <em className="italic">two-dimensional matrix</em>.
            </h2>
            <p className="mt-4 text-sm sm:text-base text-[#D4D4D8] leading-relaxed max-w-lg">
              Convolutional tensors flatten row-major from (C<sub>out</sub>, C<sub>in</sub>, k<sub>H</sub>, k<sub>W</sub>)
              into a matrix <em>W</em>. Below is a real excerpt from{' '}
              <em className="text-[#10B981]">{selectedLayer}.weight</em> inside the trained CNN.
            </p>

            {miniSlice && (
              <div
                className="pointer-events-auto mt-7 grid gap-[2px] w-72 sm:w-96 border border-[#FAFAFA]/22 bg-[#09090B]/88 p-2.5"
                style={{ gridTemplateColumns: `repeat(${miniSlice[0].length}, minmax(0, 1fr))` }}
              >
                {miniSlice.map((row, ri) =>
                  row.map((v, ci) => (
                    <div
                      key={`${ri}-${ci}`}
                      className="aspect-square"
                      style={{ backgroundColor: miniColor(v, maxMini) }}
                      title={`W[${ri}, ${ci}] = ${v.toFixed(4)}`}
                    />
                  ))
                )}
              </div>
            )}

            <Link
              to="/lab/matrix"
              className="pointer-events-auto mt-7 inline-flex items-center gap-2 text-sm italic text-[#E4E4E7] hover:text-[#FAFAFA] transition-colors"
            >
              Inspect full Matrix Playground <ArrowRight className="h-4 w-4" />
            </Link>
          </motion.div>
        </section>

        {/* IV — THE MATHEMATICS */}
        <section id="scene-04" className="min-h-screen px-6 sm:px-12 py-28 flex items-center justify-center text-center">
          <motion.div
            initial={{ opacity: 0, scale: 0.96 }}
            whileInView={{ opacity: 1, scale: 1 }}
            viewport={{ once: true, amount: 0.35 }}
            transition={{ duration: 0.9, ease: EASE_SMOOTH }}
            className="max-w-3xl"
          >
            <div className="text-xs italic text-[#A1A1AA] tracking-[0.08em] mb-6">
              IV — Low-Rank Approximation
            </div>
            <div className="text-5xl sm:text-7xl xl:text-[6.2rem] italic leading-none">
              <span className="text-[#FAFAFA]">W</span>{' '}
              <span className="text-[#A1A1AA] not-italic">≈</span>{' '}
              <span className="text-[#10B981]">U<sub>k</sub></span>{' '}
              <span className="text-[#E4E4E7] not-italic">Σ<sub>k</sub></span>{' '}
              <span className="text-[#A1A1AA]">V<sub>k</sub><sup>⊤</sup></span>
            </div>
            <p className="mt-8 text-sm sm:text-base text-[#D4D4D8] leading-relaxed max-w-xl mx-auto">
              Writing <em>W<sub>k</sub> = AB</em> with <em>A = U<sub>k</sub>Σ<sub>k</sub></em> and{' '}
              <em>B = V<sub>k</sub><sup>⊤</sup></em> replaces <em>m·n</em> weights with{' '}
              <em>k(m + n)</em> parameters, achieving the optimal Frobenius-norm approximation error{' '}
              <em>‖W − W<sub>k</sub>‖<sub>F</sub></em>.
            </p>
            <div className="pointer-events-auto mt-9 flex flex-wrap justify-center gap-4">
              <Link
                to="/lab/svd"
                className="px-6 py-2.5 border border-[#E4E4E7]/65 text-[#E4E4E7] hover:bg-[#E4E4E7] hover:text-[#09090B] text-sm transition-colors duration-300"
              >
                Open SVD Studio
              </Link>
              <Link
                to="/lab/rank"
                className="px-6 py-2.5 border border-[#10B981]/65 text-[#FAFAFA] hover:bg-[#059669] text-sm transition-colors duration-300"
              >
                Open Rank Explorer
              </Link>
            </div>
          </motion.div>
        </section>

        {/* V — TWO ALGORITHMS */}
        <section id="scene-05" className="min-h-screen px-6 sm:px-12 py-28 flex items-center">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.35 }}
            transition={{ duration: 0.85, ease: EASE_SMOOTH }}
            className="mx-auto max-w-5xl w-full grid grid-cols-1 md:grid-cols-2 gap-12 border-y border-[#FAFAFA]/18 py-14"
          >
            <div>
              <div className="text-xs italic text-[#10B981] mb-2">Algorithm I — Deterministic</div>
              <h3 className="text-3xl sm:text-4xl font-normal">
                Truncated <em className="italic text-[#10B981]">SVD</em>
              </h3>
              <p className="mt-4 text-sm sm:text-base text-[#D4D4D8] leading-relaxed">
                Computes the full thin SVD of <em>W</em> and retains the first <em>k</em> singular
                triplets. Exact, deterministic, and guaranteed optimal in the Frobenius norm at
                every target rank.
              </p>
            </div>
            <div className="md:border-l md:border-[#FAFAFA]/18 md:pl-12">
              <div className="text-xs italic text-[#A1A1AA] mb-2">Algorithm II — Probabilistic</div>
              <h3 className="text-3xl sm:text-4xl font-normal">
                Randomized <em className="italic text-[#A1A1AA]">SVD</em>
              </h3>
              <p className="mt-4 text-sm sm:text-base text-[#D4D4D8] leading-relaxed">
                Projects <em>W</em> through a Gaussian random matrix <em>Ω</em>, builds an
                orthonormal basis via QR and power iterations, and solves a smaller SVD on{' '}
                <em>Q<sup>⊤</sup>W</em>.
              </p>
            </div>
            <div className="md:col-span-2 text-center pt-2">
              <Link
                to="/lab/algorithms"
                className="pointer-events-auto inline-flex items-center gap-2 text-sm italic text-[#FAFAFA] hover:text-[#E4E4E7] transition-colors"
              >
                Compare both algorithms interactively <ArrowRight className="h-4 w-4" />
              </Link>
            </div>
          </motion.div>
        </section>

        {/* VI — METHODOLOGY */}
        <section id="scene-06" className="min-h-screen px-6 sm:px-12 py-28 flex items-center">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.35 }}
            transition={{ duration: 0.85, ease: EASE_SMOOTH }}
            className="mx-auto max-w-5xl w-full"
          >
            <div className="text-xs italic text-[#E4E4E7] tracking-[0.08em] mb-4">
              VI — Research Methodology
            </div>
            <h2 className="text-3xl sm:text-5xl font-normal mb-12">
              Measured results, separated timings, fixed seeds.
            </h2>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-8 border-t border-[#FAFAFA]/18 pt-8">
              <div>
                <div className="text-xs italic text-[#A1A1AA] mb-2">Dataset</div>
                <div className="text-2xl text-[#FAFAFA]">MNIST</div>
                <div className="text-xs text-[#A1A1AA] mt-1">60,000 train · 10,000 test</div>
              </div>
              <div>
                <div className="text-xs italic text-[#A1A1AA] mb-2">Baseline CNN</div>
                <div className="text-2xl text-[#A1A1AA]">
                  {baseAcc != null ? `${baseAcc.toFixed(2)}%` : 'MNISTCNN'}
                </div>
                <div className="text-xs text-[#A1A1AA] mt-1">Seed 42 · cached checkpoint</div>
              </div>
              <div>
                <div className="text-xs italic text-[#A1A1AA] mb-2">Target Ranks</div>
                <div className="text-2xl text-[#E4E4E7]">5, 10, 20, 30, 50</div>
                <div className="text-xs text-[#A1A1AA] mt-1">conv2 &amp; fc1 layers</div>
              </div>
              <div>
                <div className="text-xs italic text-[#A1A1AA] mb-2">Compression at k = 20</div>
                <div className="text-2xl text-[#10B981]">
                  {rank20 ? `${rank20['Compression Ratio'].toFixed(2)}×` : '—'}
                </div>
                <div className="text-xs text-[#A1A1AA] mt-1">Decomp ≠ inference time</div>
              </div>
            </div>
          </motion.div>
        </section>

        {/* VII — ENTER THE LABORATORY */}
        <section id="scene-07" className="min-h-screen px-6 sm:px-12 py-20 flex flex-col justify-center">
          <motion.div
            initial={{ opacity: 0, y: 34 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true, amount: 0.25 }}
            transition={{ duration: 0.85, ease: EASE_SMOOTH }}
            className="mx-auto max-w-5xl w-full"
          >
            <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-8">
              <div>
                <div className="text-xs italic text-[#E4E4E7] tracking-[0.08em] mb-3">
                  VII — Enter the Laboratory
                </div>
                <h2 className="text-4xl sm:text-6xl font-normal">
                  Eleven <em className="italic text-[#10B981]">Research</em> Modules
                </h2>
                <p className="mt-2 text-xs sm:text-sm text-[#A1A1AA]">
                  Starts with the CNN &amp; Network (01), followed by the dataset, math, experiments, evaluation &amp; demo (02–11).
                </p>
              </div>
              <Link
                to="/lab"
                className="pointer-events-auto inline-flex items-center gap-2 px-6 py-2.5 bg-[#E4E4E7] hover:bg-[#FAFAFA] text-[#09090B] text-sm transition-colors duration-300 shrink-0"
              >
                Open Lab Hub <ArrowRight className="h-4 w-4" />
              </Link>
            </div>

            <div className="pointer-events-auto divide-y divide-[#FAFAFA]/16 border-y border-[#FAFAFA]/16 bg-[#09090B]/88 backdrop-blur-sm">
              {LAB_MODULES.map((m) => (
                <Link
                  key={m.id}
                  to={m.path}
                  className="flex flex-col sm:flex-row sm:items-center justify-between gap-1.5 py-3 px-3.5 group hover:bg-[#FAFAFA]/[0.05] transition-colors"
                >
                  <div className="flex items-baseline gap-5">
                    <span className="text-sm italic w-6 shrink-0" style={{ color: m.accent }}>
                      {m.num}
                    </span>
                    <span className="text-lg sm:text-xl tracking-[0.01em] group-hover:translate-x-1.5 transition-transform duration-300">
                      {m.title}
                    </span>
                  </div>
                  <div className="flex items-center gap-4 pl-11 sm:pl-0">
                    <span className="text-xs italic text-[#A1A1AA] hidden md:inline">
                      {m.tagline}
                    </span>
                    <ArrowRight className="h-4 w-4 text-[#A1A1AA] group-hover:text-[#E4E4E7] transition-colors shrink-0" />
                  </div>
                </Link>
              ))}
            </div>
          </motion.div>
        </section>
      </div>
    </div>
  );
}
