import { useEffect, useMemo, useState } from 'react';
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  Loader2,
  Shuffle,
  X,
} from 'lucide-react';
import { api } from '../services/api';
import type { ExplorerItem, ExplorerResponse } from '../types/api';

function ProbBars({ probs, highlight }: { probs: number[]; highlight: number }) {
  return (
    <div className="grid grid-cols-10 gap-1 items-end h-12 mt-2">
      {probs.map((p, d) => (
        <div key={d} className="flex flex-col items-center justify-end h-full">
          <div
            className="w-full transition-all duration-200"
            style={{
              height: `${Math.max(4, p)}%`,
              backgroundColor: d === highlight ? '#10B981' : 'rgba(228, 228, 231, 0.28)',
            }}
            title={`Digit ${d}: ${p.toFixed(1)}%`}
          />
          <span className="text-[8px] text-[#A1A1AA] mt-0.5">{d}</span>
        </div>
      ))}
    </div>
  );
}

export function Scene08DatasetExplorer() {
  const [digit, setDigit] = useState<string>('all');
  const [rank, setRank] = useState<number>(20);
  const [page, setPage] = useState<number>(1);
  const [agreeFilter, setAgreeFilter] = useState<'all' | 'agree' | 'diff'>('all');
  const [loading, setLoading] = useState<boolean>(true);
  const [data, setData] = useState<ExplorerResponse | null>(null);
  const [selected, setSelected] = useState<ExplorerItem | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setErr(null);
    api
      .mnistExplorer({ digit, page, pageSize: 18, rank })
      .then((res) => {
        if (!alive) return;
        setData(res);
        setSelected((prev) =>
          res.items.find((it) => it.index === prev?.index) ?? res.items[0] ?? null
        );
      })
      .catch((e) => {
        if (alive) setErr(e instanceof Error ? e.message : 'Failed to load MNIST Explorer.');
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [digit, page, rank]);

  const visibleItems = useMemo(() => {
    if (!data) return [];
    if (agreeFilter === 'all') return data.items;
    return data.items.filter((it) => {
      const allOk = it.baseline.correct && it.truncated.correct && it.randomized.correct;
      return agreeFilter === 'agree' ? allOk : !allOk;
    });
  }, [data, agreeFilter]);

  const pageStats = useMemo(() => {
    const items = data?.items ?? [];
    if (!items.length) return null;
    const baseOk = items.filter((i) => i.baseline.correct).length;
    const truncOk = items.filter((i) => i.truncated.correct).length;
    const randOk = items.filter((i) => i.randomized.correct).length;
    const disagree = items.filter(
      (i) =>
        i.baseline.predicted_label !== i.truncated.predicted_label ||
        i.baseline.predicted_label !== i.randomized.predicted_label
    ).length;
    return { n: items.length, baseOk, truncOk, randOk, disagree };
  }, [data]);

  const jumpRandom = () => {
    if (!data?.total_pages) return;
    const nextPage = Math.max(1, Math.floor(Math.random() * data.total_pages) + 1);
    setPage(nextPage);
    setAgreeFilter('all');
  };

  const downloadSelected = () => {
    if (!selected) return;
    const a = document.createElement('a');
    a.href = selected.image_data_url;
    a.download = `mnist_test_${selected.index}_label_${selected.true_label}.png`;
    a.click();
  };

  const modelsDisagree =
    selected &&
    (selected.baseline.predicted_label !== selected.truncated.predicted_label ||
      selected.baseline.predicted_label !== selected.randomized.predicted_label);

  return (
    <div className="relative w-full h-full bg-mesh-stone text-[#18181B] overflow-hidden grid grid-cols-1 lg:grid-cols-12 pt-14 pb-16 px-6 sm:px-8 gap-6">
      {/* LEFT 8 COLS: Filter bar + paginated real MNIST image grid */}
      <div className="lg:col-span-8 flex flex-col min-h-0 h-full">
        <div className="flex flex-wrap items-end justify-between gap-3 pb-3 border-b border-[#18181B]/16">
          <div>
            <div className="text-[10px] tracking-[0.14em] uppercase text-[#047857] font-semibold">
              02 — Actual MNIST Test Set
            </div>
            <h1 className="text-3xl sm:text-4xl font-normal text-[#09090B]">
              Dataset Explorer
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="text-[#52525B] mr-1">Rank:</span>
            {[5, 10, 20, 30, 50].map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setRank(k)}
                className={`px-2.5 py-1 border cursor-pointer transition-colors ${
                  rank === k
                    ? 'bg-[#047857] text-[#FAFAFA] border-[#047857]'
                    : 'bg-[#E4E4E7] border-[#18181B]/22 text-[#18181B] hover:border-[#047857]'
                }`}
              >
                k={k}
              </button>
            ))}
            <button
              type="button"
              onClick={jumpRandom}
              className="ml-1 px-2.5 py-1 border border-[#18181B]/25 bg-[#18181B] text-[#FAFAFA] hover:bg-[#047857] hover:border-[#047857] inline-flex items-center gap-1 cursor-pointer transition-colors"
              title="Jump to a random page of MNIST test digits"
            >
              <Shuffle className="h-3 w-3" /> Shuffle
            </button>
          </div>
        </div>

        {/* Digit class filter strip + Agreement filter */}
        <div className="flex flex-wrap items-center justify-between gap-2 py-2.5">
          <div className="flex flex-wrap items-center gap-1">
            {['all', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'].map((d) => (
              <button
                key={d}
                type="button"
                onClick={() => {
                  setDigit(d);
                  setPage(1);
                }}
                className={`px-2.5 py-1 border text-xs cursor-pointer transition-colors ${
                  digit === d
                    ? 'bg-[#18181B] text-[#FAFAFA] border-[#18181B]'
                    : 'bg-[#E4E4E7] border-[#18181B]/20 text-[#18181B] hover:border-[#047857]'
                }`}
              >
                {d === 'all' ? 'All' : d}
                {d !== 'all' && data?.class_counts?.[d] != null && (
                  <span className="ml-1 opacity-60 text-[9px] hidden sm:inline">({data.class_counts[d]})</span>
                )}
              </button>
            ))}
          </div>

          <div className="flex border border-[#18181B]/22 text-[10px]">
            {(
              [
                { id: 'all', label: 'All' },
                { id: 'agree', label: '3/3 Correct' },
                { id: 'diff', label: 'Any Error' },
              ] as const
            ).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => setAgreeFilter(f.id)}
                className={`px-2.5 py-1 cursor-pointer transition-colors ${
                  agreeFilter === f.id
                    ? 'bg-[#047857] text-[#FAFAFA]'
                    : 'bg-[#E4E4E7] text-[#18181B] hover:bg-[#D4D4D8]'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        </div>

        {/* Live current-page agreement summary strip */}
        {pageStats && !loading && (
          <div className="mb-2.5 px-3 py-1.5 bg-[#E4E4E7] border border-[#18181B]/14 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#27272A]">
            <span>
              This page ({pageStats.n} digits):{' '}
              <strong className="text-[#09090B]">Base {pageStats.baseOk}/{pageStats.n}</strong> ·{' '}
              <strong className="text-[#047857]">Trunc {pageStats.truncOk}/{pageStats.n}</strong> ·{' '}
              <strong className="text-[#09090B]">Rand {pageStats.randOk}/{pageStats.n}</strong>
            </span>
            <span className={pageStats.disagree > 0 ? 'text-[#047857] font-semibold' : 'text-[#52525B]'}>
              {pageStats.disagree > 0
                ? `${pageStats.disagree} prediction disagreement(s) on this page`
                : 'All 3 models agree on this page'}
            </span>
          </div>
        )}

        {err && (
          <div className="p-4 border border-[#18181B]/30 bg-[#E4E4E7] text-sm text-[#09090B]">{err}</div>
        )}

        {/* Real MNIST thumbnails */}
        <div className="flex-1 min-h-0 overflow-y-auto inner-scroll pr-1">
          {loading ? (
            <div className="h-full flex items-center justify-center gap-2 text-sm text-[#52525B]">
              <Loader2 className="h-4 w-4 animate-spin text-[#047857]" /> Loading real MNIST images &amp; running 3 models…
            </div>
          ) : visibleItems.length === 0 ? (
            <div className="h-40 flex flex-col items-center justify-center text-xs text-[#52525B] border border-dashed border-[#18181B]/25 bg-[#E4E4E7]/60">
              <span>No digits match “{agreeFilter === 'diff' ? 'Any Error' : '3/3 Correct'}” on this page.</span>
              <button
                type="button"
                onClick={jumpRandom}
                className="mt-2 underline text-[#047857] cursor-pointer"
              >
                Shuffle to another page
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-3 sm:grid-cols-6 gap-2.5">
              {visibleItems.map((item) => {
                const isSel = selected?.index === item.index;
                const allOk =
                  item.baseline.correct && item.truncated.correct && item.randomized.correct;
                const differs =
                  item.baseline.predicted_label !== item.truncated.predicted_label ||
                  item.baseline.predicted_label !== item.randomized.predicted_label;
                return (
                  <button
                    key={item.index}
                    type="button"
                    onClick={() => setSelected(item)}
                    className={`bg-[#E4E4E7] border p-2 text-left cursor-pointer transition-all ${
                      isSel
                        ? 'border-[#047857] ring-2 ring-[#047857]'
                        : 'border-[#18181B]/16 hover:border-[#047857]'
                    }`}
                  >
                    <img
                      src={item.image_data_url}
                      alt={`MNIST digit ${item.true_label}`}
                      className="w-full aspect-square bg-[#09090B]"
                      style={{ imageRendering: 'pixelated' }}
                    />
                    <div className="mt-1.5 flex items-center justify-between text-[11px]">
                      <span className="font-semibold text-[#09090B]">Label {item.true_label}</span>
                      <span
                        className={`text-[9px] px-1.5 py-0.5 ${
                          differs
                            ? 'bg-[#18181B] text-[#FAFAFA]'
                            : allOk
                            ? 'bg-[#047857]/15 text-[#047857]'
                            : 'bg-[#18181B]/14 text-[#18181B]'
                        }`}
                      >
                        {differs ? 'Split' : allOk ? '3/3' : 'Miss'}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {/* Pagination */}
        {data && (
          <div className="pt-3 mt-2 border-t border-[#18181B]/16 flex flex-wrap items-center justify-between gap-2 text-xs text-[#3F3F46]">
            <span>
              Page <strong>{data.page}</strong> of <strong>{data.total_pages}</strong> ({data.total_items.toLocaleString()} real test images)
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="px-2.5 py-1 border border-[#18181B]/25 bg-[#E4E4E7] text-[#09090B] disabled:opacity-35 cursor-pointer flex items-center gap-1"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= data.total_pages}
                onClick={() => setPage((p) => Math.min(data.total_pages, p + 1))}
                className="px-2.5 py-1 border border-[#18181B]/25 bg-[#E4E4E7] text-[#09090B] disabled:opacity-35 cursor-pointer flex items-center gap-1"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* RIGHT 4 COLS: Sleek dark inspector framing the black MNIST digits */}
      <div className="lg:col-span-4 bg-[#18181B] border border-[#18181B]/20 text-[#FAFAFA] p-5 sm:p-6 flex flex-col justify-between overflow-y-auto inner-scroll">
        {selected ? (
          <div className="space-y-4">
            <div className="flex items-center gap-4 pb-4 border-b border-[#FAFAFA]/14">
              <img
                src={selected.image_data_url}
                alt={`Selected MNIST digit ${selected.true_label}`}
                className="h-24 w-24 border border-[#10B981]/35 bg-black shrink-0"
                style={{ imageRendering: 'pixelated' }}
              />
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] uppercase tracking-[0.14em] text-[#A1A1AA]">
                    Test Image #{selected.index}
                  </span>
                  <button
                    type="button"
                    onClick={downloadSelected}
                    className="text-[10px] text-[#A1A1AA] hover:text-[#10B981] inline-flex items-center gap-1 cursor-pointer"
                    title="Download PNG"
                  >
                    <Download className="h-3 w-3" /> PNG
                  </button>
                </div>
                <h2 className="text-3xl font-normal mt-0.5 text-white">
                  True Label: {selected.true_label}
                </h2>
                <div className="text-xs text-[#10B981] mt-1">
                  Rank k = {rank} · {modelsDisagree ? 'Models disagree!' : 'Models agree'}
                </div>
              </div>
            </div>

            {(
              [
                { label: 'Original Baseline CNN', pred: selected.baseline },
                { label: `Truncated SVD (k = ${rank})`, pred: selected.truncated },
                { label: `Randomized SVD (k = ${rank})`, pred: selected.randomized },
              ] as const
            ).map((m) => (
              <div key={m.label} className="border border-[#FAFAFA]/12 bg-[#09090B] p-3.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[#D4D4D8]">{m.label}</span>
                  <span
                    className={`inline-flex items-center gap-1 font-medium ${
                      m.pred.correct ? 'text-[#10B981]' : 'text-[#E4E4E7]'
                    }`}
                  >
                    {m.pred.correct ? <Check className="h-3.5 w-3.5" /> : <X className="h-3.5 w-3.5" />}
                    Pred: {m.pred.predicted_label} ({m.pred.confidence_pct.toFixed(1)}%)
                  </span>
                </div>
                <ProbBars probs={m.pred.probabilities} highlight={m.pred.predicted_label} />
              </div>
            ))}

            <div className="text-[10px] text-[#A1A1AA] pt-1 border-t border-[#FAFAFA]/10 leading-relaxed">
              Tip: Try lowering rank to <button type="button" onClick={() => setRank(5)} className="text-[#10B981] underline cursor-pointer">k = 5</button> and shuffling pages to watch confidence bars shift on ambiguous handwriting.
            </div>
          </div>
        ) : (
          <div className="h-full flex items-center justify-center text-sm text-[#A1A1AA]">
            Click any MNIST digit to inspect predictions from all three models.
          </div>
        )}
      </div>
    </div>
  );
}
