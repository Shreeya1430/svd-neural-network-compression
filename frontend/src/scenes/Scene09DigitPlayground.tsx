import { useCallback, useEffect, useRef, useState } from 'react';
import { Download, Eraser, Loader2, Undo2, Upload, Zap } from 'lucide-react';
import { api } from '../services/api';
import type { CustomDigitPredictionResponse, ModelPredDTO } from '../types/api';

function PredictionCard({ title, pred, agrees }: { title: string; pred: ModelPredDTO; agrees: boolean }) {
  return (
    <div className={`border p-4 bg-[#18181B] ${agrees ? 'border-[#10B981]/35' : 'border-[#E4E4E7]/50'}`}>
      <div className="flex items-baseline justify-between mb-2">
        <span className="text-xs text-[#10B981]">{title}</span>
        <span className="text-xs text-[#E4E4E7] font-medium">
          {pred.confidence_pct.toFixed(1)}%
        </span>
      </div>
      <div className="text-5xl font-normal text-white leading-none mb-3">
        {pred.predicted_label}
      </div>
      <div className="grid grid-cols-10 gap-1 items-end h-14">
        {pred.probabilities.map((p, d) => (
          <div key={d} className="flex flex-col items-center justify-end h-full">
            <div
              className="w-full transition-all duration-300"
              style={{
                height: `${Math.max(4, p)}%`,
                backgroundColor: d === pred.predicted_label ? '#10B981' : 'rgba(228, 228, 231, 0.25)',
              }}
              title={`${d}: ${p.toFixed(2)}%`}
            />
            <span className="text-[9px] text-[#A1A1AA] mt-0.5">{d}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function Scene09DigitPlayground() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const drawingRef = useRef(false);
  const lastRef = useRef<{ x: number; y: number } | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const undoStackRef = useRef<ImageData[]>([]);

  const [brushSize, setBrushSize] = useState(20);
  const [rank, setRank] = useState(20);
  const [autoPredict, setAutoPredict] = useState(true);
  const [oversampling, setOversampling] = useState(10);
  const [powerIter, setPowerIter] = useState(2);
  const [seed, setSeed] = useState(42);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [result, setResult] = useState<CustomDigitPredictionResponse | null>(null);
  const [hasInk, setHasInk] = useState(false);
  const [canUndo, setCanUndo] = useState(false);

  const resetCanvas = () => {
    const c = canvasRef.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, c.width, c.height);
    undoStackRef.current = [];
    setCanUndo(false);
    setHasInk(false);
    setResult(null);
    setErr(null);
  };

  useEffect(() => {
    resetCanvas();
  }, []);

  const runPredict = useCallback(
    async (dataUrl?: string, overrideRank?: number) => {
      const payloadUrl = dataUrl ?? canvasRef.current?.toDataURL('image/png');
      if (!payloadUrl) return;
      setBusy(true);
      setErr(null);
      try {
        const res = await api.predictCustomDigit({
          image_base64: payloadUrl,
          rank: overrideRank ?? rank,
          oversampling,
          power_iterations: powerIter,
          seed,
        });
        setResult(res);
      } catch (e) {
        setErr(e instanceof Error ? e.message : 'Prediction failed.');
      } finally {
        setBusy(false);
      }
    },
    [rank, oversampling, powerIter, seed]
  );

  // Save snapshot before each stroke for Undo
  const saveSnapshot = () => {
    const c = canvasRef.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    undoStackRef.current = [...undoStackRef.current.slice(-14), ctx.getImageData(0, 0, c.width, c.height)];
    setCanUndo(true);
  };

  const undoStroke = () => {
    const c = canvasRef.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx || undoStackRef.current.length === 0) return;
    const prev = undoStackRef.current.pop()!;
    ctx.putImageData(prev, 0, 0);
    setCanUndo(undoStackRef.current.length > 0);
    if (undoStackRef.current.length === 0) {
      setHasInk(false);
      setResult(null);
    } else if (autoPredict) {
      runPredict();
    }
  };

  const stampDigit = (d: number) => {
    const c = canvasRef.current;
    const ctx = c?.getContext('2d');
    if (!c || !ctx) return;
    saveSnapshot();
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = '#FFFFFF';
    ctx.font = 'bold 215px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(String(d), c.width / 2, c.height / 2 + 10);
    setHasInk(true);
    runPredict();
  };

  const getPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current!;
    const rect = c.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * c.width,
      y: ((e.clientY - rect.top) / rect.height) * c.height,
    };
  };

  const onDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    saveSnapshot();
    e.currentTarget.setPointerCapture(e.pointerId);
    drawingRef.current = true;
    const pos = getPos(e);
    lastRef.current = pos;
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, brushSize / 2, 0, Math.PI * 2);
      ctx.fill();
      setHasInk(true);
    }
  };

  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || !lastRef.current) return;
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    const pos = getPos(e);
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(lastRef.current.x, lastRef.current.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
    lastRef.current = pos;
    setHasInk(true);
  };

  const onUp = () => {
    if (!drawingRef.current) return;
    drawingRef.current = false;
    lastRef.current = null;
    if (autoPredict && hasInk) {
      runPredict();
    }
  };

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      const img = new Image();
      img.onload = () => {
        const c = canvasRef.current;
        const ctx = c?.getContext('2d');
        if (c && ctx) {
          saveSnapshot();
          ctx.fillStyle = '#000000';
          ctx.fillRect(0, 0, c.width, c.height);
          const scale = Math.min(c.width / img.width, c.height / img.height);
          const dw = img.width * scale;
          const dh = img.height * scale;
          ctx.drawImage(img, (c.width - dw) / 2, (c.height - dh) / 2, dw, dh);
          setHasInk(true);
        }
        runPredict(dataUrl);
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  const downloadCanvas = () => {
    const c = canvasRef.current;
    if (!c) return;
    const a = document.createElement('a');
    a.href = c.toDataURL('image/png');
    a.download = 'custom_digit.png';
    a.click();
  };

  const allAgree =
    result != null &&
    result.baseline.predicted_label === result.truncated.predicted_label &&
    result.baseline.predicted_label === result.randomized.predicted_label;

  return (
    <div className="relative w-full h-full bg-[#09090B] bg-mesh-dark text-white overflow-y-auto inner-scroll pt-16 pb-20 px-6 sm:px-10">
      <div className="mx-auto max-w-6xl">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-4 border-b border-[#FAFAFA]/14 mb-6">
          <div>
            <div className="text-[10px] tracking-[0.14em] uppercase text-[#10B981]">
              Module 11 — Interactive User-Input Demo
            </div>
            <h1 className="text-3xl sm:text-5xl font-normal mt-0.5">
              Digit Recognition Playground
            </h1>
            <p className="text-xs text-[#A1A1AA] mt-1 max-w-xl">
              Draw, stamp, or upload digits — auto-centered &amp; normalized to 28×28 MNIST format.
              Strictly separate from official 10,000-image test-set metrics.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="text-[#A1A1AA] mr-1">SVD Rank:</span>
            {[5, 10, 20, 30, 50].map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => {
                  setRank(k);
                  if (hasInk) runPredict(undefined, k);
                }}
                className={`px-2.5 py-1 border cursor-pointer transition-colors ${
                  rank === k
                    ? 'bg-[#10B981] text-[#09090B] border-[#10B981] font-semibold'
                    : 'border-[#FAFAFA]/20 text-[#D4D4D8] hover:border-[#10B981]'
                }`}
              >
                k={k}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* LEFT: Drawing Canvas + Controls */}
          <div className="lg:col-span-5 space-y-3.5">
            <div className="relative aspect-square max-w-[340px] mx-auto border-2 border-[#10B981]/50 bg-black touch-none">
              <canvas
                ref={canvasRef}
                width={280}
                height={280}
                onPointerDown={onDown}
                onPointerMove={onMove}
                onPointerUp={onUp}
                onPointerCancel={onUp}
                className="w-full h-full cursor-crosshair block"
              />
              {!hasInk && (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-sm text-[#A1A1AA]/60">
                  Draw a digit (0–9) here
                </div>
              )}
            </div>

            {/* Quick Stamp Bar */}
            <div className="max-w-[340px] mx-auto space-y-1">
              <div className="text-[10px] uppercase tracking-[0.1em] text-[#A1A1AA]">Quick Test Stamp</div>
              <div className="grid grid-cols-10 gap-1">
                {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => stampDigit(d)}
                    className="py-1 border border-[#FAFAFA]/18 bg-[#18181B] hover:border-[#10B981] hover:text-[#10B981] text-[11px] cursor-pointer"
                  >
                    {d}
                  </button>
                ))}
              </div>
            </div>

            <div className="max-w-[340px] mx-auto space-y-2.5">
              <div className="flex items-center justify-between text-xs text-[#D4D4D8]">
                <span>Brush: {brushSize}px</span>
                <input
                  type="range"
                  min={8}
                  max={34}
                  value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                  className="w-32 accent-[#10B981] cursor-pointer"
                />
                <label className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoPredict}
                    onChange={(e) => setAutoPredict(e.target.checked)}
                    className="accent-[#10B981]"
                  />
                  Auto
                </label>
              </div>

              <div className="grid grid-cols-4 gap-1.5">
                <button
                  type="button"
                  disabled={!canUndo}
                  onClick={undoStroke}
                  className="py-2 border border-[#FAFAFA]/20 hover:border-[#10B981] text-[11px] inline-flex items-center justify-center gap-1 cursor-pointer disabled:opacity-35"
                >
                  <Undo2 className="h-3.5 w-3.5" /> Undo
                </button>
                <button
                  type="button"
                  onClick={resetCanvas}
                  className="py-2 border border-[#FAFAFA]/20 hover:border-white text-[11px] inline-flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Eraser className="h-3.5 w-3.5" /> Clear
                </button>
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="py-2 border border-[#FAFAFA]/20 hover:border-white text-[11px] inline-flex items-center justify-center gap-1 cursor-pointer"
                >
                  <Upload className="h-3.5 w-3.5" /> Up
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runPredict()}
                  className="py-2 bg-[#059669] hover:bg-white hover:text-[#09090B] text-white text-[11px] inline-flex items-center justify-center gap-1 cursor-pointer transition-colors disabled:opacity-45"
                >
                  {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5" />}
                  Run
                </button>
              </div>

              {/* Randomized SVD tuning mini-row */}
              <div className="grid grid-cols-3 gap-2 pt-2 border-t border-[#FAFAFA]/12 text-[10px] text-[#A1A1AA]">
                <label>
                  p={oversampling}
                  <input type="range" min={0} max={25} value={oversampling} onChange={(e) => setOversampling(Number(e.target.value))} className="w-full accent-[#10B981]" />
                </label>
                <label>
                  q={powerIter}
                  <input type="range" min={0} max={5} value={powerIter} onChange={(e) => setPowerIter(Number(e.target.value))} className="w-full accent-[#10B981]" />
                </label>
                <label className="flex items-center gap-1">
                  seed
                  <input type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))} className="w-full bg-[#18181B] border border-[#FAFAFA]/20 px-1 py-0.5 text-white" />
                </label>
              </div>

              <input ref={fileRef} type="file" accept="image/*" onChange={handleUpload} className="hidden" />
              {err && <div className="text-xs text-[#E4E4E7] border border-[#E4E4E7]/40 p-2.5">{err}</div>}
            </div>
          </div>

          {/* RIGHT: Preprocessed 28×28 Input + Agreement Banner + 3-Model Cards */}
          <div className="lg:col-span-7 space-y-4">
            {!result ? (
              <div className="border border-dashed border-[#10B981]/35 bg-[#18181B]/60 p-10 text-center text-sm text-[#A1A1AA]">
                Draw a digit, tap a quick stamp <strong className="text-white">0–9</strong>, or upload an image to compare
                the original CNN, Truncated SVD (k={rank}), and Randomized SVD (k={rank}) live.
              </div>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-4 border border-[#FAFAFA]/14 bg-[#18181B] p-4">
                  <div className="flex items-center gap-4">
                    <img
                      src={result.preprocessed_image_url}
                      alt="Preprocessed 28×28 MNIST input"
                      className="h-20 w-20 border border-[#10B981]/45 bg-black shrink-0"
                      style={{ imageRendering: 'pixelated' }}
                    />
                    <div>
                      <div className="text-[10px] text-[#10B981] uppercase tracking-[0.12em]">
                        Preprocessed Model Input (28 × 28)
                      </div>
                      <div className="text-base text-white mt-0.5">
                        {allAgree
                          ? `All 3 models agree: Digit ${result.baseline.predicted_label}`
                          : 'Models disagree at this rank!'}
                      </div>
                      <p className="text-[11px] text-[#A1A1AA] mt-0.5 leading-relaxed">{result.note}</p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={downloadCanvas}
                    className="px-2.5 py-1.5 border border-[#FAFAFA]/20 text-[10px] inline-flex items-center gap-1 hover:border-[#10B981] cursor-pointer"
                  >
                    <Download className="h-3 w-3" /> Save PNG
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <PredictionCard title="Original CNN" pred={result.baseline} agrees={true} />
                  <PredictionCard
                    title={`Truncated SVD (k=${result.rank})`}
                    pred={result.truncated}
                    agrees={result.truncated.predicted_label === result.baseline.predicted_label}
                  />
                  <PredictionCard
                    title={`Randomized SVD (k=${result.rank})`}
                    pred={result.randomized}
                    agrees={result.randomized.predicted_label === result.baseline.predicted_label}
                  />
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
