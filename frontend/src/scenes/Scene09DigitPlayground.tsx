import { useEffect, useRef, useState } from 'react';
import { Eraser, Loader2, Upload, Zap } from 'lucide-react';
import { api } from '../services/api';
import type { CustomDigitPredictionResponse, ModelPredDTO } from '../types/api';

function PredictionCard({ title, pred }: { title: string; pred: ModelPredDTO }) {
  return (
    <div className="border border-[#10B981]/25 bg-[#059669]/22 p-4">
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
                backgroundColor: d === pred.predicted_label ? '#E4E4E7' : 'rgba(16, 185, 129, 0.3)',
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

  const [brushSize, setBrushSize] = useState(20);
  const [rank, setRank] = useState(20);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [result, setResult] = useState<CustomDigitPredictionResponse | null>(null);
  const [hasInk, setHasInk] = useState(false);

  const resetCanvas = () => {
    const c = canvasRef.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, c.width, c.height);
    setHasInk(false);
    setResult(null);
    setErr(null);
  };

  useEffect(() => {
    resetCanvas();
  }, []);

  const getPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = canvasRef.current!;
    const rect = c.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * c.width,
      y: ((e.clientY - rect.top) / rect.height) * c.height,
    };
  };

  const onDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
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
    drawingRef.current = false;
    lastRef.current = null;
  };

  const runPredict = async (dataUrl?: string) => {
    const payloadUrl = dataUrl ?? canvasRef.current?.toDataURL('image/png');
    if (!payloadUrl) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await api.predictCustomDigit({ image_base64: payloadUrl, rank });
      setResult(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Prediction failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result);
      // Draw preview onto canvas so user sees uploaded image too
      const img = new Image();
      img.onload = () => {
        const c = canvasRef.current;
        const ctx = c?.getContext('2d');
        if (c && ctx) {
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

  return (
    <div className="relative w-full h-full bg-[#09090B] text-white overflow-y-auto inner-scroll pt-16 pb-20 px-6 sm:px-10">
      <div className="mx-auto max-w-6xl">
        <div className="flex flex-wrap items-end justify-between gap-4 pb-5 border-b border-[#10B981]/20 mb-7">
          <div>
            <div className="text-[10px] tracking-[0.14em] uppercase text-[#E4E4E7]">
              Module 11 — Interactive User-Input Demo
            </div>
            <h1 className="text-3xl sm:text-5xl font-normal mt-0.5">
              Digit Recognition Playground
            </h1>
            <p className="text-xs text-[#A1A1AA] mt-1.5 max-w-xl">
              User-provided drawings and uploads are centered &amp; normalized to 28×28 MNIST format.
              Kept strictly separate from official 10,000-image test-set metrics.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span className="text-[#A1A1AA]">SVD Rank:</span>
            {[5, 10, 20, 30, 50].map((k) => (
              <button
                key={k}
                type="button"
                onClick={() => setRank(k)}
                className={`px-2.5 py-1 border cursor-pointer ${
                  rank === k
                    ? 'bg-[#E4E4E7] text-[#09090B] border-[#E4E4E7] font-medium'
                    : 'border-[#10B981]/30 text-[#10B981]'
                }`}
              >
                k={k}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* LEFT: Drawing Canvas + Controls */}
          <div className="lg:col-span-5 space-y-4">
            <div className="relative aspect-square max-w-[360px] mx-auto border-2 border-[#10B981]/45 bg-black touch-none">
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

            <div className="max-w-[360px] mx-auto space-y-3">
              <div className="flex items-center justify-between text-xs text-[#10B981]">
                <span>Brush width: {brushSize}px</span>
                <input
                  type="range"
                  min={8}
                  max={34}
                  value={brushSize}
                  onChange={(e) => setBrushSize(Number(e.target.value))}
                  className="w-40 inst-slider"
                />
              </div>

              <div className="grid grid-cols-3 gap-2">
                <button
                  type="button"
                  onClick={resetCanvas}
                  className="py-2.5 border border-[#10B981]/35 hover:border-white text-xs inline-flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Eraser className="h-3.5 w-3.5" /> Clear
                </button>
                <button
                  type="button"
                  onClick={() => fileRef.current?.click()}
                  className="py-2.5 border border-[#10B981]/35 hover:border-white text-xs inline-flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Upload className="h-3.5 w-3.5" /> Upload
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runPredict()}
                  className="py-2.5 bg-[#059669] hover:bg-[#E4E4E7] hover:text-[#09090B] text-white text-xs inline-flex items-center justify-center gap-1.5 cursor-pointer transition-colors disabled:opacity-45"
                >
                  {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5" />}
                  Predict
                </button>
              </div>
              <input
                ref={fileRef}
                type="file"
                accept="image/*"
                onChange={handleUpload}
                className="hidden"
              />
              {err && <div className="text-xs text-[#E4E4E7] border border-[#E4E4E7]/40 p-2.5">{err}</div>}
            </div>
          </div>

          {/* RIGHT: Preprocessed 28×28 Input + Side-by-Side 3-Model Results */}
          <div className="lg:col-span-7 space-y-5">
            {!result ? (
              <div className="border border-dashed border-[#10B981]/30 p-10 text-center text-sm text-[#A1A1AA]">
                Draw a digit or upload an image and click <strong className="text-white">Predict</strong> to
                compare the original CNN, Truncated SVD (k={rank}), and Randomized SVD (k={rank}) live.
              </div>
            ) : (
              <>
                <div className="flex items-center gap-4 border border-[#10B981]/25 bg-[#18181B] p-4">
                  <img
                    src={result.preprocessed_image_url}
                    alt="Preprocessed 28×28 MNIST input"
                    className="h-20 w-20 border border-[#E4E4E7]/45 bg-black shrink-0"
                    style={{ imageRendering: 'pixelated' }}
                  />
                  <div>
                    <div className="text-xs text-[#E4E4E7] uppercase tracking-[0.1em]">
                      Preprocessed Model Input (28 × 28)
                    </div>
                    <p className="text-xs text-[#A1A1AA] mt-1 leading-relaxed">{result.note}</p>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                  <PredictionCard title="Original CNN" pred={result.baseline} />
                  <PredictionCard title={`Truncated SVD (k=${result.rank})`} pred={result.truncated} />
                  <PredictionCard title={`Randomized SVD (k=${result.rank})`} pred={result.randomized} />
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
