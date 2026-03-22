import React, { useState, useRef, useCallback } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import {
  Upload,
  Image as ImageIcon,
  Video,
  X,
  Check,
  Copy,
  Download,
  Trash2,
  Layers,
  MousePointer2,
  Loader2,
  Sparkles,
  RefreshCw,
  AlertCircle,
  Film,
} from 'lucide-react';
import { useDropzone } from 'react-dropzone';
import { removeWatermarkFromImage } from './services/gemini';
import confetti from 'canvas-confetti';
import { FFmpeg } from '@ffmpeg/ffmpeg';

// ─── FFmpeg singleton (local /ffmpeg/ files, single-thread, no COEP needed) ───────────
let _ffmpeg: FFmpeg | null = null;
let _ffmpegLoaded = false;

async function getFFmpeg(): Promise<FFmpeg> {
  if (_ffmpeg && _ffmpegLoaded) return _ffmpeg;
  const ff = new FFmpeg();
  
  // Log message detail for easy debugging in browser console
  ff.on('log', ({ message }) => console.log('[FFmpeg]', message));
  
  const base = window.location.origin + '/ffmpeg';
  await ff.load({
    coreURL: `${base}/ffmpeg-core.js`,
    wasmURL: `${base}/ffmpeg-core.wasm`,
    classWorkerURL: `${base}/814.ffmpeg.js`,  // prevent unpkg block!
  });
  _ffmpeg = ff;
  _ffmpegLoaded = true;
  return ff;
}

async function convertToMP4(
  webmBlob: Blob,
  onProgress: (pct: number) => void,
): Promise<Blob> {
  const ff = await getFFmpeg();
  ff.on('progress', ({ progress }) => onProgress(Math.min(99, Math.round(progress * 100))));

  const input = new Uint8Array(await webmBlob.arrayBuffer());
  await ff.writeFile('in.webm', input);
  await ff.exec([
    '-i', 'in.webm',
    '-map', '0:v',
    '-map', '0:a?',     // Lấy audio nếu có, không có thì bỏ qua (tránh crash)
    '-c:v', 'libx264',
    '-c:a', 'aac',
    '-crf', '23',
    '-preset', 'fast',
    '-movflags', '+faststart',
    'out.mp4',
  ]);
  const data = await ff.readFile('out.mp4');
  await ff.deleteFile('in.webm');
  await ff.deleteFile('out.mp4');
  return new Blob([new Uint8Array(data as Uint8Array)], { type: 'video/mp4' });
}

interface Selection {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface ScaledSelection {
  x: number;
  y: number;
  w: number;
  h: number;
}

// ─── Canvas blur helper ────────────────────────────────────────────────────────
function applyBlurToRegions(
  ctx: CanvasRenderingContext2D,
  source: HTMLVideoElement | HTMLImageElement,
  regions: ScaledSelection[],
  blurPx: number,
  blurCanvases: HTMLCanvasElement[],
) {
  regions.forEach((s, i) => {
    const tc = blurCanvases[i].getContext('2d')!;
    tc.clearRect(0, 0, s.w, s.h);
    tc.filter = `blur(${blurPx}px)`;
    tc.drawImage(source, s.x, s.y, s.w, s.h, 0, 0, s.w, s.h);
    ctx.drawImage(blurCanvases[i], s.x, s.y);
  });
}

// ─── Content Fill: border-sampling inpaint (no AI needed) ─────────────────────
// For each pixel inside the region, weights samples from the 4 border edges
// using inverse-distance weighting → smooth blend that hides watermarks
function contentFillRegion(
  ctx: CanvasRenderingContext2D,
  cW: number,
  cH: number,
  sel: ScaledSelection,
) {
  const { x, y, w, h } = sel;
  if (w <= 0 || h <= 0) return;

  const imgData = ctx.getImageData(0, 0, cW, cH);
  const d = imgData.data;

  const getPixel = (px: number, py: number): [number, number, number] => {
    const cx = Math.max(0, Math.min(cW - 1, Math.round(px)));
    const cy = Math.max(0, Math.min(cH - 1, Math.round(py)));
    const i = (cy * cW + cx) * 4;
    return [d[i], d[i + 1], d[i + 2]];
  };

  for (let py = y; py < y + h; py++) {
    for (let px = x; px < x + w; px++) {
      const dL = px - x;           // distance from left edge
      const dR = x + w - 1 - px;  // distance from right edge
      const dT = py - y;           // distance from top edge
      const dB = y + h - 1 - py;  // distance from bottom edge

      // Sample nearest border pixel on each side
      const [lR, lG, lB] = getPixel(x - 1, py);
      const [rR, rG, rB] = getPixel(x + w, py);
      const [tR, tG, tB] = getPixel(px, y - 1);
      const [bR, bG, bB] = getPixel(px, y + h);

      // Inverse-distance weights — edges contribute more to nearby pixels
      const eps = 0.5;
      const wL = 1 / (dL + eps);
      const wR = 1 / (dR + eps);
      const wT = 1 / (dT + eps);
      const wB = 1 / (dB + eps);
      const wS = wL + wR + wT + wB;

      const r = (wL * lR + wR * rR + wT * tR + wB * bR) / wS;
      const g = (wL * lG + wR * rG + wT * tG + wB * bG) / wS;
      const b = (wL * lB + wR * rB + wT * tB + wB * bB) / wS;

      const i = (Math.round(py) * cW + Math.round(px)) * 4;
      d[i] = Math.round(r);
      d[i + 1] = Math.round(g);
      d[i + 2] = Math.round(b);
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // Smoothing pass over filled region to soften edge transitions
  const tmp = document.createElement('canvas');
  tmp.width = w; tmp.height = h;
  const tCtx = tmp.getContext('2d')!;
  tCtx.filter = 'blur(2px)';
  tCtx.drawImage(ctx.canvas, x, y, w, h, 0, 0, w, h);
  ctx.drawImage(tmp, x, y);
}

// ─── Video processing with Canvas + MediaRecorder (no FFmpeg needed) ──────────
function processVideoWithCanvas(
  file: File,
  scaledSels: ScaledSelection[],
  vW: number,
  vH: number,
  mode: 'blur' | 'ai' | 'fill',
  blurStrength: number,
  patchCanvas: HTMLCanvasElement | null,
  onProgress: (pct: number, msg: string) => void,
): Promise<{ url: string; mime: string }> {
  return new Promise((resolve, reject) => {
    const workVid = document.createElement('video');
    workVid.src = URL.createObjectURL(file);
    // Do NOT mute — need audio tracks for output
    workVid.playsInline = true;

    workVid.onloadedmetadata = () => {
      const canvas = document.createElement('canvas');
      canvas.width = vW;
      canvas.height = vH;
      const ctx = canvas.getContext('2d')!;

      // Pre-allocate blur canvases (reused each frame)
      const blurCanvases = scaledSels.map(s => {
        const c = document.createElement('canvas');
        c.width = Math.max(1, s.w);
        c.height = Math.max(1, s.h);
        return c;
      });

      // Choose best supported MIME type (prefer opus for audio)
      const mime =
        MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus') ? 'video/webm;codecs=vp9,opus' :
        MediaRecorder.isTypeSupported('video/webm;codecs=vp8,opus') ? 'video/webm;codecs=vp8,opus' :
        MediaRecorder.isTypeSupported('video/webm;codecs=vp9')      ? 'video/webm;codecs=vp9' :
        'video/webm';

      // Canvas stream = processed video frames
      const canvasStream = canvas.captureStream(30);

      // Combine canvas video track + original audio tracks
      let outputStream: MediaStream;
      try {
        // captureStream() on a <video> element exposes its audio tracks
        const vidStream: MediaStream | undefined =
          (workVid as any).captureStream?.() ??
          (workVid as any).mozCaptureStream?.();
        const audioTracks = vidStream?.getAudioTracks() ?? [];
        outputStream = new MediaStream([
          ...canvasStream.getVideoTracks(),
          ...audioTracks,   // original audio preserved
        ]);
      } catch {
        outputStream = canvasStream; // fallback: video only
      }

      const recorder = new MediaRecorder(outputStream, {
        mimeType: mime,
        videoBitsPerSecond: 8_000_000,
      });

      const chunks: Blob[] = [];
      recorder.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
      recorder.onstop = () => {
        const outMime = mime.split(';')[0];
        const blob = new Blob(chunks, { type: outMime });
        resolve({ url: URL.createObjectURL(blob), mime: outMime });
      };

      const duration = workVid.duration;

      function renderFrame() {
        if (workVid.ended) {
          recorder.stop();
          return;
        }

        // Draw base video frame
        ctx.drawImage(workVid, 0, 0, vW, vH);

        if (mode === 'blur') {
          applyBlurToRegions(ctx, workVid, scaledSels, blurStrength, blurCanvases);
        } else if (mode === 'fill') {
          scaledSels.forEach(s => contentFillRegion(ctx, vW, vH, s));
        } else if (patchCanvas) {
          // Overlay AI-patched regions
          scaledSels.forEach(s => {
            ctx.drawImage(patchCanvas, s.x, s.y, s.w, s.h, s.x, s.y, s.w, s.h);
          });
        }

        const pct = duration > 0 ? Math.min(99, Math.round((workVid.currentTime / duration) * 100)) : 0;
        onProgress(pct, `Đang xuất video... ${pct}%`);
        requestAnimationFrame(renderFrame);
      }

      recorder.start(500);
      workVid.play()
        .then(() => requestAnimationFrame(renderFrame))
        .catch(reject);
    };

    workVid.onerror = () => reject(new Error('Không thể đọc file video.'));
    workVid.load();
  });
}

// ─── Component ─────────────────────────────────────────────────────────────────
export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [processedUrl, setProcessedUrl] = useState<string | null>(null);
  const [outMime, setOutMime] = useState('video/webm');
  const [selections, setSelections] = useState<Selection[]>([]);
  const [isDrawing, setIsDrawing] = useState(false);
  const [startPos, setStartPos] = useState({ x: 0, y: 0 });
  const [currentRect, setCurrentRect] = useState<Selection | null>(null);
  const [processingMode, setProcessingMode] = useState<'ai' | 'blur' | 'fill'>('blur');
  const [blurStrength, setBlurStrength] = useState(20);
  const [progressMsg, setProgressMsg] = useState('');
  const [videoProgress, setVideoProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [isCopied, setIsCopied] = useState(false);

  const containerRef = useRef<HTMLDivElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  // ─── Drop ───────────────────────────────────────────────────────────────────
  const onDrop = useCallback((acceptedFiles: File[]) => {
    const f = acceptedFiles[0];
    if (!f) return;
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setProcessedUrl(null);
    setSelections([]);
    setError(null);
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/png': ['.png'],
      'image/jpeg': ['.jpg', '.jpeg'],
      'image/webp': ['.webp'],
      'video/mp4': ['.mp4'],
      'video/quicktime': ['.mov'],
      'video/webm': ['.webm'],
    },
    multiple: false,
  } as any);

  // ─── Drawing ────────────────────────────────────────────────────────────────
  const handleMouseDown = (e: React.MouseEvent) => {
    if (!containerRef.current || processedUrl) return;
    const rect = containerRef.current.getBoundingClientRect();
    setStartPos({ x: e.clientX - rect.left, y: e.clientY - rect.top });
    setIsDrawing(true);
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!isDrawing || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    setCurrentRect({
      x: Math.min(x, startPos.x),
      y: Math.min(y, startPos.y),
      width: Math.abs(x - startPos.x),
      height: Math.abs(y - startPos.y),
    });
  };

  const handleMouseUp = () => {
    if (isDrawing && currentRect && currentRect.width > 5 && currentRect.height > 5) {
      setSelections(prev => [...prev, currentRect]);
    }
    setIsDrawing(false);
    setCurrentRect(null);
  };

  const removeSelection = (i: number) =>
    setSelections(prev => prev.filter((_, idx) => idx !== i));

  // ─── Process Image ───────────────────────────────────────────────────────────
  const processImage = async () => {
    if (!file || !imageRef.current) return;
    const img = imageRef.current;
    const iW = img.naturalWidth, iH = img.naturalHeight;
    const dW = img.clientWidth, dH = img.clientHeight;

    const scaled = selections.map(s => ({
      x: (s.x / dW) * iW, y: (s.y / dH) * iH,
      width: (s.width / dW) * iW, height: (s.height / dH) * iH,
      imgWidth: iW, imgHeight: iH,
    }));

    const canvas = document.createElement('canvas');
    canvas.width = iW; canvas.height = iH;
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(img, 0, 0);

    if (processingMode === 'ai') {
      setProgressMsg('Đang gửi ảnh đến Gemini AI...');
      const base64 = await new Promise<string>((res, rej) => {
        const reader = new FileReader();
        reader.onload = () => res(reader.result as string);
        reader.onerror = rej;
        reader.readAsDataURL(file);
      });
      const result = await removeWatermarkFromImage(base64, file.type, scaled);
      setProcessedUrl(result);
      return;
    }

    if (processingMode === 'fill') {
      setProgressMsg('Đang xóa watermark (Content Fill)...');
      scaled.forEach(s =>
        contentFillRegion(ctx, iW, iH, { x: s.x, y: s.y, w: s.width, h: s.height })
      );
    } else {
      setProgressMsg('Đang xử lý blur...');
      scaled.forEach(s => {
        const tmp = document.createElement('canvas');
        tmp.width = s.width; tmp.height = s.height;
        const tc = tmp.getContext('2d')!;
        tc.filter = `blur(${blurStrength}px)`;
        tc.drawImage(img, s.x, s.y, s.width, s.height, 0, 0, s.width, s.height);
        ctx.drawImage(tmp, s.x, s.y);
      });
    }
    setProcessedUrl(canvas.toDataURL(file.type));
  };

  // ─── Process Video (Canvas + MediaRecorder, no FFmpeg needed) ───────────────
  const processVideo = async () => {
    if (!file || !videoRef.current) return;
    const video = videoRef.current;

    if (!video.videoWidth || !video.videoHeight) {
      throw new Error('Video chưa tải xong metadata. Vui lòng đợi video load rồi thử lại.');
    }

    const vW = video.videoWidth, vH = video.videoHeight;
    const dW = video.clientWidth, dH = video.clientHeight;

    const scaledSels: ScaledSelection[] = selections.map(s => ({
      x: Math.round((s.x / dW) * vW),
      y: Math.round((s.y / dH) * vH),
      w: Math.max(2, Math.round((s.width / dW) * vW)),
      h: Math.max(2, Math.round((s.height / dH) * vH)),
    }));

    // AI mode: capture frame and send to Gemini first
    let patchCanvas: HTMLCanvasElement | null = null;
    if (processingMode === 'ai') {
      if (!process.env.GEMINI_API_KEY) {
        throw new Error('Chưa cấu hình GEMINI_API_KEY. Hãy dùng Smart Blur hoặc thêm API key vào file .env');
      }
      setProgressMsg('Đang chụp frame từ video...');

      // Seek to time=0
      await new Promise<void>(res => {
        video.currentTime = 0;
        const onSeeked = () => { video.removeEventListener('seeked', onSeeked); res(); };
        video.addEventListener('seeked', onSeeked);
        setTimeout(res, 1000);
      });

      const fc = document.createElement('canvas');
      fc.width = vW; fc.height = vH;
      fc.getContext('2d')!.drawImage(video, 0, 0);
      const frameB64 = fc.toDataURL('image/jpeg', 0.92);

      setProgressMsg('Đang gửi frame đến Gemini AI...');
      const aiSels = scaledSels.map(s => ({ x: s.x, y: s.y, width: s.w, height: s.h, imgWidth: vW, imgHeight: vH }));
      const patchedB64 = await removeWatermarkFromImage(frameB64, 'image/jpeg', aiSels);

      setProgressMsg('Đang chuẩn bị patch...');
      patchCanvas = document.createElement('canvas');
      patchCanvas.width = vW; patchCanvas.height = vH;
      const pc = patchCanvas;
      await new Promise<void>((res, rej) => {
        const img = new Image();
        img.onload = () => { pc.getContext('2d')!.drawImage(img, 0, 0); res(); };
        img.onerror = rej;
        img.src = patchedB64;
      });
    }

    setProgressMsg('Đang xử lý video frame by frame...');
    setVideoProgress(0);

    const { url: rawUrl, mime: rawMime } = await processVideoWithCanvas(
      file, scaledSels, vW, vH,
      processingMode as 'blur' | 'ai' | 'fill',
      blurStrength, patchCanvas,
      (pct, msg) => {
        setVideoProgress(pct);
        setProgressMsg(msg);
      }
    );

    // Convert WebM → MP4 using local FFmpeg.wasm
    if (rawMime === 'video/webm') {
      setProgressMsg('Đang tải FFmpeg và chuyển đổi sang MP4...');
      setVideoProgress(0);
      try {
        const mp4Blob = await convertToMP4(
          await (await fetch(rawUrl)).blob(),
          p => { setVideoProgress(p); setProgressMsg(`Đang mã hóa MP4... ${p}%`); }
        );
        setProcessedUrl(URL.createObjectURL(mp4Blob));
        setOutMime('video/mp4');
      } catch (convErr) {
        console.warn('MP4 conversion failed, keeping WebM:', convErr);
        setProcessedUrl(rawUrl);
        setOutMime('video/webm');
      }
    } else {
      // Browser already produced MP4 natively
      setProcessedUrl(rawUrl);
      setOutMime(rawMime);
    }
  };

  // ─── Main ────────────────────────────────────────────────────────────────────
  const processFile = async () => {
    if (!file || selections.length === 0) return;
    setIsProcessing(true);
    setError(null);
    setVideoProgress(0);
    setProgressMsg('Đang khởi động...');

    try {
      if (file.type.startsWith('image/')) {
        await processImage();
      } else {
        await processVideo();
      }
      confetti({ particleCount: 100, spread: 70, origin: { y: 0.6 } });
    } catch (err: any) {
      console.error('Error:', err);
      setError(err?.message || String(err) || 'Đã xảy ra lỗi không xác định.');
    } finally {
      setIsProcessing(false);
      setProgressMsg('');
      setVideoProgress(0);
    }
  };

  const downloadResult = () => {
    if (!processedUrl || !file) return;
    const isVid = file.type.startsWith('video/');
    const ext = isVid
      ? (outMime === 'video/mp4' ? 'mp4' : 'webm')
      : (file.name.split('.').pop() || 'png');
    const link = document.createElement('a');
    link.href = processedUrl;
    link.download = `watermark-removed.${ext}`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const copyImageToClipboard = async () => {
    if (!processedUrl || !file || file.type.startsWith('video/')) return;
    try {
      const res = await fetch(processedUrl);
      const blob = await res.blob();
      // Clipboard API requires image/png
      let pngBlob = blob;
      if (blob.type !== 'image/png') {
        const img = new Image();
        await new Promise<void>((ok, err) => { img.onload = () => ok(); img.onerror = err; img.src = processedUrl; });
        const cvs = document.createElement('canvas');
        cvs.width = img.naturalWidth; cvs.height = img.naturalHeight;
        cvs.getContext('2d')!.drawImage(img, 0, 0);
        pngBlob = await new Promise<Blob>(ok => cvs.toBlob(b => ok(b!), 'image/png'));
      }
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': pngBlob })]);
      setIsCopied(true);
      setTimeout(() => setIsCopied(false), 2000);
    } catch (err) {
      console.error('Copy failed:', err);
      alert('Trình duyệt không hỗ trợ copy ảnh. Hãy nhấn chuột phải → Sao chép ảnh.');
    }
  };

  const reset = () => {
    setFile(null);
    setPreviewUrl(null);
    setProcessedUrl(null);
    setSelections([]);
    setError(null);
  };

  const isVideo = file?.type.startsWith('video/');

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="h-16 border-b bg-white flex items-center justify-between px-6 sticky top-0 z-50 shadow-sm">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 bg-brand-500 rounded-lg flex items-center justify-center">
            <Sparkles className="text-white w-5 h-5" />
          </div>
          <h1 className="font-bold text-xl tracking-tight">AI Watermark Remover</h1>
        </div>
        <span className="text-xs font-mono bg-slate-100 px-2 py-1 rounded text-slate-600">v3.0.0</span>
      </header>

      <main className="flex-1 flex flex-col md:flex-row overflow-hidden">
        {/* ── Sidebar ── */}
        <aside className="w-full md:w-80 border-r bg-white p-6 flex flex-col gap-6 overflow-y-auto">

          {/* Status */}
          <section>
            <h2 className="text-xs font-bold uppercase tracking-widest text-slate-400 mb-4">Trạng thái</h2>
            {!file ? (
              <div className="p-4 rounded-xl bg-slate-50 border border-dashed border-slate-200 text-center">
                <p className="text-sm text-slate-500">Chưa có tệp nào được tải lên</p>
              </div>
            ) : (
              <div className="flex items-center gap-3 p-3 rounded-xl bg-brand-50 border border-brand-100">
                <div className="w-10 h-10 rounded-lg bg-white flex items-center justify-center shadow-sm">
                  {isVideo
                    ? <Video className="text-brand-500 w-5 h-5" />
                    : <ImageIcon className="text-brand-500 w-5 h-5" />}
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium truncate">{file.name}</p>
                  <p className="text-xs text-slate-500">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
                </div>
                <button onClick={reset} className="p-1 hover:bg-white rounded-md text-slate-400 hover:text-red-500 transition-all">
                  <Trash2 size={16} />
                </button>
              </div>
            )}
          </section>

          {/* Mode */}
          <section>
            <h2 className="text-xs font-bold uppercase tracking-widest text-slate-400 mb-4">Chế độ xử lý</h2>
            <div className="flex flex-col gap-3">
              {/* 3-way toggle */}
              <div className="flex bg-slate-100 p-1 rounded-xl gap-0.5">
                <button
                  onClick={() => setProcessingMode('fill')}
                  title="Xóa watermark bằng nội suy màu biên — miễn phí, không cần API"
                  className={`flex-1 py-2 text-[10px] font-bold rounded-lg transition-all leading-tight ${
                    processingMode === 'fill' ? 'bg-white shadow-sm text-brand-600' : 'text-slate-500 hover:text-slate-700'
                  }`}
                >🖌 Fill</button>
                <button
                  onClick={() => setProcessingMode('blur')}
                  title="Làm mờ vùng watermark — miễn phí, không cần API"
                  className={`flex-1 py-2 text-[10px] font-bold rounded-lg transition-all leading-tight ${
                    processingMode === 'blur' ? 'bg-white shadow-sm text-brand-600' : 'text-slate-500 hover:text-slate-700'
                  }`}
                >🌫 Blur</button>
                <button
                  onClick={() => setProcessingMode('ai')}
                  title="AI xóa watermark — cần Gemini API key có quota"
                  className={`flex-1 py-2 text-[10px] font-bold rounded-lg transition-all leading-tight ${
                    processingMode === 'ai' ? 'bg-white shadow-sm text-brand-600' : 'text-slate-500 hover:text-slate-700'
                  }`}
                >✨ AI</button>
              </div>

              {/* Mode description */}
              {processingMode === 'fill' && (
                <div className="p-3 rounded-lg bg-violet-50 border border-violet-100 text-xs text-violet-700">
                  <p className="font-bold mb-0.5">🖌 Content Fill</p>
                  <p>Xóa watermark bằng cách nội suy màu từ vùng xung quanh. Hiệu quả nhất với nền đơn giản. <strong>Miễn phí, không cần API.</strong></p>
                </div>
              )}

              {processingMode === 'blur' && (
                <>
                  <div className="p-3 rounded-lg bg-slate-50 border border-slate-100 text-xs text-slate-600">
                    <p className="font-bold mb-0.5">🌫 Smart Blur</p>
                    <p>Làm mờ vùng chứa watermark. <strong>Miễn phí, không cần API.</strong></p>
                  </div>
                  <div className="px-1">
                    <div className="flex justify-between mb-1">
                      <span className="text-[10px] font-bold text-slate-400 uppercase">Độ mờ</span>
                      <span className="text-[10px] font-mono text-brand-600">{blurStrength}px</span>
                    </div>
                    <input
                      type="range" min="5" max="50" value={blurStrength}
                      onChange={e => setBlurStrength(parseInt(e.target.value))}
                      className="w-full h-1.5 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-brand-500"
                    />
                  </div>
                </>
              )}

              {processingMode === 'ai' && (
                <div className="p-3 rounded-lg bg-amber-50 border border-amber-100 text-xs text-amber-700">
                  <p className="font-bold mb-0.5">✨ AI Inpaint (Gemini)</p>
                  <p>Dùng Gemini AI để xóa thông minh. Yêu cầu <strong>GEMINI_API_KEY có quota</strong>. Free tier của model này có thể bằng 0.</p>
                </div>
              )}

              {isVideo && (
                <div className="flex items-start gap-2 p-3 rounded-lg bg-emerald-50 border border-emerald-100 text-xs text-emerald-700">
                  <Film size={14} className="mt-0.5 shrink-0" />
                  <span>Video xử lý bằng <strong>Canvas + MediaRecorder</strong> — kết quả xuất <strong>.webm</strong>.</span>
                </div>
              )}
            </div>
          </section>

          {/* Selections */}
          <section>
            <h2 className="text-xs font-bold uppercase tracking-widest text-slate-400 mb-4">
              Vùng đã chọn ({selections.length})
            </h2>
            <div className="flex flex-col gap-2">
              {selections.map((sel, i) => (
                <div key={i} className="flex items-center justify-between p-2 rounded-lg bg-slate-50 border text-xs group">
                  <span className="font-mono text-slate-500">
                    Vùng #{i + 1}: {Math.round(sel.width)}×{Math.round(sel.height)}
                  </span>
                  <button onClick={() => removeSelection(i)}
                    className="opacity-0 group-hover:opacity-100 p-1 hover:bg-red-50 text-red-500 rounded transition-all">
                    <X size={14} />
                  </button>
                </div>
              ))}
              {selections.length === 0 && file && !processedUrl && (
                <p className="text-xs text-slate-400 italic">Kéo chuột trên ảnh/video để chọn vùng watermark</p>
              )}
              {selections.length > 0 && (() => {
                const cRect = containerRef.current?.getBoundingClientRect();
                const totalArea = selections.reduce((s, sel) => s + (sel.width * sel.height), 0);
                const maxArea = cRect ? (cRect.width * cRect.height) : 1;
                const pct = (totalArea / maxArea) * 100;
                
                if (pct > 30) {
                  return (
                    <div className="mt-2 p-3 rounded-xl bg-orange-50 border border-orange-200 text-xs text-orange-800">
                      <AlertCircle size={14} className="mb-1 text-orange-600" />
                      <strong>Vùng chọn quá lớn ({Math.round(pct)}%)!</strong><br/>
                      Watermark Remover chỉ thiết kế để xóa <strong>logo/chữ nhỏ góc màn hình</strong>. Bạn chọn vùng quá to sẽ làm mờ/hỏng toàn bộ khu vực đó.
                    </div>
                  );
                }
                return null;
              })()}
            </div>
          </section>

          {/* Error */}
          {error && (
            <div className="flex items-start gap-2 p-3 rounded-xl bg-red-50 border border-red-200 text-xs text-red-700">
              <AlertCircle size={14} className="mt-0.5 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {/* Progress bar for video */}
          {isProcessing && isVideo && videoProgress > 0 && (
            <div className="px-1">
              <div className="flex justify-between mb-1">
                <span className="text-[10px] font-bold text-slate-400 uppercase">Tiến độ</span>
                <span className="text-[10px] font-mono text-brand-600">{videoProgress}%</span>
              </div>
              <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden">
                <div
                  className="h-full bg-brand-500 rounded-full transition-all duration-300"
                  style={{ width: `${videoProgress}%` }}
                />
              </div>
            </div>
          )}

          {/* Actions */}
          <div className="mt-auto pt-6 flex flex-col gap-3">
            <button
              id="btn-process"
              disabled={!file || selections.length === 0 || isProcessing || !!processedUrl}
              onClick={processFile}
              className="w-full py-3 px-4 bg-brand-500 hover:bg-brand-600 disabled:bg-slate-200 disabled:cursor-not-allowed text-white rounded-xl font-bold flex items-center justify-center gap-2 transition-all shadow-lg shadow-brand-500/20"
            >
              {isProcessing ? (
                <>
                  <Loader2 className="animate-spin w-5 h-5" />
                  <span className="truncate max-w-[180px]">{progressMsg || 'Đang xử lý...'}</span>
                </>
              ) : (
                <>
                  <Check className="w-5 h-5" />
                  Xóa Watermark
                </>
              )}
            </button>

            {processedUrl && (
              <button
                id="btn-download"
                onClick={downloadResult}
                className="w-full py-3 px-4 bg-slate-900 hover:bg-black text-white rounded-xl font-bold flex items-center justify-center gap-2 transition-all shadow-lg"
              >
                <Download className="w-5 h-5" />
                {isVideo
                  ? `Tải về (.${outMime === 'video/mp4' ? 'mp4' : 'webm'})`
                  : 'Tải về ngay'
                }
              </button>
            )}

            {/* Copy button — images only */}
            {processedUrl && !isVideo && (
              <button
                id="btn-copy"
                onClick={copyImageToClipboard}
                className={`w-full py-3 px-4 rounded-xl font-bold flex items-center justify-center gap-2 transition-all border ${
                  isCopied
                    ? 'bg-brand-500 text-white border-brand-500'
                    : 'bg-white border-slate-200 hover:bg-slate-50 text-slate-700'
                }`}
              >
                {isCopied ? <Check className="w-5 h-5" /> : <Copy className="w-5 h-5" />}
                {isCopied ? 'Đã sao chép!' : 'Copy ảnh'}
              </button>
            )}

            {processedUrl && (
              <button
                id="btn-retry"
                onClick={() => { setProcessedUrl(null); setSelections([]); setError(null); }}
                className="w-full py-3 px-4 bg-white border border-slate-200 hover:bg-slate-50 text-slate-600 rounded-xl font-bold flex items-center justify-center gap-2 transition-all"
              >
                <RefreshCw className="w-4 h-4" />
                Làm lại
              </button>
            )}
          </div>
        </aside>

        {/* ── Editor Area ── */}
        <div className="flex-1 bg-slate-100 p-4 md:p-8 flex items-center justify-center overflow-hidden">
          <AnimatePresence mode="wait">
            {!previewUrl ? (
              <motion.div
                key="upload"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.95 }}
                {...getRootProps()}
                className={`w-full max-w-2xl aspect-video glass rounded-3xl flex flex-col items-center justify-center gap-6 cursor-pointer transition-all ${isDragActive ? 'border-brand-500 bg-brand-50/50 ring-4 ring-brand-500/10' : ''}`}
              >
                <input {...getInputProps()} />
                <div className="w-20 h-20 bg-brand-100 rounded-full flex items-center justify-center">
                  <Upload className="text-brand-500 w-10 h-10" />
                </div>
                <div className="text-center">
                  <h3 className="text-xl font-bold text-slate-900">Tải lên ảnh hoặc video</h3>
                  <p className="text-slate-500 mt-2">Kéo thả tệp vào đây hoặc click để chọn</p>
                </div>
                <div className="flex gap-4">
                  <span className="px-3 py-1 bg-white border rounded-full text-xs font-medium text-slate-500">PNG, JPG, WEBP</span>
                  <span className="px-3 py-1 bg-white border rounded-full text-xs font-medium text-slate-500">MP4, MOV, WEBM</span>
                </div>
              </motion.div>
            ) : (
              <motion.div
                key="editor"
                initial={{ opacity: 0, scale: 0.95 }}
                animate={{ opacity: 1, scale: 1 }}
                className="relative max-w-full max-h-full flex flex-col items-center"
              >
                <div
                  ref={containerRef}
                  className="canvas-container glass rounded-2xl shadow-2xl relative"
                  onMouseDown={handleMouseDown}
                  onMouseMove={handleMouseMove}
                  onMouseUp={handleMouseUp}
                  onMouseLeave={handleMouseUp}
                  style={{ cursor: processedUrl ? 'default' : 'crosshair' }}
                >
                  {/* Image */}
                  {!isVideo ? (
                    <img
                      ref={imageRef}
                      src={processedUrl || previewUrl}
                      alt="Preview"
                      className="max-w-full max-h-[70vh] object-contain select-none pointer-events-none"
                      draggable={false}
                    />
                  ) : processedUrl ? (
                    /* Processed video — show result */
                    <video
                      src={processedUrl}
                      className="max-w-full max-h-[70vh] object-contain"
                      controls
                    />
                  ) : (
                    /* Original video for selection */
                    <video
                      ref={videoRef}
                      src={previewUrl}
                      className="max-w-full max-h-[70vh] object-contain select-none"
                      onLoadedMetadata={e => {
                        (e.target as HTMLVideoElement).pause();
                        (e.target as HTMLVideoElement).currentTime = 0;
                      }}
                    />
                  )}

                  {/* Drawing rect */}
                  {currentRect && !processedUrl && (
                    <div className="selection-rect" style={{
                      left: currentRect.x, top: currentRect.y,
                      width: currentRect.width, height: currentRect.height,
                    }} />
                  )}

                  {/* Saved rects */}
                  {!processedUrl && selections.map((sel, i) => (
                    <div key={i} className="selection-rect" style={{
                      left: sel.x, top: sel.y,
                      width: sel.width, height: sel.height,
                    }}>
                      <div className="absolute -top-6 left-0 bg-brand-500 text-white text-[10px] px-1.5 py-0.5 rounded font-bold">
                        #{i + 1}
                      </div>
                    </div>
                  ))}

                  {/* Processing overlay */}
                  {isProcessing && (
                    <div className="absolute inset-0 bg-black/50 backdrop-blur-sm flex flex-col items-center justify-center text-white rounded-2xl gap-4 px-8">
                      <Loader2 className="w-12 h-12 animate-spin" />
                      <div className="text-center">
                        <p className="font-bold text-lg">Đang xử lý...</p>
                        <p className="text-sm opacity-70 mt-1">{progressMsg}</p>
                      </div>
                      {isVideo && videoProgress > 0 && (
                        <div className="w-full max-w-xs">
                          <div className="w-full h-2 bg-white/20 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-brand-500 rounded-full transition-all duration-300"
                              style={{ width: `${videoProgress}%` }}
                            />
                          </div>
                          <p className="text-xs text-center mt-1 opacity-60">{videoProgress}%</p>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <div className="mt-6 flex items-center gap-4 bg-white px-6 py-3 rounded-full shadow-lg border border-slate-100">
                  <div className="flex items-center gap-2 text-sm font-medium text-slate-600">
                    <MousePointer2 size={16} className="text-brand-500" />
                    <span>{processedUrl ? 'Đã hoàn thành ✓' : 'Kéo để chọn vùng'}</span>
                  </div>
                  <div className="h-4 w-px bg-slate-200" />
                  <div className="flex items-center gap-2 text-sm font-medium text-slate-600">
                    <Layers size={16} className="text-brand-500" />
                    <span>{selections.length} vùng</span>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </main>

      <footer className="h-12 border-t bg-white flex items-center justify-center px-6 text-[10px] text-slate-400 uppercase tracking-widest font-bold">
        Powered by ChangTraiThang12 &bull; Canvas MediaRecorder &bull; Xử lý hoàn toàn trên trình duyệt
      </footer>
    </div>
  );
}
