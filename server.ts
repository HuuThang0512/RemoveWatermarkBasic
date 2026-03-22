import express from 'express';
import { createServer as createViteServer } from 'vite';
import path from 'path';
import multer from 'multer';
import ffmpeg from 'fluent-ffmpeg';
import fs from 'fs-extra';
import { GoogleGenAI } from "@google/genai";

const app = express();
const PORT = 3000;
const upload = multer({ dest: 'uploads/' });
const uploadFields = upload.fields([
  { name: 'video', maxCount: 1 },
  { name: 'patch', maxCount: 1 }
]);

// Initialize Gemini
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY || "" });

async function startServer() {
  app.use(express.json({ limit: '50mb' }));

  // Required for SharedArrayBuffer used by @ffmpeg/ffmpeg Worker
  app.use((_req, res, next) => {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    next();
  });

  // API: Process Video
  app.post('/api/process-video', uploadFields, async (req, res) => {
    const videoFile = (req as any).files?.video?.[0];
    const selections = JSON.parse(req.body.selections);
    const mode = req.body.mode || 'ai';
    const blurStrength = parseInt(req.body.blurStrength) || 20;
    
    if (!videoFile) return res.status(400).send('No video uploaded');

    const inputPath = videoFile.path;
    const workDir = path.join('temp', videoFile.filename);
    const patchPath = path.join(workDir, 'patch.png');
    const outputPath = path.join('uploads', `processed-${videoFile.filename}.mp4`);

    try {
      await fs.ensureDir(workDir);

      // Get video dimensions
      const metadata: any = await new Promise((resolve, reject) => {
        ffmpeg.ffprobe(inputPath, (err, data) => {
          if (err) reject(err);
          else resolve(data);
        });
      });
      const { width, height } = metadata.streams[0];

      let filter = '';

      if (mode === 'ai') {
        // Use the patch uploaded from frontend
        const patchFile = (req as any).files?.patch?.[0];
        if (!patchFile) throw new Error("No patch file uploaded for AI mode");
        await fs.move(patchFile.path, patchPath, { overwrite: true });

        // Create filter for AI Patch Overlay
        selections.forEach((sel: any, i: number) => {
          const vx = Math.round((sel.x / sel.displayWidth) * width);
          const vy = Math.round((sel.y / sel.displayHeight) * height);
          const vw = Math.round((sel.width / sel.displayWidth) * width);
          const vh = Math.round((sel.height / sel.displayHeight) * height);
          
          filter += `[1:v]crop=${vw}:${vh}:${vx}:${vy}[p${i}];[${i === 0 ? '0:v' : 'v'+(i-1)}] [p${i}] overlay=${vx}:${vy}${i === selections.length - 1 ? '' : '[v'+i+']'}`;
        });
      } else {
        // SMART BLUR MODE
        selections.forEach((sel: any, i: number) => {
          const vx = Math.round((sel.x / sel.displayWidth) * width);
          const vy = Math.round((sel.y / sel.displayHeight) * height);
          const vw = Math.round((sel.width / sel.displayWidth) * width);
          const vh = Math.round((sel.height / sel.displayHeight) * height);

          filter += `[0:v]boxblur=${blurStrength}:${blurStrength},crop=${vw}:${vh}:${vx}:${vy}[b${i}];[${i === 0 ? '0:v' : 'v'+(i-1)}] [b${i}] overlay=${vx}:${vy}${i === selections.length - 1 ? '' : '[v'+i+']'}`;
        });
      }

      await new Promise((resolve, reject) => {
        const ff = ffmpeg(inputPath);
        if (mode === 'ai') ff.input(patchPath);
        
        ff.complexFilter(filter)
          .outputOptions('-c:v libx264', '-crf 18', '-preset veryfast', '-c:a copy')
          .save(outputPath)
          .on('end', resolve)
          .on('error', reject);
      });

      res.json({ url: `/download/${path.basename(outputPath)}` });

    } catch (error) {
      console.error(error);
      res.status(500).send('Processing failed');
    } finally {
      // Cleanup
      await fs.remove(workDir);
      await fs.remove(inputPath);
    }
  });

  app.get('/download/:filename', (req, res) => {
    const filePath = path.join(process.cwd(), 'uploads', req.params.filename);
    res.download(filePath);
  });

  // Serve /ffmpeg/ files with CORP header so COEP-isolated pages can load them
  app.use('/ffmpeg', (req, res, next) => {
    res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
    next();
  }, express.static('public/ffmpeg'));

  // Serve other static public files
  app.use(express.static('public'));

  // Vite integration
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static('dist'));
    app.get('*', (req, res) => res.sendFile(path.resolve('dist/index.html')));
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
