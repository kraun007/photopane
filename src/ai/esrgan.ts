/**
 * Local 2× / 4× upscaling running in `ai/ortworker.ts` (WebGPU when available, otherwise WebAssembly):
 * - 'esrgan': realesr-general-x4v3 (BSD-3, 4.6 MiB) — fast dynamic-tile 4× model (halved for 2×).
 * - 'realplksr': RealPLKSR MSSIM (MIT, 28 MiB per scale) — native 2× (512×512 tiles) and 4× (256×256 tiles)
 *   photo upscaler trained without GAN hallucinations.
 */
import { ensureModelLoaded, runModel, isAbortError } from './ortclient';
import type { ModelId } from './models';

export type LocalUpscaleModel = 'esrgan' | 'realplksr';

function modelFor(model: LocalUpscaleModel, factor: 2 | 4): ModelId {
  return model === 'realplksr' ? (factor === 2 ? 'realplksr2' : 'realplksr4') : 'esrgan';
}

/**
 * Upscale a canvas 2× or 4× (colour by the neural network; alpha bicubic).
 * Processed in tiles with overlap so large images fit in memory; for 2× with Real-ESRGAN each tile's 4×
 * result is halved straight into the 2× picture.
 */
export async function esrganUpscale(
  src: HTMLCanvasElement,
  factor: 2 | 4,
  onProgress: (stage: 'download' | 'run', p: number) => void,
  cancelled: () => boolean,
  model: LocalUpscaleModel = 'esrgan',
  signal?: AbortSignal,
): Promise<HTMLCanvasElement | null> {
  const modelId = modelFor(model, factor);
  const fixedIn = model === 'realplksr' ? (factor === 2 ? 512 : 256) : 0;
  const netScale = model === 'realplksr' ? factor : 4;
  const P = model === 'realplksr' ? 16 : 12;
  const T = fixedIn ? fixedIn - 2 * P : 256;

  try {
    await ensureModelLoaded(modelId, p => onProgress('download', p), signal);
    if (cancelled() || signal?.aborted) return null;

    const W = src.width, H = src.height;
    const data = src.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, W, H).data;
    const out = document.createElement('canvas');
    out.width = W * factor; out.height = H * factor;
    const og = out.getContext('2d')!;
    og.imageSmoothingQuality = 'high';
    const tileCanvas = document.createElement('canvas');

    const tiles: { x: number; y: number; w: number; h: number }[] = [];
    for (let y = 0; y < H; y += T) for (let x = 0; x < W; x += T) tiles.push({ x, y, w: Math.min(T, W - x), h: Math.min(T, H - y) });

    onProgress('run', 0);
    for (let ti = 0; ti < tiles.length; ti++) {
      if (cancelled() || signal?.aborted) return null;
      const tl = tiles[ti];
      // Skip fully transparent tiles (sparse layers: frames, logos, text effects); neighbour context still counts.
      let empty = true;
      const ex0 = Math.max(0, tl.x - 2), ey0 = Math.max(0, tl.y - 2), ex1 = Math.min(W, tl.x + tl.w + 2), ey1 = Math.min(H, tl.y + tl.h + 2);
      for (let y = ey0; y < ey1 && empty; y++) for (let x = ex0; x < ex1; x++) if (data[(y * W + x) * 4 + 3]) { empty = false; break; }
      if (empty) {
        onProgress('run', (ti + 1) / tiles.length);
        continue;
      }

      let x0: number, y0: number, tw: number, th: number;
      if (fixedIn) {
        // RealPLKSR requires exact static input dimensions (512×512 for 2×, 256×256 for 4×);
        // edge pixels are clamped outward for border tiles.
        x0 = tl.x - P; y0 = tl.y - P;
        tw = fixedIn; th = fixedIn;
      } else {
        x0 = Math.max(0, tl.x - P); y0 = Math.max(0, tl.y - P);
        const x1 = Math.min(W, tl.x + tl.w + P), y1 = Math.min(H, tl.y + tl.h + P);
        tw = x1 - x0; th = y1 - y0;
      }

      const planeIn = tw * th;
      const input = new Float32Array(3 * planeIn);
      for (let y = 0; y < th; y++) {
        const sy = Math.max(0, Math.min(H - 1, y0 + y));
        for (let x = 0; x < tw; x++) {
          const sx = Math.max(0, Math.min(W - 1, x0 + x));
          const i = (sy * W + sx) * 4, k = y * tw + x;
          input[k] = data[i] / 255;
          input[planeIn + k] = data[i + 1] / 255;
          input[2 * planeIn + k] = data[i + 2] / 255;
        }
      }

      const outputs = await runModel(modelId, [{ dims: [1, 3, th, tw], data: input }], { signal });
      if (cancelled() || signal?.aborted) return null;

      const o = outputs[0].data;
      const OW = tw * netScale, OH = th * netScale, planeOut = OW * OH;
      const cx = (tl.x - x0) * netScale, cy = (tl.y - y0) * netScale;
      const cw = tl.w * netScale, ch = tl.h * netScale;
      const img = og.createImageData(cw, ch);
      for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
        const k = (cy + y) * OW + cx + x, p = (y * cw + x) * 4;
        img.data[p] = o[k] * 255;
        img.data[p + 1] = o[planeOut + k] * 255;
        img.data[p + 2] = o[2 * planeOut + k] * 255;
        img.data[p + 3] = 255;
      }
      if (netScale === factor) {
        og.putImageData(img, tl.x * factor, tl.y * factor);
      } else {
        tileCanvas.width = cw; tileCanvas.height = ch;
        tileCanvas.getContext('2d')!.putImageData(img, 0, 0);
        og.drawImage(tileCanvas, tl.x * factor, tl.y * factor, tl.w * factor, tl.h * factor);
      }
      onProgress('run', (ti + 1) / tiles.length);
    }

    if (cancelled() || signal?.aborted) return null;
    // Alpha: bicubic from the source
    let transparent = false;
    for (let i = 3; i < data.length; i += 4) if (data[i] < 255) { transparent = true; break; }
    if (transparent) {
      const a = document.createElement('canvas'); a.width = out.width; a.height = out.height;
      const ag = a.getContext('2d')!; ag.imageSmoothingQuality = 'high'; ag.drawImage(src, 0, 0, out.width, out.height);
      og.globalCompositeOperation = 'destination-in'; og.drawImage(a, 0, 0); og.globalCompositeOperation = 'source-over';
    }
    return out;
  } catch (e) {
    if (isAbortError(e)) return null;
    throw e;
  }
}
