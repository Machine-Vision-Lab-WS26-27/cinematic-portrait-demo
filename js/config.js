// Werte aus config.yaml der Python-App, die Quelle der Wahrheit. Pixelangaben gelten dort für
// 1280 × 720 und werden in der Web-Demo auf die kleinere Arbeitsauflösung umgerechnet.
export const PY = {
  refLongSide: 1280, // camera.width
  weights: { own: 0.4, rvm: 0.6 }, // mask.weights (own + rvm, normiert durch die Summe)
  threshold: 0.5, // blur.threshold (Nah-Gate)
  depthSoftness: 0.05, // segmenter._DEPTH_SOFTNESS
  feather: 15, // blur.feather, Pixel bei 720p
  blurDownscale: 8, // blur.downscale
  blurKernel: 15, // blur.kernel_size
};

// Rechengrößen je Modus. "normal" entspricht der Python-App:
//   Tiefe 448 × 252 (model.infer_size, Vielfache von 14),
//   Segmentierung 512 × 288 (segmentation.infer_size, Vielfache von 32),
//   RVM intern 320 px lange Seite (downsample_ratio 0,25 bei 1280 px),
//   Tiefe jedes 3. Bild, Segmentierung jedes 2. Bild (performance.*), RVM jedes Bild.
// "leicht" schaltet sich ein, wenn die Bildrate unter MIN_FPS fällt.
export const MODES = {
  normal: {
    workLongSide: 640,
    depthLongSide: 448,
    segLongSide: 512,
    rvmInternalLongSide: 320,
    depthEvery: 3,
    segEvery: 2,
  },
  light: {
    workLongSide: 480,
    depthLongSide: 336,
    segLongSide: 384,
    rvmInternalLongSide: 256,
    depthEvery: 6,
    segEvery: 3,
  },
};

export const MIN_FPS = 10;

// ImageNet-Normierung wie im Hugging-Face-Processor von Depth Anything.
export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

// Modelldateien unter web/models/. Ein- und Ausgabenamen sind in den Dateien nachgesehen
// (siehe README, Abschnitt Web-Demo).
export const MODEL_FILES = {
  depth: "models/depth_anything_small_q4.onnx",
  seg: "models/person_seg_portrait.onnx",
  rvm: "models/rvm_mobilenetv3_fp32.onnx",
};

// onnxruntime-web 1.31.1. Die .wasm-Dateien liegen gzip-gepackt da (7,1 statt 28,7 MB), loader.js
// entpackt sie. module ist relativ zu js/, wasm relativ zur Seite.
export const ORT_FILES = {
  webgpu: { module: "../vendor/ort/ort.webgpu.bundle.min.mjs", wasm: "vendor/ort/ort-wasm-simd-threaded.asyncify.wasm.gz" },
  wasm: { module: "../vendor/ort/ort.wasm.bundle.min.mjs", wasm: "vendor/ort/ort-wasm-simd-threaded.wasm.gz" },
};

/** Größe mit gegebener langer Seite, Seitenverhältnis wie (w, h), beide Seiten Vielfache von m. */
export function fitSize(w, h, longSide, m) {
  const round = (v) => Math.max(m, Math.round(v / m) * m);
  const scale = longSide / Math.max(w, h);
  return [round(w * scale), round(h * scale)];
}

/** Gauß-Sigma wie cv2.getGaussianKernel(ksize, 0). */
export function cvSigma(ksize) {
  return 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8;
}
