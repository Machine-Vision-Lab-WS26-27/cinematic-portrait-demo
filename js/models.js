// Die drei Modelle mit onnxruntime-web. Vor- und Nachverarbeitung wie in depth.py,
// segmentation.py (OwnSegmenter) und matting.py der Python-App.
//
// ModelHost läuft im Haupt-Thread oder in einem Web Worker (worker.js), mit derselben Schnittstelle.

import { IMAGENET_MEAN, IMAGENET_STD } from "./config.js";

let ort = null;

export async function hasWebGPU() {
  if (!("gpu" in navigator)) return false;
  try {
    return !!(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

/** RGBA-Bytes -> Float32 NCHW, Kanal c = rgba * scale[c] + offset[c]. */
function toPlanar(rgba, n, scale, offset) {
  const out = new Float32Array(3 * n);
  const [s0, s1, s2] = scale;
  const [o0, o1, o2] = offset;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    out[i] = rgba[j] * s0 + o0;
    out[n + i] = rgba[j + 1] * s1 + o1;
    out[2 * n + i] = rgba[j + 2] * s2 + o2;
  }
  return out;
}

const UNIT = [1 / 255, 1 / 255, 1 / 255];
const ZERO = [0, 0, 0];
const IMAGENET_SCALE = IMAGENET_STD.map((s) => 1 / (255 * s));
const IMAGENET_OFFSET = IMAGENET_MEAN.map((m, i) => -m / IMAGENET_STD[i]);

/** Werte 0..1 -> Bytes 0..255 für eine R8-Textur (Uint8Array klemmt auf 0..255). */
function toBytes(values) {
  const out = new Uint8Array(values.length);
  for (let i = 0; i < values.length; i++) out[i] = values[i] * 255 + 0.5;
  return out;
}

/** Depth Anything Small. Ergebnis: Bytes, Min-Max-normiert, 255 = nah (depth.py). */
class DepthModel {
  constructor(session) {
    this.session = session;
  }
  async run({ rgba, w, h }) {
    const x = new ort.Tensor("float32", toPlanar(rgba, w * h, IMAGENET_SCALE, IMAGENET_OFFSET), [1, 3, h, w]);
    const out = await this.session.run({ pixel_values: x }, ["predicted_depth"]);
    const t = out.predicted_depth; // relative inverse Tiefe: größer = näher, Form [1, h, w]
    const d = t.data;
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < d.length; i++) {
      if (d[i] < lo) lo = d[i];
      if (d[i] > hi) hi = d[i];
    }
    const bytes = new Uint8Array(d.length);
    if (hi - lo >= 1e-6) {
      const s = 255 / (hi - lo);
      for (let i = 0; i < d.length; i++) bytes[i] = (d[i] - lo) * s + 0.5;
    }
    return { data: bytes, w: t.dims[2], h: t.dims[1] };
  }
}

/** Eigenes PersonSegNet (portrait). Eingabe RGB 0..1, Normierung und Sigmoid stecken im Modell. */
class SegModel {
  constructor(session) {
    this.session = session;
  }
  async run({ rgba, w, h }) {
    const x = new ort.Tensor("float32", toPlanar(rgba, w * h, UNIT, ZERO), [1, 3, h, w]);
    const out = await this.session.run({ image: x }, ["prob"]);
    return { data: toBytes(out.prob.data), w, h };
  }
}

/** Robust Video Matting (MobileNetV3). Der rekurrente Zustand r1..r4 läuft von Bild zu Bild mit. */
class MattingModel {
  constructor(session) {
    this.session = session;
    this.reset();
  }
  /** Startzustand laut RVM-Doku: Nulltensoren der Form [1, 1, 1, 1]. */
  reset() {
    const zero = new ort.Tensor("float32", new Float32Array(1), [1, 1, 1, 1]);
    this.rec = [zero, zero, zero, zero];
  }
  async run({ rgba, w, h, ratio }) {
    const feeds = {
      src: new ort.Tensor("float32", toPlanar(rgba, w * h, UNIT, ZERO), [1, 3, h, w]),
      r1i: this.rec[0],
      r2i: this.rec[1],
      r3i: this.rec[2],
      r4i: this.rec[3],
      downsample_ratio: new ort.Tensor("float32", new Float32Array([ratio]), [1]),
    };
    // fgr (Vordergrundfarbe) wird nicht gebraucht und deshalb nicht abgeholt.
    const out = await this.session.run(feeds, ["pha", "r1o", "r2o", "r3o", "r4o"]);
    this.rec = [out.r1o, out.r2o, out.r3o, out.r4o];
    return { data: toBytes(out.pha.data), w, h };
  }
}

const KINDS = { depth: DepthModel, seg: SegModel, rvm: MattingModel };

/**
 * Hält onnxruntime und die geladenen Modelle. onnxruntime-web erlaubt keine zwei
 * gleichzeitigen run()-Aufrufe in einer Instanz, deshalb laufen alle Aufrufe eines Hosts
 * nacheinander durch eine Warteschlange.
 */
export class ModelHost {
  constructor() {
    this.models = {};
    this.backends = {};
    this.tail = Promise.resolve();
    this.backend = "wasm";
  }

  /**
   * modulePath relativ zu js/, wasmBinary: die schon geladene .wasm-Datei, numThreads: Prozessor-
   * Threads für WebAssembly (mehr als einer nur mit Cross-Origin-Isolation, siehe coi-sw.js).
   */
  async init({ modulePath, wasmBinary, preferGpu, numThreads = 1 }) {
    ort = await import(modulePath);
    ort.env.wasm.wasmBinary = wasmBinary;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? numThreads : 1;
    ort.env.logLevel = "warning";
    this.backend = preferGpu && (await hasWebGPU()) ? "webgpu" : "wasm";
    return this.backend;
  }

  /** Modell anlegen. Scheitert WebGPU an einem Modell, rechnet dieses eine mit WebAssembly. */
  async load(name, bytes) {
    const create = (ep) => ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: "all" });
    let backend = this.backend;
    let session;
    try {
      session = await create(backend);
    } catch (e) {
      if (backend !== "webgpu") throw e;
      console.warn(`${name}: WebGPU nicht möglich, nehme WebAssembly`, e);
      backend = "wasm";
      session = await create(backend);
    }
    this.models[name] = new KINDS[name](session);
    this.backends[name] = backend;
    return backend;
  }

  _enqueue(job) {
    const result = this.tail.then(job);
    this.tail = result.catch(() => {});
    return result;
  }

  /** Ein Bild rechnen. Ergebnis: { data: Uint8Array, w, h, ms }. */
  run(name, input) {
    return this._enqueue(async () => {
      const t0 = performance.now();
      const result = await this.models[name].run(input);
      result.ms = performance.now() - t0;
      return result;
    });
  }

  /** Rekurrenten Zustand zurücksetzen, in der Reihenfolge der Warteschlange. */
  reset(name) {
    return this._enqueue(() => this.models[name]?.reset?.());
  }
}
