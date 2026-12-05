// Startseite, Hauptschleife und Regler. Die Schleife folgt pipeline.run der Python-App:
// RVM in jedem Bild, Segmentierung jedes 2., Tiefe jedes 3. Bild. Zusätzlich gilt: Rechnet ein
// Modell noch, bleibt sein letztes Ergebnis stehen. Angezeigt wird immer das Bild, das RVM gerade
// gerechnet hat, damit Kante und Bild zusammenpassen.
//
// Anpassung an das Gerät: Beim Start misst die Seite, wie schnell RVM hier rechnet, und wählt danach
// eine Qualitätsstufe (config.js, LEVELS). Fällt die Bildrate im Betrieb unter MIN_FPS, geht sie eine
// Stufe herunter. Segmentierung und Tiefe bekommen nur einen Teil der Rechenzeit (PAUSE_FACTOR).

import { LEVELS, MIN_FPS, MODEL_FILES, ORT_FILES, PAUSE_FACTOR, PY, RVM_BUDGET_MS, fitSize } from "./config.js";
import { cachedBytes, fetchFiles, loadManifest } from "./loader.js";
import { ModelHost, hasWebGPU } from "./models.js";
import { WorkerHost } from "./worker-host.js";
import { FrameClock, openCamera, openTestCamera, stopCamera } from "./camera.js";
import { Renderer, VIEWS } from "./renderer.js";

// Für Tests in der Adresse: ?test (Testbild statt Kamera), ?backend=wasm bzw. ?backend=webgpu,
// ?singlethread (ein Prozessorkern), ?quality=voll|mittel|leicht|minimal (feste Stufe)
const QUERY = new URLSearchParams(location.search);
const TEST = QUERY.has("test");

const $ = (id) => document.getElementById(id);
const el = Object.fromEntries(
  [
    "start", "startBtn", "progress", "progressFill", "progressText", "downloadInfo", "backendInfo",
    "startMsg", "live", "video", "view", "fps", "backendPill", "qualityPill", "toast", "sheet",
    "settingsBtn", "legend", "thr", "thrOut", "wRvm", "wRvmOut", "feather", "featherOut", "blur",
    "blurOut", "blurRow", "bgFile", "switchBtn", "copyBtn", "stats", "placement",
  ].map((id) => [id, $(id)]),
);

const MB = (b) => (b / 1e6).toLocaleString("de-DE", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " MB";
const num = (v, d = 2) => v.toLocaleString("de-DE", { minimumFractionDigits: d, maximumFractionDigits: d });
const LABEL = { rvm: "RVM", seg: "Segmentierung", depth: "Tiefe" };
const BACKEND = { webgpu: "WebGPU", wasm: "WebAssembly" };

const CAMERA_TEXT = {
  insecure: "Die Kamera funktioniert im Browser nur über https. Öffne die Seite mit https:// am Anfang.",
  unsupported: "Dieser Browser kann nicht auf die Kamera zugreifen. Nimm Safari (iPhone) oder Chrome (Android) in einer aktuellen Version.",
  denied: "Kein Kamerazugriff. Erlaube die Kamera für diese Seite und tippe noch einmal auf „Kamera starten“. iPhone: aA in der Adressleiste › Website-Einstellungen › Kamera. Android: Schloss-Symbol neben der Adresse › Berechtigungen › Kamera.",
  notfound: "Keine passende Kamera gefunden.",
  busy: "Die Kamera ist gerade belegt, zum Beispiel durch eine andere App. Schließe sie und versuche es noch einmal.",
  other: "Die Kamera ließ sich nicht starten.",
};

// Regler, Startwerte aus config.yaml
const params = {
  view: VIEWS.result,
  wRvm: PY.weights.rvm / (PY.weights.own + PY.weights.rvm),
  threshold: PY.threshold,
  feather: PY.feather,
  blurKernel: PY.blurKernel,
  mirror: true,
  bgMode: 0, // 0 unscharfer Hintergrund (wie die Python-App), 1 Hintergrundbild
};

const fixedLevel = LEVELS.findIndex((l) => l.name === QUERY.get("quality"));

const app = {
  gpu: false,
  gpuName: "",
  backend: "wasm",
  manifest: null,
  paths: [],
  downloads: null,
  stream: null,
  facing: "user",
  renderer: null,
  placement: null,
  backends: {},
  threads: { rvm: 1, aux: 1 },
  cfg: null,
  level: Math.max(0, fixedLevel),
  autoQuality: fixedLevel < 0,
  levelChangedAt: 0,
  floorLevel: 0, // beste Stufe, die Auto noch wählen darf (steigt, wenn eine Stufe zu langsam war)
  switching: false,
  haveFrame: false,
  segReady: false,
  busy: { seg: false, depth: false },
  nextAllowed: { seg: 0, depth: 0 },
  stats: { rvm: { n: 0, ms: 0 }, seg: { n: 0, ms: 0 }, depth: { n: 0, ms: 0 } },
  rates: { rvm: 0, seg: 0, depth: 0 },
  fpsHistory: [],
  lastStats: 0,
  errors: { rvm: 0, seg: 0, depth: 0 },
  warmup: null,
  live: false, // Live-Ansicht aktiv (Modelle geladen, Kamera gestartet)
  paused: false, // Seite im Hintergrund oder Kamera wird neu geöffnet
  resuming: false,
  wakers: [],
  lastFrameAt: 0,
  statsTimer: 0,
  glLost: false,
  failNextResume: false, // nur für Tests mit ?test
};

// Zwischenablagen für die Modelleingaben: Kamerabild in Arbeitsauflösung, daraus verkleinert
// die Eingaben für Segmentierung und Tiefe.
const canvases = Object.fromEntries(
  ["frame", "seg", "depth"].map((name) => {
    const c = document.createElement("canvas");
    return [name, { canvas: c, ctx: c.getContext("2d", { willReadFrequently: true }) }];
  }),
);

/** Meldung auf der Startseite; info = neutraler Hinweis statt Fehler. */
function showMsg(text, info = false) {
  el.startMsg.textContent = text;
  el.startMsg.classList.toggle("info", info);
  el.startMsg.hidden = false;
}

let toastTimer = 0;
function toast(text, ms = 5000) {
  el.toast.textContent = text;
  el.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.toast.hidden = true), ms);
}

/** Meldung zum Kamerafehler; bei unbekannten Fehlern mit technischem Grund, damit Tests ihn melden können. */
const cameraText = (e) => {
  const text = CAMERA_TEXT[e?.kind] || CAMERA_TEXT.other;
  const cause = e?.kind ? e.cause : e;
  if (!cause || (e?.kind && e.kind !== "other")) return text;
  return `${text} (${cause.name || "Fehler"}: ${cause.message || cause})`;
};
const downloadText = (e) =>
  `Download fehlgeschlagen (${e?.path ?? "?"}: ${e?.reason ?? e?.message ?? e}). ` +
  "Prüfe die Verbindung und tippe auf „Erneut versuchen“. Schon geladene Teile bleiben gespeichert.";

// ---------------------------------------------------------------- Start

/**
 * Mehrere Prozessorkerne für WebAssembly. Das geht nur mit Cross-Origin-Isolation, die Header dafür
 * setzt coi-sw.js. Beim allerersten Aufruf ist der Service Worker noch nicht aktiv, dann lädt die
 * Seite einmal neu. Klappt es nicht (z. B. ohne Service Worker im privaten Modus), läuft die Demo
 * mit einem Kern weiter.
 */
async function ensureIsolation() {
  if (self.crossOriginIsolated || !("serviceWorker" in navigator) || QUERY.has("singlethread")) return;
  try {
    await navigator.serviceWorker.register("coi-sw.js");
    await navigator.serviceWorker.ready;
  } catch (e) {
    console.warn("Kein Service Worker, WebAssembly rechnet mit einem Kern:", e);
    return;
  }
  if (sessionStorage.getItem("coi-reload")) return; // schon einmal neu geladen, nicht im Kreis laufen
  sessionStorage.setItem("coi-reload", "1");
  location.reload();
  await new Promise(() => {}); // bis zum Neuladen nichts weiter tun
}

const multiThread = () => self.crossOriginIsolated && !QUERY.has("singlethread");

/**
 * Prozessor-Threads: für RVM (bestimmt die Bildrate) und für Segmentierung + Tiefe (je eigener
 * Worker). Bei 8 Kernen 4 + 2, damit die beiden RVM nicht zu viel Rechenzeit wegnehmen.
 */
function threadCounts() {
  if (!multiThread()) return { rvm: 1, aux: 1 };
  const cores = navigator.hardwareConcurrency || 2;
  const forced = Number(QUERY.get("threads")); // zum Ausprobieren, z. B. ?threads=2
  const rvm = forced > 0 ? Math.min(forced, cores) : Math.max(1, Math.min(4, Math.floor(cores / 2)));
  return { rvm, aux: Math.max(1, Math.min(3, Math.floor(cores / 4))) };
}

/**
 * Prozessor zuerst: Auf der Intel-Grafik des Entwicklungsrechners und auf einer Mali-Grafik
 * (Nothing Phone 2a) war WebAssembly mit mehreren Kernen schneller als WebGPU und musste keine
 * Shader übersetzen (dort bis zu 45 s). WebGPU nur, wenn es nur einen Prozessorkern gäbe.
 */
function chooseBackend() {
  const wanted = QUERY.get("backend");
  if (wanted === "wasm") return "wasm";
  if (wanted === "webgpu" && app.gpu) return "webgpu";
  return multiThread() || !app.gpu ? "wasm" : "webgpu";
}

async function describeGpu() {
  try {
    const adapter = await navigator.gpu.requestAdapter();
    const info = adapter.info ?? {};
    const name = [info.vendor, info.architecture, info.description].filter(Boolean).join(" ");
    return (name || "unbekannt") + (adapter.features.has("shader-f16") ? ", shader-f16" : "");
  } catch {
    return "";
  }
}

async function prepare() {
  if (!window.isSecureContext) {
    showMsg(CAMERA_TEXT.insecure);
    return;
  }
  if (!document.createElement("canvas").getContext("webgl2")) {
    showMsg("Dieser Browser kann kein WebGL2. Bitte Safari oder Chrome in einer aktuellen Version nehmen.");
    return;
  }
  app.gpu = await hasWebGPU();
  app.gpuName = app.gpu ? await describeGpu() : "";
  app.backend = chooseBackend();
  app.threads = threadCounts();
  const cores = app.threads.rvm + app.threads.aux;
  el.backendInfo.textContent =
    app.backend === "webgpu"
      ? "Rechnet auf dem Grafikchip (WebGPU) und passt die Qualität an dein Gerät an."
      : cores > 2
        ? `Rechnet auf dem Prozessor mit ${cores} Threads und passt die Qualität an dein Gerät an.`
        : "Rechnet auf dem Prozessor mit einem Kern, das ist langsamer. Die Qualität passt sich an.";

  const ortFiles = ORT_FILES[app.backend];
  app.paths = [MODEL_FILES.rvm, MODEL_FILES.seg, MODEL_FILES.depth, ortFiles.wasm];
  try {
    app.manifest = await loadManifest();
  } catch (e) {
    showMsg(`Die Modellliste ließ sich nicht laden (${e.reason ?? e}). Prüfe die Verbindung und lade die Seite neu.`);
    return;
  }
  const missing = app.paths.filter((p) => !app.manifest[p]);
  if (missing.length) {
    showMsg("Auf dem Server fehlen Dateien: " + missing.join(", "));
    return;
  }
  const total = app.paths.reduce((s, p) => s + app.manifest[p].bytes, 0);
  const cached = await cachedBytes(app.manifest, app.paths);
  el.downloadInfo.textContent =
    cached >= total
      ? `Modelle sind schon gespeichert (${MB(total)}), Start ohne Download.`
      : cached > 0
        ? `Noch ${MB(total - cached)} zu laden (${MB(total)} gesamt), danach aus dem Cache.`
        : `Einmaliger Download: ${MB(total)}, danach startet die Seite aus dem Cache.`;
  el.startBtn.disabled = false;
}

function onProgress(loaded, total) {
  el.progressFill.style.width = `${(100 * loaded) / total}%`;
  el.progressText.textContent = `${MB(loaded)} von ${MB(total)}`;
}

async function start() {
  el.startBtn.disabled = true;
  el.startMsg.hidden = true;
  // Kamera zuerst und direkt im Tipp-Ereignis anfragen (iOS verlangt eine Nutzeraktion).
  const cameraPromise = TEST ? openTestCamera(el.video) : openCamera(el.video, app.facing);
  if (app.placement) {
    // Modelle laufen schon (zurück vom Startbildschirm nach einer Unterbrechung): nur die Kamera
    // neu öffnen und weitermachen, ohne Download und Messung.
    try {
      setCamera(await cameraPromise);
    } catch (e) {
      showMsg(cameraText(e));
      el.startBtn.disabled = false;
      return;
    }
    if (app.glLost) recreateCanvas();
    goLive();
    return;
  }
  if (!app.downloads) {
    app.downloads = fetchFiles(app.manifest, app.paths, onProgress).catch((e) => {
      app.downloads = null;
      throw e;
    });
  }
  el.progress.hidden = false;

  let camera;
  try {
    camera = await cameraPromise;
  } catch (e) {
    showMsg(cameraText(e));
    el.startBtn.disabled = false;
    return;
  }
  setCamera(camera);

  let files;
  try {
    files = await app.downloads;
  } catch (e) {
    stopCamera(camera.stream);
    showMsg(downloadText(e));
    el.startBtn.textContent = "Erneut versuchen";
    el.startBtn.disabled = false;
    return;
  }
  el.progressText.textContent = files.fromCache ? "Aus dem Cache geladen. Modelle werden vorbereitet …" : "Modelle werden vorbereitet …";

  try {
    await setupModelsWithFallback(files.bytes);
    app.renderer = new Renderer(el.view);
    el.progressText.textContent = "Leistung dieses Geräts wird gemessen …";
    await warmUp();
  } catch (e) {
    console.error(e);
    stopCamera(camera.stream);
    showMsg("Die Modelle ließen sich auf diesem Gerät nicht starten: " + (e?.message ?? e));
    return;
  }
  app.lastStats = performance.now();
  app.statsTimer = setInterval(updateStats, 1000);
  goLive();
  loop();
}

/** Live-Ansicht zeigen und die Hauptschleife (wieder) laufen lassen. */
function goLive() {
  el.startMsg.hidden = true;
  el.start.hidden = true;
  el.live.hidden = false;
  app.cfg = null; // neu einrichten, setzt auch den RVM-Zustand zurück
  app.fpsHistory = [];
  app.levelChangedAt = performance.now();
  app.lastFrameAt = performance.now();
  app.live = true;
  app.paused = false;
  wakeLoop();
}

function withTimeout(promise, ms) {
  return Promise.race([promise, new Promise((_, reject) => setTimeout(() => reject(new Error("Zeitüberschreitung")), ms))]);
}

/**
 * Wo rechnen die Modelle? Am liebsten RVM in einem eigenen Worker und Segmentierung + Tiefe in einem
 * zweiten: Dann hält die langsame Tiefe das Matting nicht auf, und der Haupt-Thread bleibt für Anzeige
 * und Regler frei. Scheitert das (iPhones begrenzen den Speicher pro Tab streng, jede Rechen-Instanz
 * mit mehreren Threads braucht viel davon), geht es sparsamer weiter.
 */
const PLANS = [
  { name: "zwei Worker", workers: 2 },
  { name: "ein Worker", workers: 1 },
  { name: "Haupt-Thread, ein Thread", workers: 0 },
];

async function setupModelsWithFallback(bytes) {
  let lastError;
  const first = Math.min(PLANS.length - 1, Math.max(0, Number(QUERY.get("plan")) || 0)); // ?plan=1|2 zum Testen
  for (const [i, plan] of PLANS.entries()) {
    if (i < first) continue;
    try {
      // Die Modelle wurden beim Fehlversuch an Worker übergeben: frisch aus dem Cache holen
      if (i > first) bytes = (await fetchFiles(app.manifest, app.paths, () => {})).bytes;
      await setupModels(bytes, plan);
      app.plan = plan;
      return;
    } catch (e) {
      lastError = e;
      console.warn(`Einrichten mit ${plan.name} gescheitert:`, e);
      for (const w of app.workers ?? []) w.terminate();
      app.workers = [];
    }
  }
  throw lastError;
}

async function setupModels(bytes, plan) {
  const ortFiles = ORT_FILES[app.backend];
  const args = { modulePath: ortFiles.module, wasmBinary: bytes[ortFiles.wasm], preferGpu: app.backend === "webgpu" };
  app.workers = [];
  const host = async (numThreads) => {
    if (plan.workers === 0) {
      const main = app.mainHost ?? new ModelHost(); // onnxruntime im Haupt-Thread lässt sich nur einmal starten
      if (!app.mainHost) await main.init({ ...args, numThreads: 1 });
      app.mainHost = main;
      return main;
    }
    const worker = new WorkerHost();
    app.workers.push(worker);
    const backend = await withTimeout(worker.init({ ...args, numThreads }), 30000);
    if (backend !== app.backend) throw new Error(`Worker hat nur ${backend}`);
    return worker;
  };
  if (plan.workers === 1) app.threads = { rvm: app.threads.rvm + app.threads.aux, aux: 0 };
  if (plan.workers === 0) app.threads = { rvm: 1, aux: 0 };
  const rvmHost = await host(app.threads.rvm);
  const auxHost = plan.workers === 2 ? await host(app.threads.aux) : rvmHost;
  app.placement = { rvm: rvmHost, seg: auxHost, depth: auxHost };
  for (const name of ["rvm", "seg", "depth"]) {
    app.backends[name] = await app.placement[name].load(name, bytes[MODEL_FILES[name]]);
  }
  const threads = app.threads.aux ? `RVM ${app.threads.rvm}, Segmentierung/Tiefe ${app.threads.aux}` : `${app.threads.rvm} für alle`;
  el.placement.textContent =
    `RVM: ${BACKEND[app.backends.rvm]} · Segmentierung: ${BACKEND[app.backends.seg]} · ` +
    `Tiefe: ${BACKEND[app.backends.depth]} · ${plan.name} · Threads: ${threads}`;
  el.backendPill.textContent =
    app.backends.rvm === "webgpu" ? "WebGPU" : `Prozessor · ${app.threads.rvm + app.threads.aux} Threads`;
}

/**
 * Schnelle Leistungsmessung vor dem Live-Bild: RVM (bestimmt die Bildrate) rechnet je dreimal auf den
 * Stufen "minimal" und "leicht" (1. Lauf mit Startzustand [1,1,1,1], 2. mit echtem Zustand, der 3.
 * wird gemessen). Durch beide Zeiten geht eine Gerade über der Pixelzahl (fester Anteil + Anteil je
 * Pixel), damit wird für jede Stufe geschätzt, ob RVM_BUDGET_MS reicht; die größte passende gilt.
 * Mit WebGPU übersetzen diese Läufe zugleich die Shader. Segmentierung und Tiefe wärmen sich im
 * Betrieb selbst auf, bis dahin zählt nur RVM als Person, und alles gilt als nah.
 */
async function warmUp() {
  const t0 = performance.now();
  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  const rvm = app.placement.rvm;
  // Schnellste der Läufe ab dem dritten: Der erste nutzt den Startzustand, und die ersten Läufe
  // überhaupt sind langsamer (Threads starten, JIT, Speicher). Ausreißer nach oben zählen so nicht.
  const runRvm = async (cfg, n) => {
    const times = [];
    for (let i = 0; i < n; i++) {
      const input = { rgba: new Uint8ClampedArray(cfg.w * cfg.h * 4), w: cfg.w, h: cfg.h, ratio: cfg.ratio };
      times.push((await rvm.run("rvm", input)).ms);
    }
    await rvm.reset("rvm");
    return Math.min(...times.slice(Math.min(2, n - 1)));
  };
  const px = (c) => c.w * c.h;
  const small = sizesFor(vw, vh, LEVELS.length - 1);
  const probeLevel = 2;
  const probe = sizesFor(vw, vh, probeLevel);
  // Unter realer Last messen: Segmentierung und Tiefe rechnen im zweiten Worker nebenher, mit
  // denselben Pausen wie im Betrieb (PAUSE_FACTOR).
  const aux = app.placement.seg;
  let probing = aux !== rvm;
  const keepBusy = async (name, [w, h]) => {
    while (probing) {
      const r = await aux.run(name, { rgba: new Uint8ClampedArray(w * h * 4), w, h }).catch(() => null);
      await sleep(r ? PAUSE_FACTOR[name] * r.ms : 100);
    }
  };
  const background = probing ? [keepBusy("seg", probe.seg), keepBusy("depth", probe.depth)] : [];
  const smallMs = await runRvm(small, 5);
  const probeMs = await runRvm(probe, 4);
  probing = false;
  void background;
  let perPixel = (probeMs - smallMs) / (px(probe) - px(small));
  let fixed = probeMs - perPixel * px(probe);
  if (!(perPixel > 0) || fixed < 0) {
    perPixel = probeMs / px(probe); // Messung zu unruhig: einfach proportional zur Pixelzahl
    fixed = 0;
  }
  const estimate = (l) => fixed + perPixel * px(sizesFor(vw, vh, l));
  let level = app.level;
  if (app.autoQuality) {
    level = LEVELS.findIndex((_, l) => estimate(l) <= RVM_BUDGET_MS);
    if (level < 0) level = LEVELS.length - 1;
  }
  setLevel(level);
  const rvmMs = level === probeLevel ? probeMs : await runRvm(sizesFor(vw, vh, level), 2);
  app.warmup = { seconds: (performance.now() - t0) / 1000, smallMs, probeMs, estimate: estimate(level), rvmMs, level };
  // Für das spätere Hochschalten: RVM-Zeit auf Stufe a in Zeit auf Stufe b umrechnen (Form der Gerade)
  app.scaleRvm = (ms, from, to) => (ms * estimate(to)) / Math.max(estimate(from), 1e-6);
}

function setCamera({ stream, facing }) {
  app.stream = stream;
  app.facing = facing;
  params.mirror = facing !== "environment";
  el.video.classList.toggle("mirror", params.mirror);
  app.cfg = null;
}

// ---------------------------------------------------------------- Qualitätsstufen

/** Rechengrößen für ein Kamerabild vw × vh auf Stufe `level`. */
function sizesFor(vw, vh, level) {
  const L = LEVELS[level];
  const [w, h] = fitSize(vw, vh, L.workLongSide, 2);
  return {
    key: `${vw}x${vh}:${level}`,
    w,
    h,
    seg: fitSize(vw, vh, L.segLongSide, 32),
    depth: fitSize(vw, vh, L.depthLongSide, 14),
    ratio: Math.min(1, L.rvmInternalLongSide / Math.max(w, h)),
    segEvery: L.segEvery,
    depthEvery: L.depthEvery,
  };
}

function setLevel(level) {
  app.level = level;
  app.levelChangedAt = performance.now();
  app.fpsHistory = [];
  updateQualityUi();
}

function updateQualityUi() {
  const name = LEVELS[app.level].name;
  for (const b of document.querySelectorAll("[data-quality]")) {
    const q = b.dataset.quality;
    const on = q === "auto" ? app.autoQuality : !app.autoQuality && Number(q) === app.level;
    b.setAttribute("aria-pressed", String(on));
    if (q === "auto") b.textContent = app.autoQuality ? `Auto: ${name}` : "Auto";
  }
  el.qualityPill.textContent = `Qualität: ${name}`;
  el.qualityPill.hidden = app.level === 0;
}

// ---------------------------------------------------------------- Hauptschleife

/** Rechengrößen für das aktuelle Kamerabild; bei neuer Größe RVM-Zustand zurücksetzen. */
function configure() {
  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  if (!vw || !vh) return null;
  if (app.cfg?.key === `${vw}x${vh}:${app.level}`) return app.cfg;
  const cfg = sizesFor(vw, vh, app.level);
  const set = (c, cw, ch) => {
    c.canvas.width = cw;
    c.canvas.height = ch;
  };
  set(canvases.frame, cfg.w, cfg.h);
  set(canvases.seg, ...cfg.seg);
  set(canvases.depth, ...cfg.depth);
  app.renderer.resize(cfg.w, cfg.h);
  app.placement.rvm.reset("rvm"); // neue Eingabegröße: der alte Zustand passt nicht mehr
  app.cfg = cfg;
  return cfg;
}

const TEX = { seg: "segTex", depth: "depthTex", rvm: "rvmTex" };

function note(name, ms) {
  const s = app.stats[name];
  s.n++;
  s.ms = s.ms ? 0.85 * s.ms + 0.15 * ms : ms;
  app.errors[name] = 0;
}

function modelError(name, e) {
  console.error(`${LABEL[name]}:`, e);
  if (app.errors[name]++ === 0) toast(`${LABEL[name]}: Fehler beim Rechnen (${e?.message ?? e}). Das letzte Ergebnis bleibt stehen.`);
}

/**
 * Segmentierung bzw. Tiefe anstoßen, ohne darauf zu warten. Läuft das Modell noch oder ist seine
 * Pause (PAUSE_FACTOR × letzte Rechenzeit) nicht vorbei, wird nichts angestoßen.
 */
function schedule(name, [w, h]) {
  if (app.busy[name] || performance.now() < app.nextAllowed[name]) return;
  app.busy[name] = true;
  const { ctx } = canvases[name];
  ctx.drawImage(canvases.frame.canvas, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  app.placement[name]
    .run(name, { rgba: img.data, w, h })
    .then((r) => {
      app.renderer.uploadMask(app.renderer[TEX[name]], r.data, r.w, r.h);
      if (name === "seg") app.segReady = true;
      note(name, r.ms);
      app.nextAllowed[name] = performance.now() + PAUSE_FACTOR[name] * r.ms;
      requestRender();
    }, (e) => {
      modelError(name, e);
      app.nextAllowed[name] = performance.now() + 1000;
    })
    .finally(() => (app.busy[name] = false));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Bis die Live-Ansicht wieder läuft (goLive bzw. resume weckt die Schleife). */
function waitUntilRunning() {
  return new Promise((resolve) => app.wakers.push(resolve));
}

function wakeLoop() {
  const wakers = app.wakers;
  app.wakers = [];
  for (const wake of wakers) wake();
}

/** Kamerabild holen und Segmentierung bzw. Tiefe anstoßen. Ergebnis: Bild und Eingabe für RVM. */
function capture(cfg, frameIndex) {
  const t0 = performance.now();
  const { ctx } = canvases.frame;
  ctx.drawImage(el.video, 0, 0, cfg.w, cfg.h);
  const frame = ctx.getImageData(0, 0, cfg.w, cfg.h);
  if (frameIndex % cfg.segEvery === 0 || !app.segReady) schedule("seg", cfg.seg);
  if (frameIndex % cfg.depthEvery === 0) schedule("depth", cfg.depth);
  // Kopie, weil das Bild an den Worker übergeben wird und hier noch angezeigt werden soll
  const input = { rgba: new Uint8ClampedArray(frame.data), w: cfg.w, h: cfg.h, ratio: cfg.ratio };
  const ms = performance.now() - t0;
  app.captureMs = app.captureMs ? 0.85 * app.captureMs + 0.15 * ms : ms;
  return { frame, input };
}

/** Auf das RVM-Ergebnis eines Bilds warten und dieses Bild anzeigen. */
async function finish(job) {
  try {
    const r = await job.result;
    app.renderer.uploadFrame(job.frame);
    app.renderer.uploadMask(app.renderer.rvmTex, r.data, r.w, r.h);
    if (!app.haveFrame) {
      app.haveFrame = true;
      app.levelChangedAt = performance.now();
    }
    note("rvm", r.ms);
    requestRender();
  } catch (e) {
    modelError("rvm", e);
    await sleep(300);
  }
}

/**
 * Hauptschleife als kleine Pipeline: Während RVM an Bild n rechnet, wird Bild n + 1 schon geholt und
 * vorbereitet, und zwar möglichst spät (kurz bevor RVM voraussichtlich fertig ist), damit es frisch
 * bleibt. RVM selbst rechnet weiter streng nacheinander, sein Zustand braucht die Reihenfolge.
 */
async function loop() {
  const clock = new FrameClock(el.video);
  let seq = 0;
  let frameIndex = 0;
  let job = null;
  for (;;) {
    // Im Hintergrund, beim Wiederöffnen der Kamera oder auf dem Startbildschirm: das letzte Bild
    // noch fertig anzeigen und warten, bis es weitergeht.
    if (app.paused || !app.live || app.glLost) {
      if (job) await finish(job);
      job = null;
      await waitUntilRunning();
      continue;
    }
    if (job) {
      const wait = app.stats.rvm.ms - (app.captureMs ?? 0) - 10 - (performance.now() - job.sentAt);
      if (wait > 0) await sleep(wait);
    }
    const before = seq;
    seq = await clock.after(seq, 1000); // höchstens 1 s warten, dann oben neu prüfen
    if (seq === before || app.switching || app.paused) continue;
    app.lastFrameAt = performance.now();
    const vw = el.video.videoWidth;
    const vh = el.video.videoHeight;
    if (job && app.cfg?.key !== `${vw}x${vh}:${app.level}`) {
      await finish(job); // neue Größe: erst das alte Bild fertig anzeigen, dann umstellen
      job = null;
    }
    const cfg = configure();
    if (!cfg) continue;

    const next = capture(cfg, frameIndex++);
    if (job) await finish(job);
    job = { frame: next.frame, result: app.placement.rvm.run("rvm", next.input), sentAt: performance.now() };
  }
}

let renderQueued = false;
function requestRender() {
  if (renderQueued || !app.haveFrame || app.glLost) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    // Bis die erste Segmentierung da ist, zählt nur RVM als Person
    app.renderer.render(app.segReady ? params : { ...params, wRvm: 1 });
  });
}

// ---------------------------------------------------------------- Messwerte, Anpassung

function updateStats() {
  const now = performance.now();
  const dt = (now - app.lastStats) / 1000;
  app.lastStats = now;
  for (const name of ["rvm", "seg", "depth"]) {
    app.rates[name] = app.stats[name].n / dt;
    app.stats[name].n = 0;
  }
  // Wächter: Kommt trotz laufender Ansicht 3 s lang kein Kamerabild (ohne dass der Browser die
  // Seite als verborgen gemeldet hat, z. B. Anruf, Kontrollzentrum), Kamera neu öffnen. Auf sehr
  // langsamen Geräten entsprechend länger warten, RVM allein kann dort fast eine Sekunde brauchen.
  const stalled = now - app.lastFrameAt > Math.max(3000, 3 * app.stats.rvm.ms + 1000);
  if (app.live && !app.paused && !app.resuming && !app.switching && stalled) {
    resume();
  }
  if (!app.haveFrame || document.hidden || app.paused || !app.live) return;
  const fps = app.rates.rvm;
  app.fpsHistory.push(fps);
  if (app.fpsHistory.length > 10) app.fpsHistory.shift();
  el.fps.textContent = `${Math.round(fps)} FPS`;
  el.fps.classList.toggle("low", fps < MIN_FPS);
  const ms = (name) => `${Math.round(app.stats[name].ms)} ms`;
  const rate = (name) => `${num(app.rates[name], 1)}/s`;
  el.stats.textContent =
    `Rechenzeit: RVM ${ms("rvm")} · Segmentierung ${ms("seg")} (${rate("seg")}) · Tiefe ${ms("depth")} (${rate("depth")})` +
    (app.cfg ? ` · Arbeitsauflösung ${app.cfg.w} × ${app.cfg.h}` : "");

  // Unter MIN_FPS eine Stufe herunter. Erst nach 8 s auf derselben Stufe und gemittelt über 5 s,
  // damit kurze Einbrüche (Drehen, Kamera wechseln, erste Läufe von Segmentierung und Tiefe) nicht
  // schon umschalten. Und nur, wenn die Rechnung selbst zu langsam ist: Liefert die Kamera wenige
  // Bilder (z. B. bei wenig Licht), hilft eine kleinere Stufe nicht.
  const recent = app.fpsHistory.slice(-5);
  const avg = recent.reduce((a, b) => a + b, 0) / recent.length;
  const settled = app.autoQuality && recent.length === 5 && now - app.levelChangedAt > 8000;
  const lower = app.level < LEVELS.length - 1;
  const computeBound = app.stats.rvm.ms > 800 / MIN_FPS;
  if (settled && lower && computeBound && avg < MIN_FPS) {
    app.floorLevel = Math.max(app.floorLevel ?? 0, app.level + 1); // diese Stufe war zu viel
    setLevel(app.level + 1);
    return;
  }
  // Deutlich Luft: eine Stufe hinauf, wenn RVM dort geschätzt im Budget bleibt. Nie zurück auf eine
  // Stufe, von der wir wegen Langsamkeit herunter mussten, sonst pendelt es hin und her.
  const higher = app.level > (app.floorLevel ?? 0);
  if (settled && higher && app.scaleRvm && avg >= MIN_FPS * 1.3) {
    const next = app.scaleRvm(app.stats.rvm.ms, app.level, app.level - 1);
    if (next <= RVM_BUDGET_MS) setLevel(app.level - 1);
  }
}

async function copyStats() {
  const avg = app.fpsHistory.length ? app.fpsHistory.reduce((a, b) => a + b, 0) / app.fpsHistory.length : 0;
  const w = app.warmup;
  const text = [
    "Cinematic Portrait Web-Demo: Messwerte",
    `Datum: ${new Date().toLocaleString("de-DE")}`,
    `Gerät/Browser: ${navigator.userAgent}`,
    `Grafikchip: ${app.gpuName || "kein WebGPU"}`,
    `Rechenweg: ${el.placement.textContent}`,
    w
      ? `Start: Messung ${num(w.seconds, 1)} s, RVM minimal ${Math.round(w.smallMs)} ms, leicht ${Math.round(w.probeMs)} ms, ` +
        `gewählt „${LEVELS[w.level].name}“ (geschätzt ${Math.round(w.estimate)} ms, gemessen ${Math.round(w.rvmMs)} ms)`
      : "Start: –",
    `Qualität: ${LEVELS[app.level].name} (${app.autoQuality ? "automatisch" : "von Hand"}), Arbeitsauflösung ${app.cfg?.w} × ${app.cfg?.h}`,
    `FPS (Mittel der letzten ${app.fpsHistory.length} s): ${num(avg, 1)}, Kamerabild vorbereiten ${Math.round(app.captureMs ?? 0)} ms`,
    `Rechenzeit: RVM ${Math.round(app.stats.rvm.ms)} ms, Segmentierung ${Math.round(app.stats.seg.ms)} ms, Tiefe ${Math.round(app.stats.depth.ms)} ms`,
  ].join("\n");
  try {
    await navigator.clipboard.writeText(text);
    toast("Messwerte kopiert.", 2500);
  } catch {
    el.stats.textContent = text;
    toast("Kopieren ging nicht, die Werte stehen unten im Panel.", 4000);
  }
}

// ---------------------------------------------------------------- Kamera wechseln

async function switchCamera() {
  if (app.switching) return;
  if (TEST) {
    toast("Im Testmodus gibt es nur das Testbild.", 3000);
    return;
  }
  app.switching = true;
  el.switchBtn.disabled = true;
  const oldId = app.stream?.getVideoTracks()[0]?.getSettings?.().deviceId;
  const next = app.facing === "environment" ? "user" : "environment";
  stopCamera(app.stream);
  try {
    const camera = await openCamera(el.video, next);
    const newId = camera.stream.getVideoTracks()[0]?.getSettings?.().deviceId;
    if (oldId && newId === oldId) {
      toast("Nur eine Kamera gefunden.", 3000);
      camera.facing = app.facing;
    }
    setCamera(camera);
  } catch (e) {
    toast(cameraText(e));
    try {
      setCamera(await openCamera(el.video, app.facing));
    } catch (e2) {
      toast(cameraText(e2), 10000);
    }
  }
  app.switching = false;
  el.switchBtn.disabled = false;
}

// ---------------------------------------------------------------- Pausieren und Fortsetzen
//
// Verlässt man den Browser, pausieren oder beenden Handys die Kamera, und der Browser darf den
// Grafikkontext verwerfen. Deshalb: beim Verlassen Kamera bewusst schließen (das Kamera-Lämpchen geht
// aus), beim Zurückkommen neu öffnen und nahtlos weitermachen. Klappt das nicht innerhalb weniger
// Sekunden, zurück auf den Startbildschirm; "Kamera starten" macht dann ohne Download weiter.

function onHidden() {
  if (!app.live) return;
  app.paused = true;
  stopCamera(app.stream);
  app.stream = null;
}

function onVisible() {
  if (app.live && !document.hidden) resume();
}

/** Wartet, bis das Video wieder neue Bilder liefert (höchstens ms). */
function waitForFrame(ms) {
  return new Promise((resolve) => {
    const start = el.video.currentTime;
    let done = false;
    const end = (ok) => {
      if (done) return;
      done = true;
      clearInterval(poll);
      resolve(ok);
    };
    if ("requestVideoFrameCallback" in el.video) el.video.requestVideoFrameCallback(() => end(true));
    const poll = setInterval(() => {
      if (el.video.readyState >= 2 && el.video.currentTime !== start) end(true);
    }, 100);
    setTimeout(() => end(false), ms);
  });
}

async function reopenCamera() {
  if (app.failNextResume) {
    app.failNextResume = false;
    throw new Error("Test: Kamera lässt sich nicht öffnen");
  }
  const track = app.stream?.getVideoTracks()[0];
  if (track && track.readyState === "live" && !track.muted) {
    await el.video.play(); // Kamera lief noch, nur das Video stand
    return;
  }
  stopCamera(app.stream);
  setCamera(TEST ? await openTestCamera(el.video) : await openCamera(el.video, app.facing));
}

async function resume() {
  if (!app.live || app.resuming || app.switching) return;
  app.resuming = true;
  app.paused = true;
  try {
    await withTimeout(reopenCamera(), 8000);
    if (!(await waitForFrame(4000))) throw new Error("Kamera liefert kein Bild");
    if (app.glLost) {
      await sleep(1000); // der Browser stellt den Grafikkontext meist kurz danach wieder her
      if (app.glLost) recreateCanvas();
    }
    goLive();
  } catch (e) {
    console.warn("Fortsetzen nicht möglich:", e);
    backToStart();
  } finally {
    app.resuming = false;
  }
}

/** Zurück auf den Startbildschirm; die Modelle bleiben geladen. */
function backToStart() {
  app.live = false;
  app.paused = true;
  stopCamera(app.stream);
  app.stream = null;
  el.live.hidden = true;
  el.start.hidden = false;
  el.progress.hidden = true;
  el.startBtn.textContent = "Kamera starten";
  el.startBtn.disabled = false;
  showMsg("Die Kamera war unterbrochen. Tippe auf „Kamera starten“, dann geht es ohne neuen Download weiter.", true);
}

// Grafikkontext verloren (kommt auf Handys im Hintergrund vor): neu aufbauen
function watchContext(canvas) {
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    app.glLost = true;
  });
  canvas.addEventListener("webglcontextrestored", () => {
    app.renderer = new Renderer(canvas);
    if (app.bgSource) app.renderer.uploadBackground(app.bgSource);
    app.segReady = false; // Masken waren im verlorenen Kontext
    app.cfg = null;
    app.glLost = false;
    wakeLoop();
  });
}

/** Neue Zeichenfläche, falls der alte Grafikkontext nicht wiederkommt. */
function recreateCanvas() {
  const fresh = el.view.cloneNode(false);
  el.view.replaceWith(fresh);
  el.view = fresh;
  watchContext(fresh);
  app.renderer = new Renderer(fresh);
  if (app.bgSource) app.renderer.uploadBackground(app.bgSource);
  app.segReady = false;
  app.cfg = null;
  app.glLost = false;
}

watchContext(el.view);
document.addEventListener("visibilitychange", () => (document.hidden ? onHidden() : onVisible()));
window.addEventListener("pagehide", onHidden);
window.addEventListener("pageshow", (e) => e.persisted && onVisible());
// Nur im Testmodus: Hintergrund und Fehler beim Wiederöffnen nachstellen
if (TEST) window.__demo = { hide: onHidden, show: resume, failNextResume: () => (app.failNextResume = true) };

// ---------------------------------------------------------------- Hintergrundbild

/** Eingebaute Hintergründe, direkt gezeichnet (keine Bilddateien, keine Lizenzfragen). */
function makeBackground(kind) {
  const c = document.createElement("canvas");
  c.width = 1280;
  c.height = 720;
  const ctx = c.getContext("2d");
  if (kind === "studio") {
    const g = ctx.createRadialGradient(640, 300, 40, 640, 360, 820);
    g.addColorStop(0, "#5b6f86");
    g.addColorStop(0.45, "#2b3644");
    g.addColorStop(1, "#0b0e13");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 1280, 720);
  } else {
    // Abendrot: Fern-Blau oben, Nah-Orange unten, dazu weiche Lichter
    const g = ctx.createLinearGradient(0, 0, 0, 720);
    g.addColorStop(0, "#1d2a4f");
    g.addColorStop(0.55, "#c4461a");
    g.addColorStop(1, "#ff8c55");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 1280, 720);
    let seed = 7;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let i = 0; i < 28; i++) {
      const x = rnd() * 1280;
      const y = rnd() * 480;
      const r = 20 + rnd() * 60;
      const light = ctx.createRadialGradient(x, y, 0, x, y, r);
      light.addColorStop(0, "rgba(255, 220, 180, 0.45)");
      light.addColorStop(1, "rgba(255, 220, 180, 0)");
      ctx.fillStyle = light;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  return c;
}

/** Eigenes Foto: wird nur hier im Browser gelesen und auf höchstens 1280 px verkleinert. */
async function loadOwnImage(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, 1280 / Math.max(bitmap.width, bitmap.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(bitmap.width * scale));
  c.height = Math.max(1, Math.round(bitmap.height * scale));
  c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
  bitmap.close?.();
  return c;
}

function useBackground(kind, source) {
  app.bgKind = kind;
  app.bgSource = source;
  params.bgMode = source ? 1 : 0;
  if (source) app.renderer?.uploadBackground(source);
  for (const b of document.querySelectorAll("[data-bg]")) b.setAttribute("aria-pressed", String(b.dataset.bg === kind));
  // Die Stärke der Unschärfe wirkt nur auf den unscharfen Hintergrund
  el.blur.disabled = params.bgMode === 1;
  el.blurRow.classList.toggle("off", params.bgMode === 1);
  requestRender();
}

for (const b of document.querySelectorAll("[data-bg]")) {
  b.addEventListener("click", () => {
    const kind = b.dataset.bg;
    if (kind === "own") el.bgFile.click(); // weiter im change-Ereignis
    else useBackground(kind, kind === "blur" ? null : makeBackground(kind));
  });
}
el.bgFile.addEventListener("change", async () => {
  const file = el.bgFile.files?.[0];
  el.bgFile.value = "";
  if (!file) return;
  try {
    useBackground("own", await loadOwnImage(file));
  } catch (e) {
    console.warn(e);
    toast("Das Bild ließ sich nicht öffnen. Versuch ein JPG oder PNG.", 4000);
  }
});

// ---------------------------------------------------------------- Regler

function bindSlider(input, output, key, format) {
  const update = () => {
    params[key] = Number(input.value);
    output.textContent = format(params[key]);
    requestRender();
  };
  input.addEventListener("input", update);
  update();
}

function setView(name) {
  params.view = VIEWS[name];
  for (const b of document.querySelectorAll("[data-view]")) b.setAttribute("aria-pressed", String(b.dataset.view === name));
  el.legend.hidden = name !== "depth";
  requestRender();
}

// Startwerte der Regler = Werte der Python-App (config.yaml, gespiegelt in config.js)
el.thr.value = String(params.threshold);
el.wRvm.value = String(params.wRvm);
el.feather.value = String(params.feather);
el.blur.value = String(params.blurKernel);
bindSlider(el.thr, el.thrOut, "threshold", (v) => num(v));
bindSlider(el.wRvm, el.wRvmOut, "wRvm", (v) => num(v));
bindSlider(el.feather, el.featherOut, "feather", (v) => `${v} px`);
bindSlider(el.blur, el.blurOut, "blurKernel", (v) => String(v));
for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => setView(b.dataset.view));
for (const b of document.querySelectorAll("[data-quality]")) {
  b.addEventListener("click", () => {
    if (b.dataset.quality === "auto") {
      app.autoQuality = true;
      updateQualityUi();
    } else {
      app.autoQuality = false; // von Hand gewählt: nicht mehr automatisch umschalten
      setLevel(Number(b.dataset.quality));
    }
  });
}
updateQualityUi();
// Einstellungsknopf unten rechts: Regler auf- und zuklappen (startet zugeklappt)
el.settingsBtn.addEventListener("click", () => {
  const open = el.sheet.hidden;
  el.sheet.hidden = !open;
  el.settingsBtn.setAttribute("aria-expanded", String(open));
  el.settingsBtn.setAttribute("aria-label", open ? "Einstellungen schließen" : "Einstellungen öffnen");
});
el.switchBtn.addEventListener("click", switchCamera);
el.copyBtn.addEventListener("click", copyStats);
el.startBtn.addEventListener("click", start);
// Wie in der Python-App: h = Tiefe, m = Maske
document.addEventListener("keydown", (e) => {
  if (el.live.hidden || e.target instanceof HTMLInputElement) return;
  const current = Object.keys(VIEWS).find((k) => VIEWS[k] === params.view);
  if (e.key === "h") setView(current === "depth" ? "result" : "depth");
  if (e.key === "m") setView(current === "mask" ? "result" : "mask");
});

await ensureIsolation();
prepare();
