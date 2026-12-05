// Startseite, Hauptschleife und Regler. Die Schleife folgt pipeline.run der Python-App:
// RVM in jedem Bild, Segmentierung jedes 2., Tiefe jedes 3. Bild. Zusätzlich gilt: Rechnet ein
// Modell noch, bleibt sein letztes Ergebnis stehen. Angezeigt wird immer das Bild, das RVM gerade
// gerechnet hat, damit Kante und Bild zusammenpassen.

import { MIN_FPS, MODEL_FILES, MODES, ORT_FILES, PY, fitSize } from "./config.js";
import { cachedBytes, fetchFiles, loadManifest } from "./loader.js";
import { ModelHost, hasWebGPU } from "./models.js";
import { WorkerHost } from "./worker-host.js";
import { FrameClock, openCamera, openTestCamera, stopCamera } from "./camera.js";
import { Renderer, VIEWS } from "./renderer.js";

// ?test: Testbild statt Kamera, ?backend=wasm: WebGPU absichtlich nicht nutzen
const QUERY = new URLSearchParams(location.search);
const TEST = QUERY.has("test");
const FORCE_WASM = QUERY.get("backend") === "wasm";

const $ = (id) => document.getElementById(id);
const el = Object.fromEntries(
  [
    "start", "startBtn", "progress", "progressFill", "progressText", "downloadInfo", "backendInfo",
    "startMsg", "live", "video", "view", "fps", "backendPill", "lightPill", "toast", "sheet",
    "sheetToggle", "legend", "thr", "thrOut", "wRvm", "wRvmOut", "feather", "featherOut", "blur",
    "blurOut", "switchBtn", "lightBtn", "copyBtn", "stats", "placement",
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
};

const app = {
  gpu: false,
  manifest: null,
  paths: [],
  downloads: null,
  stream: null,
  facing: "user",
  renderer: null,
  hosts: [],
  placement: null,
  backends: {},
  cfg: null,
  light: false,
  autoLight: true,
  lightChangedAt: 0,
  switching: false,
  haveFrame: false,
  busy: { seg: false, depth: false },
  stats: { rvm: { n: 0, ms: 0 }, seg: { n: 0, ms: 0 }, depth: { n: 0, ms: 0 } },
  rates: { rvm: 0, seg: 0, depth: 0 },
  fpsHistory: [],
  lastStats: 0,
  errors: { rvm: 0, seg: 0, depth: 0 },
};

// Zwischenablagen für die Modelleingaben: Kamerabild in Arbeitsauflösung, daraus verkleinert
// die Eingaben für Segmentierung und Tiefe.
const canvases = Object.fromEntries(
  ["frame", "seg", "depth"].map((name) => {
    const c = document.createElement("canvas");
    return [name, { canvas: c, ctx: c.getContext("2d", { willReadFrequently: true }) }];
  }),
);

function showMsg(text) {
  el.startMsg.textContent = text;
  el.startMsg.hidden = false;
}

let toastTimer = 0;
function toast(text, ms = 5000) {
  el.toast.textContent = text;
  el.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.toast.hidden = true), ms);
}

const cameraText = (e) => CAMERA_TEXT[e?.kind] || CAMERA_TEXT.other;
const downloadText = (e) =>
  `Download fehlgeschlagen (${e?.path ?? "?"}: ${e?.reason ?? e?.message ?? e}). ` +
  "Prüfe die Verbindung und tippe auf „Erneut versuchen“. Schon geladene Teile bleiben gespeichert.";

// ---------------------------------------------------------------- Start

/**
 * Mehrere Prozessorkerne für WebAssembly. Das geht nur mit Cross-Origin-Isolation, die Header dafür
 * setzt coi-sw.js. Beim allerersten Aufruf ist der Service Worker noch nicht aktiv, dann lädt die
 * Seite einmal neu. Klappt es nicht (z. B. ohne Service Worker im privaten Modus), läuft die Demo
 * mit einem Kern weiter. ?singlethread schaltet das zum Vergleichen ab.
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

/** Prozessor-Threads für onnxruntime im Haupt-Thread und im Worker. */
function threadCounts() {
  if (!self.crossOriginIsolated || QUERY.has("singlethread")) return { main: 1, worker: 1 };
  const cores = navigator.hardwareConcurrency || 2;
  const main = Math.max(1, Math.min(4, Math.floor(cores / 2)));
  return { main, worker: Math.max(1, Math.min(4, cores - main - 1)) };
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
  app.gpu = !FORCE_WASM && (await hasWebGPU());
  app.gpuName = app.gpu ? await describeGpu() : "";
  el.backendInfo.textContent = app.gpu
    ? "Rechnet mit WebGPU auf dem Grafikchip."
    : "WebGPU fehlt in diesem Browser. Die Demo läuft trotzdem, mit WebAssembly, aber langsamer.";
  el.backendInfo.classList.toggle("warn", !app.gpu);

  const ortFiles = ORT_FILES[app.gpu ? "webgpu" : "wasm"];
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
    await setupModels(files.bytes);
    app.renderer = new Renderer(el.view);
    el.progressText.textContent = "Grafikchip wird eingerichtet, das dauert ein paar Sekunden …";
    await warmUp();
  } catch (e) {
    console.error(e);
    stopCamera(camera.stream);
    showMsg("Die Modelle ließen sich auf diesem Gerät nicht starten: " + (e?.message ?? e));
    return;
  }
  el.start.hidden = true;
  el.live.hidden = false;
  app.lastStats = performance.now();
  setInterval(updateStats, 1000);
  if (app.warmup.light) toast(`Dieses Gerät schafft keine ${MIN_FPS} FPS in voller Größe: Leicht-Modus ist an.`);
  loop();
}

function withTimeout(promise, ms) {
  return Promise.race([promise, new Promise((_, reject) => setTimeout(() => reject(new Error("Zeitüberschreitung")), ms))]);
}

/**
 * Wo rechnet welches Modell? RVM immer im Haupt-Thread (sein Ergebnis bestimmt das angezeigte Bild).
 * Segmentierung und Tiefe in einem Worker, wenn er dasselbe Backend bekommt wie der Haupt-Thread:
 * Dann blockiert die langsame Tiefe das Matting nicht. Ohne WebGPU rechnet so außerdem ein zweiter
 * Prozessorkern mit.
 */
async function setupModels(bytes) {
  const ortFiles = ORT_FILES[app.gpu ? "webgpu" : "wasm"];
  const wasmBinary = bytes[ortFiles.wasm];
  const args = { modulePath: ortFiles.module, wasmBinary, preferGpu: app.gpu };
  app.threads = threadCounts();
  const main = new ModelHost();
  const mainBackend = await main.init({ ...args, numThreads: app.threads.main });

  let worker = null;
  try {
    worker = new WorkerHost();
    const workerBackend = await withTimeout(worker.init({ ...args, numThreads: app.threads.worker }), 30000);
    if (workerBackend !== mainBackend) throw new Error(`Worker hat nur ${workerBackend}`);
  } catch (e) {
    console.warn("Alle Modelle im Haupt-Thread:", e);
    worker?.terminate();
    worker = null;
  }
  app.placement = { rvm: main, seg: worker ?? main, depth: worker ?? main };
  app.hosts = worker ? [main, worker] : [main];
  for (const name of ["rvm", "seg", "depth"]) {
    app.backends[name] = await app.placement[name].load(name, bytes[MODEL_FILES[name]]);
  }
  const where = (name) => BACKEND[app.backends[name]] + (app.placement[name] === worker ? " im Worker" : "");
  el.placement.textContent =
    `RVM: ${where("rvm")} · Segmentierung: ${where("seg")} · Tiefe: ${where("depth")} · ` +
    `Prozessor-Threads: ${app.threads.main}${worker ? ` + ${app.threads.worker} im Worker` : ""}`;
  const allGpu = Object.values(app.backends).every((b) => b === "webgpu");
  el.backendPill.textContent = allGpu ? "WebGPU" : app.backends.rvm === "webgpu" ? "WebGPU + WASM" : "WebAssembly";
  if (!app.gpu) toast("WebGPU fehlt: Die Demo läuft, aber langsamer.", 6000);
}

/**
 * Jedes Modell vor dem Live-Bild mit den echten Größen rechnen lassen. WebGPU übersetzt beim ersten
 * Lauf je Eingabegröße seine Shader, das dauert auf Handys Sekunden. Ohne Aufwärmen fiele das in die
 * ersten Live-Sekunden: Die Bildrate wirkte viel zu niedrig, der Leicht-Modus schaltete ein, und mit
 * seinen neuen Größen würde alles ein zweites Mal übersetzt.
 * Danach steht der Modus fest: Schafft das Gerät geschätzt keine MIN_FPS, startet gleich der
 * Leicht-Modus, der ebenfalls aufgewärmt wird.
 */
async function warmUp() {
  const t0 = performance.now();
  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  const p = app.placement;
  const blank = (w, h) => new Uint8ClampedArray(w * h * 4);
  // Zeit des letzten von n Läufen; die ersten übersetzen die Shader
  const timed = async (name, input, n) => {
    let ms = 0;
    for (let i = 0; i < n; i++) ms = (await p[name].run(name, input())).ms;
    return ms;
  };
  const runAll = async (cfg) => {
    // RVM: 1. Lauf mit Startzustand [1,1,1,1], 2. mit echtem Zustand (andere Formen), 3. gemessen
    const [rvm, seg, depth] = await Promise.all([
      timed("rvm", () => ({ rgba: blank(cfg.w, cfg.h), w: cfg.w, h: cfg.h, ratio: cfg.ratio }), 3),
      timed("seg", () => ({ rgba: blank(...cfg.seg), w: cfg.seg[0], h: cfg.seg[1] }), 2),
      timed("depth", () => ({ rgba: blank(...cfg.depth), w: cfg.depth[0], h: cfg.depth[1] }), 2),
    ]);
    await p.rvm.reset("rvm");
    // Mit Worker begrenzt nur RVM die Bildrate, sonst rechnen alle drei nacheinander
    const shared = p.seg === p.rvm;
    const frameMs = shared ? rvm + seg / cfg.segEvery + depth / cfg.depthEvery : rvm;
    return { rvm, seg, depth, fps: 1000 / frameMs };
  };
  let result = await runAll(sizesFor(vw, vh, false));
  if (result.fps < MIN_FPS) {
    setLight(true);
    el.progressText.textContent = "Dieses Gerät ist langsamer: Leicht-Modus wird vorbereitet …";
    result = await runAll(sizesFor(vw, vh, true));
  }
  app.warmup = { ...result, seconds: (performance.now() - t0) / 1000, light: app.light };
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

function setCamera({ stream, facing }) {
  app.stream = stream;
  app.facing = facing;
  params.mirror = facing !== "environment";
  el.video.classList.toggle("mirror", params.mirror);
  app.cfg = null;
}

// ---------------------------------------------------------------- Hauptschleife

/** Rechengrößen für ein Kamerabild vw × vh im normalen oder leichten Modus. */
function sizesFor(vw, vh, light) {
  const mode = MODES[light ? "light" : "normal"];
  const [w, h] = fitSize(vw, vh, mode.workLongSide, 2);
  return {
    key: `${vw}x${vh}:${light}`,
    w,
    h,
    seg: fitSize(vw, vh, mode.segLongSide, 32),
    depth: fitSize(vw, vh, mode.depthLongSide, 14),
    ratio: Math.min(1, mode.rvmInternalLongSide / Math.max(w, h)),
    segEvery: mode.segEvery,
    depthEvery: mode.depthEvery,
  };
}

/** Rechengrößen für das aktuelle Kamerabild; bei neuer Größe RVM-Zustand zurücksetzen. */
function configure() {
  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  if (!vw || !vh) return null;
  if (app.cfg?.key === `${vw}x${vh}:${app.light}`) return app.cfg;
  const cfg = sizesFor(vw, vh, app.light);
  const { w, h } = cfg;
  const set = (c, cw, ch) => {
    c.canvas.width = cw;
    c.canvas.height = ch;
  };
  set(canvases.frame, w, h);
  set(canvases.seg, ...cfg.seg);
  set(canvases.depth, ...cfg.depth);
  app.renderer.resize(w, h);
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

/** Segmentierung bzw. Tiefe anstoßen, ohne darauf zu warten. Läuft sie noch, wird nichts angestoßen. */
function schedule(name, [w, h]) {
  if (app.busy[name]) return;
  app.busy[name] = true;
  const { ctx } = canvases[name];
  ctx.drawImage(canvases.frame.canvas, 0, 0, w, h);
  const img = ctx.getImageData(0, 0, w, h);
  app.placement[name]
    .run(name, { rgba: img.data, w, h })
    .then((r) => {
      app.renderer.uploadMask(app.renderer[TEX[name]], r.data, r.w, r.h);
      note(name, r.ms);
      requestRender();
    }, (e) => modelError(name, e))
    .finally(() => (app.busy[name] = false));
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitVisible() {
  while (document.hidden) await new Promise((r) => document.addEventListener("visibilitychange", r, { once: true }));
}

async function loop() {
  const clock = new FrameClock(el.video);
  let seq = 0;
  let frameIndex = 0;
  for (;;) {
    if (document.hidden) {
      await waitVisible();
      // iOS beendet die Kamera oft im Hintergrund
      const track = app.stream?.getVideoTracks()[0];
      if (!TEST && (!track || track.readyState === "ended")) {
        try {
          setCamera(await openCamera(el.video, app.facing));
        } catch (e) {
          toast(cameraText(e), 10000);
        }
      }
      app.cfg = null;
      continue;
    }
    seq = await clock.after(seq);
    if (app.switching) continue;
    const cfg = configure();
    if (!cfg) continue;

    const { ctx } = canvases.frame;
    ctx.drawImage(el.video, 0, 0, cfg.w, cfg.h);
    const frame = ctx.getImageData(0, 0, cfg.w, cfg.h);
    const i = frameIndex++;

    const rvm = app.placement.rvm.run("rvm", { rgba: frame.data, w: cfg.w, h: cfg.h, ratio: cfg.ratio });
    if (i % cfg.segEvery === 0 || !app.stats.seg.n) schedule("seg", cfg.seg);
    if (i % cfg.depthEvery === 0) schedule("depth", cfg.depth);
    try {
      const r = await rvm;
      app.renderer.uploadFrame(frame);
      app.renderer.uploadMask(app.renderer.rvmTex, r.data, r.w, r.h);
      if (!app.haveFrame) {
        app.haveFrame = true;
        app.lightChangedAt = performance.now();
      }
      note("rvm", r.ms);
      requestRender();
    } catch (e) {
      modelError("rvm", e);
      await sleep(300);
    }
  }
}

let renderQueued = false;
function requestRender() {
  if (renderQueued || !app.haveFrame) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    app.renderer.render(params);
  });
}

// ---------------------------------------------------------------- Messwerte, Leicht-Modus

function updateStats() {
  const now = performance.now();
  const dt = (now - app.lastStats) / 1000;
  app.lastStats = now;
  for (const name of ["rvm", "seg", "depth"]) {
    app.rates[name] = app.stats[name].n / dt;
    app.stats[name].n = 0;
  }
  if (!app.haveFrame || document.hidden) return;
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

  // Unter MIN_FPS selbst nachregeln: Leicht-Modus (kleinere Auflösung, Tiefe seltener). Erst nach
  // 8 s im selben Modus und gemittelt über 5 s, damit kurze Einbrüche (Drehen, Kamera wechseln,
  // neue Shader für eine neue Größe) nicht schon umschalten.
  const recent = app.fpsHistory.slice(-5);
  const avg = recent.reduce((a, b) => a + b, 0) / recent.length;
  if (app.autoLight && !app.light && recent.length === 5 && now - app.lightChangedAt > 8000 && avg < MIN_FPS) {
    setLight(true);
    toast(`Unter ${MIN_FPS} FPS: Leicht-Modus ist an (kleinere Auflösung, Tiefe seltener).`);
  }
}

function setLight(on) {
  app.light = on;
  app.lightChangedAt = performance.now();
  app.fpsHistory = [];
  el.lightBtn.setAttribute("aria-pressed", String(on));
  el.lightPill.hidden = !on;
}

async function copyStats() {
  const avg = app.fpsHistory.length ? app.fpsHistory.reduce((a, b) => a + b, 0) / app.fpsHistory.length : 0;
  const text = [
    "Cinematic Portrait Web-Demo: Messwerte",
    `Datum: ${new Date().toLocaleString("de-DE")}`,
    `Gerät/Browser: ${navigator.userAgent}`,
    `Grafikchip: ${app.gpuName || "kein WebGPU"}`,
    `Backend: ${el.placement.textContent}`,
    app.warmup
      ? `Aufwärmen: ${num(app.warmup.seconds, 1)} s, danach RVM ${Math.round(app.warmup.rvm)} ms, ` +
        `Segmentierung ${Math.round(app.warmup.seg)} ms, Tiefe ${Math.round(app.warmup.depth)} ms, ` +
        `geschätzt ${num(app.warmup.fps, 1)} FPS${app.warmup.light ? ", Start im Leicht-Modus" : ""}`
      : "Aufwärmen: –",
    `Modus: ${app.light ? "Leicht" : "Normal"}, Arbeitsauflösung ${app.cfg?.w} × ${app.cfg?.h}`,
    `FPS (Mittel der letzten ${app.fpsHistory.length} s): ${num(avg, 1)}`,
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

bindSlider(el.thr, el.thrOut, "threshold", (v) => num(v));
bindSlider(el.wRvm, el.wRvmOut, "wRvm", (v) => num(v));
bindSlider(el.feather, el.featherOut, "feather", (v) => `${v} px`);
bindSlider(el.blur, el.blurOut, "blurKernel", (v) => String(v));
for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => setView(b.dataset.view));
el.sheetToggle.addEventListener("click", () => {
  const open = el.sheet.classList.toggle("collapsed") === false;
  el.sheetToggle.setAttribute("aria-expanded", String(open));
});
el.lightBtn.addEventListener("click", () => {
  const on = !app.light;
  if (!on) app.autoLight = false; // bewusst ausgeschaltet: nicht wieder automatisch einschalten
  setLight(on);
});
el.switchBtn.addEventListener("click", switchCamera);
el.copyBtn.addEventListener("click", copyStats);
el.startBtn.addEventListener("click", start);
await ensureIsolation();
// Wie in der Python-App: h = Tiefe, m = Maske
document.addEventListener("keydown", (e) => {
  if (el.live.hidden || e.target instanceof HTMLInputElement) return;
  const current = Object.keys(VIEWS).find((k) => VIEWS[k] === params.view);
  if (e.key === "h") setView(current === "depth" ? "result" : "depth");
  if (e.key === "m") setView(current === "mask" ? "result" : "mask");
});

prepare();
