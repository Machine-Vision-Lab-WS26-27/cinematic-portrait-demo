// Kamerazugriff mit getUserMedia. Funktioniert nur in einem sicheren Kontext (https oder localhost).

export class CameraError extends Error {
  constructor(kind, cause) {
    super(kind);
    this.kind = kind; // insecure | unsupported | denied | notfound | busy | other
    this.cause = cause;
  }
}

function kindOf(e) {
  switch (e?.name) {
    case "NotAllowedError":
    case "SecurityError":
      return "denied";
    case "NotFoundError":
    case "OverconstrainedError":
      return "notfound";
    case "NotReadableError":
    case "AbortError":
      return "busy";
    default:
      return "other";
  }
}

/** Öffnet die Kamera (facing: "user" oder "environment") und spielt sie im <video> ab. */
export async function openCamera(video, facing) {
  if (!window.isSecureContext) throw new CameraError("insecure");
  if (!navigator.mediaDevices?.getUserMedia) throw new CameraError("unsupported");
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facing },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 30 },
      },
    });
  } catch (e) {
    throw new CameraError(kindOf(e), e);
  }
  try {
    await startVideo(video, stream);
  } catch (e) {
    stopCamera(stream);
    throw new CameraError("other", e);
  }
  const settings = stream.getVideoTracks()[0]?.getSettings?.() ?? {};
  return { stream, facing: settings.facingMode || facing };
}

const timeout = (ms, what) => new Promise((_, reject) => setTimeout(() => reject(new Error(what)), ms));

/** Stream ins <video> und abspielen; nicht endlos warten (Safari kann hier hängen bleiben). */
async function startVideo(video, stream) {
  video.srcObject = stream;
  video.muted = true; // stumm und inline: darf ohne weitere Nachfrage abspielen
  video.playsInline = true;
  await Promise.race([video.play(), timeout(5000, "Video startet nicht")]);
  if (!video.videoWidth) {
    await Promise.race([
      new Promise((resolve) => video.addEventListener("loadedmetadata", resolve, { once: true })),
      timeout(5000, "Kamera liefert kein Bild"),
    ]);
  }
}

/**
 * Testkamera für ?test in der Adresse: ein langsam schwenkendes Standbild aus web/testbild.jpg
 * (nicht im Repo, beliebiges Foto) oder ohne Datei ein gezeichnetes Bild. So lässt sich die
 * Pipeline auch an einem Rechner ohne Kamera prüfen.
 */
export async function openTestCamera(video) {
  const canvas = document.createElement("canvas");
  canvas.width = 1280;
  canvas.height = 720;
  const ctx = canvas.getContext("2d");
  const img = new Image();
  img.src = "testbild.jpg";
  const haveImage = await img.decode().then(() => true, () => false);
  const t0 = performance.now();
  const draw = () => {
    const t = (performance.now() - t0) / 1000;
    if (haveImage) {
      const scale = Math.max(1280 / img.width, 720 / img.height) * (1.08 + 0.04 * Math.sin(t * 0.7));
      const w = img.width * scale;
      const h = img.height * scale;
      ctx.drawImage(img, (1280 - w) / 2 + 30 * Math.sin(t * 0.5), (720 - h) / 2, w, h);
    } else {
      const g = ctx.createLinearGradient(0, 0, 1280, 720);
      g.addColorStop(0, "#80b2ef");
      g.addColorStop(1, "#2a64ad");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, 1280, 720);
      ctx.fillStyle = "#e2b892";
      ctx.beginPath();
      ctx.ellipse(640 + 120 * Math.sin(t), 330, 120, 150, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#2f4c5e";
      ctx.fillRect(440 + 120 * Math.sin(t), 480, 400, 240);
    }
    requestAnimationFrame(draw);
  };
  draw();
  const stream = canvas.captureStream(30);
  await startVideo(video, stream);
  return { stream, facing: "environment" };
}

export function stopCamera(stream) {
  for (const track of stream?.getTracks() ?? []) track.stop();
}

/** Wartet auf das nächste neue Kamerabild (requestVideoFrameCallback, sonst requestAnimationFrame). */
export class FrameClock {
  constructor(video) {
    this.video = video;
    this.seq = 0;
    this.waiters = [];
    this._tick = () => {
      this.seq++;
      const waiters = this.waiters;
      this.waiters = [];
      for (const resolve of waiters) resolve();
      this._schedule();
    };
    this._schedule();
  }
  _schedule() {
    if ("requestVideoFrameCallback" in this.video) this.video.requestVideoFrameCallback(this._tick);
    else requestAnimationFrame(this._tick);
  }
  /**
   * Sofort zurück, wenn seit `seq` schon ein neues Bild kam, sonst beim nächsten, spätestens nach
   * timeoutMs (dann unverändertes seq). So hängt niemand ewig, wenn die Kamera keine Bilder liefert.
   */
  async after(seq, timeoutMs = Infinity) {
    if (this.seq > seq) return this.seq;
    await new Promise((resolve) => {
      this.waiters.push(resolve);
      if (timeoutMs < Infinity) setTimeout(resolve, timeoutMs);
    });
    return this.seq;
  }
}
