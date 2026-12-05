// Downloads mit Fortschritt, Prüfsumme und Cache API: Ein zweiter Aufruf startet ohne Download.
// Die Liste der Dateien samt Größe und SHA-256 steht in models/manifest.json
// (erzeugt von scripts/export_onnx.py).

const CACHE_NAME = "cinematic-portrait-v1";

export class DownloadError extends Error {
  constructor(path, reason) {
    super(`${path}: ${reason}`);
    this.path = path;
    this.reason = reason;
  }
}

export async function loadManifest() {
  let resp;
  try {
    resp = await fetch("models/manifest.json", { cache: "no-cache" });
  } catch {
    throw new DownloadError("models/manifest.json", "keine Verbindung");
  }
  if (!resp.ok) throw new DownloadError("models/manifest.json", `HTTP ${resp.status}`);
  return (await resp.json()).files;
}

// Die Prüfsumme im Namen sorgt dafür, dass ein neues Modell nicht aus dem alten Cache kommt.
const versioned = (path, info) => `${path}?v=${info.sha256.slice(0, 16)}`;

async function openCache() {
  try {
    return "caches" in self ? await caches.open(CACHE_NAME) : null;
  } catch {
    return null; // z. B. privater Modus: dann eben ohne Cache
  }
}

/** Wie viele Bytes von `paths` schon im Cache liegen. */
export async function cachedBytes(files, paths) {
  const cache = await openCache();
  if (!cache) return 0;
  let sum = 0;
  for (const path of paths) {
    if (await cache.match(versioned(path, files[path]))) sum += files[path].bytes;
  }
  return sum;
}

async function readBody(resp, expected, onBytes) {
  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onBytes(buf.length);
    return buf;
  }
  const reader = resp.body.getReader();
  let out = new Uint8Array(expected);
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (n + value.length > out.length) {
      const bigger = new Uint8Array(Math.max(out.length * 2, n + value.length));
      bigger.set(out.subarray(0, n));
      out = bigger;
    }
    out.set(value, n);
    n += value.length;
    onBytes(n);
  }
  return n === out.length ? out : out.slice(0, n);
}

function hex(buffer) {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchOne(cache, path, info, onBytes) {
  const url = versioned(path, info);
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      if (buf.length === info.bytes) {
        onBytes(info.bytes);
        return { bytes: buf, cached: true };
      }
    }
  }
  let resp;
  try {
    resp = await fetch(url);
  } catch {
    throw new DownloadError(path, "keine Verbindung");
  }
  if (!resp.ok) throw new DownloadError(path, `HTTP ${resp.status}`);
  let buf;
  try {
    buf = await readBody(resp, info.bytes, onBytes);
  } catch {
    throw new DownloadError(path, "Verbindung abgebrochen");
  }
  if (buf.length !== info.bytes) throw new DownloadError(path, "unvollständig");
  if (self.crypto?.subtle && hex(await crypto.subtle.digest("SHA-256", buf)) !== info.sha256) {
    throw new DownloadError(path, "Prüfsumme stimmt nicht");
  }
  if (cache) {
    try {
      await cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (e) {
      console.warn("Cache voll oder nicht verfügbar:", e);
    }
  }
  return { bytes: buf, cached: false };
}

/**
 * Lädt alle `paths` parallel. onProgress(geladen, gesamt) in Bytes.
 * Ergebnis: { [path]: Uint8Array }
 */
export async function fetchFiles(files, paths, onProgress) {
  const cache = await openCache();
  const total = paths.reduce((s, p) => s + files[p].bytes, 0);
  const done = Object.fromEntries(paths.map((p) => [p, 0]));
  const report = () => onProgress(Object.values(done).reduce((a, b) => a + b, 0), total);
  const results = await Promise.all(
    paths.map((p) =>
      fetchOne(cache, p, files[p], (n) => {
        done[p] = n;
        report();
      }),
    ),
  );
  if (cache) {
    // Alte Modellversionen aufräumen
    const keep = new Set(paths.map((p) => new URL(versioned(p, files[p]), location.href).href));
    for (const req of await cache.keys()) if (!keep.has(req.url)) await cache.delete(req);
  }
  // .gz-Dateien selbst entpacken (Server liefern sie nicht verlässlich komprimiert aus)
  const bytes = {};
  for (const [i, p] of paths.entries()) {
    bytes[p] = p.endsWith(".gz") ? await gunzip(results[i].bytes, p) : results[i].bytes;
  }
  return { bytes, fromCache: results.every((r) => r.cached) };
}

async function gunzip(data, path) {
  if (!("DecompressionStream" in self)) throw new DownloadError(path, "Browser zu alt zum Entpacken");
  const stream = new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
