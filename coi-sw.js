// Service Worker für Cross-Origin-Isolation.
//
// WebAssembly darf nur mehrere Prozessorkerne nutzen (SharedArrayBuffer), wenn die Seite die Header
// Cross-Origin-Opener-Policy und Cross-Origin-Embedder-Policy mitbringt. GitHub Pages kann keine
// eigenen Header setzen, deshalb fügt dieser Service Worker sie jeder Antwort der eigenen Seite hinzu.
// Er speichert nichts und lädt nichts von anderen Servern, er reicht die Antworten nur durch.

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (new URL(request.url).origin !== self.location.origin) return;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
  event.respondWith(
    fetch(request).then((response) => {
      if (response.status === 0) return response;
      const headers = new Headers(response.headers);
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      headers.set("Cross-Origin-Resource-Policy", "same-origin");
      return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
    }),
  );
});
