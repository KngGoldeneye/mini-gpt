// Lets the page work offline. The page's own files are cached on the first visit. Each model and
// the search index are cached the first time they are used, so a visitor only downloads what they
// try. Other websites (fonts, live Wikipedia) always go to the network.
//
// If a file under web/ changes but keeps its name, bump CACHE so visitors get the new copy.
const CACHE = "mini-gpt-v1";
const SHELL = ["./", "index.html", "web/app.js", "web/gpt.js", "web/models.js", "web/tools.js", "web/style.css"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== "GET" || url.origin !== self.location.origin) return;
  if (req.mode === "navigate") { e.respondWith(networkFirst(req, "index.html")); return; }
  if (/\/web\/.*\.(bin|gz|json)$/.test(url.pathname)) { e.respondWith(cacheFirst(req)); return; }
  e.respondWith(networkFirst(req));
});

// Model weights and search data are large and don't change under the same name: use the copy we have.
async function cacheFirst(req) {
  const cache = await caches.open(CACHE);
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok && res.status === 200) cache.put(req, res.clone());
  return res;
}

// Pages and scripts: the network when we can reach it, otherwise the saved copy.
async function networkFirst(req, fallback) {
  const cache = await caches.open(CACHE);
  try {
    const res = await fetch(req);
    if (res.ok && res.status === 200) cache.put(req, res.clone());
    return res;
  } catch {
    return (await cache.match(req)) || (fallback ? await cache.match(fallback) : undefined) || Response.error();
  }
}
