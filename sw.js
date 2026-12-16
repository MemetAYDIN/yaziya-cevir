// Receives videos from the Android share menu and hands them to the page.
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method === 'POST' && url.pathname.endsWith('/share')) {
    e.respondWith((async () => {
      try {
        const form = await e.request.formData();
        const file = form.get('video');
        if (file && file.size) {
          const c = await caches.open('shared');
          await c.put('shared-video', new Response(file, { headers: { 'Content-Type': file.type || 'video/mp4', 'X-Name': encodeURIComponent(file.name || 'video') } }));
        }
      } catch (err) {}
      return Response.redirect(new URL('./?shared=1', self.registration.scope).href, 303);
    })());
  }
});
