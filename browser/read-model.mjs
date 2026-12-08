const LARGE = new Map([['heads.npz', 116755310], ['encoder.onnx.data', 743882752]]);
const CHUNK = 2 * 1024 * 1024;
const CONCURRENCY = 3;
const ATTEMPTS = 3;
const baseOptions = { credentials: 'omit', redirect: 'follow', referrerPolicy: 'no-referrer' };

async function full(url, signal) {
  const response = await fetch(url, { ...baseOptions, signal });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.arrayBuffer();
}

async function ranged(url, size, signal, onProgress) {
  const dest = new Uint8Array(size);
  let next = 0, complete = 0;
  const failed = new AbortController();
  const outer = AbortSignal.any([signal, failed.signal]);
  async function pump() {
    while (next < size && !outer.aborted) {
      const start = next;
      next += CHUNK;
      const end = Math.min(next, size) - 1;
      let ok = false;
      for (let attempt = 0; attempt < ATTEMPTS && !outer.aborted; attempt++) {
        try {
          const response = await fetch(url, {
            ...baseOptions, signal: AbortSignal.any([outer, AbortSignal.timeout(30000)]),
            headers: { Range: `bytes=${start}-${end}` },
          });
          if (response.status !== 206 || response.headers.get('content-range') !== `bytes ${start}-${end}/${size}`) {
            await response.body?.cancel();
            throw new Error('Server did not return the requested file range.');
          }
          const bytes = new Uint8Array(await response.arrayBuffer());
          if (bytes.length !== end - start + 1) throw new Error('Incomplete file range.');
          dest.set(bytes, start);
          complete += bytes.length;
          onProgress(complete, size);
          ok = true;
          break;
        } catch (error) {
          if (attempt + 1 === ATTEMPTS) throw error;
          if (!outer.aborted) await new Promise(resolve => setTimeout(resolve, 250 * (attempt + 1)));
        }
      }
      if (!ok) throw outer.reason;
    }
  }
  try {
    await Promise.all(Array.from({ length: CONCURRENCY }, pump));
    outer.throwIfAborted();
    if (complete !== size) throw new Error('Incomplete model file.');
    return dest.buffer;
  } catch (error) {
    failed.abort();
    throw error;
  }
}

export async function readModelAsset(base, name, signal, onProgress) {
  const url = new URL(name, base);
  const size = LARGE.get(name);
  if (!size || base.origin === globalThis.location.origin) return full(url, signal);
  try {
    // If the direct transfer stalls or fails, resume via bounded independent
    // range requests. The worker SHA-256 checks the entire assembled file.
    const bytes = await full(url, AbortSignal.any([signal, AbortSignal.timeout(45000)]));
    if (bytes.byteLength !== size) throw new Error('Incomplete model file.');
    return bytes;
  } catch {
    signal.throwIfAborted();
    onProgress(0, size);
    return ranged(url, size, signal, onProgress);
  }
}
