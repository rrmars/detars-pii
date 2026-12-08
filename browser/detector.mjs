import { modelBase } from './model-source.mjs';
import { readModelAsset } from './read-model.mjs';

const files = new Set(['manifest.json', 'encoder.onnx', 'encoder.onnx.data', 'heads.npz', 'spm.identity.model', 'prompt.json', 'prompt.multilingual.json']);

/** Create an isolated WASM detector. Offsets are Unicode code points. */
export async function loadDetector({ onProgress = () => {}, onDownload = () => {} } = {}) {
  const reportDownload = (asset, bytes) => {
    // Presentation must not affect transfer, verification, or retry behavior.
    try { onDownload(asset, bytes); } catch { /* ignore observer errors */ }
  };
  const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
  const pending = new Map();
  let closed = false;
  let id = 0;
  const assets = new AbortController();
  function close(message = 'Detector is closed.') {
    if (closed) return;
    closed = true;
    assets.abort();
    worker.terminate();
    for (const { reject } of pending.values()) reject(new Error(message));
    pending.clear();
  }
  worker.onmessage = async ({ data: { id, progress, error, result, asset } }) => {
    const item = pending.get(id);
    if (!item) return;
    if (asset) {
      try {
        if (!files.has(asset)) throw new Error('Unexpected model asset.');
        const bytes = await readModelAsset(new URL(modelBase, import.meta.url), asset, assets.signal, (done, total) => {
          onProgress(`Downloading ${asset} in parts: ${Math.floor(100 * done / total)}%`);
          reportDownload(asset, done);
        });
        if (!closed) {
          reportDownload(asset, bytes.byteLength);
          worker.postMessage({ method: 'asset', bytes }, [bytes]);
        }
      } catch {
        if (!closed) worker.postMessage({ method: 'asset', error: `Could not download model asset: ${asset}. Check your network and retry.` });
      }
      return;
    }
    if (progress) {
      onProgress(progress);
      return;
    }
    pending.delete(id);
    if (error) item.reject(new Error(error));
    else item.resolve(result);
  };
  worker.onerror = () => close('Local detector worker failed to start or ran out of resources.');
  worker.onmessageerror = () => close('Could not read local detector worker response.');
  const call = (method, text) => new Promise((resolve, reject) => {
    if (closed) {
      reject(new Error('Detector is closed.'));
      return;
    }
    if (method !== 'load' && typeof text !== 'string') {
      reject(new TypeError('text must be a string'));
      return;
    }
    const requestId = ++id;
    pending.set(requestId, { resolve, reject });
    worker.postMessage({ id: requestId, method, text });
  });
  try {
    const modelVersion = await call('load');
    return { modelVersion, detect: text => call('detect', text), redact: text => call('redact', text), close };
  } catch (error) {
    close();
    throw error;
  }
}
