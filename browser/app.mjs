import { loadDetector } from './detector.mjs';
import { modelBase } from './model-source.mjs';

const at = id => document.getElementById(id);
const load = at('load'), status = at('status'), text = at('text'), redact = at('redact'), output = at('output');
const downloadCount = at('download-count');
// Total bytes of the seven model files consumed at the pinned revision (including the manifest).
// The broader download quoted in the hero also includes the WASM/JS/Python runtime.
const modelBytes = 865861727;
const mib = bytes => `${(bytes / (1024 ** 2)).toFixed(1)} MiB`;
let detector;

load.onclick = async () => {
  load.disabled = true;
  const downloaded = new Map();
  const showBytes = () => {
    const bytes = [...downloaded.values()].reduce((sum, count) => sum + count, 0);
    downloadCount.textContent = `${mib(bytes)} / ${mib(modelBytes)} of model files downloaded`;
  };
  showBytes();
  downloadCount.hidden = false;
  status.textContent = 'Starting local runtime…';
  try {
    // The Hub counts the standard config request. Local bundles need no request.
    if (modelBase.startsWith('https://')) {
      void fetch(`${modelBase}config.json`, {
        cache: 'no-cache', credentials: 'omit', referrerPolicy: 'no-referrer',
      }).catch(() => {});
    }
    detector = await loadDetector({
      onProgress: message => { status.textContent = message; },
      onDownload: (asset, bytes) => {
        downloaded.set(asset, bytes);
        showBytes();
      },
    });
    status.textContent = `Ready · ${detector.modelVersion}`;
    text.disabled = false;
    redact.disabled = false;
  } catch (error) {
    status.textContent = error.message;
    load.disabled = false;
  } finally {
    downloadCount.hidden = true;
  }
};

redact.onclick = async () => {
  redact.disabled = true;
  text.disabled = true;
  output.textContent = '';
  status.textContent = 'Running on this device…';
  try {
    output.textContent = await detector.redact(text.value);
    status.textContent = `Ready · ${detector.modelVersion}`;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    text.disabled = false;
    redact.disabled = false;
  }
};
