# DeTars PII 3.1 — browser-local detector

The browser runs the same pinned production encoder, external weights, tokenizer, heads, and dual-route decoder as the native Python edition. ONNX Runtime Web executes the encoder on CPU via WASM; Pyodide executes the Python tokenization and decoding in the same Web Worker. There is no inference API, telemetry, or remote processing of input text. The demo does not persist your input or results. Always review output before sharing it.

## Build and serve

Run from `browser/` with Node.js, npm, and Python 3.11 or newer. The `python/` directory must be its sibling. The committed `site/` is the hosted build: it loads the pinned model from Hugging Face only after you press **Load model**. Serve that directory over HTTPS or localhost with JavaScript and WebAssembly MIME types. For a local preview of the committed site, run `python3 -m http.server --bind 127.0.0.1 --directory site 7860`.

```sh
npm ci --ignore-scripts
python3 prepare.py --bundle /path/to/verified/model-folder
python3 serve.py
```

Open `http://127.0.0.1:7860/`. Omit `--bundle` to fetch the model at build time from the pinned public Hugging Face commit. For a self-hosted production deployment, serve the generated `site/` over HTTPS; serve `.mjs` as JavaScript and `.wasm` as `application/wasm`. The local build has no external fetches at page load. Keep the same-origin policy on the Worker script responses if your host supports custom headers.

To create a **Hugging Face Static Space** payload without re-uploading model weights:

```sh
python3 prepare.py --hosted --space --output /path/to/space-checkout
```

Publish the generated files at the Space repository root. Pressing **Load model** fetches runtime assets and the exact model from its pinned repository; the browser verifies the manifest and all required model artifacts before initialization. Use the Space’s direct app origin if its embedded preview has trouble allocating memory. For fully offline startup, use the locally bundled site above; the hosted edition needs network access when loading the model.

Both builds require WebAssembly JS Promise Integration and WASM SIMD; use a recent desktop Chromium browser. The browser must load about 857 MiB before detection, and initialization and long inputs are CPU- and memory-intensive. The browser clears model memory when the tab or worker closes; refreshing or reopening may load the model again. WebGPU, mobile, and non-Chromium engines are not validated.

## npm package source

`detector.mjs` is the browser entry point; `site/` contains the self-contained static package assets, with pinned model weights fetched separately. To create an npm tarball locally, run `npm pack ./site` from `browser/`. Serve the extracted package directory intact rather than moving individual modules, WebAssembly or worker assets.

## JavaScript API

```js
import { loadDetector } from './detector.mjs';

const detector = await loadDetector({ onProgress: console.log });
try {
  const spans = await detector.detect(input);
  const redacted = await detector.redact(input);
} finally {
  detector.close();
}
```

Each detection is `{start, end, label, category, score}`; the end is exclusive and both offsets are Unicode code-point indices, **not** JavaScript UTF-16 code-unit indices. For a code-point slice, use `Array.from(input).slice(start, end).join('')`. `detector.modelVersion` identifies the pin. Both inference methods return promises. `redact` reproduces the native Python category-masking policy.

## Smoke test

Generate an independent synthetic reference with the native Python runtime and the complete pinned bundle, then run a real Chromium session against the generated site. The test switches the browser offline after model initialization, compares structured spans and redaction, checks score differences, and asserts there are no network requests during inference.

```sh
python3 -m pip install ../python
python3 test/reference.py /path/to/verified/model-folder > /tmp/detars-pii-reference.json
npx playwright install chromium
npm run smoke -- /tmp/detars-pii-reference.json
HOSTED=1 SITE_PATH=/path/to/space-checkout npm run smoke -- /tmp/detars-pii-reference.json
```

Set `CHROME_PATH` to use an existing Chromium executable. Smoke results are not a model-quality benchmark or a guarantee of parity on other inputs, Unicode versions, or browsers.
