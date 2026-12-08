import * as ort from './vendor/ort/ort.wasm.min.mjs';
import { loadPyodide } from './vendor/pyodide/pyodide.mjs';

const here = new URL('.', import.meta.url);
const manifestSha256 = 'f6e0287087765bf87c61ebf465a55cbd7269d49fe754db1a93d22e68019cbd82';
const modelFiles = ['encoder.onnx', 'encoder.onnx.data', 'heads.npz', 'spm.identity.model', 'prompt.json', 'prompt.multilingual.json'];
ort.env.wasm.wasmPaths = new URL('./vendor/ort/', here).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

async function read(path) {
  const response = await fetch(new URL(path, here), { credentials: 'omit', redirect: 'error' });
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
  return new Uint8Array(await response.arrayBuffer());
}

async function digest(bytes) {
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), n => n.toString(16).padStart(2, '0')).join('');
}

async function start(progress, modelRead) {
  if (typeof WebAssembly.Suspending !== 'function' || typeof WebAssembly.promising !== 'function') {
    throw new Error('This browser lacks WebAssembly JS Promise Integration. Try a recent desktop Chromium browser.');
  }
  if (!globalThis.crypto?.subtle) throw new Error('Serve this page over HTTPS or localhost.');
  const manifestBytes = await modelRead('manifest.json');
  if (await digest(manifestBytes) !== manifestSha256) throw new Error('Model manifest does not match the pinned v3.1 release.');
  const manifest = JSON.parse(new TextDecoder().decode(manifestBytes));
  async function verified(name) {
    if (!modelFiles.includes(name)) throw new Error('Unexpected model file.');
    progress(`Loading and verifying ${name}…`);
    const bytes = await modelRead(name);
    const spec = manifest.files[name];
    if (bytes.byteLength !== spec.sizeBytes || await digest(bytes) !== spec.sha256) {
      throw new Error(`Model integrity check failed: ${name}`);
    }
    return bytes;
  }
  const py = await loadPyodide({ indexURL: new URL('./vendor/pyodide/', here).href });
  progress('Loading local tokenizer and scoring runtime…');
  await py.loadPackage(['numpy', 'regex', 'sentencepiece'], { checkIntegrity: true });
  py.FS.mkdir('/model');
  py.FS.mkdir('/detars_pii');
  for (const name of ['heads.npz', 'spm.identity.model', 'prompt.json', 'prompt.multilingual.json']) {
    py.FS.writeFile(`/model/${name}`, await verified(name));
  }
  for (const name of ['__init__.py', '_bundle_config.py', '_runtime.py']) {
    py.FS.writeFile(`/detars_pii/${name}`, await read(`detars_pii/${name}`));
  }
  const encoder = await verified('encoder.onnx');
  let weights = await verified('encoder.onnx.data');
  progress('Initializing the local ONNX WASM encoder…');
  const session = await ort.InferenceSession.create(encoder, {
    executionProviders: ['wasm'], enableCpuMemArena: false, enableMemPattern: false,
    externalData: [{ path: 'encoder.onnx.data', data: weights }],
  });
  weights = null;
  const inputNames = ['attention_mask', 'input_ids', 'lora_gate', 'multilingual_gate'];
  if ([...session.inputNames].sort().join() !== inputNames.join() || session.outputNames.length !== 1) {
    throw new Error('Unexpected encoder inputs or outputs.');
  }
  py.registerJsModule('detars_ort', {
    encode: async (pyIds, gate, multilingualGate) => {
      const ids = BigInt64Array.from(pyIds.toJs(), BigInt);
      const mask = new BigInt64Array(ids.length).fill(1n);
      const shape = [1, ids.length];
      const feeds = {
        input_ids: new ort.Tensor('int64', ids, shape),
        attention_mask: new ort.Tensor('int64', mask, shape),
        lora_gate: new ort.Tensor('float32', [gate], []),
        multilingual_gate: new ort.Tensor('float32', [multilingualGate], []),
      };
      const result = await session.run(feeds);
      const output = result[session.outputNames[0]];
      try {
        if (output.type !== 'float32' || output.dims.length !== 3 || output.dims[0] !== 1 || output.dims[1] !== ids.length) {
          throw new Error('Unexpected encoder output tensor.');
        }
        return new Uint8Array(output.data.buffer, output.data.byteOffset, output.data.byteLength);
      } finally {
        output.dispose();
      }
    },
  });
  progress('Initializing local tokenizer and decoder…');
  py.runPython(`import sys\nsys.path.insert(0, '/')`);
  py.runPython(new TextDecoder().decode(await read('./browser_backend.py')));
  py.FS.unlink('/model/heads.npz');
  return {
    detect: py.globals.get('detect_json'),
    redact: py.globals.get('redact'),
    modelVersion: py.runPython('detector.model_version'),
  };
}

let queue = Promise.resolve();
let engine;
let pendingAsset;
self.onmessage = ({ data: { id, method, text, bytes, error } }) => {
  if (method === 'asset') {
    const waiting = pendingAsset;
    pendingAsset = undefined;
    if (error) waiting?.reject(new Error(error));
    else waiting?.resolve(new Uint8Array(bytes));
    return;
  }
  const emit = value => self.postMessage({ id, ...value });
  queue = queue.then(async () => {
    try {
      if (method === 'load') {
        engine ??= await start(progress => emit({ progress }), asset => new Promise((resolve, reject) => {
          pendingAsset = { resolve, reject };
          emit({ asset });
        }));
        emit({ result: engine.modelVersion });
        return;
      }
      if (!engine) throw new Error('Load the pinned release before running detection.');
      if (typeof text !== 'string') throw new TypeError('text must be a string');
      if (method !== 'detect' && method !== 'redact') throw new Error('Unsupported method.');
      const result = await engine[method].callPromising(text);
      emit({ result: method === 'detect' ? JSON.parse(result) : result });
    } catch (error) {
      // Do not include traceback or input text in errors sent to the page.
      emit({ error: method === 'load' ? String(error).split('\n')[0] : 'Local inference failed.' });
    }
  });
};
