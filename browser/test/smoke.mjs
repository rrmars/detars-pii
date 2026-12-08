import { strict as assert } from 'node:assert';
import { readFile, stat } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import { createServer } from 'node:http';
import { extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = resolve(process.env.SITE_PATH ?? fileURLToPath(new URL('../site', import.meta.url)));
const hosted = process.env.HOSTED === '1';
const mirror = process.env.MIRROR_PATH && resolve(process.env.MIRROR_PATH);
const forceRanges = process.env.FORCE_RANGES === '1';
if (mirror && !hosted) throw new Error('MIRROR_PATH requires HOSTED=1');
if (forceRanges && !mirror) throw new Error('FORCE_RANGES requires MIRROR_PATH');
const reference = JSON.parse(await readFile(process.argv[2], 'utf8'));
const types = new Map([['.html', 'text/html'], ['.mjs', 'text/javascript'], ['.css', 'text/css'], ['.wasm', 'application/wasm'], ['.json', 'application/json']]);
const csp = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; connect-src 'self'; object-src 'none'; form-action 'none'; base-uri 'none'; worker-src 'self'";
const requests = [];
const mirrorRequests = [];
const retries = new Map();
const remoteMirror = mirror && createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  const name = url.pathname.split('/').at(-1);
  if (req.method !== 'GET' || !/^[a-z0-9_.]+$/.test(name) || name === '..') return res.writeHead(403).end();
  try {
    const filename = resolve(mirror, name);
    const info = await stat(filename);
    mirrorRequests.push(name);
    if (url.pathname.includes('/resolve/')) {
      res.writeHead(302, { Location: '/blob/' + name, 'Access-Control-Allow-Origin': '*' }).end();
      return;
    }
    if (forceRanges && info.size > 100_000_000) {
      const match = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? '');
      if (!match) return res.writeHead(503, { 'Access-Control-Allow-Origin': '*' }).end();
      const [, rawStart, rawEnd] = match;
      const start = Number(rawStart), end = Number(rawEnd);
      if (start > end || end >= info.size || end - start + 1 > 2 * 1024 * 1024) return res.writeHead(416).end();
      const key = `${name}:${start}`;
      retries.set(key, (retries.get(key) ?? 0) + 1);
      const badRange = start === 0 && retries.get(key) === 1;
      res.writeHead(206, { 'Content-Length': end - start + 1, 'Content-Range': `bytes ${start}-${badRange ? end - 1 : end}/${info.size}`, 'Access-Control-Allow-Origin': '*', 'Access-Control-Expose-Headers': 'Content-Range' });
      createReadStream(filename, { start, end }).on('error', () => res.destroy()).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Length': info.size, 'Access-Control-Allow-Origin': '*' });
    createReadStream(filename).on('error', () => res.destroy()).pipe(res);
  } catch { res.writeHead(404).end(); }
});
if (mirror) await new Promise(resolve => remoteMirror.listen(0, '127.0.0.1', resolve));
const mirrorOrigin = mirror && `http://127.0.0.1:${remoteMirror.address().port}`;
const server = createServer(async (req, res) => {
  requests.push([req.method, req.url]);
  const url = new URL(req.url, 'http://localhost');
  const filename = resolve(root, '.' + (url.pathname === '/' ? '/index.html' : url.pathname));
  if (req.method !== 'GET' || !filename.startsWith(root + sep) || url.search) {
    res.writeHead(403).end();
    return;
  }
  try {
    if (mirror && (url.pathname === '/' || url.pathname === '/model-source.mjs')) {
      const text = (await readFile(filename, 'utf8')).replaceAll('https://huggingface.co', mirrorOrigin);
      res.writeHead(200, { 'Content-Type': types.get(extname(filename)) }).end(text);
      return;
    }
    const info = await stat(filename);
    res.writeHead(200, { 'Content-Length': info.size, 'Content-Type': types.get(extname(filename)) ?? 'application/octet-stream', ...(!hosted || extname(filename) !== '.html' ? { 'Content-Security-Policy': csp } : {}) });
    createReadStream(filename).on('error', () => res.destroy()).pipe(res);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const origin = `http://127.0.0.1:${server.address().port}`;
let browser;
try {
  browser = await chromium.launch({ executablePath: process.env.CHROME_PATH || undefined });
  const context = await browser.newContext({ serviceWorkers: 'block' });
  const browserRequests = [];
  context.on('request', req => { browserRequests.push([req.method(), req.url()]); });
  const hub = /^https:\/\/(?:huggingface\.co|(?:[a-z0-9.-]+\.)?(?:cdn\.hf\.co|xethub\.hf\.co)|cdn-lfs(?:-us-1)?\.hf\.co|cdn-lfs\.huggingface\.co)\//;
  const allowed = url => url.startsWith(origin + '/') || (mirror ? url.startsWith(mirrorOrigin + '/') : hosted && hub.test(url));
  await context.route('**/*', route => allowed(route.request().url()) ? route.continue() : route.abort());
  const page = await context.newPage();
  page.on('console', msg => console.log(`browser ${msg.type()}: ${msg.text()}`));
  page.on('pageerror', error => console.error(`browser error: ${error}`));
  await page.goto(origin);
  assert(browserRequests.every(([, url]) => url.startsWith(origin + '/')), 'Unexpected external request before model load');
  await page.exposeFunction('smokeProgress', message => console.log(message));
  await page.evaluate(async () => {
    const { loadDetector } = await import('./detector.mjs');
    window.smokeDetector = await loadDetector({ onProgress: window.smokeProgress });
  });
  assert.equal(await page.evaluate(() => window.smokeDetector.modelVersion), reference.modelVersion);
  assert(browserRequests.every(([method, url]) => method === 'GET' && allowed(url)));
  assert.equal(browserRequests.some(([, url]) => url.startsWith((mirrorOrigin || 'https://huggingface.co') + '/')), hosted);
  if (mirror && !forceRanges) assert.equal(mirrorRequests.length, 14, 'Expected seven asset redirects and downloads');
  if (forceRanges) {
    assert.equal(retries.get('heads.npz:0'), 2);
    assert.equal(retries.get('encoder.onnx.data:0'), 2);
    assert.equal(retries.size, Math.ceil(116755310 / (2 * 1024 * 1024)) + Math.ceil(743882752 / (2 * 1024 * 1024)));
    console.log(`Recovered both refused full downloads and malformed first ranges through ${retries.size} strictly validated chunks.`);
  }
  const loaded = requests.length;
  const browserLoaded = browserRequests.length;
  const mirrorLoaded = mirrorRequests.length;
  await context.setOffline(true);
  let worst = 0;
  const scoreTolerance = 0.0001;
  for (const c of reference.cases) {
    const got = await page.evaluate(async text => ({
      spans: await window.smokeDetector.detect(text),
      redacted: await window.smokeDetector.redact(text),
    }), c.text);
    const stripScore = rows => rows.map(({ score, ...fields }) => fields);
    assert.deepEqual(stripScore(got.spans), stripScore(c.spans), c.name);
    assert.equal(got.redacted, c.redacted, c.name);
    const delta = Math.max(0, ...got.spans.map((span, i) => Math.abs(span.score - c.spans[i].score)));
    worst = Math.max(worst, delta);
    assert(delta <= scoreTolerance, `${c.name}: score delta ${delta} > ${scoreTolerance}`);
    if (c.name === 'blank') assert.equal(got.spans.length, 0);
    else {
      const chars = Array.from(c.text);
      assert(got.spans.some(s => s.category === 'EMAIL' && chars.slice(s.start, s.end).join('').endsWith('@example.' + (c.name === 'decomposed' ? 'org' : 'com'))), `${c.name}: expected a synthetic email span at its code-point offsets`);
      if (c.name === 'han') assert(got.spans.some(s => s.label === 'address'), 'Han address branch should emit a span');
    }
    console.log(`${c.name}: ${got.spans.length} spans, matching offsets/labels/categories and redaction`);
  }
  assert.equal(requests.length, loaded, 'Unexpected network traffic during offline inference');
  assert.equal(browserRequests.length, browserLoaded, 'Unexpected network attempt during offline inference');
  assert.equal(mirrorRequests.length, mirrorLoaded, 'Unexpected mirror request during offline inference');
  await page.evaluate(() => window.smokeDetector.close());
  console.log(`Chromium ${browser.version()}; ${reference.modelVersion}; score tolerance ${scoreTolerance}; max observed delta ${worst}; zero network requests during inference.`);
} finally {
  await browser?.close();
  server.close();
  if (mirror) remoteMirror.close();
}
