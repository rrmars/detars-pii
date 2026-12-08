"""Assemble an offline-capable static site from the pinned release and runtimes."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REVISION = '26496c8f4547bf168d0b37d8ce23503168092f99'
MANIFEST_SHA256 = 'f6e0287087765bf87c61ebf465a55cbd7269d49fe754db1a93d22e68019cbd82'
MODEL_ROOT = f'https://huggingface.co/DeTars/DeTars-PII/resolve/{REVISION}/'
MODEL_FILES = ('encoder.onnx', 'encoder.onnx.data', 'heads.npz', 'spm.identity.model',
               'prompt.json', 'prompt.multilingual.json', 'LICENSE.md')
PYODIDE_ROOT = 'https://cdn.jsdelivr.net/pyodide/v314.0.1/full/'
SOURCE_ROOT = 'https://raw.githubusercontent.com/'
NOTICES = (
    ('ort', 'microsoft/onnxruntime/v1.31.1/', 'LICENSE', 'LICENSE', '2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c'),
    ('ort', 'microsoft/onnxruntime/v1.31.1/', 'ThirdPartyNotices.txt', 'ThirdPartyNotices.txt', '143764b952fdb1a7c69ce653bfba74a7744d6a8a573bfb73e235fba356c83de3'),
    ('pyodide', 'pyodide/pyodide/314.0.1/', 'LICENSE', 'LICENSE-pyodide', '1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5'),
    ('pyodide', 'python/cpython/v3.14.0/', 'LICENSE', 'LICENSE-cpython', 'b0e25a78cffb43f4d92de8b61ccfa1f1f98ecbc22330b54b5251e7b6ba010231'),
    ('pyodide', 'google/sentencepiece/v0.2.1/', 'LICENSE', 'LICENSE-sentencepiece', 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),
    ('pyodide', 'emscripten-core/emscripten/5.0.3/', 'LICENSE', 'LICENSE-emscripten', '620a78084fc7ca97c0b5dea9abf891f3ffcadfdbf305276f099c9c4e12fc1d86'),
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def acquire(target, root, name, expected, size=None):
    def valid(path):
        return path.is_file() and (size is None or path.stat().st_size == size) and digest(path) == expected

    if valid(target):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.partial')
    print(f'Preparing {name}', flush=True)
    try:
        if isinstance(root, Path):
            if not valid(root / name):
                raise ValueError(f'Input failed verification: {name}')
            shutil.copyfile(root / name, temporary)
        else:
            with urlopen(root + name, timeout=120) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
        if not valid(temporary):
            raise ValueError(f'Size or checksum mismatch: {name}')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--bundle', type=Path, help='Verified local model folder; omit to download the pinned HF revision')
    args.add_argument('--runtime', type=Path, default=HERE.parent / 'python' / 'detars_pii', help='Path to released detars_pii Python package source')
    args.add_argument('--output', type=Path, default=HERE / 'site', help='Static site output directory')
    args.add_argument('--hosted', action='store_true', help='Build a static Space that fetches model files from the pinned Hub revision')
    args.add_argument('--space', action='store_true', help='Include Hugging Face Git LFS attributes in a hosted Space checkout')
    opts = args.parse_args()
    if opts.space and not opts.hosted:
        args.error('--space requires --hosted.')
    site = opts.output.resolve()
    modules = HERE / 'node_modules'
    ort = modules / 'onnxruntime-web'
    pyodide = modules / 'pyodide'
    py_lock = json.loads((pyodide / 'pyodide-lock.json').read_text())
    model = site / 'model'
    root = opts.bundle or MODEL_ROOT
    if opts.hosted:
        if model.exists() or opts.bundle:
            args.error('Use a separate output directory for --hosted, without --bundle or existing model files.')
        site.mkdir(parents=True, exist_ok=True)
    else:
        acquire(model / 'manifest.json', root, 'manifest.json', MANIFEST_SHA256)
        manifest = json.loads((model / 'manifest.json').read_text())
        for name in MODEL_FILES:
            spec = manifest['files'][name]
            acquire(model / name, root, name, spec['sha256'], spec['sizeBytes'])

    for name in ('index.html', 'app.mjs', 'detector.mjs', 'worker.mjs', 'browser_backend.py', 'style.css', 'model-source.mjs', 'read-model.mjs'):
        copy(HERE / name, site / name)
    if opts.hosted:
        (site / 'model-source.mjs').write_text(f'export const modelBase = {json.dumps(MODEL_ROOT)};\n')
        index = site / 'index.html'
        index.write_text(index.read_text().replace("connect-src 'self'", "connect-src 'self' https://huggingface.co https://*.cdn.hf.co https://*.xethub.hf.co https://cdn-lfs.huggingface.co https://cdn-lfs.hf.co https://cdn-lfs-us-1.hf.co"))
    for name in ('__init__.py', '_bundle_config.py', '_runtime.py'):
        copy(opts.runtime / name, site / 'detars_pii' / name)
    copy(opts.runtime.parent / 'LICENSE', site / 'detars_pii' / 'LICENSE')
    for name in ('ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'):
        copy(ort / 'dist' / name, site / 'vendor' / 'ort' / name)
    for vendor, base, original, name, sha256 in NOTICES:
        acquire(site / 'vendor' / vendor / name, SOURCE_ROOT + base, original, sha256)
    copy(HERE / 'THIRD_PARTY.md', site / 'THIRD_PARTY.md')
    copy(HERE / 'npm-package.json', site / 'package.json')
    copy(opts.runtime.parent / 'LICENSE', site / 'LICENSE')
    for name in ('pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json'):
        copy(pyodide / name, site / 'vendor' / 'pyodide' / name)
    for package in ('numpy', 'regex', 'sentencepiece'):
        spec = py_lock['packages'][package]
        name = spec['file_name']
        acquire(site / 'vendor' / 'pyodide' / name, PYODIDE_ROOT, name, spec['sha256'])
    if opts.hosted:
        copy(HERE / 'deploy' / 'README.md', site / 'README.md')
        attributes = site / '.gitattributes'
        if opts.space:
            copy(HERE / 'deploy' / '.gitattributes', attributes)
        else:
            attributes.write_text('*.wasm binary -filter\n')
    print('Static site ready.')


if __name__ == '__main__':
    main()
