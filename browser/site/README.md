---
title: DeTars PII Local
emoji: 🔒
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
short_description: Browser-local PII redaction with DeTars PII 3.1
---

# DeTars PII Local

This Space serves a static browser app. The browser downloads the exact pinned DeTars PII 3.1 model and processes text locally in a Web Worker using WebAssembly. There is no server inference endpoint. Use a recent desktop Chromium browser with enough free memory. The initial download is about 857 MiB.

Use the direct app origin or run the static site locally if embedding interferes with browser features. Automated PII detection can miss sensitive information; review the redacted output before sharing it.

## Deploy this Space

Publish this file as `README.md` together with the generated static-site contents at the repository root. No model weights, Node dependencies, inference server, or secrets belong in the Space repository. At runtime the browser downloads the model anonymously from its immutable public Hub revision, verifies its manifest and file hashes, and only then enables redaction.
