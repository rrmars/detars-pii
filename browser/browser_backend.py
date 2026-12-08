"""Connect the production decoder to an ONNX Runtime Web WASM encoder."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
from detars_pii import Detector, MANIFEST_SHA256
from detars_pii._bundle_config import Bundle, HAN_ROUTE, RELEASE_V31
from detars_pii._runtime import Engine, Heads, Prompt, RUNTIME_VERSION
from detars_ort import encode
from pyodide.ffi import run_sync


class BrowserEngine(Engine):
    def __init__(self, root):
        # The worker checks the pinned manifest and SHA-256 of all six model files
        # before creating this backend; the large encoder stays outside Python's FS.
        self.bundle = Bundle(3, "encoder.onnx", "spm.identity.model", MANIFEST_SHA256, RELEASE_V31)
        self.heads = Heads(root / "heads.npz")
        self.heads.validate_multilingual(RELEASE_V31.adapter_rank)
        tokenizer = root / self.bundle.tokenizer
        self.prompts = {}
        for route in (HAN_ROUTE, RELEASE_V31.multilingual):
            prompt = Prompt(tokenizer, root / route.prompt, [lab for lab, _ in route.labels])
            if len(prompt.special_positions) != len(route.labels) + 1 or not prompt.prefix_ids or any(
                type(i) is not int or not 0 <= i < len(prompt.prefix_ids) for i in prompt.special_positions
            ):
                raise ValueError(f"Invalid {route.name} prompt markers")
            self.prompts[route.name] = prompt
        self.stats = dict(windows=0, address_passes=0, address_skipped=0)

    def _encode(self, ids, gate, multilingual_gate=0.0):
        hidden = run_sync(encode(ids.ravel().tolist(), gate, multilingual_gate))
        return np.frombuffer(hidden.to_bytes(), dtype=np.float32).reshape(ids.size, -1)


class BrowserDetector(Detector):
    def __init__(self):
        self._engine = BrowserEngine(Path("/model"))
        self._lock = Lock()
        b = self._engine.bundle
        self.model_version = f"detars-pii-composite/{b.label}+{RUNTIME_VERSION}+{b.digest[:16]}"


detector = BrowserDetector()


def detect_json(text):
    return json.dumps(detector.detect(text), ensure_ascii=True, allow_nan=False)


def redact(text):
    return detector.redact(text)
