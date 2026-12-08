# Copyright 2026 DeTars contributors
# SPDX-License-Identifier: Apache-2.0
"""Local dual-route DeTars PII detection. No text is sent to a service."""
from __future__ import annotations

import hashlib
from pathlib import Path
from threading import Lock

MODEL_REPO = "DeTars/DeTars-PII"
MODEL_REVISION = "26496c8f4547bf168d0b37d8ce23503168092f99"
MANIFEST_SHA256 = "f6e0287087765bf87c61ebf465a55cbd7269d49fe754db1a93d22e68019cbd82"
_FILES = ("config.json", "manifest.json", "encoder.onnx", "encoder.onnx.data", "heads.npz",
          "spm.identity.model", "prompt.json", "prompt.multilingual.json",
          "LICENSE.md", "build-receipt.json")
__all__ = ["Detector", "MODEL_REPO", "MODEL_REVISION"]


class Detector:
    """Model-only detector, without DeTars App rules, selection policy or vault."""

    def __init__(self, model_dir: str | Path, *, threads: int = 4):
        from ._runtime import Engine, EngineConfig, RUNTIME_VERSION

        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
            raise ValueError("threads must be a positive integer")
        root = Path(model_dir).expanduser().resolve()
        digest = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        if digest != MANIFEST_SHA256:
            raise ValueError("expected the pinned DeTars PII v3.1 production manifest")
        cfg = EngineConfig(root, "encoder.onnx", "spm.identity.model", threads)
        self._engine = Engine(cfg)
        self._lock = Lock()
        b = self._engine.bundle
        self.model_version = f"detars-pii-composite/{b.label}+{RUNTIME_VERSION}+{b.digest[:16]}"

    @classmethod
    def from_pretrained(cls, model_dir: str | Path | None = None, *,
                        threads: int = 4, cache_dir: str | Path | None = None,
                        local_files_only: bool = False) -> Detector:
        """Open a local copy or anonymously download the pinned bundle once."""
        if model_dir is None:
            from huggingface_hub import constants, snapshot_download

            # A materialized local_dir, not a Hub snapshot's symlinks: the engine
            # checks that every manifest member resolves inside the bundle.
            cache = Path(cache_dir or constants.HF_HOME).expanduser()
            root = cache / "detars-pii" / MODEL_REVISION
            if not all((root / name).is_file() for name in _FILES):
                if local_files_only:
                    raise FileNotFoundError(f"bundle not cached at {root}")
                snapshot_download(MODEL_REPO, revision=MODEL_REVISION,
                                  allow_patterns=list(_FILES), local_dir=root, token=False)
            model_dir = root
        return cls(model_dir, threads=threads)

    def detect(self, text: str) -> list[dict]:
        """Predict model spans; offsets are Unicode code points, end-exclusive."""
        from ._bundle_config import CATEGORY_MAP

        if not isinstance(text, str):
            raise TypeError("text must be a str")
        if not text.strip():
            return []
        with self._lock:
            spans = self._engine.detect_spans(text)
        best = {}
        for span in spans:
            row = {**span, "category": CATEGORY_MAP.get(span["category"], span["category"]),
                   "score": float(span["score"])}
            key = row["start"], row["end"], row["category"]
            if key not in best or row["score"] > best[key]["score"]:
                best[key] = row
        return [{**best[key], "score": round(best[key]["score"], 6)} for key in sorted(best)]

    def redact(self, text: str) -> str:
        """Mask the union of detected spans, including overlapping categories."""
        intervals: list[tuple[int, int, str]] = []
        for span in self.detect(text):
            start, end, category = span["start"], span["end"], span["category"]
            if intervals and start < intervals[-1][1]:
                lo, hi, label = intervals[-1]
                intervals[-1] = (lo, max(end, hi), label if label == category else "PII")
            else:
                intervals.append((start, end, category))
        parts = []
        cursor = 0
        for start, end, label in intervals:
            parts.extend((text[cursor:start], f"[{label}]"))
            cursor = end
        parts.append(text[cursor:])
        return "".join(parts)
