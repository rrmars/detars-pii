# Copyright 2026 DeTars contributors
# SPDX-License-Identifier: Apache-2.0
"""Versioned, immutable bundle contracts. Validation precedes loading ONNX.

A v2 bundle keeps the rt5 computation unchanged. v3 adds a second low-rank
adapter, not a second encoder. Routing hints describe the original document,
so outer UTF-16 chunks and inner word windows cannot choose different paths.
A format-3 manifest names one immutable release contract (3 or 3.1): the Han
route is shared verbatim; only the multilingual threshold and the stacked
multilingual adapter rank differ, and each is fixed per release.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import regex

V2_LABELS = (
    ("person", "PERSON"), ("email", "EMAIL"), ("phone_number", "PHONE"), ("address", "ADDRESS"),
    ("government_id", "GOV_ID"), ("bank_account", "BANK_ACCOUNT"), ("card_number", "BANK_CARD"),
    ("card_expiry", "CARD_DETAIL"), ("card_cvv", "CARD_DETAIL"), ("ip_address", "IP"),
    ("api_key", "API_KEY"), ("secret", "API_KEY"), ("date_of_birth", "DOB"),
    ("organization", "COMPANY"), ("tax_id", "ORG_ID"),
)
MULTILINGUAL_LABELS = V2_LABELS + (("location", "LOCATION"), ("sensitive_date", "DATE"), ("url", "URL"))
# Broad location uses the existing address policy; generic dates and URLs are
# sensitive identifiers, NOT birthdays/emails. No new policy/UI category.
CATEGORY_MAP = {"LOCATION": "ADDRESS", "DATE": "IDENTIFIER", "URL": "IDENTIFIER"}
CONTRACT = "detars-pii-v3-rt6"
# Routing uses primary Script, exactly as the dev/test guard. Script_Extensions
# would misclassify Chinese punctuation (。/、) as kana/Hangul. Splitters use scx.
_HAN = regex.compile(r"\p{sc=Han}")
_KANA_HANGUL = regex.compile(r"[\p{sc=Hiragana}\p{sc=Katakana}\p{sc=Hangul}]")


def document_route(text: str) -> str:
    return "han" if _HAN.search(text) and not _KANA_HANGUL.search(text) else "multilingual"


@dataclass(frozen=True)
class Route:
    name: str
    labels: tuple
    splitter: str
    threshold: float
    mode: str
    door: bool
    prompt: str

    @property
    def caps(self) -> tuple:
        return tuple({"PERSON": 8, "COMPANY": 16, "ADDRESS": 64}.get(cat, 8) for _, cat in self.labels)

    def manifest(self) -> dict:
        return {"labels": [list(pair) for pair in self.labels], "splitter": self.splitter,
                "caps": list(self.caps), "threshold": self.threshold, "mode": self.mode,
                "door": self.door, "prompt": self.prompt}


HAN_ROUTE = Route("han", V2_LABELS, "unicode-script-char-v1", 0.5, "base-address", True, "prompt.json")
MULTILINGUAL_ROUTE = Route("multilingual", MULTILINGUAL_LABELS, "balanced-v1", 0.25,
                           "multilingual", False, "prompt.multilingual.json")
# v3.1: same schema/prompt/splitter/caps; threshold locked on EU-dev only (round 3).
MULTILINGUAL_ROUTE_V31 = Route("multilingual", MULTILINGUAL_LABELS, "balanced-v1", 0.65,
                               "multilingual", False, "prompt.multilingual.json")
ROUTING = "original-document:Han-and-no-kana-or-Hangul"


@dataclass(frozen=True)
class Release:
    """One immutable format-3 contract. `adapter_rank` is the multilingual LoRA
    rank stored in the bundle (3.1 combines two rank-8 stages)."""
    contract: str
    release: str
    multilingual: Route
    adapter_rank: int


RELEASE_V3 = Release("detars-pii-v3-rt6", "3", MULTILINGUAL_ROUTE, 8)
RELEASE_V31 = Release("detars-pii-v3.1-rt6", "3.1", MULTILINGUAL_ROUTE_V31, 16)
RELEASES = {r.contract: r for r in (RELEASE_V3, RELEASE_V31)}
CONTRACT = RELEASE_V3.contract


@dataclass(frozen=True)
class Bundle:
    version: int
    encoder: str
    tokenizer: str
    digest: str
    release: Release = RELEASE_V3

    @property
    def multilingual_route(self) -> Route:
        return self.release.multilingual

    @property
    def label(self) -> str:
        """Human/model-version label: '1', '2', '3' or '3.1'."""
        return self.release.release if self.version == 3 else str(self.version)

    def route(self, text: str, hint: Optional[str] = None) -> Route:
        if hint not in (None, "han", "multilingual"):
            raise ValueError("documentRoute must be 'han' or 'multilingual' (original document script)")
        if self.version < 3:
            return HAN_ROUTE
        return HAN_ROUTE if (hint or document_route(text)) == "han" else self.release.multilingual


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _member(root: Path, name: object) -> Path:
    if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"invalid bundle member {name!r}; expected a filename inside {root}")
    path = root / name
    if path.resolve().parent != root.resolve() or not path.is_file():
        raise ValueError(f"bundle member missing or outside model directory: {path}")
    return path


def load_bundle(root: Path) -> Bundle:
    manifest_path = root / "manifest.json"
    try:
        raw = manifest_path.read_bytes()
        m = json.loads(raw)
        if m.get("format") != "detars-pii-composite" or type(m.get("version")) is not int or m["version"] not in (1, 2, 3):
            raise ValueError("expected detars-pii-composite version 1, 2 or 3")
        version = m["version"]
        encoder, tokenizer = m["encoder"], m.get("tokenizer", "tokenizer.json")
        _member(root, encoder)
        _member(root, tokenizer)
        _member(root, "heads.npz")
        release = RELEASE_V3
        if version == 3:
            release = RELEASES.get(m.get("runtime_contract"))
            if release is None:
                raise ValueError(f"runtime contract mismatch: expected one of {sorted(RELEASES)}")
            # 3.0 manifests predate the field; 3.1+ must state the release they carry.
            if m.get("release", RELEASE_V3.release if release is RELEASE_V3 else None) != release.release:
                raise ValueError(f"release mismatch: contract {release.contract} requires release {release.release!r}")
            if m.get("routing") != ROUTING or m.get("routes") != {
                "han": HAN_ROUTE.manifest(), "multilingual": release.multilingual.manifest(),
            }:
                raise ValueError(f"route/schema/prompt/caps/threshold mismatch with the locked v{release.release} runtime")
            if m.get("category_map") != CATEGORY_MAP:
                raise ValueError("category_map mismatch: LOCATION->ADDRESS, DATE/URL->IDENTIFIER required")
            required = {encoder, m["encoder_data"], tokenizer, "heads.npz", HAN_ROUTE.prompt, release.multilingual.prompt}
            files = m.get("files")
            if not isinstance(files, dict) or not required.issubset(files):
                raise ValueError("v3 manifest needs sizeBytes and sha256 for every model/prompt member")
            total = 0
            for name, spec in files.items():
                path = _member(root, name)
                size = path.stat().st_size
                total += size
                if size > 2 * 1024 ** 3 or total > 2 * 1024 ** 3:
                    raise ValueError("bundle exceeds the 2 GiB single-encoder asset bound")
                if not isinstance(spec, dict) or size != spec.get("sizeBytes") or sha256_file(path) != spec.get("sha256"):
                    raise ValueError(f"size/sha256 mismatch: {path}; restore matching v3 bundle files")
        return Bundle(version, encoder, tokenizer, hashlib.sha256(raw).hexdigest(), release)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Privacy detector bundle mismatch at {root}: {exc}") from exc
