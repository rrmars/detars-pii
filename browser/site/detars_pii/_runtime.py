# Copyright 2026 DeTars contributors
# SPDX-License-Identifier: Apache-2.0
"""Torch-free runtime for the DeTars composite PII detector (model layer only).

Reproduces GLiNER2 (fastino/gliner2-privacy-filter-PII-multi) entity extraction
with a char word splitter, plus the address-LoRA pass and the door-level filter,
using an ONNX encoder (one copy of base weights; the LoRA is switched by the
`lora_gate` input) and numpy heads. Span scoring is done one width at a time
with per-label width caps, so no [L, W, 4H] tensor is ever materialised.

Han composite semantics (model only):
  base pass   : all labels except ADDRESS, caps PERSON 8 / organization 16 / rest 8
  address pass: ADDRESS only, cap 64, then door_level() filter
Both passes encode the same 15-label prompt the address model was trained with.

Decoding mirrors gliner2 2.1.0 (Apache-2.0): threshold >=, greedy confidence-
first suppression within a label for one window; long texts are split into
overlapping word windows and merged with the weighted-interval resolver.
"""
from __future__ import annotations

import bisect
import json
import os
import re
import unicodedata
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import regex

from ._bundle_config import HAN_ROUTE, Route, load_bundle

LABELS: Dict[str, str] = {
    "person": "PERSON", "email": "EMAIL", "phone_number": "PHONE", "address": "ADDRESS",
    "government_id": "GOV_ID", "bank_account": "BANK_ACCOUNT", "card_number": "BANK_CARD",
    "card_expiry": "CARD_DETAIL", "card_cvv": "CARD_DETAIL", "ip_address": "IP",
    "api_key": "API_KEY", "secret": "API_KEY", "date_of_birth": "DOB",
    "organization": "COMPANY", "tax_id": "ORG_ID",
}
LABEL_ORDER = list(LABELS)
# Bump when decoding / post-processing changes (part of DetectResult.modelVersion).
RUNTIME_VERSION = "rt6"
BASE_CAPS = {lab: {"PERSON": 8, "COMPANY": 16}.get(cat, 8) for lab, cat in LABELS.items() if cat != "ADDRESS"}
ADDRESS_CAP = 64
THRESHOLD = 0.5
SHORT_TEXT_CHARS = 450      # composite ran texts longer than this through word windows
CHUNK_WORDS, CHUNK_OVERLAP = 384, 64
# Memory bounds on one encoder pass (attention is quadratic in tokens). A word
# keeps at most this many subwords (only absurd ASCII runs - keys, base64 - hit
# it), and a window holds at most this many text subwords; a window that would
# exceed it is shortened. Ordinary text never reaches either: a 384-char Chinese
# window is about 770 subwords.
MAX_SUBWORDS_PER_WORD = 32
MAX_WINDOW_SUBWORDS = 896

# Keep letters/combining marks together for space-delimited scripts, without
# joining CJK or dictionary-segmented scripts into unbounded words. Script
# extensions include shared kana marks and halfwidth forms. Retain the original
# ASCII number/email/key alphabet (do not NFKC-fold fullwidth text into it).
# Match the ORIGINAL text: only Prompt normalizes individual model-input words,
# so every match boundary remains a Python code-point offset into the caller's
# text, even when NFC or lower() changes a word's length.
_CHAR_SPLIT = regex.compile(
    r"[[\p{L}\p{M}0-9@._+\-]--[\p{scx=Han}\p{scx=Hiragana}"
    r"\p{scx=Katakana}\p{scx=Hangul}\p{scx=Bopomofo}"
    r"\p{lb=Complex_Context}]]+|[^\s\x1c-\x1f]",  # same whitespace as Python re / str.isspace()
    regex.VERSION1,
)
# Native lexical boundaries for space-delimited scripts, dictionary-script
# characters retained individually. This is the released multilingual splitter.
_SCRIPTS = r'\p{scx=Han}\p{scx=Hiragana}\p{scx=Katakana}\p{scx=Hangul}\p{scx=Bopomofo}\p{lb=Complex_Context}'
_WORD = rf'[[\w\p{{M}}\u200c\u200d]--[{_SCRIPTS}]]'
_BALANCED_SPLIT = regex.compile(
    rf'(?:https?://[^\s]+|www\.[^\s]+)|[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{{2,}}|@[a-z0-9_]+|(?:[0-9]{{1,3}}\.){{3}}[0-9]{{1,3}}|{_WORD}+(?:[-_]{_WORD}+)*|[^\s\x1c-\x1f]',
    regex.VERSION1 | regex.I,
)


def route_splitter(route: Route):
    return _CHAR_SPLIT if route.splitter == "unicode-script-char-v1" else _BALANCED_SPLIT

# Door-level filter (policy B). A bare 丁目 is a neighborhood, not a door.
# Keep the Chinese/English alternatives unchanged; Japanese 番/番地 and marked
# postcodes also work without a trailing 号 or an ASCII hyphen.
_JP_NUMBER = r"[0-9０-９〇零一二三四五六七八九十百千万]+"
DOOR = re.compile(r"[0-9０-９一二三四五六七八九十百]+\s*(号|室|栋|幢|层|楼|弄|单元|组|座|门|铺|号院|-)"
                  rf"|{_JP_NUMBER}\s*丁目\s*{_JP_NUMBER}\s*(?:番地?|号)"
                  rf"|{_JP_NUMBER}\s*(?:番地?|号)"
                  r"|〒\s*\d{3}[-－ー]?\d{4}"
                  r"|\d+\s*[A-Za-z]?\s*(?:,|\s)\s*\w+.*\b(St|Street|Rd|Road|Ave|Avenue|Blvd|Lane|Ln|Dr|Drive|Way|Square|Sq|"
                  r"Unit|Suite|Floor|Apt)\b|\b\d+\s+\w+.*\b(St|Street|Rd|Road|Ave|Avenue|Blvd|Lane|Ln|Dr|Drive|Way|Square|Sq)\b"
                  r"|\d{3}-\d{4}|\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b", re.I)
PLATE = re.compile(r"^[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9]{5,6}$")
# Include decomposed accents in the same script run without normalizing source
# text (which would invalidate offsets). Cue and filter share this predicate.
_LATIN = regex.compile(r"\p{sc=Latin}\p{M}*")


def address_cue(window_text: str) -> bool:
    """True when the window could contain a span door_level() keeps.

    A kept span either is Latin-majority with a digit (Latin branch), or matches
    DOOR. DOOR's unanchored alternatives match the window wherever they match
    the span; its \\b alternatives and the postcode need Latin letters and a
    digit, which the second clause covers. So skipping the address pass when
    this is False never drops a kept address (verified on the eval sets)."""
    return bool(DOOR.search(window_text)) or bool(any(c.isdigit() for c in window_text) and _LATIN.search(window_text))


def door_level(span_text: str) -> bool:
    if PLATE.match(span_text.replace(" ", "")):
        return False
    latin = sum(len(m.group()) for m in _LATIN.finditer(span_text)) > len(span_text) / 2
    if latin:
        return any(c.isdigit() for c in span_text) and len(span_text.split()) >= 2
    return bool(DOOR.search(span_text))


# ---------------------------------------------------------------- overlap --
def resolve_disallow(items: Sequence[dict]) -> List[dict]:
    """gliner2.inference.overlap.resolve_overlaps(policy='disallow')."""
    if not items:
        return []
    indexed = list(enumerate(items))

    def rank_key(row):
        i, it = row
        return (-float(it["score"]), int(it["start"]), int(it["end"]), i)

    ranked = sorted(indexed, key=rank_key)
    distinct, seen = [], set()
    for row in ranked:
        b = (row[1]["start"], row[1]["end"])
        if b in seen:
            continue
        seen.add(b)
        distinct.append(row)
    by_end = sorted(distinct, key=lambda r: (r[1]["end"], r[1]["start"], -float(r[1]["score"]), r[0]))
    ends = [r[1]["end"] for r in by_end]
    preds = [bisect.bisect_right(ends, r[1]["start"], 0, i) - 1 for i, r in enumerate(by_end)]
    best: List[Tuple[float, Tuple[int, ...]]] = [(0.0, ())]

    def selection_key(sel):
        rows = [by_end[i] for i in sel]
        return tuple(rank_key(r) for r in sorted(rows, key=rank_key))

    for i, (_, it) in enumerate(by_end):
        ps, psel = best[preds[i] + 1]
        with_item = (ps + float(it["score"]), psel + (i,))
        without = best[i]
        if with_item[0] != without[0]:
            best.append(with_item if with_item[0] > without[0] else without)
        elif len(with_item[1]) != len(without[1]):
            best.append(with_item if len(with_item[1]) > len(without[1]) else without)
        else:
            best.append(with_item if selection_key(with_item[1]) < selection_key(without[1]) else without)
    chosen = [by_end[i] for i in best[-1][1]]
    return [it for _, it in sorted(chosen, key=rank_key)]


# ------------------------------------------------------------------ heads --
def _relu(x):
    return np.maximum(x, 0, out=x)


def _sigmoid(x):
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


class Heads:
    """numpy port of span_rep / count_pred / count_embed with optional LoRA."""

    def __init__(self, npz_path: Path):
        z = np.load(npz_path)
        self.w = {k: z[k].astype(np.float32, copy=False) for k in z.files}

    def validate_multilingual(self, rank: int = 8):
        """A missing v3 adapter is a mixed bundle, not a request for base heads.

        Only the eight adapted modules are required: count_pred and GRU
        weights were intentionally frozen and have no adapter. `rank` is the
        release's stacked multilingual rank (3: 8, 3.1: 16).
        """
        modules = ["span_rep.span_rep_layer." + name for name in (
            "project_start.0", "project_start.3", "project_end.0", "project_end.3",
            "out_project.0", "out_project.3")]
        modules += ["count_embed.projector.0", "count_embed.projector.2"]
        expected = {name + ".multilingual_" + side for name in modules for side in ("A", "B")}
        actual = {key for key in self.w if ".multilingual_" in key}
        if actual != expected:
            raise ValueError(f"Privacy detector v3 heads mismatch: missing={sorted(expected-actual)}, unexpected={sorted(actual-expected)}; restore matching v3 heads.npz")
        for name in modules:
            a, b = self.w[name + ".multilingual_A"], self.w[name + ".multilingual_B"]
            weight = self.w.get(name + ".weight")
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank or weight is None or weight.shape != (b.shape[0], a.shape[1]) or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"Privacy detector v3 head adapter shape/value mismatch: {name}; restore matching v3 heads.npz")

    def lin(self, x, name, lora):
        y = x @ self.w[name + ".weight"].T
        b = self.w.get(name + ".bias")
        if b is not None:
            y += b
        a, b = self.adapter_keys(name, lora)
        if a in self.w:
            y += (x @ self.w[a].T) @ self.w[b].T
        return y

    @staticmethod
    def adapter_keys(name, lora):
        suffix = "multilingual" if lora == "multilingual" else "lora" if lora else "none"
        return name + "." + suffix + "_A", name + "." + suffix + "_B"

    def mlp2(self, x, prefix, lora):            # Linear -> ReLU -> (Dropout) -> Linear at index 0 / 2|3
        h = _relu(self.lin(x, prefix + ".0", lora))
        last = prefix + (".3" if prefix + ".3.weight" in self.w else ".2")
        return self.lin(h, last, lora)

    def queries(self, p_emb, field_embs, lora) -> Optional[np.ndarray]:
        count_logits = self.mlp2(p_emb[None, :], "count_pred", lora)[0]
        if int(np.argmax(count_logits)) <= 0:
            return None
        # CountLSTM, instance 0 only: one GRU step from h = field embeddings.
        x = self.w["count_embed.pos_embedding.weight"][0]
        h = field_embs
        gi = x @ self.w["count_embed.gru.weight_ih_l0"].T + self.w["count_embed.gru.bias_ih_l0"]
        gh = h @ self.w["count_embed.gru.weight_hh_l0"].T + self.w["count_embed.gru.bias_hh_l0"]
        H = h.shape[1]
        i_r, i_z, i_n = gi[:H], gi[H:2 * H], gi[2 * H:]
        h_r, h_z, h_n = gh[:, :H], gh[:, H:2 * H], gh[:, 2 * H:]
        r = _sigmoid(i_r + h_r)
        z = _sigmoid(i_z + h_z)
        n = np.tanh(i_n + r * h_n)
        out = (1 - z) * n + z * h
        return self.mlp2(np.concatenate([out, field_embs], axis=1), "count_embed.projector", lora)

    def span_probs(self, words, queries, caps: Sequence[int], lora) -> List[np.ndarray]:
        """Per query: probs[L, cap] (sigmoid), computed one width at a time."""
        P = "span_rep.span_rep_layer."
        L, H = words.shape
        start_rep = _relu(self.mlp2(words, P + "project_start", lora))
        end_rep = _relu(self.mlp2(words, P + "project_end", lora))
        w1 = self.w[P + "out_project.0.weight"]
        start_hidden = start_rep @ w1[:, :H].T
        end_hidden = end_rep @ w1[:, H:].T
        ak, bk = self.adapter_keys(P + "out_project.0", lora)
        if ak in self.w:
            a, b = self.w[ak], self.w[bk]
            start_hidden += (start_rep @ a[:, :H].T) @ b.T
            end_hidden += (end_rep @ a[:, H:].T) @ b.T
        b1 = self.w[P + "out_project.0.bias"]
        w2 = self.w[P + "out_project.3.weight"]
        b2 = self.w[P + "out_project.3.bias"]
        ak, bk = self.adapter_keys(P + "out_project.3", lora)
        if ak in self.w:
            w2 = w2 + self.w[bk] @ self.w[ak]
        folded = queries @ w2                    # [Q, 4H]
        qbias = queries @ b2                     # [Q]
        caps = list(caps)
        out = [np.zeros((L, c), dtype=np.float32) for c in caps]
        for w in range(min(max(caps), L)):
            active = [q for q, c in enumerate(caps) if c > w]
            if not active:
                break
            hid = start_hidden[: L - w] + end_hidden[w:]
            hid += b1
            _relu(hid)
            logits = hid @ folded[active].T + qbias[active]
            probs = _sigmoid(logits)
            for j, q in enumerate(active):
                out[q][: L - w, w] = probs[:, j]
        return out


# -------------------------------------------------------------- tokenizer --
def schema_tokens(label_order=LABEL_ORDER) -> List[str]:
    """GLiNER2's entity prompt for the fixed 15-label schema (no descriptions)."""
    schema = ["(", "[P]", "entities", "("]
    for lab in label_order:
        schema += ["[E]", lab]
    return schema + [")", ")"]


def build_prompt_prefix(encode, label_order=LABEL_ORDER) -> dict:
    """Prefix ids + marker positions with a tokenizer that knows the special
    tokens ([P], [E], [SEP_TEXT]); stored in the bundle (prompt.json) so the
    runtime tokenizer never needs them."""
    schema = schema_tokens(label_order)
    ids, specials = [], []
    marker_idx = {1} | set(range(4, len(schema) - 2, 2))
    for i, t in enumerate(schema):
        if i in marker_idx:
            specials.append(len(ids))
        ids += encode(t)
    ids += encode("[SEP_TEXT]")
    return {"prefix_ids": ids, "special_positions": specials}


class Prompt:
    """Builds GLiNER2 input ids for the fixed 15-label entity schema.

    Text words go through sentencepiece on mDeBERTa's spm model with its
    normalizer set to identity and byte fallback off, after NFC: id-for-id the
    same as the GLiNER2-PII tokenizer.json (Replace-ws, NFC, Metaspace, Unigram,
    unknown -> [UNK]), at ~40 MB instead of ~200 MB. The vocabulary already
    contains multilingual subwords: changing word boundaries does not renumber
    ids or require training new pieces. NFC is per word, never on source text;
    NFKC would change the model's input semantics and is deliberately not used.
    `tokenizer.json` is still accepted (used by the experiment harness and to
    build prompt.json).
    """

    def __init__(self, tokenizer_path: Path, prompt_path: Optional[Path] = None, label_order=LABEL_ORDER):
        self._cache: Dict[str, List[int]] = {}
        if tokenizer_path.suffix == ".model":
            import sentencepiece as spm
            sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
            self._encode = lambda w: sp.encode(unicodedata.normalize("NFC", w))
            prefix = json.loads((prompt_path or tokenizer_path.with_name("prompt.json")).read_text(encoding="utf-8"))
        else:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(tokenizer_path))
            self._encode = lambda w: tok.encode(w, add_special_tokens=False).ids
            prefix = build_prompt_prefix(self._encode, label_order)
        self.prefix_ids = list(prefix["prefix_ids"])
        self.special_positions = list(prefix["special_positions"])

    def ids(self, token: str) -> List[int]:
        got = self._cache.get(token)
        if got is None:
            got = self._encode(token)
            if len(self._cache) < 50000:
                self._cache[token] = got
        return got

    def build(self, words: List[str]):
        ids = list(self.prefix_ids)
        first = []
        for w in words:
            first.append(len(ids))
            ids += self.ids(w)[:MAX_SUBWORDS_PER_WORD]
        return np.asarray(ids, dtype=np.int64)[None, :], first


# ----------------------------------------------------------------- engine --
@dataclass
class EngineConfig:
    model_dir: Path
    encoder_file: str = "encoder.q8.onnx"
    tokenizer_file: str = "tokenizer.json"
    threads: int = 4


class Engine:
    def __init__(self, cfg: EngineConfig):
        import onnxruntime as ort
        t0 = time.perf_counter()
        self.bundle = load_bundle(cfg.model_dir)
        if cfg.encoder_file != self.bundle.encoder or cfg.tokenizer_file != self.bundle.tokenizer:
            raise ValueError("EngineConfig encoder/tokenizer do not match the selected bundle manifest")
        self.heads = Heads(cfg.model_dir / "heads.npz")
        if self.bundle.version == 3:
            self.heads.validate_multilingual(self.bundle.release.adapter_rank)
        so = ort.SessionOptions()
        so.intra_op_num_threads = cfg.threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_cpu_mem_arena = False          # return activation memory after each run
        so.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(cfg.model_dir / cfg.encoder_file), so,
                                            providers=["CPUExecutionProvider"])
        self.prompt = Prompt(cfg.model_dir / cfg.tokenizer_file)
        self.prompts = {"han": self.prompt}
        if self.bundle.version == 3:
            multilingual = self.bundle.multilingual_route
            self.prompts["multilingual"] = Prompt(cfg.model_dir / cfg.tokenizer_file,
                cfg.model_dir / multilingual.prompt, [lab for lab, _ in multilingual.labels])
            for route in (HAN_ROUTE, multilingual):
                prompt = self.prompts[route.name]
                if len(prompt.special_positions) != len(route.labels) + 1 or not prompt.prefix_ids or any(
                        type(i) is not int or not 0 <= i < len(prompt.prefix_ids) for i in prompt.special_positions):
                    raise ValueError(f"bundle prompt markers do not match {route.name} label schema")
            if {x.name for x in self.session.get_inputs()} != {"input_ids", "attention_mask", "lora_gate", "multilingual_gate"}:
                raise ValueError("v3 encoder inputs mismatch: expected address and multilingual gates on ONE encoder")
        self.load_seconds = time.perf_counter() - t0
        self.lab_index = {lab: i for i, lab in enumerate(LABEL_ORDER)}
        self.stats = {"windows": 0, "address_passes": 0, "address_skipped": 0}

    def _encode(self, ids, gate: float, multilingual_gate: float = 0.0):
        inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                  "lora_gate": np.asarray(gate, dtype=np.float32)}
        if self.bundle.version == 3:
            inputs["multilingual_gate"] = np.asarray(multilingual_gate, dtype=np.float32)
        return self.session.run(None, inputs)[0][0]

    def _window(self, text: str, max_words: Optional[int], want_address: bool, route: Route = HAN_ROUTE) -> List[dict]:
        """One gliner2 extract call on `text` (already the window's text)."""
        norm = text if text and text.endswith((".", "!", "?")) else (text + "." if text else ".")
        words, smap, emap = [], [], []
        for m in route_splitter(route).finditer(norm):
            words.append(m.group().lower()); smap.append(m.start()); emap.append(m.end())
        if max_words is not None and len(words) > max_words:
            words, smap, emap = words[:max_words], smap[:max_words], emap[:max_words]
        prompt = self.prompts[route.name] if hasattr(self, "prompts") else self.prompt
        labels = [lab for lab, _ in route.labels]
        lab_index = {lab: i for i, lab in enumerate(labels)}
        ids, first = prompt.build(words)
        sp = prompt.special_positions
        out: List[dict] = []
        self.stats["windows"] += 1
        passes = [("multilingual", [lab for lab in labels if want_address or lab != "address"])] if route.mode == "multilingual" else [(False, [lab for lab in labels if lab != "address"])]
        if route.mode == "base-address" and want_address:
            if address_cue(norm):
                passes.append((True, ["address"]))
                self.stats["address_passes"] += 1
            else:
                self.stats["address_skipped"] += 1
        for lora, labs in passes:
            hidden = self._encode(ids, 0.0, 1.0) if lora == "multilingual" else self._encode(ids, 1.0 if lora else 0.0)
            wordv = hidden[first]
            q = self.heads.queries(hidden[sp[0]], hidden[sp[1:]], lora)
            if q is None:
                continue
            qi = [lab_index[l] for l in labs]
            caps = [route.caps[i] for i in qi]
            probs = self.heads.span_probs(wordv, q[qi], caps, lora)
            L = len(words)
            for lab, pr in zip(labs, probs):
                starts, widths = np.nonzero(pr >= route.threshold)
                cands = []
                for s, w in zip(starts.tolist(), widths.tolist()):
                    e = s + w + 1
                    if e > L:
                        continue
                    cs, ce = smap[s], emap[e - 1]
                    if norm[cs:ce].strip():
                        cands.append({"label": lab, "start": cs, "end": ce, "score": float(pr[s, w])})
                cands.sort(key=lambda c: c["score"], reverse=True)   # stable, like torch.where order
                kept: List[dict] = []
                for c in cands:
                    if any(c["start"] < k["end"] and k["start"] < c["end"] for k in kept):
                        continue
                    kept.append(c)
                out.extend(kept)
        return out

    def _windows(self, text: str, route: Route = HAN_ROUTE) -> List[Tuple[int, int]]:
        """gliner2 word windows (384 words, 64 overlap), shortened where they would
        exceed MAX_WINDOW_SUBWORDS. Unshortened windows are exactly gliner2's."""
        toks = [(m.start(), m.end(), m.group().lower()) for m in route_splitter(route).finditer(text)]
        if not toks:
            return [(0, len(text))]
        prompt = self.prompts[route.name] if hasattr(self, "prompts") else self.prompt
        cost = [min(len(prompt.ids(w)), MAX_SUBWORDS_PER_WORD) for _, _, w in toks]
        windows, sw, n = [], 0, len(toks)
        while sw < n:
            ew = min(sw + CHUNK_WORDS, n)
            total = sum(cost[sw:ew])
            shortened = False
            while ew > sw + 1 and total > MAX_WINDOW_SUBWORDS:
                ew -= 1
                total -= cost[ew]
                shortened = True
            windows.append((toks[sw][0], toks[ew - 1][1]))
            if ew == n:
                break
            if shortened:
                sw = max(sw + 1, ew - min(CHUNK_OVERLAP, (ew - sw) // 4))
            else:
                sw += CHUNK_WORDS - CHUNK_OVERLAP
        return windows

    def detect_spans(self, text: str, want_address: bool = True, document_route: Optional[str] = None) -> List[dict]:
        """Raw label spans in Python code-point offsets of `text` (door filter applied)."""
        route = self.bundle.route(text, document_route) if hasattr(self, "bundle") else HAN_ROUTE
        if len(text) <= SHORT_TEXT_CHARS:
            spans = self._window(text, None, want_address, route)
        else:
            per_label: Dict[str, List[dict]] = {}
            windows = self._windows(text, route)
            for cs, ce in windows:
                for sp in self._window(text[cs:ce], CHUNK_WORDS, want_address, route):
                    sp = dict(sp, start=sp["start"] + cs, end=sp["end"] + cs)
                    per_label.setdefault(sp["label"], []).append(sp)
            spans = []
            for lab, items in per_label.items():
                spans.extend(resolve_disallow(items))
        res = []
        for sp in spans:
            s, e = sp["start"], min(sp["end"], len(text))
            if not (0 <= s < e):
                continue
            if route.door and sp["label"] == "address" and not door_level(text[s:e]):
                continue
            res.append({**sp, "end": e, "category": dict(route.labels)[sp["label"]]})
        return res


def utf16_offsets(text: str) -> List[int]:
    """Map code-point index -> UTF-16 index (len(text)+1 entries)."""
    out, acc = [0], 0
    for ch in text:
        acc += 2 if ord(ch) > 0xFFFF else 1
        out.append(acc)
    return out
