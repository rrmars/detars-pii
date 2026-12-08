#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline validation for the pinned, model-only DeTars dual-route Detector."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, gettempdir

MODEL_REVISION = "121f3ecb91f7a9ced30a8b397583af5377605795"
MODEL_MANIFEST = "f6e0287087765bf87c61ebf465a55cbd7269d49fe754db1a93d22e68019cbd82"
DATASET_REVISION = "062c374e34f9805b9344a0ef06c5385e616642ae"
DATASET_SHA256 = "adf5315b3415f1fb4f636c585a090fb2b2eb510757cc4cf9164b6a0db667e975"
SCORER_REVISION = "7e2f4a33801d03f983b804554baa189f67ccacd4"
SCORER_FILES = {
    "scripts/score_public.py": "66deaa52c85285a683055789b9cedfcb33aa558ab6c962a2bd621df6da85bc5e",
    "pii_leaderboard/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "pii_leaderboard/evaluation.py": "16c7d6bc6d39f8f68ee565dbdac6ee16c72db42b7511562c796de84d2af79b4b",
    "pii_leaderboard/scoring.py": "e870fe1ea08898c6e9ba74c706c4fef672367e63abf093e4f16e23cdd06cdd9a",
}

# Map native `label`, not `category`: the public masking API collapses DATE/URL
# and LOCATION/ADDRESS. Keep unmatched dates masked (`OTHER`), never as DOB.
LABEL_MAP = {
    "person": "PERSON", "email": "EMAIL", "phone_number": "PHONE",
    "address": "ADDRESS", "government_id": "ID_NUMBER", "bank_account": "FINANCIAL",
    "card_number": "FINANCIAL", "card_expiry": "FINANCIAL", "card_cvv": "FINANCIAL",
    "ip_address": "ID_NUMBER", "api_key": "SECRET", "secret": "SECRET",
    "date_of_birth": "DATE_OF_BIRTH", "organization": "ORG", "tax_id": "ID_NUMBER",
    "location": "ADDRESS", "sensitive_date": "OTHER", "url": "URL",
}
RELEASE_ROOT = Path(__file__).resolve().parent.parent

# Original fixtures; email domains and IPv4 values are documentation-only.
# Annotation needles are converted to Python code-point spans, not byte offsets.
FIXTURES = (
    ("en-01", "en", "📨 For the classroom exercise, enter lantern@example.org in the email field, then close the form.",
     (("lantern@example.org", "EMAIL"),)),
    ("en-02", "en", "Network training card: the sample client's IP address is 192.0.2.44.",
     (("192.0.2.44", "ID_NUMBER"),)),
    ("en-03", "en", "The paper lantern drawing is under the blue folder; no form was submitted.", ()),
    ("zh-01", "zh", "📨 测试表的电子邮箱填写为 origami@example.net，填写后关闭练习页面。",
     (("origami@example.net", "EMAIL"),)),
    ("zh-02", "zh", "网络教学卡片：示例客户端的 IP 地址为 198.51.100.27，请勿连接。",
     (("198.51.100.27", "ID_NUMBER"),)),
    ("zh-03", "zh", "把纸灯笼的草图放在蓝色文件夹下面，不需要提交表格。", ()),
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def outside_release(path):
    if path.resolve().is_relative_to(RELEASE_ROOT):
        raise ValueError("keep external benchmark inputs and scratch space outside the release tree")


def fixture_rows():
    rows = []
    for ident, lang, text, annotations in FIXTURES:
        spans = []
        for needle, label in annotations:
            if text.count(needle) != 1:
                raise ValueError("annotation needle must appear exactly once")
            start = text.index(needle)
            spans.append(dict(start=start, end=start + len(needle), label=label))
        rows.append(dict(id=ident, lang=lang, text=text, spans=spans))
    return rows


def newmean_predictions(detector, rows):
    seen = set()
    for row in rows:
        ident, text = row["id"], row["text"]
        if not isinstance(ident, str) or not ident or ident in seen or not isinstance(text, str):
            raise ValueError("expected unique string ids and string text")
        seen.add(ident)
        spans = set()
        for span in detector.detect(text):
            start, end, label = span["start"], span["end"], span["label"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
                raise ValueError("Detector span outside Unicode code-point bounds")
            if label not in LABEL_MAP:
                raise ValueError("unmapped Detector native label; review adapter and pin")
            spans.add((start, end, LABEL_MAP[label]))
        yield dict(id=ident, spans=[dict(start=s, end=e, label=l) for s, e, l in sorted(spans)])


def span_set(row):
    return {(s["start"], s["end"], s["label"]) for s in row["spans"]}


def covered(spans):
    return {i for start, end, _ in spans for i in range(start, end)}


def fixture_scores(rows, predictions):
    tp = fp = fn = leaked = overmasked = gold_chars = other_chars = 0
    for row, pred_row in zip(rows, predictions, strict=True):
        if row["id"] != pred_row["id"]:
            raise ValueError("fixture/prediction id mismatch")
        gold, pred = span_set(row), span_set(pred_row)
        gc, pc = covered(gold), covered(pred)
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        gold_chars += len(gc)
        other_chars += len(row["text"]) - len(gc)
        leaked += len(gc - pc)
        overmasked += len(pc - gc)
    return dict(documents=len(rows), exact_tp=tp, exact_fp=fp, exact_fn=fn,
                exact_f1=2 * tp / (2 * tp + fp + fn) if tp or fp or fn else None,
                leaked_chars=leaked, gold_chars=gold_chars,
                overmasked_chars=overmasked, non_gold_chars=other_chars,
                leak_rate=leaked / gold_chars if gold_chars else None,
                overmask_rate=overmasked / other_chars if other_chars else None)


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=out)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def verify_scorer(root):
    for name, expected in SCORER_FILES.items():
        if sha(root / name) != expected:
            raise ValueError(f"pinned scorer hash mismatch: {name}")


def official_summary(root, test, predictions):
    # Use a separate isolated Python process; the verified script resolves its
    # own sibling modules, not a package installed on the caller's PYTHONPATH.
    command = [sys.executable, "-I", "-B", str(root / "scripts/score_public.py"),
               "--test", str(test), "--preds", str(predictions),
               "--labels", *sorted(set(LABEL_MAP.values()))]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", check=False)
    if result.returncode:
        raise RuntimeError("upstream scorer failed; inspect locally without publishing row data")
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixtures", "newmean"))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--scorer-dir", type=Path, help="local copy of the pinned upstream scorer")
    parser.add_argument("--test", type=Path, help="permission-cleared, pinned newmean test JSONL")
    parser.add_argument("--confirm-dataset-permission", action="store_true",
                        help="operator confirmed permission for this specific evaluation purpose")
    args = parser.parse_args()
    newmean = args.mode == "newmean"
    scorer_root = args.scorer_dir.resolve() if args.scorer_dir else None
    if newmean and not args.confirm_dataset_permission:
        parser.error("newmean evaluation requires prior permission for the intended use")
    if newmean and (args.test is None or scorer_root is None):
        parser.error("newmean requires --test and --scorer-dir")
    if not newmean and (args.test is not None or args.confirm_dataset_permission):
        parser.error("fixtures takes no external test data or permission flag")
    if scorer_root:
        outside_release(scorer_root)
        scratch_root = Path(gettempdir()).resolve()
        outside_release(scratch_root)
        verify_scorer(scorer_root)
    if newmean:
        test = args.test.resolve()
        outside_release(test)
        if sha(test) != DATASET_SHA256:
            parser.error("newmean test file does not match the pinned data/test.jsonl SHA-256")

    import detars_pii

    if (detars_pii.MODEL_REVISION != MODEL_REVISION
            or sha(args.model_dir / "manifest.json") != MODEL_MANIFEST):
        parser.error("only the pinned DeTars production Detector and bundle are supported")
    detector = detars_pii.Detector.from_pretrained(args.model_dir, threads=args.threads, local_files_only=True)
    output = dict(model_revision=MODEL_REVISION, model_manifest_sha256=MODEL_MANIFEST,
                  model_version=detector.model_version, threads=args.threads)
    if not newmean:
        rows = fixture_rows()
        predictions = list(newmean_predictions(detector, rows))
        output.update(evaluation="original synthetic fixture smoke; not a benchmark rank",
                      fixture_metrics=fixture_scores(rows, predictions))
    else:
        output.update(evaluation="local newmean public test; not a leaderboard result",
                      dataset_revision=DATASET_REVISION, dataset_sha256=DATASET_SHA256)

    if scorer_root:
        # No predictions remain after a normal exit or an exception.
        with TemporaryDirectory(prefix="detars-eval-", dir=scratch_root) as scratch:
            paths = Path(scratch)
            preds = paths / "preds.jsonl"
            if newmean:
                write_jsonl(preds, newmean_predictions(detector, read_jsonl(test)))
            else:
                test = paths / "original-fixtures.jsonl"
                write_jsonl(test, rows)
                write_jsonl(preds, predictions)
            output.update(scorer_revision=SCORER_REVISION,
                          label_map_revision="detars-to-newmean-v1",
                          official_metrics=official_summary(scorer_root, test, preds))
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"Validation stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
