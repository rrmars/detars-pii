# Offline validation for DeTars PII 3.1

This runner uses the exact DeTars model-only dual-route ONNX Detector, pinned to `DeTars/DeTars-PII` revision `121f3ecb91f7a9ced30a8b397583af5377605795`. Supply a local copy of the pinned bundle. The Detector chooses the route from the original text, not the dataset's language field. This is not the standalone GLiNER2 checkpoint, the app's masking policies, or a regex ensemble.

## Safe smoke test (no third-party data)

From the release root, use Python 3.11+ in an environment with the runtime installed (`python -m pip install ./python`):

```sh
HF_HUB_OFFLINE=1 python -B benchmark/benchmark.py fixtures --model-dir "$MODEL_DIR"
```

Six original English and Chinese fixtures cover both routes, code-point offsets after an emoji, reserved email and IP examples, and negatives. The smoke reports exact boundary-and-label micro-F1 and union character leak/overmask; it does not assess model quality or rank. Add `--scorer-dir "$SCORER_DIR"` to run the official scorer **on these original fixtures** through the same projection and temporary prediction format. The scores need not equal the fixture-only scorer: upstream trims edge whitespace and has its own definitions and reporting.

## Official newmean public scorer (permission required before obtaining the test data)

The [newmean dataset card](https://huggingface.co/datasets/newmean-ai/pii-dataset/blob/062c374e34f9805b9344a0ef06c5385e616642ae/README.md) licenses the test data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en). The test data and scoring code are separate. Sections 1(i) and 2(a)(1) make the noncommercial condition apply to reproduction, not just publication. An internal, unpublished run supporting a commercial product is not automatically noncommercial. Do not obtain or use the test data for this purpose without written permission from the rights holder covering that use, or a documented determination that it is otherwise permitted. No newmean test data or predictions are included here. You can verify the pipeline with the fixtures while permission is unresolved.

Fetch only the upstream scorer code to a temporary directory outside the release tree. These four files are the script's import closure and their hashes are verified by the runner:

```sh
SCORER_DIR=$(mktemp -d)
export SCORER_DIR
rev=7e2f4a33801d03f983b804554baa189f67ccacd4
base="https://huggingface.co/spaces/newmean-ai/pii-leaderboard/raw/$rev"
mkdir -p "$SCORER_DIR/scripts" "$SCORER_DIR/pii_leaderboard"
for file in scripts/score_public.py pii_leaderboard/__init__.py \
            pii_leaderboard/evaluation.py pii_leaderboard/scoring.py; do
  curl --fail --silent --show-error --location "$base/$file" -o "$SCORER_DIR/$file" || exit 1
done
HF_HUB_OFFLINE=1 python -B benchmark/benchmark.py fixtures \
  --model-dir "$MODEL_DIR" --scorer-dir "$SCORER_DIR"
```

**After clearance only:** obtain `data/test.jsonl` from `newmean-ai/pii-dataset` at `062c374e34f9805b9344a0ef06c5385e616642ae`. Set `NEWMEAN_TEST` to the file path. Keep the file and scratch space outside the release tree. `--confirm-dataset-permission` records an operator decision; it does not grant permission. For this pinned input the runner checks the published LFS SHA-256, retains one prediction record per row (including empty predictions), supplies the explicit output label set to the official scorer, and prints aggregate JSON only. Do not publish the resulting summary without checking the scope of the clearance. On completion remove the scratch scorer copy when no longer needed.

```sh
HF_HUB_OFFLINE=1 python -B benchmark/benchmark.py newmean --model-dir "$MODEL_DIR" \
  --scorer-dir "$SCORER_DIR" --test "$NEWMEAN_TEST" --confirm-dataset-permission
```

The projection uses native `label` rather than masking `category`, preserving distinctions lost in the masking layer. `ip_address` maps to `ID_NUMBER` per upstream; `sensitive_date` maps to `OTHER`, not `DATE_OF_BIRTH`; `location` maps to `ADDRESS` per the detector's location policy. The map emits no `PERSON_L2`, `URL_L2`, or `USERNAME`. No prediction is added, no threshold is tuned, and no unmatched predicted span is dropped for being outside the gold taxonomy. A local newmean public-test result is **not** an official leaderboard result and does not use the private test.
