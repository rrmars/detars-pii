# DeTars PII integrations

Use the pinned DeTars PII 3.1 detector from Python in Microsoft Presidio or from a local MCP host. Both integrations use `detars-pii`; neither downloads an alternate model or sends input to an inference service.

## Install

Use Python 3.11 or later:

```sh
python -m pip install 'detars-pii[presidio,mcp]'
```

Choose just `[presidio]` or `[mcp]` if you only need one. To install from source, run this from the repository root:

```sh
python -m pip install './python[presidio,mcp]'
```

By default, the first model load downloads and caches the pinned public weights if needed. To load without a model download, give the integration an existing, complete pinned bundle directory. The bundle files are verified by `detars-pii`.

## Presidio

Register `DeTarsRecognizer` with your existing `AnalyzerEngine` (and its local NLP engine):

```python
from detars_pii.presidio import DeTarsRecognizer
from presidio_analyzer import AnalyzerEngine

recognizer = DeTarsRecognizer(supported_language="en")
analyzer = AnalyzerEngine(log_decision_process=False)  # Configure its NLP model as needed.
analyzer.registry.add_recognizer(recognizer)

text = "Contact jane.doe@example.com."
results = analyzer.analyze(text=text, language="en", entities=["EMAIL_ADDRESS"])
```

`AnalyzerEngine()` can load or download its own NLP model. The recognizer itself does not use Presidio's NLP artifacts: call `recognizer.analyze(text, entities=["EMAIL_ADDRESS"])` to use it on its own, without a separate NLP model or competing recognizers. For a local-only bundle use `DeTarsRecognizer(model_dir="/path/to/model-bundle")`. To register more languages, share a `Detector` instance and register one recognizer per language supported by your analyzer; the registration language selects the Presidio recognizer, not the DeTars model route.

The adapter maps the model's raw labels to Presidio entity types, preserving distinctions such as expiry versus CVV. Each `RecognizerResult` includes the model score and the original end-exclusive Python Unicode code-point offsets. The original `detars_label`, `detars_category`, and `detars_model_version` are in `recognition_metadata`. Types are different from redaction categories: for example `location` → `LOCATION` with category `ADDRESS`; `sensitive_date` → `SENSITIVE_DATE` and `url` → `URL`, both with category `IDENTIFIER`. See `ENTITY_TYPES` in the adapter for the complete mapping. `AnalyzerEngine` can filter or deduplicate results and include results from other recognizers; use the direct adapter for results attributable only to this detector. Keep Presidio decision tracing off for sensitive inputs.

## Local stdio MCP

Launch `detars-pii-mcp` from an MCP host. Example for a host that uses an `mcpServers` JSON configuration:

```json
{
  "mcpServers": {
    "detars-pii": {
      "command": "/absolute/path/to/venv/bin/detars-pii-mcp",
      "args": ["--model-dir", "/absolute/path/to/model-bundle"]
    }
  }
}
```

Substitute the installed executable path. Use an empty `args` array to let the server locate or download the pinned bundle. The server starts without loading the model; the first valid call loads it and may take longer. For development, `python -m detars_pii.mcp` is equivalent to the installed command.

Both tools accept exactly `{"text": "…"}` and return structured JSON plus a JSON text fallback:

| Tool | Result fields |
| --- | --- |
| `detect_pii` | `model_version`, `spans` (`start`, `end`, `label`, `category`, `score`; no matched text) |
| `redact_pii` | `model_version`, `redacted_text` (the detector's category masking) |

Offsets are end-exclusive Python Unicode code-point indices, not UTF-16 indices or byte offsets. For example, in `"🙂abc"` the `a` begins at offset `1`.

The server only processes text explicitly passed to a tool. It does not intercept, redact, or block other messages or outbound requests. This server does not log tool text, but the MCP host or agent provider may retain or receive tool inputs or outputs. In particular, a hosted agent may already have seen raw text before calling a local tool. For redaction before upload, invoke the local detector in your application before passing text to the hosted agent. Redaction can miss PII; review the result before treating it as safe to share.

## Migrate from the early integration wheel

If you installed `detars-pii-integrations` from an earlier model release, uninstall that separate distribution before installing the extras above. The new distribution includes compatibility imports under `detars_pii_integrations`; new code should use `detars_pii.presidio` and `detars_pii.mcp`.

## Test

From the checkout root:

```sh
python -m pip install './python[presidio,mcp,test]'
python -m pytest python/tests
```

The default tests use a simulated detector with real Presidio and MCP APIs. To also run the real-bundle smoke test, set `DETARS_PII_TEST_MODEL_DIR` to the pinned bundle directory and rerun the same command.
