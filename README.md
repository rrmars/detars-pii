# Same sentence. Three models. Two left the address in plain text.

![The Leak Test: three PII models redact the same synthetic sentence](assets/leak-test-16x9.gif)

[Try the Leak Test](https://huggingface.co/spaces/DeTars/DeTars-PII-Compare) · [Model and evaluation](https://huggingface.co/DeTars/DeTars-PII) · [PyPI](https://pypi.org/project/detars-pii/)

**DeTars PII 3.1** redacts names, addresses, emails, phone numbers and other identifiers in 27 languages. It runs inference locally on CPU; the first load downloads the pinned model, but text is not sent to a service by this package.

## Results at a glance

| Evaluation | DeTars PII | Best other open PII model |
|---|---|---|
| Independent: 600 new documents, 10 languages | 86.0 average strict F1; 4.0% PII leak | 77.0 F1; 7.2% leak (Urchade) |
| 23 European languages: 2,300 held-out documents | 91.5 strict F1; 1.7% leak | 68.2 F1; 6.0% leak (Fastino) |
| Chinese: public `wan9yu/pii-bench-zh` | 92.1 strict F1 | 56.2 F1 (OpenAI Privacy Filter) |

These are model-card results, not guarantees on new text. The [model card](https://huggingface.co/DeTars/DeTars-PII) lists the comparison settings and evaluation limitations.

## Install and use

Python 3.11 or newer:

```sh
python -m pip install detars-pii
```

```python
from detars_pii import Detector

detector = Detector.from_pretrained()
print(detector.redact("Send it to robin@example.org."))
```

**Microsoft Presidio**

```sh
python -m pip install 'detars-pii[presidio]'
```

```python
from detars_pii.presidio import DeTarsRecognizer

recognizer = DeTarsRecognizer(supported_language="en")
results = recognizer.analyze("Contact robin@example.org.", ["EMAIL_ADDRESS"])
```

**MCP over local stdio**

```sh
uvx --from 'detars-pii[mcp]' detars-pii-mcp
```

The MCP server handles text explicitly passed to its tools; it does not intercept other messages. A hosted agent may already have received the original text before calling a local tool. See [integration instructions](python/INTEGRATIONS.md) for configuring a host or a local model bundle.

## Repository layout

- [`python/`](python/): Python detector, optional Presidio and MCP integrations, and tests.
- [`browser/`](browser/): JavaScript API, static browser app, and build instructions. Inference runs inside a Web Worker.
- [`benchmark/`](benchmark/): offline validation runner and synthetic fixtures. No third-party benchmark data are bundled.

The model can miss PII. Review redacted output before sharing it. This model-only package does not include DeTars app policies, supplementary rules, or a vault.

Source code: [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [browser third-party notices](browser/THIRD_PARTY.md).
