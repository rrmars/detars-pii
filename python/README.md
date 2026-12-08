# DeTars PII · local Python runtime

```bash
python -m pip install detars-pii
```

```python
from detars_pii import Detector

detector = Detector.from_pretrained()
print(detector.redact("Write to robin@example.org."))
print(detector.detect("请联系李明，邮箱 ming@example.org。"))
```

The first load downloads the pinned ~866 MB public ONNX bundle. Inference is local and CPU-only. For an air-gapped machine, copy the complete bundle and use `Detector.from_pretrained("/path/to/bundle")`. The runtime checks the model manifest and member hashes before loading. No PyTorch or DeTars installation is needed.

This is the **complete dual-route model**, not the multilingual GLiNER2 checkpoint alone. The original document selects the Han route when it has Han characters and no kana or Hangul, otherwise it uses the multilingual route. The Han route uses the base model for non-address labels and its own address adapter and filters for addresses; the multilingual route uses its own fine-tuned adapter. `detect()` gives zero-based, end-exclusive Python Unicode code-point offsets. Masking is best effort; this model-only interface omits the DeTars app's supplementary rules, policy and vault, and cannot guarantee anonymity.

## Integrations

```sh
python -m pip install 'detars-pii[presidio]'
uvx --from 'detars-pii[mcp]' detars-pii-mcp
```

Presidio uses `from detars_pii.presidio import DeTarsRecognizer`. The MCP server handles explicit tool calls over local stdio; it does not intercept other messages. See the [integration guide](https://github.com/rrmars/detars-pii/blob/main/python/INTEGRATIONS.md) for examples.
