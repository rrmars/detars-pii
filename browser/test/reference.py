"""Generate an independent native CPU reference for synthetic smoke inputs."""

import json
import sys

from detars_pii import Detector

detector = Detector.from_pretrained(sys.argv[1], threads=2)
cases = {
    'latin': '📧 Contact Alice Example at alice@example.com or +1 202-555-0105.',
    'han': '📧 联系张小明，邮箱 alice@example.com，地址北京市朝阳区示例路88号3单元502室。',
    'japanese': '📧 名前は山田太郎です。連絡先は alice@example.com です。',
    'decomposed': 'Contact E\u0301lodie Laurent at elodie@example.org.',
    'overlapping-windows': 'plain words ' * 169 + 'Contact Alice Example at alice@example.com. ' + 'plain words ' * 30,
    'blank': ' \n\t',
}
reference = {'modelVersion': detector.model_version, 'cases': []}
for name, text in cases.items():
    reference['cases'].append({'name': name, 'text': text, 'spans': detector.detect(text), 'redacted': detector.redact(text)})
print(json.dumps(reference, ensure_ascii=True, allow_nan=False))
