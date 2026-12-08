import json
import os
import sysconfig
from pathlib import Path

import anyio
import pytest
import spacy
from detars_pii import Detector
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.shared.exceptions import MCPError
from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import SpacyNlpEngine

from detars_pii.mcp import create_server
from detars_pii.presidio import DeTarsRecognizer


TEXT = "🙂 e\u0301: jane.doe@example.com, Sampleville; 01/30 123 at https://example.com"
ROWS = [
    ("jane.doe@example.com", "email", "EMAIL", "EMAIL_ADDRESS"),
    ("Sampleville", "location", "ADDRESS", "LOCATION"),
    ("01/30", "card_expiry", "CARD_DETAIL", "CARD_EXPIRY"),
    ("123", "card_cvv", "CARD_DETAIL", "CARD_CVV"),
    ("https://example.com", "url", "IDENTIFIER", "URL"),
]


class SimulatedDetector:
    model_version = "simulated"

    def detect(self, text):
        if text.startswith("FAIL "):
            raise ValueError(text)  # Prove the MCP error path does not expose inputs.
        return [
            dict(start=text.index(value), end=text.index(value) + len(value),
                 label=label, category=category, score=0.75, matched_text=value)
            for value, label, category, _ in ROWS if value in text
        ]

    def redact(self, text):
        for row in reversed(self.detect(text)):
            text = text[:row["start"]] + f'[{row["category"]}]' + text[row["end"]:]
        return text


def test_presidio_recognizer_preserves_offsets_scores_and_categories():
    recognizer = DeTarsRecognizer(SimulatedDetector())
    results = recognizer.analyze(TEXT)
    assert isinstance(results[0], RecognizerResult)
    assert len(results) == len(ROWS)
    for result, (value, label, category, entity_type) in zip(results, ROWS):
        assert TEXT[result.start:result.end] == value
        assert result.entity_type == entity_type
        assert result.score == 0.75
        assert result.recognition_metadata["detars_label"] == label
        assert result.recognition_metadata["detars_category"] == category
        assert result.recognition_metadata["detars_model_version"] == "simulated"
    assert results[0].start == 6  # emoji and a separate combining mark
    assert [result.entity_type for result in recognizer.analyze(TEXT, ["URL"])] == ["URL"]
    assert recognizer.analyze(TEXT, []) == []
    assert recognizer.analyze(TEXT, ["NONEXISTENT"]) == []


def test_presidio_registry_integration_with_explicit_language():
    detector = SimulatedDetector()
    english = DeTarsRecognizer(detector, supported_language="en")
    french = DeTarsRecognizer(detector, supported_language="fr")
    registry = RecognizerRegistry(supported_languages=["en", "fr"])
    registry.add_recognizer(english)
    registry.add_recognizer(french)
    nlp = SpacyNlpEngine()
    nlp.nlp = {language: spacy.blank(language) for language in registry.supported_languages}
    analyzer = AnalyzerEngine(
        registry=registry, nlp_engine=nlp, supported_languages=["en", "fr"],
        log_decision_process=False,
    )
    results = analyzer.analyze(TEXT, language="fr", entities=["EMAIL_ADDRESS"])
    assert len(results) == 1
    result = results[0]
    assert result.recognition_metadata[RecognizerResult.RECOGNIZER_IDENTIFIER_KEY] == french.id
    assert result.recognition_metadata["detars_category"] == "EMAIL"
    assert TEXT[result.start:result.end] == "jane.doe@example.com"
    assert analyzer.analyze(TEXT, language="fr", entities=["EMAIL_ADDRESS"], score_threshold=0.9) == []


def test_mcp_tools_and_safe_errors(caplog):
    async def run():
        async with Client(create_server(detector=SimulatedDetector())) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {"detect_pii", "redact_pii"}
            for tool in tools.values():
                assert tool.input_schema["required"] == ["text"]
                assert tool.output_schema["type"] == "object"

            detected = await client.call_tool("detect_pii", {"text": TEXT})
            assert not detected.is_error
            assert detected.structured_content["model_version"] == "simulated"
            assert detected.structured_content == json.loads(detected.content[0].text)
            assert "jane.doe@example.com" not in detected.content[0].text
            for span, (value, label, category, _) in zip(detected.structured_content["spans"], ROWS, strict=True):
                assert set(span) == {"start", "end", "label", "category", "score"}
                assert TEXT[span["start"]:span["end"]] == value
                assert (span["label"], span["category"]) == (label, category)

            redacted = await client.call_tool("redact_pii", {"text": TEXT})
            assert redacted.structured_content == {
                "model_version": "simulated",
                "redacted_text": "🙂 e\u0301: [EMAIL], [ADDRESS]; [CARD_DETAIL] [CARD_DETAIL] at [IDENTIFIER]",
            }
            assert json.loads(redacted.content[0].text) == redacted.structured_content
            blank = await client.call_tool("detect_pii", {"text": ""})
            assert blank.structured_content == {"model_version": "simulated", "spans": []}

            marker = "sample-input-that-must-not-leak"
            for args in ({"text": [marker]}, {"text": marker, "extra": marker}, {"text": "FAIL " + marker}):
                result = await client.call_tool("detect_pii", args)
                assert result.is_error
                assert result.structured_content is None
                assert marker not in result.content[0].text
            with pytest.raises(MCPError, match="Unknown tool"):
                await client.call_tool("nonexistent", {"text": marker})
            assert marker not in caplog.text

    anyio.run(run)


@pytest.mark.skipif(not os.environ.get("DETARS_PII_TEST_MODEL_DIR"), reason="No model bundle supplied")
def test_pinned_bundle_presidio_and_installed_mcp_stdio():
    model_dir = Path(os.environ["DETARS_PII_TEST_MODEL_DIR"])
    detector = Detector.from_pretrained(model_dir=model_dir)
    recognizer = DeTarsRecognizer(detector)
    examples = [
        ("😀 Please email me at jane.doe@example.com.", "jane.doe@example.com"),
        ("🙂请联系张三，邮箱是 zhang.san@example.com。", "zhang.san@example.com"),
    ]
    expected = []
    for text, email in examples:
        detections = detector.detect(text)
        email_hit = next(hit for hit in detections if hit["label"] == "email")
        result, = recognizer.analyze(text, ["EMAIL_ADDRESS"])
        assert text[result.start:result.end] == email
        assert (result.start, result.end, result.score) == (email_hit["start"], email_hit["end"], email_hit["score"])
        assert result.recognition_metadata["detars_category"] == "EMAIL"
        masked = detector.redact(text)
        assert "[EMAIL]" in masked and email not in masked
        expected.append((text, detections, masked))

    # Use the installed entry point, not a test copy of the server.
    executable = "detars-pii-mcp.exe" if os.name == "nt" else "detars-pii-mcp"
    parameters = StdioServerParameters(
        command=str(Path(sysconfig.get_path("scripts")) / executable),
        args=["--model-dir", str(model_dir)],
        env={"HF_HUB_OFFLINE": "1"},
    )

    async def run():
        # Exercise the initialize handshake used by legacy hosts over real stdio.
        async with Client(parameters, mode="legacy", read_timeout_seconds=180) as client:
            assert client.server_info.name == "detars-pii"
            assert client.server_info.version == "3.1.1"
            assert {tool.name for tool in (await client.list_tools()).tools} == {"detect_pii", "redact_pii"}
            for text, detections, masked in expected:
                detected = await client.call_tool("detect_pii", {"text": text})
                assert not detected.is_error
                assert detected.structured_content["model_version"] == detector.model_version
                # Compare inventory and offsets exactly; don't assume numeric parity.
                assert [{key: row[key] for key in ("start", "end", "label", "category")}
                        for row in detected.structured_content["spans"]] == [
                            {key: row[key] for key in ("start", "end", "label", "category")} for row in detections
                        ]
                redacted = await client.call_tool("redact_pii", {"text": text})
                assert not redacted.is_error
                assert redacted.structured_content == {
                    "model_version": detector.model_version, "redacted_text": masked,
                }

    anyio.run(run)
