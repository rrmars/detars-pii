"""Register the DeTars PII detector with Microsoft Presidio Analyzer."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from detars_pii import Detector
from presidio_analyzer import EntityRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts


# Preserve distinctions even when DeTars uses one redaction category for several
# labels. Do not map country-neutral identifiers to country-specific types.
ENTITY_TYPES = MappingProxyType({
    "person": "PERSON",
    "email": "EMAIL_ADDRESS",
    "phone_number": "PHONE_NUMBER",
    "address": "ADDRESS",
    "government_id": "GOV_ID",
    "bank_account": "BANK_ACCOUNT",
    "card_number": "CREDIT_CARD",
    "card_expiry": "CARD_EXPIRY",
    "card_cvv": "CARD_CVV",
    "ip_address": "IP_ADDRESS",
    "api_key": "API_KEY",
    "secret": "SECRET",
    "date_of_birth": "DOB",
    "organization": "ORGANIZATION",
    "tax_id": "TAX_ID",
    "location": "LOCATION",
    "sensitive_date": "SENSITIVE_DATE",
    "url": "URL",
})


class DeTarsRecognizer(EntityRecognizer):
    """Expose Detector hits as Presidio results with their original offsets."""

    def __init__(
        self,
        detector: Detector | None = None,
        *,
        model_dir: str | Path | None = None,
        supported_language: str = "en",
    ) -> None:
        if detector is not None and model_dir is not None:
            raise ValueError("Pass either detector or model_dir, not both.")
        self._detector = detector
        self._model_dir = model_dir
        super().__init__(
            supported_entities=list(ENTITY_TYPES.values()),
            supported_language=supported_language,
        )

    def load(self) -> None:
        """Load the pinned bundle unless a detector was provided."""
        if self._detector is None:
            self._detector = Detector.from_pretrained(model_dir=self._model_dir)

    def analyze(
        self,
        text: str,
        entities: list[str] | None = None,
        nlp_artifacts: NlpArtifacts | None = None,
    ) -> list[RecognizerResult]:
        """Analyze original text, without relying on Presidio NLP artifacts."""
        selected = set(self.supported_entities if entities is None else entities)
        if not selected.intersection(self.supported_entities):
            return []
        if self._detector is None:
            raise RuntimeError("DeTars detector is not loaded.")

        results = []
        for hit in self._detector.detect(text):
            # An unknown label is a contract mismatch, not a clean result.
            entity_type = ENTITY_TYPES[hit["label"]]
            if entity_type not in selected:
                continue
            results.append(RecognizerResult(
                entity_type=entity_type,
                start=hit["start"],
                end=hit["end"],
                score=hit["score"],
                recognition_metadata={
                    RecognizerResult.RECOGNIZER_IDENTIFIER_KEY: self.id,
                    RecognizerResult.RECOGNIZER_NAME_KEY: self.name,
                    "detars_label": hit["label"],
                    "detars_category": hit["category"],
                    "detars_model_version": self._detector.model_version,
                },
            ))
        return results
