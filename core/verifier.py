"""Visual-language verification and threshold decision logic."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import cv2
import numpy as np

from core.query import Query, QueryUnderstandingError, ollama_chat

VerdictValue = Literal["true", "false", "unknown"]


class VerificationError(RuntimeError):
    """An image could not be verified by the configured VLM."""


@dataclass(frozen=True, slots=True)
class Verdict:
    attribute: str
    verdict: VerdictValue
    reason: str = ""


@dataclass(frozen=True, slots=True)
class VerificationResult:
    verdicts: tuple[Verdict, ...]
    matched: bool
    score: float
    true_count: int
    false_count: int
    unknown_count: int


class Verifier(Protocol):
    def verify(self, query: Query, crop: np.ndarray, threshold: float) -> VerificationResult: ...


def decide(verdicts: Sequence[Verdict], threshold: float = 0.65) -> VerificationResult:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold harus berada pada rentang 0..1")
    rows = tuple(verdicts)
    true_count = sum(row.verdict == "true" for row in rows)
    false_count = sum(row.verdict == "false" for row in rows)
    unknown_count = sum(row.verdict == "unknown" for row in rows)
    score = true_count / len(rows) if rows else 0.0
    matched = bool(rows) and false_count == 0 and score >= threshold
    return VerificationResult(rows, matched, score, true_count, false_count, unknown_count)


VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["true", "false", "unknown"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "verdict", "reason"],
            },
        }
    },
    "required": ["answers"],
}


class OllamaVerifier:
    def __init__(self, host: str = "http://127.0.0.1:11434", model: str = "qwen2.5vl:3b", timeout: float = 120.0):
        self.host = host
        self.model = model
        self.timeout = timeout

    def verify(self, query: Query, crop: np.ndarray, threshold: float) -> VerificationResult:
        ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise VerificationError("Crop tidak dapat di-encode sebagai JPEG")
        statements = "\n".join(
            f"{index}. The {query.target} {attribute}" for index, attribute in enumerate(query.attributes, 1)
        )
        prompt = (
            f"This is one CCTV crop around a {query.target}. Judge every statement using only clearly visible "
            "evidence. Return true, false, or unknown. Use unknown when the detail is hidden, too small, blurry, "
            "or outside the crop; never guess. Left/right refers to the subject's own body.\n"
            f"Statements:\n{statements}"
        )
        try:
            response = ollama_chat(
                self.host,
                self.model,
                [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [base64.b64encode(encoded.tobytes()).decode("ascii")],
                    }
                ],
                schema=VERIFY_SCHEMA,
                timeout=self.timeout,
            )
            parsed = json.loads(response)
        except (QueryUnderstandingError, json.JSONDecodeError) as exc:
            raise VerificationError(str(exc)) from exc
        raw_answers = parsed.get("answers", [])
        if not isinstance(raw_answers, list):
            raise VerificationError("VLM tidak mengembalikan array answers")
        answers = {
            int(item["id"]): item
            for item in raw_answers
            if isinstance(item, dict) and isinstance(item.get("id"), int)
        }
        verdicts: list[Verdict] = []
        for index, attribute in enumerate(query.attributes, 1):
            answer = answers.get(index, {})
            raw_verdict = answer.get("verdict", "unknown")
            verdict: VerdictValue = raw_verdict if raw_verdict in {"true", "false", "unknown"} else "unknown"
            verdicts.append(Verdict(attribute, verdict, str(answer.get("reason", ""))))
        return decide(verdicts, threshold)


class FakeVerifier:
    """Deterministic all-true verifier for demo mode and service tests."""

    def __init__(self, verdict: VerdictValue = "true") -> None:
        self.verdict = verdict

    def verify(self, query: Query, crop: np.ndarray, threshold: float) -> VerificationResult:
        rows = [Verdict(attribute, self.verdict, "deterministic demo verdict") for attribute in query.attributes]
        return decide(rows, threshold)
