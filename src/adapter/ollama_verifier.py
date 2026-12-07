"""Ollama-backed visual verification adapter."""

import base64
import json
from typing import TYPE_CHECKING

import cv2

from src.adapter.ollama_client import ollama_chat
from src.domain.models import Query, Verdict, VerificationResult
from src.ports.query import QueryError
from src.ports.verifier import VerificationError, Verifier

if TYPE_CHECKING:
    import numpy as np

VERIFY_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "verdict": {"type": "string", "enum": ["true", "false", "unknown"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "verdict", "reason"],
            },
        }
    },
    "required": ["answers"],
}

PROMPT = (
    "This is one CCTV crop around a {target}. Judge every statement using only clearly visible "
    "evidence. Return true, false, or unknown. Use unknown when the detail is hidden, too small, blurry, "
    "or outside the crop; never guess. Left/right refers to the subject's own body.\n"
    "Statements:\n{statements}"
)


class OllamaVerifier(Verifier):
    """Verifier backed by a local Ollama VLM."""

    def __init__(self, host: str = "http://127.0.0.1:11434", model: str = "qwen2.5vl:3b", timeout: float = 120.0):
        self.host, self.model, self.timeout = host, model, timeout

    def verify(self, query: Query, crop: "np.ndarray", threshold: float) -> VerificationResult:
        """Verify a crop against the query attributes through Ollama."""
        ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise VerificationError("Crop tidak dapat di-encode sebagai JPEG")
        statements = "\n".join(f"{i}. The {query.target} {a}" for i, a in enumerate(query.attributes, 1))
        message = {"role": "user", "content": PROMPT.format(target=query.target, statements=statements), "images": [base64.b64encode(encoded.tobytes()).decode("ascii")]}
        try:
            parsed = json.loads(ollama_chat(self.host, self.model, [message], schema=VERIFY_SCHEMA, timeout=self.timeout))
            raw = parsed["answers"]
        except (QueryError, KeyError, TypeError, ValueError) as exc:
            raise VerificationError(f"VLM verifikasi gagal ({type(exc).__name__})") from exc
        answers = {a["id"]: a for a in raw if isinstance(a, dict) and isinstance(a.get("id"), int)}
        missing = set(range(1, len(query.attributes) + 1)) - answers.keys()
        if missing:
            raise VerificationError(f"VLM tidak menjawab atribut ke-{sorted(missing)}")
        verdicts = [
            Verdict(attribute, (answers[index].get("verdict") if answers[index].get("verdict") in {"true", "false", "unknown"} else "unknown"), str(answers[index].get("reason", "")))
            for index, attribute in enumerate(query.attributes, 1)
        ]
        return VerificationResult.decide(verdicts, threshold)
