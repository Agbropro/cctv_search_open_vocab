"""Compatibility shim re-exporting the verifier port, domain rule, and adapters."""

from src.adapter.fake_verifier import FakeVerifier
from src.adapter.ollama_verifier import VERIFY_SCHEMA, OllamaVerifier
from src.domain.models import Verdict, VerdictValue, VerificationResult
from src.ports.verifier import VerificationError, Verifier

decide = VerificationResult.decide

__all__ = [
    "VERIFY_SCHEMA",
    "FakeVerifier",
    "OllamaVerifier",
    "Verdict",
    "VerdictValue",
    "VerificationError",
    "VerificationResult",
    "Verifier",
    "decide",
]
