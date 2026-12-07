"""Deterministic, model-free verifier for demo and tests."""

from typing import TYPE_CHECKING

from src.domain.models import Query, Verdict, VerificationResult, VerdictValue

if TYPE_CHECKING:
    import numpy as np


class FakeVerifier:
    """Returns a fixed verdict for every attribute."""

    def __init__(self, verdict: VerdictValue = "true") -> None:
        self.verdict = verdict

    def verify(self, query: Query, crop: "np.ndarray", threshold: float) -> VerificationResult:
        """Return the configured verdict for every attribute."""
        return VerificationResult.decide([Verdict(a, self.verdict, "deterministic demo verdict") for a in query.attributes], threshold)
