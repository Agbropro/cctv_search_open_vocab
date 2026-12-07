"""Outbound port for verifying a crop against query attributes."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from src.domain.models import Query, VerificationResult

if TYPE_CHECKING:
    import numpy as np


class VerificationError(RuntimeError):
    """Raised when a crop cannot be verified."""


class Verifier(ABC):
    """Port implemented by every visual verification adapter."""

    @abstractmethod
    def verify(self, query: Query, crop: "np.ndarray", threshold: float) -> VerificationResult:
        """Verify a crop against the query attributes."""
        ...
