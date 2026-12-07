"""Domain models and rules."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.domain.enums import Target

VerdictValue = Literal["true", "false", "unknown"]


@dataclass(frozen=True, slots=True)
class Query:
    """A user search request resolved to a detector target and visual attributes."""

    raw: str
    target: Target
    attributes: tuple[str, ...]
    generation: int


@dataclass(frozen=True, slots=True)
class Verdict:
    """One attribute checked against a crop."""

    attribute: str
    verdict: VerdictValue
    reason: str = ""


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of checking every attribute against a crop."""

    verdicts: tuple[Verdict, ...]
    matched: bool
    score: float
    true_count: int
    false_count: int
    unknown_count: int

    @classmethod
    def decide(cls, verdicts: Sequence[Verdict], threshold: float = 0.65) -> "VerificationResult":
        """Build a result: any false fails, score = true/total must meet threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold harus berada pada rentang 0..1")
        rows = tuple(verdicts)
        true_count = sum(row.verdict == "true" for row in rows)
        false_count = sum(row.verdict == "false" for row in rows)
        unknown_count = sum(row.verdict == "unknown" for row in rows)
        score = true_count / len(rows) if rows else 0.0
        return cls(rows, bool(rows) and false_count == 0 and score >= threshold, score, true_count, false_count, unknown_count)
