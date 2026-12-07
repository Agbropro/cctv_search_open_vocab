"""Search query domain model."""

from dataclasses import dataclass

from src.domain.enums import Target


@dataclass(frozen=True, slots=True)
class Query:
    """A user search request resolved to a detector target and visual attributes."""

    raw: str
    target: Target
    attributes: tuple[str, ...]
    generation: int
