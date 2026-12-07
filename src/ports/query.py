"""Outbound port for turning free text into a structured query."""

from typing import Protocol

from src.domain.models import Query


class QueryError(RuntimeError):
    """Raised when a query cannot be interpreted into a usable search."""


class QueryInterpreter(Protocol):
    """Port implemented by every query-understanding adapter."""

    def interpret(self, raw: str, generation: int) -> Query:
        """Interpret free text into a structured query."""
        ...
