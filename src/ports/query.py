"""Outbound port for turning free text into a structured query."""

from abc import ABC, abstractmethod

from src.domain.models import Query


class QueryError(RuntimeError):
    """Raised when a query cannot be interpreted into a usable search."""


class QueryInterpreter(ABC):
    """Port implemented by every query-understanding adapter."""

    @abstractmethod
    def interpret(self, raw: str, generation: int) -> Query:
        """Interpret free text into a structured query."""
        ...
