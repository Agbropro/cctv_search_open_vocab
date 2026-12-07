"""Compatibility shim re-exporting the query port, domain model, and adapters."""

from src.adapter.fake_query import FakeQueryInterpreter
from src.adapter.ollama_client import ollama_chat
from src.adapter.ollama_query import PARSE_SCHEMA, OllamaQueryInterpreter
from src.domain.enums import Target
from src.domain.models import Query
from src.ports.query import QueryError as QueryUnderstandingError
from src.ports.query import QueryInterpreter

COCO_IDS: dict[str, int] = {target.value: target.coco_id for target in Target}

__all__ = [
    "COCO_IDS",
    "PARSE_SCHEMA",
    "FakeQueryInterpreter",
    "OllamaQueryInterpreter",
    "Query",
    "QueryInterpreter",
    "QueryUnderstandingError",
    "Target",
    "ollama_chat",
]
