"""Deterministic, model-free query interpretation adapter for demo and tests."""

import re

from src.domain.constants import COCO_CONTEXT_KEYWORDS, COLO_MAPPING
from src.domain.enums import Target
from src.domain.models import Query
from src.ports.query import QueryError, QueryInterpreter


class FakeQueryInterpreter(QueryInterpreter):
    """Keyword parser that never calls a model."""

    def interpret(self, raw: str, generation: int) -> Query:
        """Interpret free text with keyword, colour, and object rules."""
        text = re.sub(r"\s+", " ", raw.strip())
        if not text:
            raise QueryError("Query kosong")
        if len(text) > 2_000:
            raise QueryError("Query terlalu panjang (maksimal 2.000 karakter)")
        lowered = text.lower()
        words = set(re.findall(r"\w+", lowered))
        target = next((candidate for keys, candidate in COCO_CONTEXT_KEYWORDS if words & set(keys)), Target.PERSON)
        attributes: list[str] = []
        color = next((english for local, english in COLO_MAPPING.items() if local in lowered), None)
        if color and target is Target.PERSON:
            attributes.append(f"is wearing {color} clothing")
        if "laptop" in lowered:
            attributes.append("is carrying a laptop")
        if words & {"tas", "bag", "backpack", "ransel"}:
            attributes.append("is carrying a bag")
        if "tangan kanan" in lowered or "right hand" in lowered:
            attributes.append("is holding the item with the right hand")
        if not attributes:
            attributes.append(f"matches the requested visual description: {text}")
        return Query(text, target, tuple(dict.fromkeys(attributes)), generation)
