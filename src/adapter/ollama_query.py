"""Ollama-backed query interpretation adapter."""

import json

from src.adapter.ollama_client import ollama_chat
from src.domain.enums import Target
from src.domain.models import Query
from src.ports.query import QueryError, QueryInterpreter

PARSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "enum": [t.value for t in Target]},
        "attributes": {"type": "array", "minItems": 1, "maxItems": 12, "items": {"type": "string", "minLength": 1}},
    },
    "required": ["target", "attributes"],
}

PROMPT = (
    "Ubah permintaan pencarian CCTV berikut menjadi JSON. Permintaan bisa berbahasa Indonesia atau Inggris.\n"
    f"- target wajib salah satu dari: {', '.join(t.value for t in Target)}.\n"
    "- attributes berisi pernyataan visual bahasa Inggris yang singkat dan independen. "
    "Setiap pernyataan harus dapat dinilai dari satu crop, harus diawali kata kerja seperti 'is wearing' "
    "atau 'is carrying', dan tidak boleh menambah detail yang tidak disebut pengguna.\n"
    "- Pecah deskripsi majemuk menjadi ciri terpisah.\n"
    "Permintaan: {text}"
)


class OllamaQueryInterpreter(QueryInterpreter):
    """Query interpreter backed by a local Ollama VLM."""

    def __init__(self, host: str = "http://127.0.0.1:11434", model: str = "qwen2.5vl:3b", timeout: float = 60.0):
        self.host, self.model, self.timeout = host, model, timeout

    def interpret(self, raw: str, generation: int) -> Query:
        """Interpret free text through Ollama into a Query."""
        text = raw.strip()
        if not text:
            raise QueryError("Query kosong")
        if len(text) > 2_000:
            raise QueryError("Query terlalu panjang (maksimal 2.000 karakter)")
        content = ollama_chat(self.host, self.model, [{"role": "user", "content": PROMPT.format(text=text)}], schema=PARSE_SCHEMA, timeout=self.timeout)
        try:
            parsed = json.loads(content)
            target = Target(parsed["target"])
            attributes = tuple(item.strip() for item in parsed["attributes"] if isinstance(item, str) and item.strip())
        except (ValueError, KeyError, TypeError) as exc:
            raise QueryError(f"Respons VLM tidak valid ({type(exc).__name__})") from exc
        if not attributes:
            raise QueryError("VLM tidak mengembalikan ciri")
        return Query(text, target, attributes, generation)
