"""Natural-language query interpretation for CCTV search."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

COCO_IDS = {
    "person": 0,
    "bicycle": 1,
    "car": 2,
    "motorcycle": 3,
    "bus": 5,
    "truck": 7,
    "cat": 15,
    "dog": 16,
}


class QueryUnderstandingError(RuntimeError):
    """The configured VLM could not produce a safe, usable query."""


@dataclass(frozen=True, slots=True)
class Query:
    raw: str
    target: str
    attributes: tuple[str, ...]
    generation: int

    def describe(self) -> str:
        details = "\n".join(f"{index}. {attribute}" for index, attribute in enumerate(self.attributes, 1))
        return (
            f"Aku mengerti targetnya **{self.target}**, dengan ciri:\n{details}\n\n"
            "Pemantauan semua kamera sudah dimulai. Ketik ulang bila tafsiran ini keliru."
        )


class QueryInterpreter(Protocol):
    def understand(self, raw: str, generation: int) -> Query: ...


PARSE_SCHEMA = {
    "type": "object",
    "properties": {
        "target": {"type": "string", "enum": list(COCO_IDS)},
        "attributes": {
            "type": "array",
            "minItems": 1,
            "items": {"type": "string"},
        },
    },
    "required": ["target", "attributes"],
}


def ollama_chat(
    host: str,
    model: str,
    messages: list[dict[str, object]],
    *,
    schema: dict[str, object],
    timeout: float,
) -> str:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": 1024},
    }
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except (OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise QueryUnderstandingError(f"Ollama tidak tersedia atau responsnya rusak ({type(exc).__name__})") from exc
    try:
        return str(payload["message"]["content"])
    except (KeyError, TypeError) as exc:
        raise QueryUnderstandingError("Respons Ollama tidak memiliki message.content") from exc


class OllamaQueryInterpreter:
    def __init__(self, host: str = "http://127.0.0.1:11434", model: str = "qwen2.5vl:3b", timeout: float = 60.0):
        self.host = host
        self.model = model
        self.timeout = timeout

    def understand(self, raw: str, generation: int) -> Query:
        text = raw.strip()
        if not text:
            raise QueryUnderstandingError("Query kosong")
        if len(text) > 2_000:
            raise QueryUnderstandingError("Query terlalu panjang (maksimal 2.000 karakter)")
        prompt = (
            "Ubah permintaan pencarian CCTV berikut menjadi JSON. Permintaan bisa berbahasa Indonesia atau Inggris.\n"
            f"- target wajib salah satu dari: {', '.join(COCO_IDS)}.\n"
            "- attributes berisi pernyataan visual bahasa Inggris yang singkat dan independen. "
            "Setiap pernyataan harus dapat dinilai dari satu crop, harus diawali kata kerja seperti 'is wearing' "
            "atau 'is carrying', dan tidak boleh menambah detail yang tidak disebut pengguna.\n"
            "- Pecah deskripsi majemuk menjadi ciri terpisah.\n"
            f"Permintaan: {text}"
        )
        response = ollama_chat(
            self.host,
            self.model,
            [{"role": "user", "content": prompt}],
            schema=PARSE_SCHEMA,
            timeout=self.timeout,
        )
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError as exc:
            raise QueryUnderstandingError("VLM tidak mengembalikan JSON yang valid") from exc
        target = parsed.get("target")
        if target not in COCO_IDS:
            raise QueryUnderstandingError("Target hasil parser tidak didukung detector")
        raw_attributes = parsed.get("attributes")
        if not isinstance(raw_attributes, list):
            raise QueryUnderstandingError("Parser tidak mengembalikan daftar ciri")
        attributes = tuple(
            item.strip() for item in raw_attributes if isinstance(item, str) and item.strip()
        )
        if not attributes:
            raise QueryUnderstandingError("Parser mengembalikan daftar ciri kosong")
        if len(attributes) > 12:
            raise QueryUnderstandingError("Parser menghasilkan terlalu banyak ciri")
        return Query(text, str(target), attributes, generation)


class FakeQueryInterpreter:
    """Small deterministic parser for demo/test mode; never calls a model."""

    TARGETS = (
        (("motor", "motorcycle"), "motorcycle"),
        (("sepeda", "bicycle"), "bicycle"),
        (("mobil", "car"), "car"),
        (("truk", "truck"), "truck"),
        (("bus",), "bus"),
        (("anjing", "dog"), "dog"),
        (("kucing", "cat"), "cat"),
    )

    def understand(self, raw: str, generation: int) -> Query:
        text = re.sub(r"\s+", " ", raw.strip())
        if not text:
            raise QueryUnderstandingError("Query kosong")
        if len(text) > 2_000:
            raise QueryUnderstandingError("Query terlalu panjang (maksimal 2.000 karakter)")
        lowered = text.lower()
        target = "person"
        for words, candidate in self.TARGETS:
            if any(re.search(rf"\b{re.escape(word)}\b", lowered) for word in words):
                target = candidate
                break

        attributes: list[str] = []
        colors = {
            "hijau tua": "dark green",
            "biru tua": "dark blue",
            "biru muda": "light blue",
            "hijau": "green",
            "biru": "blue",
            "merah": "red",
            "hitam": "black",
            "putih": "white",
            "kuning": "yellow",
        }
        color = next((english for local, english in colors.items() if local in lowered), None)
        if color and target == "person":
            attributes.append(f"is wearing {color} clothing")
        if "laptop" in lowered:
            attributes.append("is carrying a laptop")
        if any(word in lowered for word in ("tas", "bag", "backpack", "ransel")):
            attributes.append("is carrying a bag")
        if "tangan kanan" in lowered or "right hand" in lowered:
            attributes.append("is holding the item with the right hand")
        if not attributes:
            attributes.append(f"matches the requested visual description: {text}")
        return Query(text, target, tuple(dict.fromkeys(attributes)), generation)
