
from src.domain.constants import COCO_IDS

COCO_CONTEXT_MAP:  tuple[tuple[tuple[str, ...], str], ...] = (
        (("motor", "motorcycle"), "motorcycle"),
        (("sepeda", "bicycle"), "bicycle"),
        (("mobil", "car"), "car"),
        (("truk", "truck"), "truck"),
        (("bus",), "bus"),
        (("anjing", "dog"), "dog"),
        (("kucing", "cat"), "cat"),
    )

COLO_MAPPING: dict[str, str] =  {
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
    
LLM_PARSE = {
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