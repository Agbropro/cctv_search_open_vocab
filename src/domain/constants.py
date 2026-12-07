"""Static lookups for query interpretation."""

from src.domain.enums import Target

COCO_CONTEXT_KEYWORDS: tuple[tuple[tuple[str, ...], Target], ...] = (
    (("motor", "motorcycle"), Target.MOTORCYCLE),
    (("sepeda", "bicycle"), Target.BICYCLE),
    (("mobil", "car"), Target.CAR),
    (("truk", "truck"), Target.TRUCK),
    (("bus",), Target.BUS),
    (("anjing", "dog"), Target.DOG),
    (("kucing", "cat"), Target.CAT),
    (("orang", "person"), Target.PERSON),
)

COLO_MAPPING: dict[str, str] = {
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
