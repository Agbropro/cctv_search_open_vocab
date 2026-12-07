"""Closed vocabularies used by the search domain."""

from enum import IntEnum, StrEnum


class COCO_IDS(IntEnum):
    """Detector class ids for the supported COCO targets."""

    PERSON = 0
    BICYCLE = 1
    CAR = 2
    MOTORCYCLE = 3
    BUS = 5
    TRUCK = 7
    CAT = 15
    DOG = 16


class Target(StrEnum):
    """Canonical target name shared by the domain, LLM schema, and detector."""

    PERSON = "person"
    BICYCLE = "bicycle"
    CAR = "car"
    MOTORCYCLE = "motorcycle"
    BUS = "bus"
    TRUCK = "truck"
    CAT = "cat"
    DOG = "dog"

    @property
    def coco_id(self) -> COCO_IDS:
        """Return the detector class id for this target."""
        return COCO_IDS[self.name]


class COCO_CONTEXT_MAP(StrEnum):
    """Indonesian keyword used to recognise each target in free text."""

    PERSON = "orang"
    BICYCLE = "sepeda"
    CAR = "mobil"
    MOTORCYCLE = "motor"
    BUS = "bus"
    TRUCK = "truk"
    CAT = "kucing"
    DOG = "anjing"