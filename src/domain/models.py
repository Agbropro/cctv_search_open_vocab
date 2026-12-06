from dataclasses import dataclass
from pydantic import BaseModel, Field
from src.domain.constants import COCO_IDS
from enums import Enum

@dataclass(frozen=True, slots=True)
class Query:
    raw: str
    target: str
    attributes: tuple[str, ...]
    generation: int
    
CocoTarget = Enum(
    "CocoTarget",
    {member.name: member.name.lower() for member in COCO_IDS},
    type=str,
)

class LLMParseResult(BaseModel):
    target: CocoTarget
    attributes: list[str] = Field(min_length=1)

    # Optional helper: convert the LLM's string back to your COCO_IDS integer enum!
    @property
    def coco_id(self) -> COCO_IDS:
        return COCO_IDS[self.target.name]


# 3. Auto-generated JSON schema (produces strings: ["person", "bicycle", ...])
PARSE_SCHEMA: dict[str, Any] = LLMParseResult.model_json_schema()

#model_json_schema automatically creates required fields, type based on the  model definition (object), and enum values based on the CocoTarget enum. This schema can be used for validating LLM outputs or for generating prompts that require structured responses.

    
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