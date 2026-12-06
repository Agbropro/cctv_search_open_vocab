import json
from enum import Enum
from pydantic import BaseModel, Field

class DrinkSize(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"

class CoffeeOrder(BaseModel):
    drink_name: str
    size: DrinkSize
    toppings: list[str] = Field(min_length=1)
    extra_hot: bool = False  # Has a default, so it won't be in "required"

# Print formatted JSON schema
schema = CoffeeOrder.model_json_schema()
print(json.dumps(schema, indent=5))
