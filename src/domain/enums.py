from enums import Enum

class COCO_IDS(Enum):
    PERSON = 0
    BICYCLE = 1
    CAR = 2
    MOTORCYCLE = 3
    BUS = 5
    TRUCK = 7
    CAT = 15
    DOG = 16
    
    
class COCO_CONTEXT_MAP(Enum):
    PERSON = "orang"
    BICYCLE = "sepeda"
    CAR = "mobil"
    MOTORCYCLE = "motor"
    BUS = "bus"
    TRUCK = "truk"
    CAT = "kucing"
    DOG = "anjing"