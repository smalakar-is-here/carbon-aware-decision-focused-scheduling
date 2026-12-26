from dataclasses import dataclass
@dataclass
class Machine:
    id:int; region:int; capacity:float; pue:float; power:dict
