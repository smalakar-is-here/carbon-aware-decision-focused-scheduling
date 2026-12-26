from dataclasses import dataclass
@dataclass
class Scenario:
    workflow:any; machines:list; carbon:any; delta:int; horizon:int; carbon_budget:float; ci_max:float=1.0
