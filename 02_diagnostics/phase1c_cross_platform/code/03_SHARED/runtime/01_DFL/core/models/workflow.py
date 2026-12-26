from dataclasses import dataclass, field
import math
@dataclass
class Task:
    id:int; runtime:dict; demand:float; deadline:int
    def slots(self,delta): return {m:math.ceil(v/delta) for m,v in self.runtime.items()}
@dataclass
class Workflow:
    tasks:dict; edges:list
    def validate(self):
        ids=set(self.tasks)
        assert all(a in ids and b in ids for a,b in self.edges)
        return True
    def predecessors(self,i): return [a for a,b in self.edges if b==i]
