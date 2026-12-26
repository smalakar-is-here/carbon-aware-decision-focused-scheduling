def _slots(s,i,sc): return sc.workflow.tasks[i].slots(sc.delta)[s.assignment[i]]

def _facility_energy_component(i,j,q,sc):
 return (sc.machines[j].power[i]/1000.0) * sc.machines[j].pue * q * sc.delta

def direct_f1(schedule,scenario,truth=True):
 c=scenario.carbon.realised if truth else scenario.carbon.forecast; out=0.0
 for i,j in schedule.assignment.items():
  m=scenario.machines[j]
  for t in range(schedule.start[i],schedule.start[i]+_slots(schedule,i,scenario)):
   out += (m.power[i]/1000.0) * m.pue * scenario.delta * c[(m.region,t)]
 return out

def direct_f2(schedule,scenario):
 return sum(_facility_energy_component(i,j,_slots(schedule,i,scenario),scenario) for i,j in schedule.assignment.items())

def direct_f3(schedule,scenario):
 return sum(1 for i in schedule.assignment if schedule.start[i]+_slots(schedule,i,scenario)>scenario.workflow.tasks[i].deadline)/len(schedule.assignment)

def direct_f4(schedule,scenario):
 return scenario.delta*max(schedule.start[i]+_slots(schedule,i,scenario) for i in schedule.assignment)
