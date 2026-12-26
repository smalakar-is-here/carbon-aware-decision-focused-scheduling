from dataclasses import dataclass,field
@dataclass
class Schedule:
    assignment:dict=field(default_factory=dict); start:dict=field(default_factory=dict)
    def copy(self): return Schedule(dict(self.assignment),dict(self.start))
@dataclass
class ConstraintViolation:
    name:str; task:any=None; machine:any=None; slot:any=None; observed:any=None; limit:any=None

def check_constraints(s,sc,forecast=True,partial=False):
    v=[]; wf=sc.workflow
    for i in wf.tasks:
        if i not in s.assignment or i not in s.start:
            if not partial:v.append(ConstraintViolation('assignment',i))
            continue
        if s.assignment[i]<0 or s.assignment[i]>=len(sc.machines):v.append(ConstraintViolation('integrality',i))
        if s.start[i]<0 or s.start[i]+wf.tasks[i].slots(sc.delta)[s.assignment[i]]>sc.horizon:v.append(ConstraintViolation('horizon',i))
    for a,b in wf.edges:
        if b in s.start and a in s.start:
            ca=s.start[a]+wf.tasks[a].slots(sc.delta)[s.assignment[a]]
            if ca>s.start[b]:v.append(ConstraintViolation('precedence',b,observed=ca,limit=s.start[b]))
    for t in range(sc.horizon):
        for j,m in enumerate(sc.machines):
            use=sum(wf.tasks[i].demand for i in wf.tasks if i in s.assignment and s.assignment[i]==j and s.start[i]<=t<s.start[i]+wf.tasks[i].slots(sc.delta)[j])
            if use>m.capacity:v.append(ConstraintViolation('capacity',machine=j,slot=t,observed=use,limit=m.capacity))
    carbon=0
    c=sc.carbon.forecast if forecast else sc.carbon.realised
    for i,j in s.assignment.items():
        m=sc.machines[j]
        for t in range(s.start[i],s.start[i]+wf.tasks[i].slots(sc.delta)[j]):
            carbon+=(m.power[i]/1000.0)*m.pue*sc.delta*c[(m.region,t)]
    if (not partial) and carbon>sc.carbon_budget:v.append(ConstraintViolation('carbon_budget',observed=carbon,limit=sc.carbon_budget))
    return v
