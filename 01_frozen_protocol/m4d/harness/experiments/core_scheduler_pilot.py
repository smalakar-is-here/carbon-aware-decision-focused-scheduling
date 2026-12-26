import yaml, random
from models.workflow import *
from models.machine import *
from models.carbon_trace import *
from models.scenario import *
from scheduler.frozen_decoder import decode
from evaluation.objectives import *
from evaluation.normalization import normalize
from archive.pareto import update
from archive.epsilon_box import insert,box

def build():
 tasks={i:Task(i,{0:1,1:2,2:1},1,10) for i in range(6)}
 tasks[1].runtime={0:2,1:3,2:2}; tasks[2].runtime={0:1,1:2,2:1}
 wf=Workflow(tasks,[(0,1),(0,2),(1,3),(2,4),(3,5),(4,5)])
 ms=[Machine(0,0,2,1.2,{i:1 for i in tasks}),Machine(1,1,1,1.1,{i:1.5 for i in tasks}),Machine(2,2,2,1.3,{i:.8 for i in tasks})]
 c={(r,t):.2+.05*((r+t)%4) for r in range(3) for t in range(12)}
 rc={(r,t):.3+.03*((r*2+t)%5) for r in range(3) for t in range(12)}
 return Scenario(wf,ms,CarbonTrace(rc,c),1,12,100)

def main():
 sc=build(); n=len(sc.workflow.tasks); z=([1.0,.9,.8,.7,.6,.1],[[0.1,0.2,0.9] for _ in range(n)],[0.0,0.0,0.0,0.0,0.0,0.0])
 s=decode(z,sc); assert s
 vals=[direct_f1(s,sc),direct_f2(s,sc),direct_f3(s,sc),direct_f4(s,sc)]
 pred_carbon=direct_f1(s,sc,truth=True)
 pred_energy=direct_f2(s,sc)
 print('diagnostics', {'decoder_predicted_carbon':pred_carbon,'direct_recomputed_carbon':vals[0],'absolute_carbon_difference':abs(pred_carbon-vals[0]),'decoder_predicted_energy':pred_energy,'direct_recomputed_energy':vals[1],'absolute_energy_difference':abs(pred_energy-vals[1])})
 print('schedule',s.assignment,s.start)
 print('objectives',vals)
 print('norm',normalize(vals,sc))
 A=update([],tuple(normalize(vals,sc))); print('pareto',A)
 print('epsilon',box(A[0],(.1,.1,.1,.1)))
if __name__=='__main__': main()
