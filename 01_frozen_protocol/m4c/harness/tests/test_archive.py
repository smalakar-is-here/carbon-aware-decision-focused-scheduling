from archive.pareto import dominates
from archive.epsilon_box import box,insert

def test_T11_pareto(): assert dominates((1,2),(2,3))
def test_T12_epsilon_boundary():
    A=[]; A=insert(A,(.1,.2),(.1,.1)); assert len(A)==1
    A=insert(A,(.15,.25),(.1,.1)); assert len(A)==1
    assert box((1,1),(.1,.1))==(10,10)
