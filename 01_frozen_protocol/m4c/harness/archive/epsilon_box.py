from .pareto import dominates

def box(v,eps):
    out=[]
    for x,e in zip(v,eps):
        if x>=1: out.append(int(1/e))
        else: out.append(int(x/e))
    return tuple(out)

def lower_corner(v,eps):
    return tuple(i*e for i,e in zip(box(v,eps),eps))

def distance_corner(v,eps):
    c=lower_corner(v,eps)
    return sum((a-b)**2 for a,b in zip(v,c))

def preferred(a,b,eps):
    if dominates(a,b): return True
    if dominates(b,a): return False
    da,db=distance_corner(a,eps),distance_corner(b,eps)
    return da<db

def insert(A,item,eps):
    b=box(item,eps)
    for idx,x in enumerate(A):
        if box(x,eps)==b:
            if preferred(item,x,eps):
                A[idx]=item
            return A
    A.append(item)
    return A
