def dominates(a,b): return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
def update(A,item):
 if any(dominates(x,item) for x in A): return A
 return [x for x in A if not dominates(item,x)]+[item]
