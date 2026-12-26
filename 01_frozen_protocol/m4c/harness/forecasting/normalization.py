import numpy as np
class TraceNormalizer:
    def __init__(self): self.mean=None; self.std=None
    def fit(self,x):
        x=np.asarray(x,dtype=float); self.mean=x.mean(axis=0); self.std=x.std(axis=0); self.std=np.where(self.std==0,1,self.std); return self
    def transform(self,x): return (np.asarray(x)-self.mean)/self.std
    def inverse_transform(self,x): return np.asarray(x)*self.std+self.mean
