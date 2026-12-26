import numpy as np
def chronological_split(series, train=0.6, val=0.2):
    n=len(series); a=int(n*train); b=int(n*(train+val)); return series[:a],series[a:b],series[b:]
def windows(series, lookback, horizon):
    X=[];Y=[]
    for i in range(len(series)-lookback-horizon+1):
        X.append(series[i:i+lookback]); Y.append(series[i+lookback:i+lookback+horizon])
    return np.asarray(X),np.asarray(Y)
