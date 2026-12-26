# independent recomputation (scipy + own Holm) from the saved rows
import pandas as pd,numpy as np,sys; from scipy.stats import wilcoxon
d=pd.read_csv(sys.argv[1]); e=d[d.window>=67]
def bw(a,b):
    x=(a.groupby(['topology','gamma','window']).r.mean()-b.groupby(['topology','gamma','window']).r.mean()); P=[];M=[]
    for _,v in x.groupby(level=[0,1]):
        v=v.values; v=np.where(abs(v)<=1e-12,0,v); P.append(wilcoxon(v).pvalue if (v!=0).any() else 1); M.append(v.mean())
    o=np.argsort(P); adj=np.zeros(12); c=0
    for r,i in enumerate(o): c=max(c,min(1,P[i]*(12-r))); adj[i]=c
    return sum((adj<.05)&(np.array(M)<0)),sum((adj<.05)&(np.array(M)>0))
q=lambda a,h=1.,s=60: e[(e.arm==a)&(e.h==h)&(e.slot==s)]
for s in (60,180,300): print(s,{a:(round(q(a,1.,s).r.mean(),4),bw(q(a,1.,s),q('pto',1.,s))) for a in ('ridge_conf0.05','persistence_conf0.05','patchtf_conf0.05','pto_conf0.05','ridge','spo_l0','lstm_fy_l0','r3raw')})
for a,h in (('ridge',.9),('pto',.85),('persistence',.5),('patchtf_pto',.95)): print(a,h,round(q(a,h).r.mean(),4),round(100*q(a,h).feas.mean(),1),'vs pto',bw(q(a,h),q('pto')),'conf vs cut',bw(q(a.replace('tf_pto','tf')+'_conf0.05'),q(a,h)))
print('margin minus ridge',[bw(q('ridge_conf0.05',1.,s),q('ridge',1.,s)) for s in (180,300)], 'max mk/trace',[(q('pto',1.,s).mk.max()/(24*s)).round(2) for s in (180,300)], 'all',[(e[e.slot==s].mk.max()/(24*s)).round(2) for s in (180,300)])
