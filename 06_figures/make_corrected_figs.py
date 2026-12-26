"""Corrected Figs. 1, 3-6 of Paper 2 (2026-12-23).
usage: python make_corrected_figs.py <M4C_paired_csv> <out_dir>
M4C is read from the raw CSV. Other values are transcribed from:
 TEST_RQ1_RQ2_RESULTS_2026-12-10.md s2; PHASE1_A_..._RESULTS s4-5; PHASE1_B_..._RESULTS s2-3; PHASE1_C_..._RESULTS s2-3."""
import csv, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
src, out = sys.argv[1:3]
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","font.size":7.8,"axes.linewidth":.6,"pdf.fonttype":42})
B,O,G,V,P,K,S="#0072B2","#E69F00","#009E73","#D55E00","#CC79A7","#7F7F7F","#56B4E9"
def clean(*ax):
    for a in ax: a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=7)
def save(f,n): f.savefig(os.path.join(out,n)); plt.close(f)
def ci(a,y,m,lo,hi,c,**k): a.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt="o",ms=4,color=c,capsize=2.5,lw=1.1,**k)

# Fig 1
f=plt.figure(figsize=(7.16,2.75)); a=f.add_axes([0,0,1,1]); a.set_xlim(0,100); a.set_ylim(0,38); a.axis("off")
def box(x,y,w,h,t,s,c,fs=7.0):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.1,rounding_size=0.8",fc="white",ec=c,lw=1.1))
    a.text(x+w/2,y+h-1.5,t,ha="center",va="top",weight="bold",fontsize=7.8); a.text(x+w/2,y+1.5,s,ha="center",va="bottom",fontsize=fs)
st=[("Workflow DAG +\ncarbon trace","tasks, VMs, history",K),("LSTM\nforecaster","carbon intensity",B),("DFL training","$10\\times10$ inner search",O),("Lévy-GJO-JAYA\nscheduler","$30\\times33$ search",G),("Truth\nevaluation","regret on realized $c$",P),("Holm-corrected\ntests","{H3, H4}, {H1, H5}",K)]
w,g=14.2,2.2
for i,(t,s,c) in enumerate(st):
    x=1.5+i*(w+g); box(x,21,w,10,t,s,c)
    if i<5: a.annotate("",(x+w+g-.1,26),(x+w+.1,26),arrowprops=dict(arrowstyle="-|>",lw=.9))
x3=1.5+3*(w+g)+w/2; x2=1.5+2*(w+g)+w/2
a.annotate("",(x2,31.3),(x3,31.3),arrowprops=dict(arrowstyle="-|>",lw=.9,ls="--",connectionstyle="arc3,rad=0.28")); a.text((x2+x3)/2,35.6,"regret feedback (DFL training)",ha="center",fontsize=7,style="italic")
fm=[("Phase-1 C: numerical drift","H200 default vs. T4: up to 10,201 ULP;\n24-28% of units change decision;\nH5 verdict flips in 5-20 of 200 mixes",V,1+w+g+w/2),("Phase-1 B: search error","$10\\times10$ adds about 0.06 regret;\nPtO forecast costs -0.005 to +0.003;\npopulation 120 fails on wide DAGs",O,x2),("Phase-1 A: cap regime","$U_1=C_{\\max}U_2$ never binds ($|$VoI$|\\leq0.02$);\ncaps with $f\\leq0.15$: initialization\nfails in 30-100% of windows",G,x3)]
for i,(t,s,c,tx) in enumerate(fm):
    x=1.5+i*33; box(x,2,31,12.5,t,s,c,7.2); a.annotate("",(tx,20.8),(min(max(tx,x+3),x+28),14.8),arrowprops=dict(arrowstyle="-|>",lw=1,color=c))
save(f,"fig1_architecture_anatomy.pdf")

# Fig 3
d=[-float(r["deltaE"]) for r in csv.DictReader(open(src,encoding="utf-8-sig"))]
n=(sum(x>1e-9 for x in d),sum(abs(x)<=1e-9 for x in d),sum(x<-1e-9 for x in d)); m=sum(d)/len(d); assert n==(384,66,0) and len(d)==450
f,ax=plt.subplots(1,2,figsize=(7.16,2.45),gridspec_kw={"width_ratios":[1,1.25]})
ties=[x for x in d if abs(x)<=1e-9]; pos=[x for x in d if x>1e-9]; bins=[5*i for i in range(int(max(d)//5)+2)]
ax[0].hist([pos,ties],lw=0,bins=bins,stacked=True,color=[V,K],label=[f"CarbonLGMH higher ({n[0]})",f"Tie ({n[1]})"]); ax[0].axvline(m,color="k",ls="--",lw=.9,label=f"Mean +{m:.2f}")
ax[0].plot([],[]," ",label=f"CarbonLGMH lower ({n[2]})"); ax[0].legend(fontsize=6.8,frameon=False); ax[0].set_xlabel("$\\Delta E$ = CarbonLGMH $-$ Greedy-CA-ST (gCO$_2$e)"); ax[0].set_ylabel("Pairs ($n=450$)"); ax[0].set_title("(a) M4C, perfect information",fontsize=8.2)
rows=[("H1, frozen",.01713,.01491,.01917,"1.000"),("H5, frozen",-.000097,-.000249,.000067,"0.151"),("H1, A1",-.000013,-.000352,.000302,"0.511"),("H5, A1",-.000254,-.000582,.000114,"0.121")]
for i,(l,e,lo,hi,p) in enumerate(rows): ci(ax[1],i,e*1e3,lo*1e3,hi*1e3,B if "H1" in l else O); ax[1].text(60,i,f"{e*1e3:+.3f}  ($p$={p})",va="center",fontsize=7)
ax[1].set_xscale("symlog",linthresh=1); ax[1].set_xlim(-2,900); ax[1].set_xticks([-1,0,1,10],["-1","0","1","10"]); ax[1].minorticks_off(); ax[1].axvline(0,color=K,ls=":",lw=.8); ax[1].set_yticks(range(4),[r[0] for r in rows]); ax[1].set_ylim(3.5,-.5)
ax[1].set_xlabel("Treatment $-$ comparator regret ($\\times10^{-3}$, symlog); 95% CI",loc="left"); ax[1].set_title("(b) TEST, DFL vs. DFL contrasts (Holm $p$)",fontsize=8.2)
clean(*ax); f.tight_layout(pad=.4); save(f,"fig3_confirmatory_results.pdf")

# Fig 4
f,ax=plt.subplots(1,2,figsize=(7.16,2.4)); lab=["Frozen\n$U_1$","B15","R1B05","NVH05"]
tr=[0,20,25,51]; va=[None,19,32,55]
for i in range(4):
    ax[0].bar(i-.19,100*tr[i]/60,.36,color=B,label="TRAIN" if i==0 else None); ax[0].text(i-.19,100*tr[i]/60+2,f"{tr[i]}/60",ha="center",fontsize=6.8)
    if va[i] is not None: ax[0].bar(i+.19,100*va[i]/60,.36,color=O,label="VAL" if i==1 else None); ax[0].text(i+.19,100*va[i]/60+2,f"{va[i]}/60",ha="center",fontsize=6.8)
ax[0].set_xticks(range(4),lab); ax[0].set_ylim(0,108); ax[0].set_ylabel("Windows with no feasible\npopulation (%)"); ax[0].legend(frameon=False,fontsize=7,loc="upper left"); ax[0].set_title("(a) Search failure under perfect information",fontsize=8.2)
for i,(e,lo,hi) in enumerate([(-.004,-.012,.005),(.079,.033,.132),(.158,.092,.228),(.035,.008,.069)]): ci(ax[1],i,e,lo,hi,K if i==0 else G)
ax[1].axvline(0,color=K,ls=":",lw=.8); ax[1].set_yticks(range(4),["Frozen $U_1$ (TRAIN)","B15 (VAL)","R1B05 (VAL)","NVH05 (VAL)"]); ax[1].set_ylim(3.5,-.5); ax[1].set_xlabel("VoI of perfect over PtO forecast, failures scored 1; 95% CI"); ax[1].set_title("(b) Forecast value, preference-aware model",fontsize=8.2)
clean(*ax); f.tight_layout(pad=.4); save(f,"fig4_phase1a_voi_feasibility.pdf")

# Fig 5
f,ax=plt.subplots(1,2,figsize=(7.16,2.45)); b=["$10\\times10$\n(training)","$30\\times33$\n(frozen)","$30\\times1056$\n($32\\times$)","$60\\times66$","$120\\times132$"]
ser=[("TRAIN, truth",[.0928,.0320,.0269,.0216,.2082],B),("TRAIN, PtO",[.0882,.0272,.0276,.0225,.2149],S),("VAL, truth",[.1008,.0343,.0269,.0216,.2120],V),("VAL, PtO",[.0957,.0371,.0224,.0207,.2130],O)]
for j,(l,y,c) in enumerate(ser): ax[0].bar([i+(j-1.5)*.2 for i in range(5)],y,.19,color=c,label=l)
ax[0].set_xticks(range(5),b); ax[0].set_ylabel("Mean regret vs. oracle"); ax[0].legend(frameon=False,fontsize=6.8,loc="upper left",bbox_to_anchor=(.2,1)); ax[0].set_title("(a) Regret by search budget",fontsize=8.2)
rows=[("$10\\times10$ penalty, TRAIN",.0610,.0489,.0734,V),("$10\\times10$ penalty, VAL",.0586,.0468,.0707,V),("$32\\times$ gain, TRAIN",-.0004,-.0104,.0092,B),("$32\\times$ gain, VAL",.0146,.0068,.0221,B),("Forecast VoI, TRAIN",-.0048,-.0134,.0033,G),("Forecast VoI, VAL",.0027,-.0059,.0104,G)]
for i,(l,e,lo,hi,c) in enumerate(rows): ci(ax[1],i,e,lo,hi,c)
ax[1].axvline(0,color=K,ls=":",lw=.8); ax[1].set_yticks(range(6),[r[0] for r in rows]); ax[1].set_ylim(5.5,-.5); ax[1].set_xlabel("Regret difference (PtO forecast); 95% CI"); ax[1].set_title("(b) Search effects vs. forecast value",fontsize=8.2)
clean(*ax); f.tight_layout(pad=.4); save(f,"fig5_phase1b_solver_noise.pdf")

# Fig 6
f,ax=plt.subplots(1,3,figsize=(7.16,2.4))
def bars(a,l,v,t,c,yl,ti,top):
    a.bar(range(len(v)),v,.6,color=c); a.set_xticks(range(len(v)),l,fontsize=6.6); a.set_ylabel(yl); a.set_title(ti,fontsize=8.2); a.set_ylim(0,top)
    for i,(x,s) in enumerate(zip(v,t)): a.text(i,x*(1.25 if a.get_yscale()!="linear" else 1)+(.02*top if a.get_yscale()=="linear" else .15),s,ha="center",va="bottom",fontsize=6.8)
ax[0].set_yscale("symlog",linthresh=1); bars(ax[0],["H200 default\nvs. T4","H200 TF32 off\nvs. T4","CPU, 3\nmachines"],[10201,15,0],["10,201","15","0"],[V,O,G],"Max forecast ULP","(a) Forecast drift",1e5); ax[0].set_yticks([0,1,100,10000]); ax[0].minorticks_off()
bars(ax[1],["Default\nTEST","Default\nVAL","TF32 off\nVAL","CPU\nVAL"],[24.1,28.3,22.8,0],["24.1","28.3","22.8","0"],[V,V,O,G],"Units changing decision (%)","(b) Decision changes",35)
bars(ax[2],["H1\nfrozen","H1\nA1","H5\nfrozen","H5\nA1"],[0,0,2.5,10],["0/200","0/200","5/200","20/200"],[B,B,O,O],"Mixes changing verdict (%)","(c) Random T4/H200 mixes",12.5)
clean(*ax); ax[0].tick_params(axis="x",labelsize=6.4); ax[1].tick_params(axis="x",labelsize=6.4); f.tight_layout(pad=.4,w_pad=1); save(f,"fig6_phase1c_tf32_drift.pdf")
