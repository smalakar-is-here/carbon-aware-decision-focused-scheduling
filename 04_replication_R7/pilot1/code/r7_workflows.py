"""Real workflows -> R7 instances. Rules: 20-1000 tasks; serial time on the slowest VM plus transfers <= 48 h, so no schedule started
within 24 h can outlast the 72 h trace; up to 2 per family by fixed-seed draw. Recorded run time = time at mean VM speed (min 1 s)."""
import sys, gzip, json, glob, os, pickle, collections, numpy as np
import r7_engine as G
D, OUT = sys.argv[1:3]
SPEED = np.array([13.5, 20.5] * 4) / 17.; PW = np.array([.08 + .35 * .25 ** 1.4, .08 + .35 * .75 ** 1.4] * 4); VZ = np.repeat(np.arange(4), 2); BW = 100.
keep = collections.defaultdict(list); why = collections.Counter(); per = collections.Counter()
for f in sorted(glob.glob(D + "/wf/*.gz")):
    n = os.path.basename(f)[:-8]; fam = "/".join(n.split("__")[:2]); w = json.load(gzip.open(f))["workflow"]; S = w["specification"]; T = S["tasks"]
    if fam.startswith("streamflow"): fam = "streamflow/1000genome"
    per[fam] += 1
    if not 20 <= len(T) <= 1000: why["size"] += 1; continue
    rt = {}
    for e in w["execution"]["tasks"]: rt[e["id"]] = float(e.get("runtimeInSeconds") or 0)
    ids = [t["id"] for t in T]; ix = {q: i for i, q in enumerate(ids)}
    if len(ix) != len(ids) or any(q not in rt for q in ids): why["missing run time or duplicate id"] += 1; continue
    sz = {q["id"]: float(q.get("sizeInBytes") or 0) for q in S.get("files", [])}
    pr = [sorted({ix[p] for p in t.get("parents", []) if p in ix}) for t in T]
    deg = [len(p) for p in pr]; ch = [[] for _ in T]
    for t, p in enumerate(pr):
        for q in p: ch[q].append(t)
    st = [i for i in range(len(T)) if deg[i] == 0]; o = []
    while st:
        i = st.pop(0); o.append(i)
        for c in ch[i]:
            deg[c] -= 1
            if deg[c] == 0: st.append(c)
    if len(o) != len(T): why["cycle"] += 1; continue
    new = {a: b for b, a in enumerate(o)}
    out = [set(T[i].get("outputFiles") or []) for i in o]; inp = [set(T[i].get("inputFiles") or []) for i in o]
    P = [sorted(new[q] for q in pr[i]) for i in o]; cm = [[sum(sz.get(x, 0.) for x in out[q] & inp[t]) * 8e-6 / BW for q in P[t]] for t in range(len(o))]
    dur = np.array([max(1., rt[ids[i]]) for i in o])[:, None] / SPEED[None]
    d = G.make(dur, PW, VZ, P, cm)
    if d["tub"] > 48 * 3600: why["could outlast the trace"] += 1; continue
    d.update(name=n, family=fam, hours=float(sum(max(1., rt[q]) for q in ids) / 3600)); keep[fam].append(d)
rng = np.random.default_rng(20261224); sel = []
for fam in sorted(keep):
    k = keep[fam]; sel += [k[i] for i in sorted(rng.choice(len(k), min(2, len(k)), replace=False))]
pickle.dump(sel, open(OUT + "/workflows.pkl", "wb"))
print("excluded:", dict(why)); print("eligible per family:", {f: (len(keep[f]), per[f]) for f in sorted(per)}); print("selected", len(sel))
for d in sel: print("  %-75s N=%4d task-hours=%7.2f serial bound h=%6.2f" % (d["name"][:75], len(d["topo"]), d["hours"], d["tub"] / 3600))
