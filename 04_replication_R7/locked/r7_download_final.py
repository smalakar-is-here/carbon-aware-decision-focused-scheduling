"""R7 final-period download, 2025-07-01 to 2026-11-30 UTC. Refuses to run without a verified lock."""
import json, sys, time, datetime as dt, urllib.request as u, os, gzip
from concurrent.futures import ThreadPoolExecutor
import r7_final; r7_final.verify_lock(); OUT = '../data'
T0 = dt.datetime(2025,7,1,tzinfo=dt.timezone.utc); T1 = dt.datetime(2026,12,1,tzinfo=dt.timezone.utc)
MS0, MS1 = int(T0.timestamp()*1000), int(T1.timestamp()*1000)
F = {1223:"lignite",1224:"nuclear",1225:"wind_off",1226:"hydro",1227:"other_conv",1228:"other_ren",4066:"biomass",4067:"wind_on",4068:"solar",4069:"hard_coal",4070:"pumped",4071:"gas"}
Z = ["50Hertz","Amprion","TenneT","TransnetBW"]
def g(url, raw=False):
    err = None
    for k in range(5):
        try:
            with u.urlopen(u.Request(url, headers={"User-Agent":"python-urllib"}), timeout=40) as r:
                b = r.read(); return b if raw else json.loads(b)
        except u.HTTPError as e:
            if e.code == 404: return None
            err = e
        except Exception as e: err = e
        time.sleep(1+2*k)
    raise RuntimeError(url+" "+repr(err))
def save(name, obj):
    with gzip.open(f"{OUT}/{name}.json.gz","wt") as f: json.dump(obj, f)
def smard():
    idx = []
    with ThreadPoolExecutor(8) as ex:
        ix = dict(zip([(f,z) for f in F for z in Z], ex.map(lambda a: g(f"https://www.smard.de/app/chart_data/{a[0]}/{a[1]}/index_hour.json"), [(f,z) for f in F for z in Z])))
        for (f,z),j in ix.items():
            for w in (j or {}).get("timestamps", []):
                if MS0-7*864e5 <= w < MS1: idx.append((f,z,w))
        res = list(ex.map(lambda a: g(f"https://www.smard.de/app/chart_data/{a[0]}/{a[1]}/{a[0]}_{a[1]}_hour_{a[2]}.json"), idx))
    s = {}
    for (f,z,w),j in zip(idx,res):
        for t,v in (j or {}).get("series", []):
            if MS0 <= t < MS1: s.setdefault(z+"|"+F[f],{})[t] = v
    save("smard_final_2025-07_2026-11", s); print("smard files", len(idx), "missing files", sum(r is None for r in res), {k:(len(v),sum(x is None for x in v.values())) for k,v in s.items()}, flush=True)
def uk():
    d = dt.date(2025,7,1); ch=[]
    while d < T1.date():
        e = min(d+dt.timedelta(days=13), T1.date()); ch.append((d,e)); d = e
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(lambda a: g(f"https://api.carbonintensity.org.uk/intensity/{a[0]}T00:00Z/{a[1]}T00:00Z")["data"], ch))
    s = {}
    for r in R:
        for q in r:
            if "2025-07-01" <= q["from"] < "2026-12-01": s[q["from"]] = q["intensity"]["actual"]
    save("uk_national_final_2025-07_2026-11", s); print("uk half-hours", len(s), "null", sum(v is None for v in s.values()), max(s), flush=True)
def wf():
    c = g("https://api.github.com/repos/wfcommons/WfInstances/commits/main"); sha = c["sha"]
    t = g(f"https://api.github.com/repos/wfcommons/WfInstances/git/trees/{sha}?recursive=1")["tree"]
    p = [x["path"] for x in t if x["path"].endswith(".json") and not x["path"].startswith("helloworld")]
    with ThreadPoolExecutor(12) as ex: R = list(ex.map(lambda q: g(f"https://raw.githubusercontent.com/wfcommons/WfInstances/{sha}/{q}"), p))
    os.makedirs(OUT+"/wf", exist_ok=True)
    for q,j in zip(p,R):
        with gzip.open(f"{OUT}/wf/{q.replace('/','__')}.gz","wt") as f: json.dump(j,f)
    open(OUT+"/wf_commit.txt","w").write(sha+"\n"); print("wf", sha, len(p), flush=True)
t0=time.time()
with ThreadPoolExecutor(3) as ex:
    for f in [ex.submit(h) for h in (smard,uk)]: f.result()
print("done", round(time.time()-t0), "s")
