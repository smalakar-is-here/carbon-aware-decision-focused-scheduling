"""Share of a schedule's energy that falls after the 24 trace slots (Section 3.5 of the article), and share of schedules that outlast the trace.
Every stored schedule of R6-A (EVAL) and R6-D (TEST) is evaluated twice with the evaluator of the archive: once with a carbon trace that is zero
during the 24 slots and one afterwards, and once with a trace that is one everywhere. The ratio is the energy share after the trace.
Run from the archive root: python 03_followup/posthoc_checks/energy_after_trace.py [processes]        takes about one minute with 6 processes"""
import sys
sys.path.insert(0, "03_followup/R6/code/r1_modules")
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
import p2_1_feasibility_seeding as p

SLOTS, SLOT_S = 24, 60
BASE = {t: p.generate_synthetic_dag(topology=t, num_tasks=30, num_vms=6, rng_seed=700 + i) for i, t in enumerate(["diamond", "wide", "chain", "layered"])}
flat = lambda b, trace: replace(b, vms=tuple(replace(v, carbon_trace=tuple(trace)) for v in b.vms))
AFTER = {t: flat(b, [0.] * SLOTS + [1.]) for t, b in BASE.items()}
ALL = {t: flat(b, [1.] * (SLOTS + 1)) for t, b in BASE.items()}


def energy(key):
    topology, assignment = key; x = [int(c) for c in assignment]; out = []
    for inst in (AFTER[topology], ALL[topology]):
        r = p.evaluate_assignment(inst, x, 1e9); out.append(getattr(r, [n for n in vars(r) if "carbon" in n][0]))
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for name, f in (("EVAL", "03_followup/R6/results/r6a/r6a_rows.csv.gz"), ("TEST", "03_followup/R6/results/r6d/r6d_test_rows.csv.gz")):
        d = pd.read_csv(f, dtype={"assignment": str}, usecols=["topology", "assignment", "realised_makespan_s"])
        c = d.groupby(["topology", "assignment"]).size(); w = c.values
        with Pool(n) as pool: e = np.array(pool.map(energy, list(c.index), chunksize=200))
        print(f"{name}: {len(d)} schedules ({len(c)} distinct) | outlast the trace {(d.realised_makespan_s > SLOTS * SLOT_S).mean():.4f} | mean share of energy after it {(w * e[:, 0] / e[:, 1]).sum() / w.sum():.4f} | share of the total energy {(w * e[:, 0]).sum() / (w * e[:, 1]).sum():.4f}")
