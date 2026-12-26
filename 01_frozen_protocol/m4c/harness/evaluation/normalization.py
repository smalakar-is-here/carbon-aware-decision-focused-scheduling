def bounds(sc):
    u2 = 0.0
    for i, task in sc.workflow.tasks.items():
        task_max = 0.0
        for j, m in enumerate(sc.machines):
            q = task.slots(sc.delta)[j]
            task_max = max(task_max, (m.power[i] / 1000.0) * m.pue * q * sc.delta)
        u2 += task_max
    if u2 <= 0:
        raise ValueError("U2 must be positive")
    ci_max = float(getattr(sc, "ci_max", 1.0))
    if ci_max <= 0:
        raise ValueError("ci_max must be positive")
    return [ci_max * u2, u2, 1.0, sc.horizon * sc.delta]

def normalize(v,sc):
    u=bounds(sc)
    if len(v) != 4:
        raise ValueError("expected exactly four objectives")
    if any(float(a) < -1e-12 for a in v):
        raise ValueError("objectives must be non-negative")
    return [max(0,min(1,float(a)/b)) for a,b in zip(v,u)]
