"""Render summary.json (search_budget) into markdown tables. usage: python render.py summary.json"""
import json, sys
s = json.load(open(sys.argv[1]))
f = lambda x: f"{x:+.4f}" if isinstance(x, float) else str(x)
ci = lambda d: f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
print(f"### {s['split']}: W = {s['windows']}, {s['n_rho']} rho, F = {s['frozen_budget']}, M = {s['max_budget_used']}\n")
print("| Budget | Source | mean decodes | s/search | search fails | oracle NA | F25 mean-rho | F25 fixed-rho | R_dep mean-rho |")
print("|---|---|---|---|---|---|---|---|---|")
for r in s["rows"]:
    print(f"| {r['budget']} | {r['source']} | {r['decodes_mean']:.0f} | {r['seconds_mean']:.1f} | {r['search_failures']} | "
          f"{r['na_rho_records']} | {r['F25_mean_rho']:.4f} | {r['F25_fixed_rho']:.4f} | {r['Rdep_mean_rho']:.4f} |")
for key in ("primary", "secondary_fixed_rho", "secondary_rdep"):
    p = s.get(key)
    if not p:
        continue
    print(f"\n**{key}**: verdict **{p['verdict']}**\n")
    print("| Quantity | mean [95% CI] |\n|---|---|")
    for q in ("VoI_pto", "SG_pto", "SG_minus_VoI", "SG_truth", "VoI_pto_at_max"):
        print(f"| {q} | {ci(p[q])} |")
    d = p["decomposition_pto_at_frozen"]
    print(f"| decomposition: R(pto,F) = forecast + search-closed-by-M + residual | {d['R_pto_frozen']:.4f} = "
          f"{d['forecast_part']:+.4f} + {d['search_part_closed_by_max']:+.4f} + {d['residual_truth_at_max']:.4f} |")
if "VoI_untrained" in s:
    print(f"\nVoI_untrained (R(untrained,F) − R(truth,F)): {ci(s['VoI_untrained'])}")
print("\nGain over 30x33 (R(F) − R(b), positive = budget b better), mean [95% CI]:\n")
srcs = ["truth", "pto", "untrained"]
print("| Budget | " + " | ".join(srcs) + " |\n|---|" + "---|" * len(srcs))
for b, v in s.get("gain_vs_frozen_by_budget", {}).items():
    print(f"| {b} | " + " | ".join(ci(v[x]) if x in v else "—" for x in srcs) + " |")
print("\nPer-family F25 mean-rho (selected cells):\n")
cells = [c for c in ("30x33|truth", "30x33|pto", "30x33|untrained", f"{s['max_budget_used']}|truth", f"{s['max_budget_used']}|pto")]
print("| Family | " + " | ".join(cells) + " |\n|---|" + "---|" * len(cells))
for fam, v in s.get("per_family_F25_mean_rho", {}).items():
    print(f"| {fam} | " + " | ".join(f"{v[c]:.4f}" if c in v else "—" for c in cells) + " |")
