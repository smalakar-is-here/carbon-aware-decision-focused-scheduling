#!/usr/bin/env python3
"""R5-D2: H200 energy / net-carbon ROI for LSTM-PtO, TCN-PtO, PatchTransformer-PtO and LSTM-SPO+(lambda*).

Power telemetry: `nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits` polled every 0.25 s in a
background thread during every training and inference phase. If the vGPU/MIG slice exposes no power reading
(every sample 'N/A' / '[N/A]'), measured energy is reported as UNAVAILABLE and an explicitly labelled ESTIMATE is
computed from measured busy wall-clock time x an assumed power draw (scenarios below). No number is presented as
measured unless at least one numeric power sample exists for that phase.

Carbon intensity for ML operations: mean of all TRAIN CSV cells (NW, BY, BB, every row), gCO2/kWh.
Scheduling savings: from R5-B (gamma = 0.10, EVAL, 4 topologies, 5 seeds x 29 windows): mean realised schedule
carbon of Persistence minus that of the model arm (gCO2e per workflow execution). Break-even = ML carbon / saving.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import threading
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r5_common as C  # noqa: E402
import torch  # noqa: E402

POWER_SCENARIOS_W = {"low_50W": 50.0, "mig_1g_share_100W": 100.0, "full_H200_TDP_700W": 700.0}
QUERY = ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"]


class Poller:
    def __init__(self, interval=0.25):
        self.interval, self.samples, self._stop = interval, [], threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            ts = time.perf_counter()
            try:
                raw = subprocess.run(QUERY, capture_output=True, text=True, timeout=5).stdout.strip()
            except Exception as e:  # noqa: BLE001
                raw = f"ERR {e}"
            try:
                val = float(raw.splitlines()[0])
            except (ValueError, IndexError):
                val = None
            self.samples.append((ts, raw, val))
            self._stop.wait(max(0.0, self.interval - (time.perf_counter() - ts)))

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.t.join()


def phase(name, fn):
    torch.cuda.synchronize()
    with Poller() as pol:
        t0 = time.perf_counter()
        res = fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    vals = [v for _, _, v in pol.samples if v is not None]
    raws = sorted({r for _, r, _ in pol.samples})
    meas_wh = (statistics.mean(vals) * dt / 3600.0) if vals else None
    return res, {"phase": name, "seconds": dt, "n_power_samples": len(pol.samples), "n_numeric_samples": len(vals),
                 "distinct_raw_values": raws[:5], "measured_energy_wh": meas_wh,
                 "mean_power_w": statistics.mean(vals) if vals else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--co2map-csv", required=True)
    ap.add_argument("--score-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--smoke-test", action="store_true")
    a = ap.parse_args()
    out = pathlib.Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sel = json.loads((pathlib.Path(a.score_dir) / "r5_selection.json").read_text())
    lam = float(sel["lambda_star"])
    seeds = [42] if a.smoke_test else C.SEEDS
    epochs = 4 if a.smoke_test else C.EPOCHS
    inf_repeats = 5 if a.smoke_test else 200
    X_all, Y_all = C.load_all(a.co2map_csv)
    n_fit, _ = C.split_indices(len(X_all))
    X_fit, Y_fit = X_all[:n_fit], Y_all[:n_fit]
    energy_mat = C.p2b.instance_energy_matrix(C.base_instance("diamond"))
    models = {"lstm_pto": ("lstm", "mse"), "tcn_pto": ("tcn", "mse"), "patchtf_pto": ("patchtf", "mse"),
              f"lstm_spo_l{lam:g}": ("lstm", "spo")}
    phases, per_model = [], {}
    dev = torch.device("cuda")
    for key, (arch, loss) in models.items():
        trained = []

        def do_train():
            for s in seeds:
                trained.append(C.train_model(arch, loss, X_fit, Y_fit, energy_mat if loss == "spo" else None,
                                             lam if loss == "spo" else 0.0, s, epochs=epochs))
            return trained

        _, ph_t = phase(f"{key}_train_{len(seeds)}seeds", do_train)
        # inference: batch 256 on CUDA FP32 (allow_tf32=False), inf_repeats forward passes
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        m = trained[0]["model"].to(device=dev, dtype=torch.float32).eval()
        xb = np.concatenate([X_all] * 3)[:256]
        xt = torch.tensor((xb - trained[0]["x_mean"]) / trained[0]["x_std"], dtype=torch.float32, device=dev)

        def do_inf():
            with torch.no_grad():
                for _ in range(inf_repeats):
                    m(xt)
            return None

        with torch.no_grad():
            for _ in range(3):
                m(xt)
        _, ph_i = phase(f"{key}_infer_b256_x{inf_repeats}", do_inf)
        ph_t["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        phases += [ph_t, ph_i]
        per_model[key] = {"train_seconds_total": ph_t["seconds"], "train_seconds_per_model": ph_t["seconds"] / len(seeds),
                          "infer_seconds_per_forecast": ph_i["seconds"] / (inf_repeats * 256),
                          "train_measured_wh": ph_t["measured_energy_wh"], "infer_measured_wh": ph_i["measured_energy_wh"]}
        torch.cuda.empty_cache()

    # grid intensity for ML operations
    mat, cols = C.rc.read_co2map_matrix(C.guard_csv(a.co2map_csv))
    ci = float(np.mean(mat))
    # scheduling carbon per workflow (gamma 0.10) from R5-B
    rb = json.loads((pathlib.Path(a.score_dir) / "r5b_architectures_results.json").read_text())
    arm_of = {"lstm_pto": "pto", "tcn_pto": "tcn_pto", "patchtf_pto": "patchtf_pto", f"lstm_spo_l{lam:g}": f"spo_l{lam:g}"}
    cells10 = [c for c in rb["cells"] if abs(c["gamma"] - 0.10) < 1e-12]
    pers_c = statistics.mean(c["persistence__carbon_mean"] for c in cells10) if cells10 else None
    roi = {}
    measured_any = any(p["n_numeric_samples"] > 0 for p in phases)
    for key, info in per_model.items():
        arm = arm_of[key]
        mc = statistics.mean(c[f"{arm}__carbon_mean"] for c in cells10) if cells10 else None
        saving = (pers_c - mc) if (cells10 and mc is not None) else None   # gCO2e per workflow (positive = model saves)
        r = {"arm": arm, "schedule_carbon_g_per_workflow": mc, "persistence_carbon_g_per_workflow": pers_c,
             "saving_g_per_workflow": saving, "saving_g_per_1000_workflows": None if saving is None else 1000 * saving,
             "train_seconds_per_model": info["train_seconds_per_model"], "infer_seconds_per_forecast": info["infer_seconds_per_forecast"]}
        scen = {}
        for sname, pw in POWER_SCENARIOS_W.items():
            train_wh = pw * info["train_seconds_per_model"] / 3600.0
            inf_wh = pw * info["infer_seconds_per_forecast"] / 3600.0
            train_g = train_wh / 1000.0 * ci
            inf_g = inf_wh / 1000.0 * ci
            net = None if saving is None else saving - inf_g
            scen[sname] = {"train_wh_est": train_wh, "train_gco2e_est": train_g, "infer_wh_per_forecast_est": inf_wh,
                           "infer_gco2e_per_forecast_est": inf_g,
                           "net_saving_g_per_workflow": net,
                           "break_even_workflows": (train_g / net) if (net is not None and net > 0) else None}
        r["estimates_by_assumed_power"] = scen
        roi[key] = r
    payload = {"experiment": "R5-D2", "smoke_test": a.smoke_test, "lambda_star": lam, "seeds": seeds, "epochs": epochs,
               "power_query": " ".join(QUERY), "poll_interval_s": 0.25, "power_telemetry_available": measured_any,
               "note": ("power.draw returned no numeric sample on this vGPU/MIG slice; all energies below are ESTIMATES = "
                        "measured busy time x assumed power" if not measured_any else "measured power available"),
               "assumed_power_scenarios_w": POWER_SCENARIOS_W, "grid_intensity_gco2_per_kwh_mean_train_csv": ci,
               "grid_columns": cols, "gpu": torch.cuda.get_device_name(0), "phases": phases, "per_model": per_model, "roi": roi}
    (out / "r5d_energy_results.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps({"power_telemetry_available": measured_any, "ci": ci,
                      "roi": {k: {"saving_g_per_workflow": v["saving_g_per_workflow"],
                                  "break_even_100W": v["estimates_by_assumed_power"]["mig_1g_share_100W"]["break_even_workflows"]}
                              for k, v in roi.items()}}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
