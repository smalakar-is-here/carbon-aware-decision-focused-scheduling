"""RMSE_PTO_IDENTICAL_DOWNSTREAM training: GPU only (CPU fallback prohibited).

Frozen shared values (bindings.TRAIN): Adam, lr 1e-3, wd 0, batch 32, 30 epochs, no
early stopping.  Loss = F14 prediction loss: RMSE(C_MAX*sigmoid(mu), c) / sigma_R.
Checkpoint selection: once per epoch on MODEL_SELECTION_VALIDATION by normalised RMSE,
earliest exact tie (backend_contracts.select_checkpoint).  TEST is never loaded.

RNG: frozen substreams (campaign/rng_mapping.py) for RQ1: model_init, minibatch_order.

usage: python -m rq_campaign.pto <data_dir> <out_dir> <H> <seed> [<seed> ...]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import bindings as B
from . import realdata

METHOD_ID = "RMSE_PTO_IDENTICAL_DOWNSTREAM"
CAMPAIGN = Path(__file__).resolve().parents[4] / "campaign"


def _campaign_imports():
    if str(CAMPAIGN) not in sys.path:
        sys.path.insert(0, str(CAMPAIGN))
    from rng_mapping import substream_seed
    from backend_contracts import select_checkpoint
    return substream_seed, select_checkpoint


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("FAIL-CLOSED: CUDA not available; CPU training is prohibited")
    return torch.device("cuda:0")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def train_one(seed: int, data_dir, out_dir, H: int, sigma_r: float, data):
    import io
    import torch
    from forecasting.model import CarbonLSTM
    substream_seed, select_checkpoint = _campaign_imports()
    dev = require_cuda()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    (Xtr, Ytr), (Xva, Yva) = data
    init_seed = substream_seed("RQ1", seed, "model_init") % (2 ** 63)
    order_seed = substream_seed("RQ1", seed, "minibatch_order")
    torch.manual_seed(init_seed)
    torch.cuda.manual_seed_all(init_seed)
    model = CarbonLSTM(B.LSTM["input_dim"], B.LSTM["hidden_dim"], H, 3).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=B.TRAIN["learning_rate"], weight_decay=B.TRAIN["weight_decay"])
    cmax = float(B.C_MAX)
    xtr = torch.tensor(Xtr / cmax, dtype=torch.float32, device=dev)
    ytr = torch.tensor(Ytr, dtype=torch.float32, device=dev)
    xva = torch.tensor(Xva / cmax, dtype=torch.float32, device=dev)
    yva = torch.tensor(Yva, dtype=torch.float32, device=dev)
    rng = np.random.default_rng(order_seed)
    bs = int(B.TRAIN["global_batch"])
    records, states = [], {}
    t0 = time.time()
    for epoch in range(1, int(B.TRAIN["epochs"]) + 1):
        model.train()
        perm = torch.as_tensor(rng.permutation(xtr.shape[0]), device=dev)
        tot, nb = 0.0, 0
        for i in range(0, xtr.shape[0], bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            mu = model(xtr[idx])
            loss = torch.sqrt(torch.mean((cmax * torch.sigmoid(mu) - ytr[idx]) ** 2) + 1e-12) / sigma_r
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1
        model.eval()
        with torch.no_grad():
            se, n = 0.0, 0
            for i in range(0, xva.shape[0], 1024):
                pred = cmax * torch.sigmoid(model(xva[i:i + 1024]))
                se += float(torch.sum((pred - yva[i:i + 1024]) ** 2)); n += pred.numel()
            vrmse = (se / n) ** 0.5
        rec = {"criterion": "validation_normalized_rmse", "scope": "model_selection_validation",
               "uses_test": False, "uses_H1": False, "uses_H5": False, "epoch": epoch,
               "value": vrmse / sigma_r, "validation_rmse_g_per_kwh": vrmse, "train_loss_mean": tot / nb,
               "elapsed_s": time.time() - t0}
        records.append(rec)
        buf = io.BytesIO(); torch.save(model.state_dict(), buf); states[epoch] = buf.getvalue()
        print(json.dumps({"seed": seed, **rec}), flush=True)
    sel = select_checkpoint(METHOD_ID, records)
    ckpt = states[int(sel["epoch"])]
    od = Path(out_dir) / f"seed{seed}"
    od.mkdir(parents=True, exist_ok=True)
    (od / "selected_checkpoint.pt").write_bytes(ckpt)
    (od / "final_epoch_checkpoint.pt").write_bytes(states[int(B.TRAIN["epochs"])])
    meta = {"method_id": METHOD_ID, "rq": "RQ1", "seed": seed, "H": H, "history": B.HISTORY,
            "selected_epoch": int(sel["epoch"]), "selected_value": float(sel["value"]),
            "selected_checkpoint_sha256": _sha_bytes(ckpt),
            "final_epoch_checkpoint_sha256": _sha_bytes(states[int(B.TRAIN['epochs'])]),
            "sigma_R": sigma_r, "C_MAX": B.C_MAX, "binding_hash": B.binding_hash(),
            "substreams": {"model_init": init_seed, "minibatch_order": order_seed},
            "n_train_windows": int(Xtr.shape[0]), "n_val_windows": int(Xva.shape[0]),
            "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
            "code_sha": os.environ.get("CARBONLGMH_CODE_SHA"), "train_seconds": time.time() - t0,
            "records": records, "test_access": False}
    (od / "training_record.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv):
    data_dir, out_dir, H = argv[0], argv[1], int(argv[2])
    seeds = [int(s) for s in argv[3:]]
    if any(s not in range(42, 72) for s in seeds):
        raise SystemExit("FAIL-CLOSED: seeds must be frozen 42..71")
    require_cuda()
    _, tr = realdata.load_split(data_dir, "TRAIN")
    _, va = realdata.load_split(data_dir, "MODEL_SELECTION_VALIDATION")
    sigma_r = realdata.sigma_r(tr, H)
    Xtr, Ytr, _ = realdata.windows(tr, horizon=H)
    Xva, Yva, _ = realdata.windows(va, horizon=H)
    for s in seeds:
        train_one(s, data_dir, out_dir, H, sigma_r, ((Xtr, Ytr), (Xva, Yva)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
