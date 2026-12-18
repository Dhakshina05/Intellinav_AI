"""Train the AI outage speed tracker.

Training sequences start at a real phone GNSS fix (anchor = that fix's speed,
exactly what the filter knows at the start of an outage) and run 10-180 s
forward; the target at every second is the VBOX speed.

    python -m idr_engine.ml.train_tracker --out models/idrnet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from idr_engine.io.iovnbd import load_trip, segments
from idr_engine.ml.features import feature_matrix
from idr_engine.ml.speedtracker import BLOCK, SpeedTracker, block_features, export_json
from idr_engine.ml.train import random_rotations

SPLITS = Path(__file__).resolve().parents[1] / "eval" / "splits.json"
SEQ = 120   # steps (s)


def build(trips: list[str], rng: np.random.Generator, rotate: bool, per_trip_cap: int = 4000):
    """Return raw 10 Hz acc/gyro chunks so rotation augmentation can be redrawn every epoch."""
    items = []
    for name in trips:
        tr = load_trip(name)
        for seg in segments(tr, min_len_s=SEQ + 5):
            acc = seg[["acc_x", "acc_y", "acc_z"]].to_numpy()
            gyr = seg[["gyro_x", "gyro_y", "gyro_z"]].to_numpy()
            v = seg["gt_speed"].to_numpy()
            fixes = np.flatnonzero(seg["gnss_new_fix"].to_numpy() == 1)
            spd = seg["gnss_speed"].to_numpy()
            fixes = fixes[fixes + SEQ * BLOCK + 1 < len(seg)]
            if len(fixes) > per_trip_cap:
                fixes = rng.choice(fixes, per_trip_cap, replace=False)
            for f in fixes:
                end = f + SEQ * BLOCK
                if not np.isfinite(spd[f]) or not np.isfinite(v[f:end]).all():
                    continue
                items.append((acc, gyr, int(f), float(spd[f]), v[f + BLOCK - 1:end:BLOCK].astype(np.float32)))
    return items


def materialise(items, rng: np.random.Generator, rotate: bool):
    X, A, Y = [], [], []
    for acc, gyr, f, anchor, target in items:
        # features need history for the filters: start 30 s before the anchor
        s0 = max(0, f - 300)
        a = np.nan_to_num(acc[s0:f + SEQ * BLOCK])
        g = np.nan_to_num(gyr[s0:f + SEQ * BLOCK])
        if rotate:
            R = random_rotations(1, rng)[0]
            a = a @ R.T
            g = g @ R.T
            a = a * rng.uniform(0.85, 1.15)
        feats = feature_matrix(a, g)[f - s0:]
        X.append(block_features(feats)[:SEQ])
        A.append(anchor)
        Y.append(target[:SEQ])
    return (torch.from_numpy(np.stack(X)), torch.tensor(A, dtype=torch.float32), torch.from_numpy(np.stack(Y)))


def evaluate(model, data) -> dict:
    X, A, Y = data
    model.eval()
    with torch.no_grad():
        sp, lv = [], []
        for i in range(0, len(X), 512):
            s, v = model(X[i:i + 512], A[i:i + 512])
            sp.append(s)
            lv.append(v)
    sp = torch.cat(sp).numpy()
    lv = torch.cat(lv).numpy()
    y = Y.numpy()
    hold = np.repeat(A.numpy()[:, None], y.shape[1], 1)
    res = {}
    for horizon in (10, 30, 60, 120):
        h = horizon
        d_true = y[:, :h].sum(1)
        res[f"{h}s"] = {
            "rmse_ms": float(np.sqrt(np.mean((sp[:, h - 1] - y[:, h - 1]) ** 2))),
            "hold_rmse_ms": float(np.sqrt(np.mean((hold[:, h - 1] - y[:, h - 1]) ** 2))),
            "dist_err_pct_median": float(np.median(np.abs(sp[:, :h].sum(1) - d_true) / np.maximum(d_true, 1) * 100)),
            "hold_dist_err_pct_median": float(np.median(np.abs(hold[:, :h].sum(1) - d_true) / np.maximum(d_true, 1) * 100)),
            "coverage_1sigma": float(np.mean(np.abs(sp[:, h - 1] - y[:, h - 1]) <= np.sqrt(np.exp(lv[:, h - 1])))),
        }
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/idrnet")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    splits = json.loads(SPLITS.read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_items = build(splits["train"], rng, True)
    val = materialise(build(splits["val"], rng, False), rng, False)
    test = materialise(build(splits["test"], rng, False), rng, False)
    print(f"sequences train={len(train_items)} val={len(val[0])} test={len(test[0])} ({time.time()-t0:.0f}s)", flush=True)

    model = SpeedTracker()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_state = float("inf"), None
    for ep in range(args.epochs):
        # fresh random rotations on a random half of the training items each epoch
        idx = rng.choice(len(train_items), size=min(len(train_items), 6000), replace=False)
        X, A, Y = materialise([train_items[i] for i in idx], rng, True)
        model.train()
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), 128):
            b = perm[i:i + 128]
            sp, lv = model(X[b], A[b])
            nll = 0.5 * (torch.exp(-lv) * (sp - Y[b]) ** 2 + lv)
            dist = (sp.cumsum(1) - Y[b].cumsum(1)).abs() / (Y[b].cumsum(1) + 10.0)
            loss = nll.mean() + 0.5 * (sp - Y[b]).abs().mean() + 2.0 * dist.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(b)
        sched.step()
        m = evaluate(model, val)
        score = np.mean([m[h]["dist_err_pct_median"] for h in ("30s", "60s", "120s")])
        print(f"epoch {ep+1:2d} loss {tot/len(X):.3f} val dist err 30/60/120s "
              f"{m['30s']['dist_err_pct_median']:.1f}/{m['60s']['dist_err_pct_median']:.1f}/{m['120s']['dist_err_pct_median']:.1f}% "
              f"(hold {m['30s']['hold_dist_err_pct_median']:.1f}/{m['60s']['hold_dist_err_pct_median']:.1f}/{m['120s']['hold_dist_err_pct_median']:.1f}%)",
              flush=True)
        if score < best:
            best = score
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    metrics = {"val": evaluate(model, val), "test": evaluate(model, test),
               "params": sum(p.numel() for p in model.parameters())}
    torch.save(model.state_dict(), out / "speedtracker.pt")
    export_json(model, out / "speedtracker.json", {"block_s": 1.0, "seq_s": SEQ})
    (out / "speedtracker_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
