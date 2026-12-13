"""Train IDRNet on IO-VNBD (train split), select on val, report on test.

Labels come from the synchronised vehicle (V) data, never from the phone:
    speed        VBOX Doppler speed
    stationary   VBOX speed < 0.2 m/s
    shock        sharp phone vertical/total jolt while the vehicle is not
                 braking or turning hard (pothole, speed bump, road joint)
    handling     large phone rotation while the vehicle yaw rate is quiet
                 (phone picked up, knocked or re-seated in the holder)

Usage:  python -m idr_engine.ml.train --out models/idrnet
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from idr_engine.io.iovnbd import load_trip, segments
from idr_engine.ml.features import feature_matrix, N_CH
from idr_engine.ml.idrnet import IDRNet, WINDOW, export_onnx, export_weights_json

SPLITS = Path(__file__).resolve().parents[1] / "eval" / "splits.json"


def weak_labels(seg) -> dict[str, np.ndarray]:
    v = seg["gt_speed"].to_numpy()
    feats = feature_matrix(seg[["acc_x", "acc_y", "acc_z"]].to_numpy(), seg[["gyro_x", "gyro_y", "gyro_z"]].to_numpy())
    acc_mag = feats[:, 6]
    gyr_mag = feats[:, 7]
    med = np.median(acc_mag) + 1e-6
    veh_ax = np.abs(np.nan_to_num(seg["veh_ax"].to_numpy()))
    veh_yaw = np.abs(np.nan_to_num(seg["veh_yaw_rate"].to_numpy()))
    stationary = (v < 0.2).astype(np.float32)
    shock = ((acc_mag > 6.0 * med) & (veh_ax < 2.0) & (v > 1.0)).astype(np.float32)
    handling = ((gyr_mag > 4.0) & (veh_yaw < 0.1)).astype(np.float32)
    return {"feats": feats, "speed": v.astype(np.float32), "stationary": stationary,
            "shock": shock, "handling": handling}


def windows_for(trips: list[str], stride: int) -> dict[str, np.ndarray]:
    X, ys = [], {k: [] for k in ("speed", "stationary", "shock", "handling")}
    for name in trips:
        tr = load_trip(name)
        for seg in segments(tr, min_len_s=WINDOW * 0.1 + 1):
            lab = weak_labels(seg)
            f = lab["feats"]
            ok = np.isfinite(lab["speed"])
            for end in range(WINDOW, len(f), stride):
                if not ok[end - 1]:
                    continue
                X.append(f[end - WINDOW:end])
                ys["speed"].append(lab["speed"][end - 1])
                # event labels: any event in the last 1 s of the window
                for k in ("shock", "handling"):
                    ys[k].append(lab[k][end - 10:end].max())
                ys["stationary"].append(lab["stationary"][end - 1])
    return {"X": np.asarray(X, np.float32), **{k: np.asarray(v, np.float32) for k, v in ys.items()}}


def random_rotations(n: int, rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1).astype(np.float32)


def augment(xb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random phone orientation + small gain errors: the model must not depend on mounting."""
    R = random_rotations(len(xb), rng)
    out = xb.copy()
    out[:, :, 0:3] = np.einsum("bij,btj->bti", R, xb[:, :, 0:3])
    out[:, :, 3:6] = np.einsum("bij,btj->bti", R, xb[:, :, 3:6])
    gain = rng.uniform(0.85, 1.15, size=(len(xb), 1, 1)).astype(np.float32)
    out[:, :, [0, 1, 2, 6]] *= gain
    return out


def loss_fn(out, sp, st, sh, ha, pos_w):
    speed, log_var = out[:, 0], out[:, 1]
    nll = 0.5 * (torch.exp(-log_var) * (speed - sp) ** 2 + log_var)
    l1 = torch.abs(speed - sp)
    bce = nn.functional.binary_cross_entropy_with_logits
    return (nll.mean() + 0.5 * l1.mean()
            + 0.5 * bce(out[:, 2], st)
            + 0.3 * bce(out[:, 3], sh, pos_weight=pos_w[0])
            + 0.3 * bce(out[:, 4], ha, pos_weight=pos_w[1]))


def evaluate(model, data, batch=4096) -> dict:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(data["X"]), batch):
            preds.append(model(torch.from_numpy(data["X"][i:i + batch])).numpy())
    p = np.concatenate(preds)
    err = p[:, 0] - data["speed"]
    std = np.sqrt(np.exp(p[:, 1]))
    var_y = float(np.var(data["speed"]))
    stat_acc = float(np.mean((p[:, 2] > 0) == (data["stationary"] > 0.5)))
    return {
        "n": int(len(err)),
        "rmse_ms": float(np.sqrt(np.mean(err ** 2))),
        "mae_ms": float(np.mean(np.abs(err))),
        "r2": float(1 - np.mean(err ** 2) / var_y) if var_y > 0 else float("nan"),
        "mean_speed_ms": float(np.mean(data["speed"])),
        "distance_bias_pct": float(100 * (p[:, 0].sum() - data["speed"].sum()) / max(1e-6, data["speed"].sum())),
        "coverage_1sigma": float(np.mean(np.abs(err) <= std)),
        "stationary_acc": stat_acc,
        "shock_rate_pred": float(np.mean(p[:, 3] > 0)), "shock_rate_label": float(np.mean(data["shock"])),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/idrnet")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    splits = json.loads(SPLITS.read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tr = windows_for(splits["train"], args.stride)
    va = windows_for(splits["val"], 10)
    te = windows_for(splits["test"], 10)
    print(f"windows train={len(tr['X'])} val={len(va['X'])} test={len(te['X'])} ({time.time()-t0:.0f}s)")

    model = IDRNet()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pos_w = torch.tensor([
        min(50.0, (1 - tr["shock"].mean()) / max(1e-4, tr["shock"].mean())),
        min(50.0, (1 - tr["handling"].mean()) / max(1e-4, tr["handling"].mean())),
    ])
    best, best_state = math.inf, None
    bs = 256
    for ep in range(args.epochs):
        model.train()
        idx = rng.permutation(len(tr["X"]))
        tot = 0.0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb = torch.from_numpy(augment(tr["X"][b], rng))
            out = model(xb)
            loss = loss_fn(out, *(torch.from_numpy(tr[k][b]) for k in ("speed", "stationary", "shock", "handling")), pos_w)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(b)
        sched.step()
        m = evaluate(model, va)
        print(f"epoch {ep+1:2d} loss {tot/len(idx):.3f} val rmse {m['rmse_ms']:.2f} m/s mae {m['mae_ms']:.2f} "
              f"bias {m['distance_bias_pct']:+.1f}% cov {m['coverage_1sigma']:.2f}", flush=True)
        if m["rmse_ms"] < best:
            best = m["rmse_ms"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    metrics = {"params": n_params, "train": evaluate(model, tr), "val": evaluate(model, va), "test": evaluate(model, te),
               "splits": splits, "window_s": WINDOW * 0.1, "epochs": args.epochs, "seed": args.seed}
    torch.save(model.state_dict(), out_dir / "idrnet.pt")
    export_onnx(model, out_dir / "idrnet.onnx")
    export_weights_json(model, out_dir / "idrnet.json", {"window": WINDOW, "channels": N_CH, "dt": 0.1})
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("params", "val", "test")}, indent=2))


if __name__ == "__main__":
    main()
