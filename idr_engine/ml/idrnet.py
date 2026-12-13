"""IDRNet: the on-device AI model of the dead-reckoning engine.

One small multi-task network (about 20k parameters) reads the last 10 s of
IMU features (see ``features.py``) and outputs, once per second or faster:

    speed        forward vehicle speed (m/s)                -> EKF pseudo-measurement
    log_var      log variance of that speed (aleatoric)     -> EKF measurement noise R
                 (this is the AI part of the fusion: the network tells the
                 filter how much to trust each speed estimate, so potholes,
                 idling and odd mounts are automatically down-weighted)
    p_stationary probability the vehicle is stopped          -> ZUPT / ZARU trigger
    p_shock      probability of a pothole / bump / jolt      -> gate updates
    p_handling   probability the phone is being moved by hand -> recalibration

Architecture: Conv1d(8->32,k5) -> Conv1d(32->32,k5,d2) -> GRU(32->48) -> heads.
Deliberately simple layers so it is easy to run anywhere: ONNX for the edge
engine and a dependency-free Dart implementation in the app (weights JSON).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
try:                      # torch is only needed for training/export; the edge runtime is numpy-only
    import torch
    from torch import nn
    _Module = nn.Module
except ImportError:       # pragma: no cover
    torch = nn = None
    _Module = object

from idr_engine.ml.features import N_CH

WINDOW = 100          # samples (10 s at 10 Hz)


class IDRNet(_Module):
    def __init__(self, hidden: int = 48, conv: int = 32):
        super().__init__()
        self.conv1 = nn.Conv1d(N_CH, conv, kernel_size=5, padding=0)
        self.conv2 = nn.Conv1d(conv, conv, kernel_size=5, dilation=2, padding=0)
        self.gru = nn.GRU(conv, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, N_CH) -> (B, 5) = [speed, log_var, logit_stat, logit_shock, logit_handling]."""
        h = torch.relu(self.conv1(x.transpose(1, 2)))
        h = torch.relu(self.conv2(h))
        out, _ = self.gru(h.transpose(1, 2))
        y = self.head(out[:, -1])
        speed = nn.functional.softplus(y[:, 0:1]) * 10.0
        log_var = torch.clamp(y[:, 1:2], -6.0, 6.0)
        return torch.cat([speed, log_var, y[:, 2:]], dim=1)


def export_weights_json(model: IDRNet, path: Path, meta: dict) -> None:
    """Plain JSON weights for the Dart runtime (no ML library needed on the phone)."""
    sd = {k: v.detach().cpu().numpy().tolist() for k, v in model.state_dict().items()}
    path.write_text(json.dumps({"meta": meta, "weights": sd}))


def export_onnx(model: IDRNet, path: Path) -> None:
    model.eval()
    dummy = torch.zeros(1, WINDOW, N_CH)
    torch.onnx.export(model, dummy, str(path), input_names=["imu"], output_names=["out"],
                      dynamic_axes={"imu": {0: "batch"}, "out": {0: "batch"}}, opset_version=17,
                      dynamo=False)


class NumpyIDRNet:
    """Reference numpy forward pass. Mirrors the Dart implementation line by line."""

    def __init__(self, weights: dict):
        self.w = {k: np.asarray(v, dtype=np.float64) for k, v in weights.items()}

    @classmethod
    def load(cls, path: Path | str) -> "NumpyIDRNet":
        data = json.loads(Path(path).read_text())
        obj = cls(data["weights"])
        obj.meta = data.get("meta", {})
        return obj

    @staticmethod
    def _conv(x, W, b, dil):
        # x: (T, Cin), W: (Cout, Cin, K)
        cout, cin, k = W.shape
        T = x.shape[0] - dil * (k - 1)
        out = np.empty((T, cout))
        for t in range(T):
            patch = x[t: t + dil * (k - 1) + 1: dil]          # (K, Cin)
            out[t] = np.einsum("ock,kc->o", W, patch) + b
        return np.maximum(out, 0.0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        w = self.w
        h = self._conv(np.asarray(x, float), w["conv1.weight"], w["conv1.bias"], 1)
        h = self._conv(h, w["conv2.weight"], w["conv2.bias"], 2)
        Wi, Wh = w["gru.weight_ih_l0"], w["gru.weight_hh_l0"]
        bi, bh = w["gru.bias_ih_l0"], w["gru.bias_hh_l0"]
        H = Wh.shape[1]
        s = np.zeros(H)
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))
        for t in range(h.shape[0]):
            gi = Wi @ h[t] + bi
            gh = Wh @ s + bh
            r = sig(gi[:H] + gh[:H])
            z = sig(gi[H:2 * H] + gh[H:2 * H])
            n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            s = (1.0 - z) * n + z * s
        y = w["head.weight"] @ s + w["head.bias"]
        speed = np.log1p(np.exp(-abs(y[0]))) + max(y[0], 0.0)
        return np.array([speed * 10.0, np.clip(y[1], -6, 6), y[2], y[3], y[4]])
