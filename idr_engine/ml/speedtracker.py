"""AI outage speed tracker (the core of the AI dead reckoning).

Absolute speed is hard to read from a phone IMU, but *changes* of speed
(stopping, braking, pulling away, slowing for a bend) leave clear traces in
vibration and rotation. So the tracker is anchored to the last speed the
filter trusted (a GNSS fix) and then steps once per second:

    h_0   = init(anchor_speed)
    h_k   = GRU(h_{k-1}, [block_features_k, anchor_speed, time_since_anchor])
    out_k = [speed_k, log_var_k]

block_features = per-second mean and standard deviation of the 8 feature
channels plus per-second peaks (18 numbers). It is trained on IO-VNBD with
random phone rotations, so it does not depend on mounting.

Runs once per second, so on a phone it costs ~10 microseconds per second.
"""

from __future__ import annotations

import json
import math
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

BLOCK = 10              # feature samples per step (1 s at 10 Hz)
N_BLOCK = 2 * N_CH + 2  # 18
N_IN = N_BLOCK + 2      # + anchor speed, time since anchor
SPEED_SCALE = 10.0
TIME_SCALE = 60.0


def block_features(feats: np.ndarray) -> np.ndarray:
    """(N, 8) 10 Hz features -> (N // BLOCK, 18) per-second blocks."""
    n = (len(feats) // BLOCK) * BLOCK
    b = feats[:n].reshape(-1, BLOCK, N_CH)
    return np.concatenate([b.mean(1), b.std(1), b[:, :, 6].max(1, keepdims=True), b[:, :, 7].max(1, keepdims=True)],
                          axis=1).astype(np.float32)


def block_from_window(window: np.ndarray) -> np.ndarray:
    """Single block from the last BLOCK feature rows (streaming use)."""
    return block_features(np.asarray(window[-BLOCK:], np.float32))[0]


class SpeedTracker(_Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.hidden = hidden
        self.init = nn.Linear(1, hidden)
        self.gru = nn.GRUCell(N_IN, hidden)
        self.head = nn.Linear(hidden, 2)

    def init_state(self, anchor: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.init(anchor[:, None] / SPEED_SCALE))

    def step(self, h, blk, anchor, t_since):
        x = torch.cat([blk, anchor[:, None] / SPEED_SCALE, t_since[:, None] / TIME_SCALE], dim=1)
        h = self.gru(x, h)
        y = self.head(h)
        speed = nn.functional.softplus(y[:, 0] + anchor / SPEED_SCALE * 1.0) * SPEED_SCALE
        return h, speed, torch.clamp(y[:, 1], -6.0, 6.0)

    def forward(self, blocks: torch.Tensor, anchor: torch.Tensor):
        """blocks: (B, T, 18); anchor: (B,) -> speeds (B, T), log_vars (B, T)."""
        h = self.init_state(anchor)
        sp, lv = [], []
        for k in range(blocks.shape[1]):
            t_since = torch.full_like(anchor, float(k + 1))
            h, s, v = self.step(h, blocks[:, k], anchor, t_since)
            sp.append(s)
            lv.append(v)
        return torch.stack(sp, 1), torch.stack(lv, 1)


def export_json(model: SpeedTracker, path: Path, meta: dict) -> None:
    sd = {k: v.detach().cpu().numpy().tolist() for k, v in model.state_dict().items()}
    path.write_text(json.dumps({"meta": meta, "weights": sd}))


class NumpySpeedTracker:
    """Streaming numpy implementation (mirrors the Dart one)."""

    def __init__(self, weights: dict):
        self.w = {k: np.asarray(v, float) for k, v in weights.items()}
        self.h = None
        self.anchor = float("nan")
        self.t_since = 0.0

    def __deepcopy__(self, memo):
        clone = NumpySpeedTracker.__new__(NumpySpeedTracker)
        clone.w = self.w                      # weights are shared, state is copied
        clone.h = None if self.h is None else self.h.copy()
        clone.anchor = self.anchor
        clone.t_since = self.t_since
        return clone

    @classmethod
    def load(cls, path: Path | str) -> "NumpySpeedTracker":
        return cls(json.loads(Path(path).read_text())["weights"])

    def reset(self, anchor_speed: float) -> None:
        self.anchor = float(anchor_speed)
        self.t_since = 0.0
        self.h = np.tanh(self.w["init.weight"][:, 0] * (self.anchor / SPEED_SCALE) + self.w["init.bias"])

    def step(self, blk: np.ndarray, dt: float = 1.0) -> tuple[float, float]:
        if self.h is None:
            return float("nan"), float("nan")
        self.t_since += dt
        x = np.r_[blk, self.anchor / SPEED_SCALE, self.t_since / TIME_SCALE]
        w = self.w
        H = self.h.shape[0]
        gi = w["gru.weight_ih"] @ x + w["gru.bias_ih"]
        gh = w["gru.weight_hh"] @ self.h + w["gru.bias_hh"]
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))
        r = sig(gi[:H] + gh[:H])
        z = sig(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        self.h = (1 - z) * n + z * self.h
        y = w["head.weight"] @ self.h + w["head.bias"]
        a = y[0] + self.anchor / SPEED_SCALE
        speed = (math.log1p(math.exp(-abs(a))) + max(a, 0.0)) * SPEED_SCALE
        return float(speed), float(np.clip(y[1], -6, 6))
