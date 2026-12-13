"""Causal per-sample IMU feature stream shared by training and on-device inference.

Only first-order IIR filters are used so the exact same arithmetic runs in
Python (training, edge engine) and Dart (mobile app); golden-vector tests
check both produce identical numbers.

Channels (N_CH = 8), per sample:
    0..2  accelerometer with gravity/DC removed (high-pass, 0.3 Hz)
    3..5  gyroscope with DC removed (high-pass, 0.02 Hz, keeps turns)
    6     |acc_hp|
    7     |gyro|
"""

from __future__ import annotations

import math

import numpy as np

N_CH = 8
ACC_SCALE = 2.0      # m/s^2
GYRO_SCALE = 0.3     # rad/s


def iir_alpha(fc: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * fc)
    return dt / (tau + dt)


class FeatureStream:
    """Streaming version (one sample at a time), mirrors ``feature_matrix``."""

    def __init__(self, dt: float = 0.1):
        self.dt = dt
        self.a_acc = iir_alpha(0.3, dt)
        self.a_gyr = iir_alpha(0.02, dt)
        self.lp_acc: np.ndarray | None = None
        self.lp_gyr: np.ndarray | None = None

    def push(self, acc: np.ndarray, gyro: np.ndarray) -> np.ndarray:
        acc = np.nan_to_num(np.asarray(acc, float))
        gyro = np.nan_to_num(np.asarray(gyro, float))
        if self.lp_acc is None:
            self.lp_acc = acc.copy()
            self.lp_gyr = gyro.copy()
        self.lp_acc = self.lp_acc + self.a_acc * (acc - self.lp_acc)
        self.lp_gyr = self.lp_gyr + self.a_gyr * (gyro - self.lp_gyr)
        ah = (acc - self.lp_acc) / ACC_SCALE
        gh = (gyro - self.lp_gyr) / GYRO_SCALE
        return np.r_[ah, gh, np.linalg.norm(ah), np.linalg.norm(gh)].astype(np.float32)


def feature_matrix(acc: np.ndarray, gyro: np.ndarray, dt: float = 0.1) -> np.ndarray:
    """Vectorised equivalent of running ``FeatureStream`` over a recording."""
    acc = np.nan_to_num(np.asarray(acc, float))
    gyro = np.nan_to_num(np.asarray(gyro, float))
    from scipy.signal import lfilter

    def lp(x, a):
        b_, a_ = [a], [1.0, -(1.0 - a)]
        zi = (1.0 - a) * x[0]
        out = np.empty_like(x)
        for j in range(x.shape[1]):
            out[:, j], _ = lfilter(b_, a_, x[:, j], zi=[zi[j]])
        return out

    ah = (acc - lp(acc, iir_alpha(0.3, dt))) / ACC_SCALE
    gh = (gyro - lp(gyro, iir_alpha(0.02, dt))) / GYRO_SCALE
    return np.c_[ah, gh, np.linalg.norm(ah, axis=1), np.linalg.norm(gh, axis=1)].astype(np.float32)
