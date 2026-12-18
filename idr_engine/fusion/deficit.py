"""Seamless GNSS deficit handler.

A small state machine evaluated on every IMU step (so the switch happens in
the same filter step, i.e. well under a millisecond of compute):

    GNSS_AIDED --(fix stale / poor / rejected)--> DEAD_RECKONING
    DEAD_RECKONING --(good fixes again)--> RECOVERY
    RECOVERY --(blend finished)--> GNSS_AIDED

RECOVERY exists so that the displayed position never jumps: the correction
the first fixes apply to the filter is spread over ``blend_sec`` for display.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class NavMode(str, Enum):
    GNSS_AIDED = "GNSS_AIDED"
    DEAD_RECKONING = "DEAD_RECKONING"
    RECOVERY = "RECOVERY"


@dataclass
class DeficitParams:
    expected_fix_interval: float = 1.0   # s (1 Hz phone GNSS)
    stale_factor: float = 1.5            # fix older than 1.5 x interval => outage
    max_accuracy_m: float = 25.0         # worse reported accuracy => treat as no fix
    min_satellites: int = 4
    good_fixes_to_recover: int = 2
    blend_sec: float = 1.0


@dataclass
class GnssDeficitHandler:
    params: DeficitParams = field(default_factory=DeficitParams)
    mode: NavMode = NavMode.GNSS_AIDED
    last_good_fix_t: float | None = None
    good_streak: int = 0
    blend_left: float = 0.0
    blend_offset_e: float = 0.0
    blend_offset_n: float = 0.0
    transitions: int = 0
    fix_interval: float | None = None    # learnt from the receiver (1 s on most phones, 10 s in IO-VNBD)

    def fix_quality_ok(self, accuracy_m: float | None, satellites: float | None) -> bool:
        if accuracy_m is not None and accuracy_m == accuracy_m and accuracy_m > self.params.max_accuracy_m:
            return False
        if satellites is not None and satellites == satellites and satellites < self.params.min_satellites:
            return False
        return True

    def on_fix(self, t: float, accepted: bool) -> None:
        """Report a GNSS fix (accepted = passed quality checks and innovation gate)."""
        if accepted:
            if self.last_good_fix_t is not None:
                gap = t - self.last_good_fix_t
                if 0.05 < gap < 30.0:
                    self.fix_interval = gap if self.fix_interval is None else 0.9 * self.fix_interval + 0.1 * gap
            self.last_good_fix_t = t
            self.good_streak += 1
        else:
            self.good_streak = 0

    def step(self, t: float) -> NavMode:
        """Evaluate the mode at time t. Call once per IMU sample."""
        p = self.params
        interval = max(p.expected_fix_interval, self.fix_interval or 0.0)
        stale = (
            self.last_good_fix_t is None
            or (t - self.last_good_fix_t) > p.stale_factor * interval
        )
        prev = self.mode
        if self.mode == NavMode.GNSS_AIDED and stale:
            self.mode = NavMode.DEAD_RECKONING
            self.good_streak = 0
        elif self.mode == NavMode.DEAD_RECKONING and not stale and self.good_streak >= p.good_fixes_to_recover:
            self.mode = NavMode.RECOVERY
            self.blend_left = p.blend_sec
        elif self.mode == NavMode.RECOVERY:
            if stale:
                self.mode = NavMode.DEAD_RECKONING
            elif self.blend_left <= 0.0:
                self.mode = NavMode.GNSS_AIDED
        if self.mode != prev:
            self.transitions += 1
        return self.mode

    # ---------------------------------------------------- display smoothing
    def start_blend(self, jump_e: float, jump_n: float) -> None:
        """Called when a recovery fix moves the filter; hide the jump from the display."""
        self.blend_offset_e += -jump_e
        self.blend_offset_n += -jump_n
        self.blend_left = self.params.blend_sec

    def display_offset(self, dt: float) -> tuple[float, float]:
        """Offset to add to the filter position for display; decays linearly to 0."""
        if self.blend_left <= 0.0:
            self.blend_offset_e = self.blend_offset_n = 0.0
            return 0.0, 0.0
        frac = min(1.0, dt / self.blend_left)
        self.blend_offset_e *= (1.0 - frac)
        self.blend_offset_n *= (1.0 - frac)
        self.blend_left -= dt
        return self.blend_offset_e, self.blend_offset_n
