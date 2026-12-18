"""Online map matching used *inside* the filter during GNSS outages.

At each matching step (1 Hz):
  1. Candidate road segments near the predicted position (grid index).
  2. Each candidate is scored like an HMM step:
        emission   = (distance / sigma)^2 + heading mismatch to the road bearing
        transition = 0 if the candidate is the current edge or topologically
                     connected to it, otherwise a jump penalty
     The best-scoring candidate becomes the current edge (Viterbi with a
     one-step lag, which is what can run in real time on a phone).
  3. The EKF receives two road-constraint updates:
        cross-track  the vehicle is on the road: the position error
                     perpendicular to the road is observed (std ~ half a lane
                     plus OSM error); the along-road position is left to the
                     speed estimate, so the map never fights the odometry.
        heading      the vehicle drives along the road: heading is pulled to the
                     road bearing (nearest of the two directions, unless one-way),
                     but not near junctions where the vehicle may be turning.
"""

from __future__ import annotations

import math

import numpy as np

from idr_engine.fusion.ekf import CHI2_1, N_STATES
from idr_engine.geo import wrap_pi
from idr_engine.mapmatch.graph import RoadGraph


class OnlineMapMatcher:
    def __init__(self, graph: RoadGraph, every_s: float = 1.0, search_m: float = 60.0,
                 cross_std: float = 4.0, heading_std_deg: float = 6.0, jump_penalty: float = 6.0,
                 junction_clearance_m: float = 15.0):
        self.graph = graph
        self.every_s = every_s
        self.search_m = search_m
        self.cross_std = cross_std
        self.heading_std = math.radians(heading_std_deg)
        self.jump_penalty = jump_penalty
        self.junction_clearance = junction_clearance_m
        self.current: int | None = None
        self._last_t = -1e9
        self.matched = 0
        self.attempts = 0

    def __deepcopy__(self, memo):
        # the graph is immutable and large: share it between engine copies
        clone = OnlineMapMatcher.__new__(OnlineMapMatcher)
        clone.__dict__.update(self.__dict__)
        return clone

    def reset(self) -> None:
        self.current = None

    def constrain(self, ekf, t: float) -> None:
        if t - self._last_t < self.every_s:
            return
        self._last_t = t
        self.attempts += 1
        x, y, psi, v = ekf.x[0], ekf.x[1], ekf.x[2], ekf.x[3]
        if v < 1.0:
            return
        radius = min(self.search_m, 15.0 + 3.0 * ekf.pos_std)
        ids = self.graph.candidates(x, y, radius)
        if len(ids) == 0:
            self.current = None
            return
        g = self.graph
        d, s, proj = g.project(ids, x, y)
        bear = g.bearing[ids]
        dpsi = np.abs(np.asarray(wrap_pi(psi - bear)))
        two_way = ~g.oneway[ids]
        dpsi = np.where(two_way, np.minimum(dpsi, math.pi - dpsi), dpsi)
        sigma = max(self.cross_std, ekf.pos_std)
        cost = (d / sigma) ** 2 + (dpsi / math.radians(20.0)) ** 2
        if self.current is not None:
            near = set(g.connected(self.current)) | {self.current}
            cost = cost + np.array([0.0 if int(i) in near else self.jump_penalty for i in ids])
        order = np.argsort(cost)
        k = int(order[0])
        if dpsi[k] > math.radians(45.0):          # no road matches our direction: do not constrain
            return
        # Ambiguity: another road with a different bearing is almost as likely
        # (parallel roads, junctions). Then only the cross-track update is safe
        # if both candidates agree on it, and the heading update is skipped.
        ambiguous = False
        for j in order[1:4]:
            j = int(j)
            if cost[j] - cost[k] > 3.0:
                break
            bdiff = abs(float(wrap_pi(bear[j] - bear[k])))
            bdiff = min(bdiff, math.pi - bdiff)
            if bdiff > math.radians(15.0) or d[j] > d[k] + 2.0 * self.cross_std:
                ambiguous = True
                break
        e = int(ids[k])
        self.current = e
        self.matched += 1

        # Cross-track update: observe the position error along the road normal.
        nx, ny = -g.dir[e, 1], g.dir[e, 0]
        resid = (proj[k, 0] - x) * nx + (proj[k, 1] - y) * ny
        H = np.zeros((1, N_STATES))
        H[0, 0], H[0, 1] = nx, ny
        if ambiguous:
            return
        ekf._update(np.array([resid]), H, np.array([[self.cross_std ** 2]]), CHI2_1 * 4, only=(0, 1, 2))

        # Heading update away from junctions.
        if self.junction_clearance < s[k] < g.len[e] - self.junction_clearance:
            road = bear[k]
            if two_way[k] and abs(float(wrap_pi(psi - road))) > math.pi / 2:
                road = road + math.pi
            Hh = np.zeros((1, N_STATES))
            Hh[0, 2] = 1.0
            ekf._update(np.array([float(wrap_pi(road - psi))]), Hh, np.array([[self.heading_std ** 2]]), CHI2_1,
                        only=(0, 1, 2, 4))
