"""Offline road graph built once from OpenStreetMap and shipped with the app/engine.

``build_graph_from_overpass`` is run ahead of time (scripts/build_osm_graph.py)
to download a region; at runtime only ``RoadGraph.load`` is used, so no
network access is needed while driving.

File format (gzip JSON, also read by the Flutter app):
    {"origin": [lat0, lon0], "nodes": [[lat, lon], ...],
     "edges": [[u, v, oneway, way_id, highway_code], ...], "highways": [...]}
"""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from idr_engine.geo import latlon_to_enu

DRIVABLE = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
            "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street",
            "service", "road")
# Public Overpass mirrors, tried in order (override with IDR_OVERPASS_URL).
OVERPASS_URLS = tuple(filter(None, (os.environ.get("IDR_OVERPASS_URL"),
                                    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
                                    "https://overpass-api.de/api/interpreter",
                                    "https://overpass.kumi.systems/api/interpreter")))


class RoadGraph:
    def __init__(self, origin, nodes_ll, edges, highways, cell: float = 100.0):
        self.origin = (float(origin[0]), float(origin[1]))
        self.nodes_ll = np.asarray(nodes_ll, float)
        e, n = latlon_to_enu(self.nodes_ll[:, 0], self.nodes_ll[:, 1], *self.origin)
        self.xy = np.c_[e, n]
        self.edges = np.asarray(edges, dtype=np.int64).reshape(-1, 5)
        self.highways = list(highways)
        self.cell = cell
        a = self.xy[self.edges[:, 0]]
        b = self.xy[self.edges[:, 1]]
        self.a, self.b = a, b
        d = b - a
        self.len = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        self.dir = d / self.len[:, None]
        self.bearing = np.arctan2(self.dir[:, 1], self.dir[:, 0])     # ENU radians
        self.oneway = self.edges[:, 2].astype(bool)
        # node -> incident edges (topology)
        self.adj: dict[int, list[int]] = {}
        for i, (u, v, *_r) in enumerate(self.edges):
            self.adj.setdefault(int(u), []).append(i)
            self.adj.setdefault(int(v), []).append(i)
        # uniform grid spatial index over segment bounding boxes
        self.grid: dict[tuple[int, int], list[int]] = {}
        lo = np.minimum(a, b) // cell
        hi = np.maximum(a, b) // cell
        for i in range(len(self.edges)):
            for gx in range(int(lo[i, 0]), int(hi[i, 0]) + 1):
                for gy in range(int(lo[i, 1]), int(hi[i, 1]) + 1):
                    self.grid.setdefault((gx, gy), []).append(i)

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> "RoadGraph":
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        return cls(d["origin"], d["nodes"], d["edges"], d["highways"])

    def to_enu_of(self, origin: tuple[float, float]) -> "RoadGraph":
        """Re-express the graph around another origin (the engine's)."""
        return RoadGraph(origin, self.nodes_ll, self.edges, self.highways, self.cell)

    # -------------------------------------------------------------- queries
    def candidates(self, x: float, y: float, radius: float) -> np.ndarray:
        gx0, gx1 = int((x - radius) // self.cell), int((x + radius) // self.cell)
        gy0, gy1 = int((y - radius) // self.cell), int((y + radius) // self.cell)
        ids = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                ids.update(self.grid.get((gx, gy), ()))
        if not ids:
            return np.empty(0, dtype=np.int64)
        ids = np.fromiter(ids, dtype=np.int64)
        d, _, _ = self.project(ids, x, y)
        return ids[d <= radius]

    def project(self, ids: np.ndarray, x: float, y: float):
        """Distance, along-edge parameter s (m) and projected point for each edge id."""
        a = self.a[ids]
        u = self.dir[ids]
        s = np.clip(((x - a[:, 0]) * u[:, 0] + (y - a[:, 1]) * u[:, 1]), 0.0, self.len[ids])
        px = a[:, 0] + u[:, 0] * s
        py = a[:, 1] + u[:, 1] * s
        return np.hypot(x - px, y - py), s, np.c_[px, py]

    def connected(self, edge: int) -> list[int]:
        u, v = int(self.edges[edge, 0]), int(self.edges[edge, 1])
        return list(set(self.adj.get(u, []) + self.adj.get(v, [])))


# ---------------------------------------------------------------- building
def _overpass(query: str) -> dict:
    import requests
    last = None
    for url in OVERPASS_URLS:
        for attempt in range(3):
            try:
                r = requests.post(url, data={"data": query}, timeout=180,
                                  headers={"User-Agent": "idr-engine-offline-map-builder"})
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    return r.json()
                last = f"HTTP {r.status_code} (server busy or not JSON)"
            except Exception as exc:  # network errors: retry, then next mirror
                last = str(exc)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Overpass failed: {last}")


def _ways_to_graph(elements, highways: list[str]):
    """Turn Overpass ways into (nodes, edges); shared nodes are merged by coordinate."""
    node_index: dict[tuple[float, float], int] = {}
    nodes: list[list[float]] = []
    edges: list[list[int]] = []
    seen: set[tuple[int, int, int]] = set()

    def nid(lat, lon):
        key = (round(lat, 7), round(lon, 7))
        if key not in node_index:
            node_index[key] = len(nodes)
            nodes.append([key[0], key[1]])
        return node_index[key]

    for el in elements:
        if el.get("type") != "way" or "geometry" not in el:
            continue
        tags = el.get("tags", {})
        hwy = tags.get("highway", "road")
        code = highways.index(hwy) if hwy in highways else len(highways) - 1
        oneway = 1 if tags.get("oneway") in ("yes", "true", "1") or hwy in ("motorway",) or tags.get("junction") == "roundabout" else 0
        reverse = tags.get("oneway") == "-1"
        pts = [nid(p["lat"], p["lon"]) for p in el["geometry"]]
        if reverse:
            pts = pts[::-1]
            oneway = 1
        wid = int(el["id"]) % 2_000_000_000
        for u, v in zip(pts[:-1], pts[1:]):
            if u != v and (u, v, wid) not in seen:  # ways crossing tile borders come back twice
                seen.add((u, v, wid))
                edges.append([u, v, oneway, wid, code])
    return nodes, edges


def _write_graph(out: Path, bbox, nodes, edges, highways) -> dict:
    south, west, north, east = bbox
    doc = {"origin": [0.5 * (south + north), 0.5 * (west + east)], "bbox": [south, west, north, east],
           "source": "OpenStreetMap (ODbL) via Overpass", "nodes": nodes, "edges": edges, "highways": highways}
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        json.dump(doc, f, separators=(",", ":"))
    return {"nodes": len(nodes), "edges": len(edges), "bytes": out.stat().st_size}


def build_graph_from_overpass(south: float, west: float, north: float, east: float, out: Path,
                              roads: tuple[str, ...] = DRIVABLE, tile_deg: float | None = None) -> dict:
    """Download drivable roads in a bounding box and save the offline graph.

    ``tile_deg`` splits a large area (a whole city) into tiles so each Overpass
    query stays small; ways that cross tile borders are de-duplicated.
    """
    hw = "|".join(roads)
    highways = list(DRIVABLE)
    if tile_deg is None:
        tiles = [(south, west, north, east)]
    else:
        lats = np.arange(south, north, tile_deg)
        lons = np.arange(west, east, tile_deg)
        tiles = [(float(a), float(b), float(min(a + tile_deg, north)), float(min(b + tile_deg, east)))
                 for a in lats for b in lons]
    elements: list[dict] = []
    for i, (s, w, n, e) in enumerate(tiles):
        q = f'[out:json][timeout:170];way["highway"~"^({hw})$"]({s},{w},{n},{e});out geom tags;'
        elements.extend(_overpass(q).get("elements", []))
        if len(tiles) > 1:
            print(f"  tile {i + 1}/{len(tiles)}: {len(elements)} ways so far", flush=True)
            time.sleep(2)  # be polite to the public Overpass servers
    nodes, edges = _ways_to_graph(elements, highways)
    return _write_graph(out, (south, west, north, east), nodes, edges, highways)


def bbox_around(lats: np.ndarray, lons: np.ndarray, pad_m: float = 1500.0) -> tuple[float, float, float, float]:
    lats = lats[np.isfinite(lats)]
    lons = lons[np.isfinite(lons)]
    dlat = pad_m / 111_000.0
    dlon = pad_m / (111_000.0 * math.cos(math.radians(float(np.mean(lats)))))
    return float(lats.min() - dlat), float(lons.min() - dlon), float(lats.max() + dlat), float(lons.max() + dlon)
