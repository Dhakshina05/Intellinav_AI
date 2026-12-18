"""Download the offline road graph for each benchmark trip (run once, needs internet).

The bounding box comes from the *phone* GNSS track (never the ground truth),
padded by 1.5 km, just like a user downloading the map of the area they drive in.

    python scripts/build_osm_graph.py            # val + test trips
    python scripts/build_osm_graph.py S1 Y1      # specific trips
    python scripts/build_osm_graph.py --city chennai   # a city pack for live demos
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idr_engine.io.iovnbd import load_trip  # noqa: E402
from idr_engine.mapmatch.graph import bbox_around, build_graph_from_overpass  # noqa: E402

OUT = Path("data/osm")

# City packs for live demos: (south, west, north, east). Service roads are left
# out to keep the file small enough for a phone; everything a car drives on is in.
CITIES = {
    "chennai": (12.83, 80.10, 13.24, 80.33),  # Greater Chennai Corporation + OMR/GST corridors
}
CITY_ROADS = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
              "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "road")


def build_city(city: str) -> None:
    bb = CITIES[city.lower()]
    out = OUT / f"city_{city.lower()}.json.gz"
    info = build_graph_from_overpass(*bb, out, roads=CITY_ROADS, tile_deg=0.05)
    print(f"{city}: {info} -> {out}")


def main(names: list[str]) -> None:
    if not names:
        splits = json.loads(Path("idr_engine/eval/splits.json").read_text())
        names = splits["val"] + splits["test"]
    for name in names:
        out = OUT / f"{name}.json.gz"
        if out.is_file():
            print(f"{name}: exists ({out.stat().st_size // 1024} KB)")
            continue
        df = load_trip(name).df
        fixes = df[df.gnss_new_fix == 1]
        bb = bbox_around(fixes.gnss_lat.to_numpy(), fixes.gnss_lon.to_numpy())
        info = build_graph_from_overpass(*bb, out)
        print(f"{name}: {info}")
        time.sleep(5)  # be polite to the public Overpass servers


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--city"]:
        for c in args[1:]:
            build_city(c)
    else:
        main(args)
