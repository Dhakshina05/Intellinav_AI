"""Download the offline road graph for each benchmark trip (run once, needs internet).

The bounding box comes from the *phone* GNSS track (never the ground truth),
padded by 1.5 km, just like a user downloading the map of the area they drive in.

    python scripts/build_osm_graph.py            # val + test trips
    python scripts/build_osm_graph.py S1 Y1      # specific trips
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
    main(sys.argv[1:])
