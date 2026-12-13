"""Regression gate: fails if outage drift gets >10 % worse than the committed baseline.

Runs a small fixed-seed benchmark (2 held-out trips, 4 outages per setting).
Needs the IO-VNBD data and torch, so it is skipped in CI without them.
Refresh the baseline deliberately with:  python tests/test_regression_gate.py --update
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results" / "regression_baseline.json"
HAVE_DATA = (ROOT / "data" / "raw" / "iovnbd_sync").is_dir()
TRIPS = ["Vw14b", "S1"]
CONFIGS = ["full_with_map"]


def run_small():
    from idr_engine.eval.benchmark import ABLATIONS, run_benchmark, summarise
    out = run_benchmark(str(ROOT / "models" / "idrnet"), TRIPS, n_per_setting=4, seed=0,
                        configs={c: ABLATIONS[c] for c in CONFIGS}, verbose=False)
    return {c: {r["setting"]: round(float(r["drift_pct_median"]), 3) for _, r in summarise(res).iterrows()}
            for c, res in out.items()}


@unittest.skipUnless(HAVE_DATA and BASELINE.is_file(), "IO-VNBD data or baseline missing")
class TestRegressionGate(unittest.TestCase):
    def test_drift_not_worse_than_baseline(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        base = json.loads(BASELINE.read_text())
        now = run_small()
        for cfg, settings in base.items():
            for setting, b in settings.items():
                with self.subTest(cfg=cfg, setting=setting):
                    self.assertLessEqual(now[cfg][setting], b * 1.10 + 0.5,
                                         f"{cfg} {setting}: median drift {now[cfg][setting]:.1f} % vs baseline {b:.1f} %")


if __name__ == "__main__":
    if "--update" in sys.argv:
        sys.path.insert(0, str(ROOT))
        BASELINE.write_text(json.dumps(run_small(), indent=2))
        print("baseline written:", BASELINE.read_text())
    else:
        unittest.main()
