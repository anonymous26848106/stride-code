"""Run the simulations and store their raw output in output/.

    python scripts/simulate.py --list
    python scripts/simulate.py main_p1_calibration main_p1_test
    python scripts/simulate.py --all [--limit 20] [--output DIR]
"""
import argparse
import time
from pathlib import Path

from common import ROOT
from stride.experiments import EXPERIMENTS, run, save


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="NAME")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="use only the first LIMIT topologies (for a quick check)")
    ap.add_argument("--output", type=Path, default=ROOT / "output")
    a = ap.parse_args()
    if a.list or not (a.names or a.all):
        for name, e in EXPERIMENTS.items():
            print(f"{name:30s} {e.topologies}/{e.part}  {e.setting}")
        return
    unknown = set(a.names) - set(EXPERIMENTS)
    if unknown:
        ap.error(f"unknown experiment: {', '.join(sorted(unknown))}")
    for name in EXPERIMENTS if a.all else a.names:
        path = a.output / f"{name}.npz"
        if path.exists():
            print(f"{path} exists, skipped", flush=True)
            continue
        t0 = time.perf_counter()
        step = lambda i, n: print(f"{name}: {i}/{n}, {time.perf_counter() - t0:.0f} s", flush=True) if i % 50 == 0 or i == n else None  # noqa: E731
        save(path, run(name, a.workers, a.limit, step))


if __name__ == "__main__":
    main()
