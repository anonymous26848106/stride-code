"""Paths and small helpers shared by the scripts."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def folders(doc):
    """--output (raw simulation output) and --results (tables), shared by all evaluation scripts."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=ROOT / "output")
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    return ap


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print("wrote", path)


def read_factors(results, name):
    """(method, T, kind) -> factor, None for abstention."""
    table = json.loads((results / "factors.json").read_text())[name]
    return {(m, int(T), k): c for m, by_T in table.items() for T, by_kind in by_T.items() for k, c in by_kind.items()}
