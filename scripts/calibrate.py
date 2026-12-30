"""Compute the factors of every calibration run and write results/factors.json (null: the procedure abstains)."""
import json

from common import folders
from stride.evaluation import factors, load_cells
from stride.experiments import EXPERIMENTS


def main():
    a = folders(__doc__).parse_args()
    out = {}
    for name in (n.removesuffix("_calibration") for n in EXPERIMENTS if n.endswith("_calibration")):
        table = out.setdefault(name, {})
        for (method, T, kind), c in factors(load_cells(a.output / f"{name}_calibration.npz")).items():
            table.setdefault(method, {}).setdefault(str(T), {})[kind] = c
    a.results.mkdir(parents=True, exist_ok=True)
    (a.results / "factors.json").write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", a.results / "factors.json")


if __name__ == "__main__":
    main()
