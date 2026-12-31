"""Compute the factors of every calibration run found in output/ and update results/factors.json (null: the procedure abstains)."""
import json

from common import folders
from stride.evaluation import factors, load_cells
from stride.experiments import EXPERIMENTS


def main():
    a = folders(__doc__).parse_args()
    path = a.results / "factors.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name in (n.removesuffix("_calibration") for n in EXPERIMENTS if n.endswith("_calibration")):
        if not (a.output / f"{name}_calibration.npz").exists():
            continue
        table = out[name] = {}
        for (method, T, kind), c in factors(load_cells(a.output / f"{name}_calibration.npz")).items():
            table.setdefault(method, {}).setdefault(str(T), {})[kind] = c
    a.results.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
