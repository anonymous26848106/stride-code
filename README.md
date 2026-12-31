# STRIDE

Code and data for *Repair, re-select, recalibrate: a framework for dynamic structural equation models with an imperfect
causal graph*.

STRIDE computes intervals for the cumulative effects of a structural vector autoregression when the causal skeleton is
given but may contain missing, extra or reversed edges. The user states how many edges may be wrong; the method reopens
that much structure, repeats the selection inside a residual bootstrap, and rescales the interval with a factor
calibrated on simulated systems.

## Install and test

Python 3.13 was used; any version from 3.10 should work.

```sh
pip install -r requirements.txt
python -m unittest tests/test_stride.py      # about 10 s
```

## Use

```python
import json
import numpy as np
from stride.method import rescale, stride
from stride.skeleton import Skeleton, stated_kind

X = ...                                              # (T, n) array, one column per variable
skel = Skeleton(n=X.shape[1], oriented={(0, 1), (1, 2)}, damage={"kind": "missing", "k": 1})
raw = stride(X, skel, p=1, H=4, n_boot=199, rng=np.random.default_rng(0))

factors = json.load(open("results/factors.json"))["main_p1"]["stride"]
res = rescale(raw, factors["40"][stated_kind(skel.damage)])          # sample size 40
res.lo[2, 0], res.hi[2, 0]                           # effect of variable 0 on variable 2
```

Matrices of effects are indexed `[effect, cause]`, edges and pairs are written `(cause, effect)`. The stored factors hold
for systems like those of the simulator (14 variables, 21 edges). For another system, draw topologies from your own
generator, compute one score per topology with `stride.calibration.run_score`, and pass the scores to `calibrated_factor`.

## Reproduce

```sh
./reproduce.sh
```

The case study is skipped unless its panel is present (see the notes). The simulations take about 9 hours with ten processes on a laptop (Apple M4 Pro). `python scripts/simulate.py --list`
shows them, and each can be run by name. For a quick check of the pipeline, add `--limit 20 --output output-check` to
`simulate.py` and pass the same folder, with a separate `--results` folder, to `calibrate.py`.

`results/` contains the tables of the paper and `topology_scores.csv.gz`, the score of every topology in every cell. All
covered shares and factors follow from these scores, and `scripts/sampling.py` needs nothing else.

| In the paper | Script | File in `results/` |
|---|---|---|
| Covered share, factor, width and score on the main test; figure of the covered shares | `tables.py`, `figures.py` | `main_test.csv` |
| Sampling variability, topology profiles, seed pairs | `sampling.py` | `sampling*.csv`, `profiles.csv`, `seed_pairs.csv` |
| Comparison at the same guarantee level, value of the stated damage | `tables.py` | `compare.csv` |
| Replication, role of repair and re-selection, joint bands | `replication.py`, `sampling.py` | `replication*.csv`, `reselection.csv`, `bands.csv` |
| Misstated counts, negligible effects | `probe.py` | `probe_misstated.csv`, `probe_zero.csv` |
| Departures from the generator | `tables.py` | `departures.csv` |
| Recalibration on other simulators, comparison with feedback | `tables.py` | `recalibration*.csv`, `compare_feedback.csv` |
| Reliability flag | `flag.py` | `flag.csv`, `flag_selection.csv` |
| Case study | `case_study.py`, `figures.py` | `panel_*.csv` |

## Layout

| Path | Content |
|---|---|
| `stride/method.py` | the interval, the variant without stated counts, the residual-bootstrap plug-in and joint bands |
| `stride/estimator.py`, `effects.py`, `skeleton.py` | least squares and bootstrap, impulse responses, skeletons and their damage |
| `stride/calibration.py`, `evaluation.py` | scores, factors, covered shares, interval scores |
| `stride/baselines.py` | the five reference methods |
| `stride/topology.py`, `generator.py` | random graphs and systems |
| `stride/simulation.py`, `experiments.py` | one simulated unit, and the list of all runs with their seeds |
| `stride/flag.py`, `panel.py` | features of the flag, reading of the case-study data |
| `data/topologies/` | the four topology sets; `python -m stride.topology` generates them again |
| `data/case_study/` | variables and assumed skeleton of the case study, without the panel |

## Notes

- **Case-study panel.** The panel (14 variables, 19 quarters) is not distributed, so the case study cannot be run from
  this repository alone. Its results are in `results/panel_*.csv`. `case_study.py` expects `data/case_study/panel.csv`
  with one row per quarter and one standardised column per name in `variables.csv`. The seven banking variables are
  simulated and calibrated to published figures. They are not observations. `variables.csv` marks every variable as
  observed or simulated.
- **Random numbers.** Every stream is derived from the seed of the topology, so results do not depend on the number of
  processes. Calibration and test topologies with the same index share their seeds in the main experiment.
  The replication uses separate seeds.
- **Reliability flag.** A pair counts as missed when its true effect lies outside the final interval. The features that
  involve the estimate use the point estimate, which can differ from the midpoint of the interval.
- **Role of repair.** `probe_repair.csv` is an earlier, smaller version of the comparison in `bands.csv` and
  `reselection.csv` on the design topologies. It is not used in the paper.
- **Test parts.** In the study every test part was run once, after the factors had been computed. The flag was
  trained and evaluated a second time, after a correction of its label and of the direction of its graph features. The runs named
  `departure_*` and the analyses in `sampling.py`, `probe.py` and `case_study.py` are exploratory.
