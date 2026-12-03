# AI-Chlorella-Optimization
### Surrogate models and Pareto search for *Chlorella vulgaris* cultivation in aquaculture wastewater — an exploratory study

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24793766.svg)](https://doi.org/10.5281/zenodo.24793766)

## Overview
This repository contains an exploratory framework that links cultivation conditions of *Chlorella vulgaris* in aquaculture wastewater to four outcomes — nitrogen (N) removal, phosphorus (P) removal, COD removal and biomass yield — and searches for operating conditions that balance them.

It combines:
- one random-forest regression model per outcome (surrogate models),
- leave-one-out cross-validation against a simple baseline,
- multi-objective search with NSGA-II over operating conditions only.

**Status:** exploratory. The dataset is very small (see *Data and limitations*), so the results show how the method works; they are not validated recommendations for operating a treatment system.

---

## Data and limitations
`data/chlorella_cleaned.csv` holds **14 rows** compiled from published studies (Mendeley Data, MDPI and Elsevier journals, and aquaculture studies). Only processed values are shared; the original data remain in the source publications.

Read the results with these limits in mind:
- **Few rows.** N and P removal are reported in 14 rows, biomass yield in 13, and COD removal in only 5. COD removal is therefore summarised but not modelled.
- **Rows are not independent.** Ten rows share the same influent (TN₀ = 55 mg/L, TP₀ = 7.1 mg/L, COD₀ = 420) and probably come from a single source study. The source of each row is not stored in the cleaned file, so a leave-one-study-out test is not yet possible.
- **Narrow range.** pH 7.0–8.0, light 100–160 µmol/m²/s, 24–30 °C, 5–7 days. The search stays inside this range on purpose.
- **Rough uncertainty.** The spread across the trees of a random forest is reported as a rough uncertainty. It is not a calibrated interval.

---

## Results (v1.1)
Leave-one-out cross-validation (`results/validation/loocv_metrics.csv`), compared with a baseline that always predicts the mean of the training rows:

| Outcome | Rows | MAE, forest | MAE, mean baseline | R², forest |
|---|---|---|---|---|
| N removal (%) | 14 | 5.09 | 7.04 | 0.25 |
| P removal (%) | 14 | 8.02 | 9.95 | 0.18 |
| Biomass (g/L) | 13 | 0.51 | 0.55 | −0.08 |
| COD removal (%) | 5 | not modelled | — | — |

- The forest predicts N and P removal somewhat better than the mean. For biomass it is no better than the mean (R² below zero).
- For the most common influent (TN₀ 55, TP₀ 7.1, COD₀ 420), the search converges to a single region rather than a broad trade-off curve: **pH ≈ 7.8, temperature ≈ 29–30 °C, about 6.8 days**, with light between 128 and 159 µmol/m²/s. The predicted outcomes are about 93 % N removal (±3), 91 % P removal (±4–5) and 2.0 g/L biomass (±0.5), where ± is one standard deviation across trees.
- With this little data the model cannot separate a real trade-off from noise. The next step is more data, not a finer optimiser.

Figures in `results/figures/` show the model optimum against the observed rows.

---

## Changes in v1.1
| v1.0 | v1.1 | Why |
|---|---|---|
| Dropped every row with any missing outcome, leaving 5 rows; trained on 4 and tested on 1 | One model per outcome, each using every row where that outcome is reported | v1.0 trained on 4 rows, and R² on a single test row is undefined |
| 80/20 split | Leave-one-out cross-validation with a mean baseline | Usable validation for 13–14 rows |
| Influent TN₀, TP₀ and COD₀ were decision variables | Influent fixed to a scenario; only pH, light, temperature and time are optimised | An operator does not choose the wastewater that arrives |
| Search bounds well outside the data (e.g. COD₀ 150–600) | Search limited to the observed range | Random forests cannot extrapolate |
| COD removal optimised | COD removal not modelled (5 rows) | Too few rows |
| No uncertainty | Spread across trees and distance to the nearest observed condition for every solution | Shows how far each recommendation can be trusted |

---

## Project structure
```
AI-Chlorella-Optimization/
├── data/
│   └── chlorella_cleaned.csv        # processed dataset (14 rows)
├── src/
│   ├── preprocess.py                # cleaning; needs the raw file, which is not redistributed
│   ├── train_model.py               # per-outcome forests, LOOCV, NSGA-II
│   └── visualize_pareto.py          # figures
├── results/
│   ├── validation/                  # LOOCV metrics and the influent scenario
│   ├── pareto/pareto_front.csv      # solutions with tree spread and distance to data
│   └── figures/
└── requirements.txt
```

## How to run
```bash
git clone https://github.com/phthienan99/AI-Chlorella-Optimization
cd AI-Chlorella-Optimization
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/train_model.py        # validation + Pareto search
python src/visualize_pareto.py   # figures
```
`src/preprocess.py` needs `data/chlorella_raw.csv`, which is not included because the raw values belong to the source publications. The cleaned file above is enough to reproduce every result.

## Next steps
1. Add more published studies, and keep a source column so the model can be tested on studies it has not seen.
2. Replace the tree spread with calibrated prediction intervals (for example, conformal prediction) and report their coverage.
3. Model COD removal once enough rows report it.

## Use
For academic and research purposes. Please cite the original publications for the underlying data.
