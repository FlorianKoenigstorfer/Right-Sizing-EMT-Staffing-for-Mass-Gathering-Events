# Right-Sizing-EMT-Staffing-for-Mass-Gathering-Events

This is a sanitized reconstruction of a model / prototype I built for a national emergency-medical-services provider; the real dataset and client are withheld for privacy. The synthetic dataset reproduces the published distributions so the methodology is fully reviewable.
The notebooks in this project attempt to answer the following question: Can event-level planning attributes (known in advance) be used to right-size on-site EMT staffing and trigger hospital coordination for mass-gathering events — well enough to correct the mismatches found in current volunteer-roster-based practice?

**Author:** Florian Königstorfer

## Problem & Operational Context
In Austria, organizers of large public events — such as soccer matches, parades, and balls — are legally required to have paramedics on site once the event exceeds a certain size, so that medical emergencies can be handled quickly and effectively. These events are staffed primarily by volunteer paramedics from emergency medical service (EMS) providers such as the Austrian Red Cross or the Samariterbund. The main task of the on-scene paramedics is to stabilize patients and arrange safe transport to a hospital. On-scene medical treatment is minimal and generally limited to what is necessary to prepare a patient for transport.

One challenge is that volunteer paramedics may stop volunteering if their per-shift workload is consistently too high, or if they are repeatedly assigned to demanding, high-workload events. To address this challenge, the workload of each mass gathering should be estimated in advance. This project applies machine learning to two questions:
-) Can the workload of mass gatherings be estimated in advance?
-) Can an optimal number of volunteer paramedics be calculated?

## Solution

This project addresses that gap on a synthetic event-level dataset of 2,000 Belgian-style mass gatherings. The dataset is **synthetic** and must not be used for operational planning. It was constructed to follow the marginal distributions and tree-implied conditional means of Scheers et al. (2022), augmented with a `Num_EMTs` column to support the workload analysis. Effect sizes are calibrated to published estimates from the mass-gathering medicine literature (Arbon et al., 2001; Locoh-Donou et al., 2016; Milsten et al., 2002).

The questions are answered across five notebooks, each focusing on a separate but related set of questions.

### `01_eda.ipynb` — Roster vs. workload mismatch

> Does the existing roster of volunteer EMTs match event-specific workload and risk, and if not, where is the mismatch?

- **No — the EMT roster does not match event-specific workload and risk, and the mismatch is systematic.**
- EMT staffing scales with event duration but ignores per-capita demand: it is allocated mainly to city-festival, outdoor, and unbounded events, whereas the heaviest per-EMT workload falls on indoor EDM, outdoor EDM, and outdoor music events.
- The clearest mismatch is on transport burden — the highest-TTHR events (indoor EDM) receive roughly 76% fewer EMTs than the dataset average — and on the bounded/unbounded axis, where the busier events are staffed several times more thinly than the quieter ones.

### `02_cart_modeling.ipynb` — CART replication of Scheers et al. (2022)

> Can event-level planning attributes predict medical resource demand at mass-gathering events well enough to size first-aid and ambulance/hospital capacity in advance? A replication of the training pipeline presented by Scheers et al. (2022).

- **Event-level planning attributes predict medical demand well enough for coarse capacity triage, but not as point estimates.**
- The chained PPR→TTHR pipeline replicates Scheers et al. (2022) faithfully — the same nine predictors, the `cp = 0.01` / 128-combination grid, 10-fold CV, and predicted-PPR-as-input. The flat hyperparameter heatmap is an inherited weakness, not a replication bug: the paper's own published trees are far shallower than the grid's minimum searched depth of 8, so the 128-combination sweep was non-binding for the original authors too.

### `02b_cart_modeling_improved.ipynb` — CART replication with improved methodology

> Can event-level planning attributes predict medical resource demand at mass-gathering events well enough to size first-aid and ambulance/hospital capacity in advance? An improved replication of the training pipeline presented by Scheers et al. (2022).

- **Re-running the chained CART pipeline with improved methodology does not rescue it.** The trees still fit only modestly (PPR R² 0.62, TTHR R² 0.46), function purely as within-category lookup tables with no extrapolation ability (leave-one-category-out R² of −36.4 and −2.1), and severely under-predict 22–29% of events — so they remain unsuitable as general predictors despite the dominant `mg_category` signal being genuine.
- Of the six methodology corrections, only two — reporting operational metrics and adding the leave-one-category-out (GroupKFold) check — materially changed the interpretation. The other four (`ccp_alpha` pruning, the `min_samples_leaf` floor, bootstrap stability, stratified CV) were correctness fixes that confirmed the original trees were structurally sound, and that two of the original's stated worries (the chained-model label leak and the small-sample "worst-case" leaf) were less damaging than feared.
- Bootstrap diagnostics showed `mg_category` wins the root in 100/100 resamples for both trees, but tree size and leaf values are loosely determined. The leak-corrected TTHR R² came out at 0.459 — essentially identical to the original's leaked figure — confirming the leak was real in principle but immaterial in magnitude.

### `03_pycaret_modeling.ipynb` — Can a different model class beat CART?

> Holding the feature set fixed, can a different model class beat the published CART tree from Scheers et al. (2022)?

- **A PyCaret model-class search does not beat the improved CART** — its best estimator (Gradient Boosting) matches the CART's accuracy on identical folds.
- On identical CV folds, Gradient Boosting is fractionally ahead of the CART for PPR (R² 0.636 vs 0.621) and fractionally behind for TTHR (R² 0.439 vs 0.460), with all differences small enough to be fold-to-fold noise.
- Both model classes still severely mis-staff roughly one event in five to one in three, and both fail the leave-one-category-out test (PPR LOCO R² ≈ −34, TTHR ≈ −1 to −2) — confirming that the ceiling is set by the data and feature set rather than the choice of estimator.

### `04_staffing_calculator.ipynb` — Translating predictions into staffing numbers

> How many Emergency Medical Technicians (EMTs) should be staffed at three given (example) mass-gathering events?

- **The staffing calculator converts predicted PPR into per-event minimum-EMT recommendations of 3, 2, and 55** across the three test scenarios — showing that attendance, not the per-capita rate, drives the headcount, and that the planned 25 EMTs leave the high-demand EDM festival roughly 30 EMTs short.

## Usage

Run the notebooks in order:

- `notebooks/01_eda.ipynb` — workload imbalance, demand-side drivers, and the supply-side mismatch.
- `notebooks/02_cart_modeling.ipynb` — Python replication of the Scheers et al. (2022) CART pipeline for PPR and TTHR.
- `notebooks/02b_cart_modeling_improved.ipynb` — improved CART replication with `ccp_alpha` pruning, bootstrap stability, OOF chained features, and operational metrics; see notebook for the issues addressed.
- `notebooks/03_pycaret_modeling.ipynb` — does a PyCaret model-class search beat the improved CART tree? Uses ordinal integer encoding for ordered variables, a stratified train/holdout split, and the same controlled `StratifiedKFold` + `GroupKFold` evaluation as 02b (operational metrics, leave-one-category-out R²) so the PyCaret-vs-CART benchmark is on identical folds and metric definitions; the chained `predicted_PPR` is built leak-free via `cross_val_predict`.
- `notebooks/04_staffing_calculator.ipynb` — Staffing calculator.

## Project Structure

```
.
├── data/
│   └── Scheers_2022_synthetic_dataset_with_EMTs.xlsx
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cart_modeling.ipynb
│   ├── 02b_cart_modeling_improved.ipynb
│   ├── 03_pycaret_modeling.ipynb
│   └── 04_staffing_calculator.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── cart_grid.py
│   ├── cart_improvements.py
│   ├── importance.py
│   ├── eda_helpers.py
│   ├── prediction_helpers.py
│   └── evaluation_helpers.py
├── models/
├── figures/
│   ├── eda/
│   ├── cart/
│   └── pycaret/
├── requirements.txt
└── README.md
```

## References

Arbon, P., Bridgewater, F. H., & Smith, C. (2001). Mass gathering medicine: A predictive model for patient presentation and transport rates. *Prehospital and Disaster Medicine*, *16*(3), 150–158. https://doi.org/10.1017/S1049023X00025905

Locoh-Donou, S., Yan, G., Berry, T., O'Connor, R., Sochor, M., Charlton, N., & Brady, W. (2016). Mass gathering medicine: Event factors predicting patient presentation rates. *Internal and Emergency Medicine*, *11*(5), 745–752. https://doi.org/10.1007/s11739-015-1387-1

Milsten, A. M., Maguire, B. J., Bissell, R. A., & Seaman, K. G. (2002). Mass-gathering medical care: A review of the literature. *Prehospital and Disaster Medicine*, *17*(3), 151–162. https://doi.org/10.1017/S1049023X00000388

Scheers, H., Van Remoortel, H., Lauwers, K., Gillebeert, J., Stroobants, S., Vranckx, P., De Buck, E., & Vandekerckhove, P. (2022). Predicting medical usage rate at mass gathering events in Belgium: Development and validation of a nonlinear multivariable regression model. *BMC Public Health*, *22*, 173. https://doi.org/10.1186/s12889-022-12580-8

Wolin, J., & Friedman, M. S. (2023). EMS mass gatherings. In *StatPearls*. StatPearls Publishing. https://www.ncbi.nlm.nih.gov/books/NBK597369/

## Notice

All rights reserved. This repository is provided for review and reference only. No part of this code or its derivatives may be used, copied, modified, distributed, sublicensed, or incorporated into any work — in whole or in part, in any form, by any means — without prior written permission from the author. No license, express or implied, is granted under any patent, copyright, trade secret, or other intellectual-property right.
