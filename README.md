# Right Sizing EMT Staffing for Mass Gathering Events

Notebooks that predict first-aid and hospital-transport demand of mass gatherings from event-level planning attributes and turn the prediction into a banded EMT staffing recommendation.

## Problem & Solution

Austrian organisers of large events must have paramedics on site, mostly volunteers who drop out when their shifts are consistently too heavy. The notebooks ask whether workload (patient presentations, hospital transports) can be estimated before the event and converted into a defensible EMT headcount: EDA of the current roster, a CART replication of Scheers et al. (2022), a PyCaret model-class search, and a staffing calculator.

> **Warning:** the dataset is **synthetic**. Results describe the modelling pipeline, not real events, and must not be used for operational planning.

## Quick Start

Requirements: Docker with Compose, no GPU. The image is Python 3.11 (PyCaret 3.3.2 supports 3.9–3.11 only). The only setting is `JUPYTER_PASSWORD` in `.env`.

```bash
cp .env.example .env          # then set JUPYTER_PASSWORD in .env
docker compose up --build
```

- Open http://127.0.0.1:8888 and log in with the `JUPYTER_PASSWORD` you set.
- Open `notebooks/01_eda.ipynb`.
- Stop with `docker compose down`.

## Usage

Run in order 01 → 02 → 02b → 03 → 04. 03 reads `cart_reference_metrics.json` and 04 reads the models and holdout predictions, both written by 02b.

- `01_eda.ipynb`: does the EMT roster match event workload and risk? No. Median workload per EMT per day spans 1.7 (outdoor city festival) to 61.1 (indoor EDM); the top-5% TTHR events get 14.3 EMTs on average vs 58.7 for the rest.
- `02_cart_modeling.ipynb`: can the Scheers et al. (2022) CART pipeline be replicated? Yes, but the 128-cell grid is degenerate: every cell gives the same tree (PPR 6 leaves, CV R² 0.614; TTHR 8 leaves, CV R² 0.459).
- `02b_cart_modeling_improved.ipynb`: does a corrected methodology rescue the CART? No. Out-of-fold R² 0.621 (PPR) and 0.459 (TTHR), 22.4% / 29.4% severely under-predicted, leave-one-category-out R² −36.4 / −2.1.
- `03_pycaret_modeling.ipynb`: can another model class beat the CART? No. Gradient Boosting wins both leaderboards: R² 0.636 (PPR) vs 0.621 and 0.439 (TTHR) vs 0.459 for the CART; leave-one-category-out R² −34.1 / −0.88.
- `04_staffing_calculator.ipynb`: how many EMTs for three example events? Required EMTs (low / expected / high) are 2 / 2 / 5 (planned 12), 1 / 2 / 3 (planned 5) and 34 / 55 / 123 (planned 25): only the 100k outdoor EDM festival is under-staffed, in every band.

Pre-publish check (executes all notebooks in order; the 1800 s cell timeout is set in 03's notebook metadata):

```bash
docker compose run --rm jupyter pytest --nbmake notebooks/
```

## Data

### Source and acquisition

- 2,000 synthetic events built to follow the marginal distributions and tree-implied conditional means of Scheers et al. (2022, BMC Public Health, CC BY 4.0), with an added `Num_EMTs` column and effect sizes calibrated to Arbon et al. (2001), Locoh-Donou et al. (2016) and Milsten et al. (2002).
- The generator is not in this repo. TODO (Florian): how and when the dataset was generated
- TODO (Florian): licence of the synthetic dataset

References:

- Arbon, P., Bridgewater, F. H., & Smith, C. (2001). Mass gathering medicine: A predictive model for patient presentation and transport rates. *Prehospital and Disaster Medicine*, *16*(3), 150–158. https://doi.org/10.1017/S1049023X00025905
- Locoh-Donou, S., Yan, G., Berry, T., O'Connor, R., Sochor, M., Charlton, N., & Brady, W. (2016). Mass gathering medicine: Event factors predicting patient presentation rates. *Internal and Emergency Medicine*, *11*(5), 745–752. https://doi.org/10.1007/s11739-015-1387-1
- Milsten, A. M., Maguire, B. J., Bissell, R. A., & Seaman, K. G. (2002). Mass-gathering medical care: A review of the literature. *Prehospital and Disaster Medicine*, *17*(3), 151–162. https://doi.org/10.1017/S1049023X00000388
- Scheers, H., Van Remoortel, H., Lauwers, K., Gillebeert, J., Stroobants, S., Vranckx, P., De Buck, E., & Vandekerckhove, P. (2022). Predicting medical usage rate at mass gathering events in Belgium: Development and validation of a nonlinear multivariable regression model. *BMC Public Health*, *22*, 173. https://doi.org/10.1186/s12889-022-12580-8
- Wolin, J., & Friedman, M. S. (2023). EMS mass gatherings. In *StatPearls*. StatPearls Publishing. https://www.ncbi.nlm.nih.gov/books/NBK597369/

### Formats

xlsx sheet `Event Data` (the file also has the sheets `README` and `Summary by MG`, not read by the code) → csv / json in `data/processed/` → pkl and png in `data/outputs/`.

### Schema and assumptions

One row per event edition, 19 columns plus one derived column. Descriptions follow the `README` sheet of the xlsx.

| Column | dtype as loaded | Unit / allowed values | Description |
|---|---|---|---|
| `event_id` | string | EV0001 … EV2000, unique | synthetic event id, not used by the models |
| `mg_category` | category | city festival, indoor dance, indoor EDM, outdoor EDM, outdoor music, sports event | mass-gathering category |
| `attendance` | int | 2,035 – 1,498,590 persons | cumulative attendees over the whole event |
| `n_days` | int | 1 – 4 days | event duration |
| `n_days_class` | ordered category | 1, 2, 3+ | `n_days` bucketed as in the paper's tree |
| `age_class` | category | children (<16), young adults (16–30), middle adults (>30), mixed/family | dominant crowd age |
| `timing` | category | day, night, day+night | time of day |
| `indoor_outdoor` | category | indoor, outdoor | venue type |
| `bounded_unbounded` | category | bounded, unbounded | venue has a fixed perimeter or not |
| `camping` | category | no, yes | on-site camping |
| `alcohol` | ordered category | none, limited, unlimited | alcohol availability |
| `season` | category | winter, spring, summer, autumn | used to draw temperature, not a model input |
| `temp_max_C` | float | −5.0 – 36.0 °C | daily maximum temperature |
| `humidity_pct` | int | 30 – 100 % | mean daytime relative humidity |
| `distance_hospital_km` | float | 0.8 – 45.0 km | road distance to the nearest emergency department |
| `time_hospital_min` | float | 3.0 – 59.2 min | estimated ambulance transport time |
| `PPR_per_10000` | float | 1.0 – 646.3 | patient presentations per 10,000 attendees (outcome) |
| `TTHR_per_10000` | float | 0.0 – 15.85 | transports to hospital per 10,000 attendees (outcome) |
| `Num_EMTs` | int | 1 – 448 EMTs | EMTs deployed concurrently |
| `attendance_class` | ordered category | <10000, 10000-20000, 20000-30000, 30000-100000, 100000-1000000, >1000000 | **derived in the loader** from `attendance` (left-closed bins), not in the xlsx |

The code assumes without checking:

- no missing values (none in the file today);
- the category sets above are complete: an unseen value silently becomes NaN;
- `n_days` ≥ 1 and `Num_EMTs` ≥ 1, because workload ratios divide by them;
- the sheet is named `Event Data` and the column names are as above.

### Sensitivity

Synthetic, no personal data, not for operational planning. The original client data is withheld.

### Physical location

Plain in-repo folders. `data/raw/` is tracked because it is the only copy of the dataset; `data/processed/` and `data/outputs/` are gitignored and regenerated by the notebooks. CatBoost also writes `catboost_info/` next to the notebooks (gitignored).

### Layout

| Path | Written by | Read by |
|---|---|---|
| `data/raw/Scheers_2022_synthetic_dataset_with_EMTs.xlsx` | — | all notebooks |
| `data/processed/cart_holdout_predictions.csv` | 02b | 04 |
| `data/processed/cart_reference_metrics.json` | 02b | 03 |
| `data/outputs/models/ppr_cart.pkl`, `tthr_cart.pkl` | 02b | 04 |
| `data/outputs/models/best_ppr_model.pkl`, `best_tthr_model.pkl` | 03 | — |
| `data/outputs/figures/eda/` | 01 | — |
| `data/outputs/figures/cart/` | 02 | — |
| `data/outputs/figures/cart_improved/` | 02b | — |
| `data/outputs/figures/pycaret/` | 03 | — |
| `data/outputs/logs.log` | PyCaret (03) | — |

## Project Structure

```
.
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── .env                    (local, gitignored; copy of .env.example)
├── .env.example
├── .dockerignore
├── .gitignore
├── LICENSE
├── README.md
├── data/
│   ├── raw/Scheers_2022_synthetic_dataset_with_EMTs.xlsx
│   ├── processed/          (generated)
│   └── outputs/            (generated: figures/, models/, logs.log)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cart_modeling.ipynb
│   ├── 02b_cart_modeling_improved.ipynb
│   ├── 03_pycaret_modeling.ipynb
│   └── 04_staffing_calculator.ipynb
├── src/
│   ├── __init__.py
│   ├── helpers.py          (paths, schema, loading, CART, CV, metrics, staffing calculator)
│   └── plots.py            (every figure, save_fig, OLS diagnostics)
├── MedTRIS_Medical Triage and Registration Informatics System_A Web-based Client Server System for the Registration of Patients Being Treated in First Aid Posts at Public Events and Mass Gatherings.pdf
└── Predicting medical usage rate at mass gathering events in Belgium.pdf
```

`src/` has exactly two modules. A single file would be about 1,000 lines, so the size exception applies; `plots.py` imports `helpers.py`, never the reverse.

## License

MIT, see `LICENSE`. The licence does not cover the third-party sources cited under Data (the Scheers et al. data basis, the reference papers and the two PDFs in the repo root), which keep their own terms.
