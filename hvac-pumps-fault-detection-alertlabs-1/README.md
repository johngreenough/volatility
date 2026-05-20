# HVAC fault detection & diagnosis

**Alert Labs — pump / capacitor health monitoring**

Interactive **Streamlit** dashboards and **Jupyter** research for multi-model fault prediction on HVAC telemetry: per-core timelines, fleet overview, configurable thresholds, and trained hybrid ML pipelines (Isolation Forest + Random Forest, LSTM autoencoder + RF, and baselines).

---

## What’s in this repo

| | |
|---|---|
| **App** | Multi-page Streamlit UI: home, single-core analysis, global system overview, artifact configuration. |
| **Models** | Binary and 3-class heads; anomaly scores fused with Random Forest `predict_proba` for alert thresholds. |
| **Research** | Notebooks for training, scaling sensitivity, and hybrid variants under `notebooks/` and `research/`. |

---

## Requirements

- **Python 3.10+** (3.11 works well)
- **Git LFS** (optional) if you store large Parquet/joblib in remote
- Disk space for `data/*.parquet` and `artifacts/**/*.joblib` (not all are committed; see `.gitignore`)

---

## Install

```bash
cd hvac-pumps-fault-detection-alertlabs
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Run the app

From the **repository root** (important):

```bash
streamlit run streamlit_app/Homepage.py
```

Then in the browser:

1. **Configuration** — Set data path (default: `data/final_df_2.parquet`) and click **Load Data**. Confirm **Artifacts folder** (default: `artifacts`) and model file paths.
2. **Single Core View** — Pick a core, model, and run inference.
3. **Global Overview** — As-of date, model, and fleet-level status.

Paths like `data/...` are resolved against the repo root if they are not found from your current working directory.

---

## Project structure

```
├── streamlit_app/          # Application (Homepage.py, pages/, modules/, assets/)
├── data/                   # Datasets & CSV exports (see data/README.md)
├── artifacts/              # Shipped model bundles (iso_hybrid, baseline, 3-label, …)
│   └── experiments/        # Extra global-only joblibs (not default app paths)
├── notebooks/              # RF / hybrid / LSTM training & exploration
├── research/
│   └── sens_analysis_scaling/   # Scaling comparison & hybrid_iso notebooks
├── legacy/                 # Older dashboard_app.py
├── assets/images/          # Static images
├── docs/                   # Optional report snippets
├── requirements.txt
└── README.md
```

---

## Models (summary)

| Mode | Idea |
|------|------|
| **Baseline RF** | Supervised RF on scaled sensors only. |
| **IF + RF (binary)** | Per-core IF anomaly score + RF; default artifacts often under `artifacts/iso_hybrid/`. |
| **LSTM-AE + RF** | Per-core LSTM reconstruction error + RF (sequence-aware signal). |
| **IF + RF (3-class)** | Normal / pre-failure / failure via RF with IF-augmented features. |

---

## Notebooks & paths

| Location | Typical data path in cells |
|----------|----------------------------|
| `notebooks/` | `../data/final_df_2.parquet` (or `.pkl` exports) |
| `research/sens_analysis_scaling/` | `../../data/final_df_2.parquet` |

Run Jupyter with the notebook’s folder as cwd, or adjust paths to match your machine.

---

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| **Data not found** | Use `data/final_df_2.parquet` or an absolute path; run Streamlit from repo root. |
| **Stale session path** | Old sessions may still say `final_df_2.parquet` at repo root — update in **Configuration** and **Load Data** again. |
| **Missing joblib** | Check **Configuration** paths; defaults expect files under `artifacts/` as in `streamlit_app/lib.py` (`DEFAULT_ARTIFACTS`). |
| **LSTM won’t load** | Keras/TF versions and large `lstm_ae_models.joblib`; see app error text and `modules/inference.py`. |

---

## Data & artifacts

Training data, many Parquet/CSV/pickle files, and some artifacts are listed in **`.gitignore`**. Add your own `data/` and `artifacts/` contents per your organization’s policy. Do not commit secrets.

---

## Contributing / legacy

- Prefer changes under **`streamlit_app/`** for product behavior.  
- **`legacy/dashboard_app.py`** is retained for reference; it may contain outdated absolute paths.
