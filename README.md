# Time-Series Anomaly Detection (Conv1D Autoencoder)

Reproducible pipeline for multi-source time series anomaly detection with a **Conv1D Autoencoder**.

## Layout
```
.
├─ src/
│  ├─ preprocessing.py
│  ├─ autoencoder.py
│  ├─ results_ae.py
│  └─ data_generator.py
├─ notebook/
│  └─ visualization.ipynb
├─ .gitignore
├─ .gitattributes
├─ requirements.txt
├─ LICENSE
└─ README.md
```
> Runtime outputs are written to `artifacts/` at execution time and are **not versioned**.

## Quickstart
### 1) Environment
```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2) Preprocess
Put your input JSONL/JSON under a data folder of your choice (e.g., `data/`), then:
```bash
python src/preprocessing.py
```
This will produce:
```
artifacts/train/{X.npy, y.npy, meta.csv, meta.json}
artifacts/test/{X.npy, y.npy, meta.csv, meta.json}
```

### 3) Train & thresholds
```bash
python src/autoencoder.py
```
- Global threshold: **ROC** (Youden-J).
- Per-source threshold: **percentile** (default `PERCENTILE = 99.995`).
- Median-shift alignment toggle: `USE_MEDIAN_SHIFT` (default: off).

### 4) Evaluate & visualize
```bash
python src/results_ae.py
```
Open `notebook/visualization.ipynb` and **Run All** to see the overview (AUROC/AUPRC, precision/recall, confusion), per-source metrics, top anomalies, and ROC/PR/error histogram & timelines.

