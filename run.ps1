#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"
python src/preprocessing.py
python src/autoencoder.py
python src/results_ae.py
Write-Host "Done. Open notebook/visualization.ipynb and run all cells."
