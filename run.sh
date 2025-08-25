#!/usr/bin/env bash
set -e
python src/preprocessing.py
python src/autoencoder.py
python src/results_ae.py
echo "Done. Open notebook/visualization.ipynb and run all cells."
