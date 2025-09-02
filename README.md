# PCA for Magnetic Order Detection in the 2D Ising Model

This project applies Principal Component Analysis (PCA) to 2D Ising model configurations to detect phase transitions without explicit knowledge of the Hamiltonian.

## 🔍 Overview
- Spins are generated using the Metropolis algorithm
- PCA is applied to flatten configurations
- Visualization shows clustering by temperature

## 📁 Structure
```
Ising-PCA-PhaseDetection/
├── data/               # Saved .npy spin configurations
├── src/                # Source codes: generation and PCA
├── results/            # PCA plots
├── README.md           # This file
├── requirements.txt    # Dependencies
```

## ▶️ How to Run
```bash
cd src
python generate_ising.py
python pca_analysis.py
```

## ✅ Dependencies
```bash
pip install -r requirements.txt
```

## 📊 Result
Generated plot: `results/pca_clusters.png`

## 📌 Author
Jadson Lucas Portela Silva