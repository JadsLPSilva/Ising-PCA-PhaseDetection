# src/pca_analysis.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import glob
import re
import os


def load_all_configs():
    files = sorted(glob.glob("../data/ising_configs_T*.npy"))
    all_data = []
    temperatures = []
    
    for file in files:
        basename = os.path.basename(file)
        m = re.search(r'T([0-9]+(?:\.[0-9]+)?)', basename)
        if not m:
            raise ValueError(f"Could not parse temperature from filename: {file}")
        T = float(m.group(1))
        configs = np.load(file)
        n_samples = configs.shape[0]
        configs_flat = configs.reshape((n_samples, -1))
        all_data.append(configs_flat)
        temperatures.extend([T] * n_samples)

    return np.vstack(all_data), np.array(temperatures)


def run_pca():
    X, T = load_all_configs()
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plt.figure(figsize=(8,6))
    sc = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=T, cmap='coolwarm', alpha=0.6)
    plt.colorbar(sc, label='Temperature')
    plt.xlabel('PC 1')
    plt.ylabel('PC 2')
    plt.title('PCA applied to Ising model configurations')
    plt.tight_layout()
    plt.savefig("../results/pca_clusters.png")
    plt.show()


if __name__ == "__main__":
    run_pca()