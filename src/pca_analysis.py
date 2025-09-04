# src/pca_analysis.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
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

def plot_histogram_low_T(X_pca, T, T_cut=2.0):
    plt.figure(figsize=(6,4))
    low_temp = T < T_cut
    plt.hist(X_pca[low_temp, 0], bins=50, alpha=0.7, edgecolor='black')
    plt.title(f'Distribuição de PC1 para T < {T_cut}')
    plt.xlabel('PC1')
    plt.ylabel('Contagem')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"../results/hist_PC1_Tbelow{T_cut}.png")
    #plt.show()

def run_pca():
    X, T = load_all_configs()
    # Centralizar por site (remove viés de média); não escalonar a variância
    Xc = StandardScaler(with_mean=True, with_std=False).fit_transform(X)
    pca = PCA(n_components=2, svd_solver='full', random_state=0)
    Z = pca.fit_transform(Xc)
    print("Explained variance ratio (PC1, PC2):", pca.explained_variance_ratio_)

    plt.figure(figsize=(8,6))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=T, s=6, alpha=0.2, cmap='coolwarm')
    plt.colorbar(sc, label='Temperature')
    plt.xlabel('PC 1')
    plt.ylabel('PC 2')
    plt.title('PCA of Ising configurations (sample-level)')
    plt.tight_layout()
    plt.savefig("../results/pca_clusters.png")
    #plt.show()
    plot_histogram_low_T(Z, T, T_cut=2.0)





if __name__ == "__main__":
    run_pca()
    plt.show()