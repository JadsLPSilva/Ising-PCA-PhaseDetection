import numpy as np


def metropolis_step(config, beta):
    L = config.shape[0]
    for _ in range(L * L):
        i, j = np.random.randint(0, L, 2)
        s = config[i, j]
        neighbors = config[(i+1)%L, j] + config[(i-1)%L, j] + config[i, (j+1)%L] + config[i, (j-1)%L]
        dE = 2 * s * neighbors
        if dE <= 0 or np.random.rand() < np.exp(-beta * dE):
            config[i, j] *= -1
    return config


def generate_configs(L=20, n_samples=1000, beta=0.5, n_eq_steps=1000, n_skip=10):
    configs = []
    config = np.random.choice([-1, 1], size=(L, L))

    # Equilibração
    for _ in range(n_eq_steps):
        config = metropolis_step(config, beta)

    # Coleta de amostras
    for _ in range(n_samples):
        for _ in range(n_skip):
            config = metropolis_step(config, beta)
        configs.append(config.copy())

    return np.array(configs)


if __name__ == "__main__":
    import os
    os.makedirs("../data", exist_ok=True)
    
    for T in [1.0, 2.0, 2.3, 2.5, 3.0, 5.0]:
        beta = 1.0 / T
        configs = generate_configs(L=20, n_samples=3000, beta=beta)
        np.save(f"../data/ising_configs_T{T}.npy", configs)

    print("Configurações salvas em /data")