"""Privacy mechanisms for federated training.

Secure aggregation here demonstrates the arithmetic (pairwise masks that cancel in the sum). It is NOT a deployable
protocol: no key agreement, no dropout recovery, seeds come from one process. Use Flower's SecAgg+ between real institutions.
"""
import numpy as np

SCALE, MOD = 2 ** 20, 2 ** 48


def mask_update(vec, i, n_clients, round_seed):
    """What client i sends: its fixed-point update plus masks shared pairwise with every other client."""
    q = np.mod(np.round(vec * SCALE).astype(np.int64), MOD)
    for j in range(n_clients):
        if j == i: continue
        m = np.random.default_rng([round_seed, min(i, j), max(i, j)]).integers(0, MOD, len(vec), dtype=np.int64)
        q = np.mod(q + (m if i < j else -m), MOD)
    return q


def unmask_sum(masked):
    s = np.zeros_like(masked[0])
    for m in masked: s = np.mod(s + m, MOD)
    return np.where(s >= MOD // 2, s - MOD, s).astype(float) / SCALE


def clip(vec, c):
    return vec * min(1.0, c / (np.linalg.norm(vec) + 1e-12))


def epsilon(noise_multiplier, rounds, delta=1e-5):
    """(epsilon, delta) for `rounds` full-participation Gaussian mechanisms, by Renyi DP composition.
    The protected unit is ONE WHOLE INSTITUTION's update (client-level DP), not one customer."""
    if noise_multiplier <= 0: return float("inf")
    a = np.concatenate([np.linspace(1.01, 20, 2000), np.arange(21, 2000)])
    return float(np.min(rounds * a / (2 * noise_multiplier ** 2) + np.log(1 / delta) / (a - 1)))
