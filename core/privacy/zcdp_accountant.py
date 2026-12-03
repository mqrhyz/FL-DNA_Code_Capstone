"""Noise level of the Gaussian DP baseline (thesis, Experimental Setup, "DP baseline").

Each client update is clipped to norm C. Replacing one update by another changes it by at most 2C (the sensitivity),
and Gaussian noise with standard deviation 2C * sigma is added in each of the 50 rounds (no sampling). By
zero-concentrated DP (Bun and Steinke 2016) one round costs rho_1 = 1 / (2 sigma^2), so 50 rounds cost
rho = 50 / (2 sigma^2), and rho-zCDP gives (rho + 2 sqrt(rho ln(1/delta)), delta)-DP. Solving for rho at a target
epsilon gives rho = (epsilon / (sqrt(ln(1/delta) + epsilon) + sqrt(ln(1/delta))))^2.

Copied from the project's earlier phase (FL-DNA experiments/priority35b_design.py, function `account`) without its
fixed epsilon grid. The experiments store the resulting noise SD for C = 0.01 in `DP_SD`
(experiments/step01_paysim_core.py) and scale it linearly with the real C of each dataset.
"""
import math

ROUNDS = 50
DELTA = 1e-5


def account(epsilon, rounds=ROUNDS, delta=DELTA, clip=0.01):
    d = math.log(1 / delta)
    rho = (epsilon / (math.sqrt(d + epsilon) + math.sqrt(d))) ** 2
    sigma = math.sqrt(rounds / (2 * rho))
    alpha = 1 + math.sqrt(d / rho)                                   # optimal Renyi order, used as a cross-check
    certified = rounds * alpha / (2 * sigma * sigma) + d / (alpha - 1)
    return {"epsilon": epsilon, "rho": rho, "sigma": sigma, "certified_epsilon": certified,
            "sensitivity": 2 * clip, "noise_sd": 2 * clip * sigma}
