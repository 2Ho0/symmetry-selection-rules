"""Arrays for the figures of the paper that are not written by the experiment scripts themselves.

rules(): errors and bounds of E1 against time, from the arrays stored by E1. Writes results/matlab/fig3_charge_classification.mat.
first_sequences(): first-order part of the leakage response with uniform phases, estimated from the first sequence of every group (32
independent sequences, stored by E39b). In the group averages of E37 this part cancels for every native error that follows the frame, so
they do not test the selection rule. Writes results/matlab/tac_hardware_first.mat.
noise_curves(): smallest error over n of the design example with random Pauli errors of probability 1e-4 per qubit and step, from the
stored errors of E42 (laws none, uniform, cycle). Writes results/matlab/tac_noise.mat.
The other arrays come from E39 (tac_hardware.mat), E41 (tac_cycles.mat) and E44 (tac_order.mat).
Run: python tac_figdata.py from experiments/ (seconds).
"""

import json

import numpy as np
from scipy.io import savemat

from common import RESULTS

OUT = RESULTS / "matlab"


def rules():
    import e1_charge_anatomy as m

    data = m.load_plot_data()
    obs, per = list(m.OBSERVABLES), list(m.PERTURBATIONS)
    delta = np.full((len(obs), len(per), len(m.GAMMA_CS), len(m.T)), np.nan)
    bound = np.full((len(obs), len(per), len(m.T)), np.nan)
    for r, o in enumerate(obs):
        for c, p in enumerate(per):
            if not m.reachable(m.OBSERVABLES[o][1], p):
                continue
            for g, gc in enumerate(m.GAMMA_CS):
                d = data[(gc, p, m.EPS[1], o)]["delta"].copy()
                d[d <= 0] = np.nan
                delta[r, c, g] = d
            bounds = data[(m.GAMMA_CS[-1], p, m.EPS[1], o)]["bounds"]
            b = bounds[m.bound_of(bounds)].copy()
            b[b <= 0] = np.nan
            bound[r, c] = b
    savemat(OUT / "fig3_charge_classification.mat", {"T": m.T, "gammas": np.array(m.GAMMA_CS), "delta": delta, "bound": bound})
    print("largest errors of the charge-0 observable (columns: charge of the imperfection):", np.nanmax(delta[0], axis=(1, 2)))


def first_sequences():
    d = json.loads((RESULTS / "e39b_sampling_identities.json").read_text(encoding="utf-8"))["stored counts"]
    key = "odd part, one member per group (shift 0, pi/2, pi, 3 pi/2), mean and 95% t interval"
    savemat(OUT / "tac_hardware_first.mat", {"first": np.array(d[key])})
    print("first-order part, one member per group:", np.round(d[key], 4).tolist())


def noise_curves(rate=1e-4):
    z = np.load(RESULTS / "e42_phase_tradeoff.npz")
    best = z["D"][int(np.argmin(np.abs(z["rates"] - rate)))].min(axis=1).T  # laws x kappa
    savemat(OUT / "tac_noise.mat", {"kappa": z["kappa"], "rate": rate, "smallest": best})
    print("smallest errors with noise (none, uniform, cycle):", np.round(best, 4).tolist())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rules()
    first_sequences()
    noise_curves()
