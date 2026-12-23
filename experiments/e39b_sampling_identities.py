"""E39b (post hoc, exploratory, no new hardware run, no decision rule): which E37 statements hold by construction?

Three results of the uniform-phase arm of E37 follow from the way the phases were drawn. This script checks the argument on three qubits and re-estimates what the stored counts can test.

Pulses only see the phase chi_k = psi_k + phi_1 + ... + phi_k of the XY layer of step k, and the inserted rotation has the
phase phi_1 + ... + phi_k. Therefore:
  (a) Shifting all psi_k by a common angle is the same as rotating the inserted generator G = S^x by the opposite angle,
      if the native error follows the frame. The four shifts by multiples of pi/2 then cancel the first-order response
      (charges +-1) for EVERY native error, symmetric or not. T1 is a test of the frame assumption only: a rotation by
      lam about the axis of G that does not follow the frame gives the odd part 2 (lam / theta) x even part.
  (b) If the psi_k are independent and uniform, so are the chi_k, whatever the walk phi is. Without inserted rotation every
      output is then independent of v for every native error, also for one that is fixed in the laboratory. T3 (the
      difference S5 of the twirl arm) is satisfied by construction.
  (c) The symmetric over-rotation is part of the XY layer, so its effect under uniform phases is independent of v by (b).
      T5 is satisfied by construction as well and says nothing about symmetric errors.
Not affected: the accuracy gain (T7), the native breaking seen without control (P2), and the damping of the second-order
response to the inserted rotation (T4, T4b, T6), whose phase differs from that of the XY layer.

Part 1, three qubits, exact average over the uniform phases (seven equally spaced phases per step), strong native error.
Part 2, stored counts: first-order part from one member of each group (32 independent sequences, nothing cancels), the
bound on lam, the lower limit of eps_ch from a t interval over the groups, and the exact ideal ratios of the figure.
Run: python e39b_sampling_identities.py from experiments/ (under a minute).
"""

import itertools

import numpy as np
import scipy.linalg as sl
from scipy import stats

import e36_ibm_selection_rule as e36
import e39_hardware_reanalysis as e39
from common import RESULTS, save_json
from e38_frame_design import R

THETA, NSTEP = 0.04, 3


def three_qubits():
    rng, N = np.random.default_rng(1), 3
    X, Y, Z = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)
    emb = lambda op, i: np.kron(np.kron(np.eye(2 ** i), op), np.eye(2 ** (N - 1 - i)))
    Sz, Sx = np.diag(sum(emb(Z, i) for i in range(N))).real / 2, sum(emb(X, i) for i in range(N)) / 2
    H = sum(emb(X, i) @ emb(X, i + 1) + emb(Y, i) @ emb(Y, i + 1) for i in range(N - 1)) / 2
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    A = (A + A.conj().T) / 2
    A /= np.linalg.norm(A, 2)
    layer = lambda a: sl.expm(-0.35j * A) @ sl.expm(-1j * a * H)       # native error of 0.35 rad, breaks the symmetry
    start, sector = np.zeros(8, complex), np.isclose(Sz, Sz[0b101])
    start[0b101] = 1.0

    def turn(V, p):
        return np.exp(-1j * p * Sz)[:, None] * V * np.exp(1j * p * Sz)[None, :]

    def leak(psi, phi, th, lam=0.0, V=layer(0.25)):
        """Pulse picture: layer k has the phase chi_k, the inserted rotation the phase of the walk, the laboratory error none."""
        walk, x = np.concatenate([[0.0], np.cumsum(phi)[:-1]]), start.copy()
        for k in range(NSTEP):
            x = turn(V, psi[k] + walk[k]) @ x
            x = sl.expm(-1j * lam * Sx) @ x
            x = turn(INJ[th], walk[k]) @ x if th else x
        return 1 - np.sum(np.abs(x[sector]) ** 2)

    INJ = {s * THETA: sl.expm(-1j * s * THETA * Sx) for s in (1, -1)}
    odd = lambda psi, phi, lam=0.0: (leak(psi, phi, THETA, lam) - leak(psi, phi, -THETA, lam)) / 2
    even = lambda psi, phi, lam=0.0: (leak(psi, phi, THETA, lam) + leak(psi, phi, -THETA, lam)) / 2 - leak(psi, phi, 0, lam)
    zero, walk = np.zeros(NSTEP), rng.normal(0, np.sqrt(6.4), NSTEP)
    grid = [np.array(p) * 2 * np.pi / 7 for p in itertools.product(range(7), repeat=NSTEP)]
    mean = lambda f: float(np.mean([f(p) for p in grid]))
    lam = 0.01
    return {
        "(a) odd part, all psi = 0": odd(zero, zero),
        "(a) the same, mean over the four common shifts": float(np.mean([odd(zero + j * np.pi / 2, zero) for j in range(4)])),
        "(a) odd part, uniform phases, laboratory error 0.01 rad about x": mean(lambda p: odd(p, zero, lam)),
        "(a) prediction 2 even lam / theta": 2 * lam / THETA * mean(lambda p: even(p, zero, lam)),
        "(b) leakage, uniform phases, change by a walk, no laboratory error": mean(lambda p: leak(p, walk, 0) - leak(p, zero, 0)),
        "(b) the same with a laboratory error of 0.05 rad": mean(lambda p: leak(p, walk, 0, 0.05) - leak(p, zero, 0, 0.05)),
        "(c) change of the over-rotation effect by a walk": mean(lambda p: leak(p, walk, 0, 0, layer(0.2875)) - leak(p, walk, 0)
                                                               - leak(p, zero, 0, 0, layer(0.2875)) + leak(p, zero, 0)),
        "(c) size of the over-rotation effect": mean(lambda p: leak(p, zero, 0, 0, layer(0.2875)) - leak(p, zero, 0))}


def counts():
    raw = e39.load()
    val = {o: np.array([e36.observables(r)[o] for r in np.eye(e36.D)]) for o in e39.OBS}
    k = lambda arm, n, s2, th=0.0: raw[e39.key(arm, n, s2, th)] @ val["L"] / 64
    t95 = lambda x: [float(x.mean() + s * stats.t.ppf(0.975, 31) * x.std(ddof=1) / np.sqrt(32)) for s in (-1, 1)]
    odd = ((k("twirl", 8, 0.0, 0.04) - k("twirl", 8, 0.0, -0.04)) / 2).reshape(32, 4)
    even = ((k("twirl", 8, 0.0, 0.04) + k("twirl", 8, 0.0, -0.04)) / 2 - k("twirl", 8, 0.0)).reshape(32, 4)
    idx = np.random.default_rng(37).integers(0, 32, (4000, 32))
    lam = 0.04 * odd.mean(1)[idx].mean(1) / (2 * even.mean(1)[idx].mean(1))
    s5 = (k("plain", 16, 0.0) - k("plain", 16, 6.4)).reshape(32, 4).mean(1)
    low = s5.mean() - stats.t.ppf(0.95, 31) * s5.std(ddof=1) / np.sqrt(32)
    den = 0.5 * (R(16, 0.0) + R(16, 6.4))
    ideal = {}
    for s2 in (0.0, 1.6, 6.4):
        x = {t: e36.simulate(dict(state="neel", basis="z", n=16, s2=s2, th=t, eps=0.0, eta=0.0))[0] for t in (0.0, 0.04, -0.04)}
        ideal[s2] = {o: (x[0.04][o] + x[-0.04][o]) / 2 - x[0.0][o] for o in e39.OBS}
    return {
        "odd part of L, n = 8, all groups": float(odd.mean()),
        "odd part, one member per group (shift 0, pi/2, pi, 3 pi/2), mean and 95% t interval":
            [[float(odd[:, j].mean()), *t95(odd[:, j])] for j in range(4)],
        "rotation about x that does not follow the frame, rad per step": float(0.04 * odd.mean() / (2 * even.mean())),
        "the same, CI95": [float(q) for q in np.quantile(lam, [0.025, 0.975])],
        "walk-only difference of L, n = 16, mean and 95% t interval": [float(s5.mean()), *t95(s5)],
        "eps_ch at least, one-sided 95% t limit": float(np.sqrt(low / den)),
        "the same, charged state part 0.05": float(np.sqrt((low - 0.05) / den)),
        "exact ideal ratios of the second-order response at v = 1.6 and 6.4":
            {o: [float(ideal[s][o] / ideal[0.0][o]) for s in (1.6, 6.4)] for o in e39.OBS}}


if __name__ == "__main__":
    out = {"three qubits": three_qubits(), "stored counts": counts()}
    save_json(RESULTS / "e39b_sampling_identities.json", out)
    for part, d in out.items():
        print(part)
        for a, b in d.items():
            print("  ", a, ":", b)
