"""E42: what a phase law gains for one time dependence of the error it loses for another, and the design example with noise

Setting as in E38 and E41. Step k runs exp(-i Ad_{psi_k}(K_k)) U_k with symmetric unitary steps U_k and coherent errors K_k
without a charge-0 part. The initial state and the output O have charge 0.

Relation T. Let e2(mu, theta) be the part of second order in the errors of (expected output - intended output) for the law mu
  of the phases and for the errors Ad_{k theta}(K_k), whose axes turn by the additional angle theta per step. The average of
  e2(mu, theta) over theta is the same for every law, and for uniform phases e2 has this value at every theta.
  Proof: e2 = sum_q [sum_{j<k} E exp(i q (psi_k - psi_j)) exp(i q theta (k - j)) m_kj(q) + sum_k m_kk(q)/2]. The average over
  theta removes the terms with j < k, and so does the average over independent uniform phases.
  Consequence: for every law and every sequence of errors there is a sequence with the same sizes for which the error of second
  order is at least that of uniform phases.

Part 1, relation T on random instances (N = 2 and 3 qubits, six steps, independent random U_k, K_k, initial states and outputs,
  eight seeds) for five deterministic phase sequences: all zero, alternating 0 and pi, and three random ones. A random law is a
  mixture of deterministic sequences, so these tests cover it. The part of second order is computed exactly.
Part 2, design example of E41 (N = 6 XY chain, Neel state, T = 4, second-order splitting, error exp(-i kappa S^x) after every
  step) with an additional random Pauli error on every qubit after every step, with the probability r = 0, 1e-5, 1e-4, 1e-3
  (depolarizing noise). Laws none, uniform and cycle (M = 2). Smallest error over n for the seven kappa of E41, with n = 2, 4,
  ..., 80 and 90, 100, 120, 150, 200, 300, 400. The error is the largest one over all z-diagonal observables with osc(O) = 1.
Part 3, error whose size alternates from step to step, K_k = kappa (1 + a (-1)^k) S^x (n = 32, kappa = 0.01, a = 0, 0.05, 0.1,
  0.25, 0.45), laws none, alternating, uniform and cycle.
Part 4, read from the stored data of E41 (part 3 there, axis of a static error turned by theta per step): average over theta of
  the error for every law, and the ranges of theta in which no control beats uniform phases and cycles.

Disclosed before the run (2026-12-22, earlier checks): relation T on six instances with one
  K for all steps (agreement to all printed digits). Part 2 with kappa = 0.0095 and 0.03 on 18 values of n: 0.060, 0.032, 0.027
  (none, uniform, cycle) for r = 1e-4 and 0.133, 0.124, 0.122 for r = 1e-3 at kappa = 0.0095, and 0.156, 0.068, 0.030 and
  0.205, 0.144, 0.126 at kappa = 0.03. Part 3 for all a (cycle 5.3e-4, 1.5e-3, 4.5e-3 and alternating 2.6e-3, 1.5e-2, 4.8e-2
  for a = 0.1, 0.25, 0.45). Part 4 completely (averages 0.01096, 0.01085, 0.01086, no control below uniform for
  |theta| > 0.145 pi and below the cycle for |theta| > 0.215 pi).
Rules, fixed before the run:
  U1  part 1: the average over theta deviates from the value of uniform phases by less than 1e-9 times the largest |e2| for
      every instance and sequence.
  U2  part 2, r = 1e-4: the smallest error with uniform phases is less than 3 times that with cycles for every kappa.
  U3  part 2, r = 1e-3: the smallest errors of the three laws lie within a factor of 2 for every kappa.
  U4  part 3: the cycle is below the alternating phases for every a >= 0.05 and below uniform phases for every a.
All numbers are reported whatever they are.
Run: python e42_phase_tradeoff.py from experiments/ (about a minute with eight processes).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as sl

import e41_phase_cycles as e41

e38, RESULTS = e41.e38, e41.RESULTS
SEEDS = range(4201, 4209)
RATES = (0.0, 1e-5, 1e-4, 1e-3)
NS = list(range(2, 81, 2)) + [90, 100, 120, 150, 200, 300, 400]
SIZES = (0.0, 0.05, 0.1, 0.25, 0.45)
LAWS = ("none", "uniform", "cycle")


# ---------------------------------------------------------------------------------------------- part 1
def part1(seed, n=6, grid=48):
    rng = np.random.default_rng(seed)
    worst, count = 0.0, 0
    spread = []
    for N in (2, 3):
        s = e38.Charges(N)
        d, sz = s.d, s.sz
        q = s.q.reshape(d, d)
        neutral = np.where(q == 0, 1.0, 0.0)
        U = [sl.expm(-1j * neutral * e38.random_hermitian(rng, d)) for _ in range(n)]
        K = [(1 - neutral) * e38.random_hermitian(rng, d) for _ in range(n)]
        r = neutral * e38.random_hermitian(rng, d)
        r = r @ r
        r /= np.trace(r).real
        O = neutral * e38.random_hermitian(rng, d)
        W = [U[0]]
        for u in U[1:]:
            W.append(u @ W[-1])
        Khat = [w.conj().T @ k @ w for w, k in zip(W, K)]
        Ohat = W[-1].conj().T @ O @ W[-1]

        def turned(X, phi):
            f = np.exp(1j * phi * sz)
            return f[:, None] * X * f.conj()[None, :]

        def second(phases):
            A, B = np.zeros((d, d), complex), np.zeros((d, d), complex)  # evolution 1 - i A + B up to second order
            for k in range(n):
                X = turned(Khat[k], phases[k])
                B = B - X @ A - X @ X / 2
                A = A + X
            return np.trace(Ohat @ (A @ r @ A.conj().T + B @ r + r @ B.conj().T)).real

        def same_step(k):  # term j = k, averaged over the phase of step k
            v = 0.0
            for phi in 2 * np.pi * np.arange(4 * N + 1) / (4 * N + 1):
                X = turned(Khat[k], phi)
                v += np.trace(Ohat @ (X @ r @ X - (X @ X @ r + r @ X @ X) / 2)).real / (4 * N + 1)
            return v

        uniform = sum(same_step(k) for k in range(n))
        theta = 2 * np.pi * np.arange(grid) / grid
        for p in [np.zeros(n), np.pi * np.arange(n)] + [rng.uniform(0, 2 * np.pi, n) for _ in range(3)]:
            curve = np.array([second(p + t * np.arange(n)) for t in theta])
            worst = max(worst, abs(curve.mean() - uniform) / np.abs(curve).max())
            spread.append(np.abs(curve).max() / abs(uniform))
            count += 1
    return worst, count, spread


# ---------------------------------------------------------------------------------------------- part 2
def pauli_noise(r, rate):
    """Random Pauli error of the given total probability on every qubit (X, Y and Z equally likely)."""
    if rate == 0:
        return r
    N, d, p = e41.N, 2 ** e41.N, 4 * rate / 3
    t = r.reshape([2] * (2 * N))
    for i in range(N):
        mixed = np.zeros_like(t)
        half = np.trace(t, axis1=i, axis2=N + i) / 2
        for s in range(2):
            idx = [slice(None)] * (2 * N)
            idx[i] = idx[N + i] = s
            mixed[tuple(idx)] = half
        t = (1 - p) * t + p * mixed
    return t.reshape(d, d)


def part2(task):
    rate, c, n = task
    exact = np.abs(sl.expm(-1j * e41.T * e41.H) @ e41.PSI) ** 2
    W = sl.expm(-1j * e41.KAPPAS[c] * e41.ERRORS["A"])
    V0 = e38.step(n)
    V, Vpi = W @ V0, e41.rotated(W, np.pi) @ V0
    start = np.outer(e41.PSI, e41.PSI.conj()).astype(complex)
    out = []
    for law in LAWS:
        r = start
        for k in range(n):
            B = Vpi if law == "cycle" and k % 2 else V
            r = pauli_noise(B @ r @ B.conj().T, rate)
            if law == "uniform" or (law == "cycle" and k % 2):
                r = np.where(e41.P0, r, 0)
        out.append(float(np.abs(np.real(np.diag(r)) - exact).sum()))
    return rate, c, n, out


# ---------------------------------------------------------------------------------------------- part 3
def part3(n=32, kap=0.01):
    V0 = e38.step(n)
    ref = np.abs(np.linalg.matrix_power(V0, n) @ e41.PSI) ** 2
    out = {}
    for a in SIZES:
        W = [sl.expm(-1j * kap * (1 + s * a) * e38.GX) for s in (1, -1)]
        Wpi = [e41.rotated(w, np.pi) for w in W]
        x, y = e41.PSI, e41.PSI
        r = np.outer(e41.PSI, e41.PSI.conj())
        for k in range(n):
            x = W[k % 2] @ (V0 @ x)
            y = (Wpi if k % 2 else W)[k % 2] @ (V0 @ y)
            V = W[k % 2] @ V0
            r = np.where(e41.P0, V @ r @ V.conj().T, 0)
        cycle = e41.averaged([Wpi[1] @ V0 @ W[0] @ V0], n // 2)
        g = kap * (1 + a) * e38.osc(e38.GX)
        d = max(kap * e38.osc((1 + s * a) * (V0 @ e38.GX @ V0.conj().T) - (1 - s * a) * e38.GX) for s in (1, -1))
        out[str(a)] = {"d / g": float(d / g), "none": float(np.abs(np.abs(x) ** 2 - ref).sum()),
                       "alternating": float(np.abs(np.abs(y) ** 2 - ref).sum()),
                       "uniform": float(np.abs(np.real(np.diag(r)) - ref).sum()), "cycle": float(np.abs(cycle - ref).sum())}
    return out


# ---------------------------------------------------------------------------------------------- part 4
def part4():
    z = np.load(RESULTS / "e41_phase_cycles.npz")
    stored = json.loads((RESULTS / "e41_phase_cycles.json").read_text(encoding="utf-8"))["part 3"]
    th, none, cyc, uniform = z["theta"], z["D_none"], z["D_cycle"], stored["uniform"]
    size = np.abs((th / np.pi + 1) % 2 - 1)
    alternating = np.roll(none, len(th) // 2)
    at = {f"{t}": {"none": float(none[i]), "alternating": float(alternating[i]), "uniform": uniform, "cycle": float(cyc[i])}
          for t in (0.0, 0.25, 0.5, 0.75, 1.0) for i in [int(np.argmin(np.abs(th / np.pi - t)))]}
    return {"average over theta": {"none": float(none.mean()), "alternating": float(alternating.mean()), "uniform": uniform,
                                   "cycle": float(cyc.mean())},
            "no control below uniform phases for |theta|/pi above": float(size[none >= uniform].max()),
            "no control below the cycle for |theta|/pi above": float(size[none >= cyc].max()),
            "alternating below the cycle for |theta|/pi below": float(size[alternating >= cyc].min()),
            "alternating below uniform phases for |theta|/pi below": float(size[alternating >= uniform].min()),
            "largest uniform / none": float((uniform / none).max()), "largest cycle / none": float((cyc / none).max()),
            "errors at theta/pi": at}


def main():
    t0 = time.time()
    tasks = sorted(((r, c, n) for r in RATES for c in range(len(e41.KAPPAS)) for n in NS), key=lambda t: -t[2])
    with ProcessPoolExecutor(max_workers=8) as pool:
        r1 = list(pool.map(part1, SEEDS))
        print(f"part 1 done ({time.time() - t0:.0f} s)", flush=True)
        r2 = list(pool.map(part2, tasks, chunksize=2))
    print(f"part 2 done ({time.time() - t0:.0f} s)", flush=True)
    D = np.full((len(RATES), len(e41.KAPPAS), len(NS), 3), np.nan)
    for rate, c, n, out in r2:
        D[RATES.index(rate), c, NS.index(n)] = out
    assert not np.isnan(D).any()
    best = D.min(axis=2)
    kap = np.log(e41.KAPPAS)
    p2 = {"kappa": e41.KAPPAS.tolist(), "n": NS}
    for i, rate in enumerate(RATES):
        p2[f"r = {rate:g}"] = {
            "min_n D": {l: best[i, :, j].tolist() for j, l in enumerate(LAWS)},
            "n of the minimum": {l: [NS[m] for m in D[i, :, :, j].argmin(axis=1)] for j, l in enumerate(LAWS)},
            "exponent of min_n D": {l: float(np.polyfit(kap, np.log(best[i, :, j]), 1)[0]) for j, l in enumerate(LAWS)},
            "uniform / cycle": (best[i, :, 1] / best[i, :, 2]).tolist(), "none / uniform": (best[i, :, 0] / best[i, :, 1]).tolist()}
    p3, p4 = part3(), part4()
    worst, spread = max(r[0] for r in r1), np.concatenate([r[2] for r in r1])
    p1 = {"tests": sum(r[1] for r in r1), "largest relative deviation": float(worst),
          "max over theta of |e2| / uniform value: smallest, median": [float(spread.min()), float(np.median(spread))]}
    rules = {
        "U1 relation T": bool(worst < 1e-9),
        "U2 r = 1e-4, uniform / cycle < 3": max(p2["r = 0.0001"]["uniform / cycle"]) < 3,
        "U3 r = 1e-3, within a factor of 2": bool((best[3].max(axis=1) / best[3].min(axis=1)).max() < 2),
        "U4 alternating size": all(v["cycle"] < v["uniform"] and (a == "0.0" or v["cycle"] < v["alternating"])
                                   for a, v in p3.items())}
    res = {"rules": rules, "part 1": p1, "part 2": p2, "part 3": p3, "part 4": p4}
    (RESULTS / "e42_phase_tradeoff.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(RESULTS / "e42_phase_tradeoff.npz", n=NS, kappa=e41.KAPPAS, rates=RATES, D=D)
    print(json.dumps({"rules": rules, "part 1": p1, "part 3": p3, "part 4": p4}, indent=1))
    for i, rate in enumerate(RATES):
        for c, k in enumerate(e41.KAPPAS):
            print(f"r {rate:g} kappa {k:.4f}: " + "  ".join(f"{l} {best[i, c, j]:.3e}" for j, l in enumerate(LAWS)))
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
