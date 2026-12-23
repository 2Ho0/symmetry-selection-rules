"""E43: optimal phase law without a convexity condition, and the average over the turning angle for any native step

Setting as in E38. Step k runs the native channel Phi_k in the frame psi_k, Phi_k^(psi) = Ad_psi Phi_k Ad_{-psi}, and a law mu
  gives the joint distribution of the phases. rho_0 and O have charge 0, y_* is the intended output, y_inf the expected output
  for independent uniform phases, that is, the output of the symmetric parts Phi_{k,0}, and eps_ch bounds the norm
  ||Phi_k - Phi_{k,0}||_{1->1}.
Statement A (optimality for sets of native steps that need not be convex). Replace Phi_k by Phi_k^(alpha_k). The average of
  the expected output over independent uniform angles alpha_k is y_inf for every law mu. For every law there are thus angles
  for which the error is at least |y_inf - y_*|. Proof: the device applies Phi_k^(psi_k + alpha_k), and the average over alpha_k
  is Phi_{k,0}.
Statement B (trade-off between turning angles). Replace Phi_k by Phi_k^(k theta), so that the axis of the error turns by theta
  per step, and let y_mu(theta) be the expected output. Then for every law
      | average over theta of y_mu(theta) - y_inf | <= C(n, 3) eps_ch^3 osc(O),
  and y(theta) = y_inf for every theta if the phases are uniform.
  Proof: telescoping three times. Terms with one charged factor vanish. Terms with two charged factors at the steps j < k carry
  charges q and -q and the factor exp(i q (k - j) theta), whose average is 0. C(n, 3) terms with three charged factors remain.
Example C. For intended steps equal to the identity, the error kappa S^x, a Dicke state and the leakage, the part of second
  order relative to uniform phases is sin^2(n theta/2) / (n sin^2(theta/2)) without control and 1 - cos(theta) for cycles of
  two steps.

Part 1, statement B on random instances (N = 1, 2, 3 qubits, 60 sequences for each N, n = 4 and 8). Steps as in E38: coherent,
  incoherent and mixed errors of the sizes 0.02, 0.1, 0.4, half of the sequences repeat one step. Laws: none, alternating 0 and
  pi, one random deterministic sequence, cycles of 2 and 3 steps, random walk with v = 1. The average over theta is exact on
  N (n - 1) + 1 equally spaced angles, because the output is a trigonometric polynomial of degree N (n - 1). eps_ch is computed
  from below, so a violation cannot be hidden.
Part 2, statement A for coherent errors (N = 1 and 2, n = 4, 20 sequences each, the same laws). Average over all (2 N + 1)^4
  sequences of equally spaced angles, which is exact, and the largest error over these sequences.
Part 3, order of the deviation in statement B for no control: coherent errors exp(-i e K) with e = 0.02 and 0.01, N = 2,
  n = 6, 20 seeds, K with all charges and K with charges +-1 only.
Part 4, example C for N = 2 and 3, n = 8, kappa = 1e-4, 24 angles.

Disclosed before the run: a pilot of all parts with other seeds (4390 to 4392) to test the code.
Rules, fixed before the run:
  V1  part 1: no violation of statement B.
  V2  part 2: the averages agree with y_inf to 1e-10, and the largest error over the angles is at least |y_inf - y_*| for every
      sequence and law.
  V3  part 3: halving e divides the deviation by 8 (within 20 %, median over the seeds) for K with all charges and by 16
      (within 20 %, median) for K with charges +-1.
  V4  part 4: the ratios agree with the formulas of example C to 1e-3.
All numbers are reported whatever they are.
Run: python e43_turning_average.py from experiments/ (seconds).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import comb

import numpy as np
import scipy.linalg as sl

import e38_frame_design as e38
from common import RESULTS

LAWS = ("none", "alternating", "deterministic", "cycle 2", "cycle 3", "walk")
V_WALK = 1.0


def turned(Phi, Q, phi):
    return np.exp(1j * phi * Q) * Phi


def random_pair(rng, s):
    """Charge-0 state and observable with osc(O) = 1."""
    d = s.d
    rho, O = np.zeros((d, d), complex), np.zeros((d, d), complex)
    for b in s.blocks:
        x = rng.normal(size=(len(b),) * 2) + 1j * rng.normal(size=(len(b),) * 2)
        rho[np.ix_(b, b)] = x @ x.conj().T * rng.random() ** 3
        O[np.ix_(b, b)] = e38.random_hermitian(rng, len(b))
    return rho / np.trace(rho), O / e38.osc(O)


def expected(maps, s, rho, O, law, fixed):
    """Expected output for the law of the phases, with the native steps maps[0], maps[1], ..."""
    n, neutral = len(maps), s.q == 0
    out = lambda r: float(np.real(np.vdot(O.reshape(-1), r)))
    r0 = rho.reshape(-1)
    if law in ("none", "alternating", "deterministic"):
        psi = np.zeros(n) if law == "none" else np.pi * np.arange(n) if law == "alternating" else fixed
        r = r0
        for k in range(n):
            r = turned(maps[k], s.Q, psi[k]) @ r
        return out(r)
    if law == "walk":
        w, r = s.dephase(V_WALK), r0
        for k in range(n):
            r = w * (maps[k] @ r)
        return out(r)
    M = int(law[-1])  # cycles: the offset is uniform, the direction +1 or -1; a remainder of n forms a shorter cycle
    r = r0
    for start in range(0, n, M):
        new = 0
        for chi in (1, -1):
            x = r
            for k in range(start, min(start + M, n)):
                x = turned(maps[k], s.Q, 2 * np.pi * chi * (k - start) / M) @ x
            new = new + x / 2
        r = np.where(neutral, new, 0)
    return out(r)


def symmetric(maps, s, rho, O):
    r = rho.reshape(-1)
    for P in maps:
        r = np.where(s.Q == 0, P, 0) @ r
    return float(np.real(np.vdot(O.reshape(-1), r)))


def part1(seed, sequences=60):
    res = {l: {"tests": 0, "violations": 0, "max deviation / bound": 0.0} for l in LAWS}
    for N in (1, 2, 3):
        s = e38.Charges(N)
        for trial in range(sequences):
            rng = np.random.default_rng([seed, N, trial])
            e, repeat = float(rng.choice([0.02, 0.1, 0.4])), trial % 2 == 0
            pairs = [e38.native_step(rng, s, trial % 4, e) for _ in range(1 if repeat else 8)]
            Phi = [p[1] for p in pairs] * (8 if repeat else 1)
            ec = max(e38.norm_from_below(rng, np.where(s.Q == 0, 0, P), s.d) for P in Phi[:len(pairs)])
            rho, O = random_pair(rng, s)
            fixed = rng.uniform(0, 2 * np.pi, 8)
            for n in (4, 8):
                y_inf, grid = symmetric(Phi[:n], s, rho, O), N * (n - 1) + 1
                mean = dict.fromkeys(LAWS, 0.0)
                for t in range(grid):
                    maps = [turned(Phi[k], s.Q, 2 * np.pi * t / grid * (k + 1)) for k in range(n)]
                    for l in LAWS:
                        mean[l] += expected(maps, s, rho, O, l, fixed) / grid
                for l in LAWS:
                    dev, bound = abs(mean[l] - y_inf), comb(n, 3) * ec ** 3
                    res[l]["tests"] += 1
                    res[l]["violations"] += int(dev > bound + 1e-10)
                    res[l]["max deviation / bound"] = max(res[l]["max deviation / bound"], dev / bound)
    return res


def part2(seed, n=4):
    rng = np.random.default_rng(seed)
    res = {l: {"cases": 0, "max |average - y_inf|": 0.0, "smallest (largest error) / |y_inf - y_*|": np.inf} for l in LAWS}
    for N in (1, 2):
        s = e38.Charges(N)
        for _ in range(20):
            e = float(rng.choice([0.02, 0.1, 0.4]))
            pairs = [e38.native_step(rng, s, 0, e) for _ in range(n)]
            rho, O = random_pair(rng, s)
            fixed = rng.uniform(0, 2 * np.pi, n)
            y_star = float(np.real(np.vdot(O.reshape(-1), np.linalg.multi_dot([p[0] for p in pairs[::-1]]) @ rho.reshape(-1))))
            Phi = [p[1] for p in pairs]
            y_inf, M = symmetric(Phi, s, rho, O), 2 * N + 1
            versions = [[turned(P, s.Q, 2 * np.pi * l / M) for l in range(M)] for P in Phi]
            for law in LAWS:
                y = np.array([expected([versions[k][l] for k, l in enumerate(ls)], s, rho, O, law, fixed)
                              for ls in itertools.product(range(M), repeat=n)])
                r = res[law]
                r["cases"] += 1
                r["max |average - y_inf|"] = max(r["max |average - y_inf|"], abs(y.mean() - y_inf))
                key = "smallest (largest error) / |y_inf - y_*|"
                r[key] = min(r[key], np.abs(y - y_star).max() / abs(y_inf - y_star))
    return res


def part3(seed, N=2, n=6, seeds=20):
    s, out = e38.Charges(N), {}
    grid = N * (n - 1) + 1
    for name, keep in (("all charges", np.abs(s.q) <= N), ("charges +-1", np.abs(s.q) == 1)):
        ratio = []
        for i in range(seeds):
            rng = np.random.default_rng([seed, i])
            K = [np.where(keep.reshape(s.d, s.d), e38.random_hermitian(rng, s.d), 0) for _ in range(n)]
            K = [k / np.linalg.norm(k, 2) for k in K]
            U = [e38.native_step(rng, s, 0, 0.1)[0] for _ in range(n)]
            rho, O = random_pair(rng, s)
            dev = []
            for e in (0.02, 0.01):
                Phi = [e38.unitary_map(sl.expm(-1j * e * k)) @ u for k, u in zip(K, U)]
                y = [expected([turned(Phi[k], s.Q, 2 * np.pi * t / grid * (k + 1)) for k in range(n)], s, rho, O, "none", None)
                     for t in range(grid)]
                dev.append(abs(np.mean(y) - symmetric(Phi, s, rho, O)))
            ratio.append(dev[0] / dev[1])
        out[name] = {"median ratio": float(np.median(ratio)), "range": [float(min(ratio)), float(max(ratio))]}
    return out


def part4(n=8, kap=1e-4, grid=24):
    worst = {"none": 0.0, "cycle 2": 0.0}
    for N in (2, 3):
        s = e38.Charges(N)
        Sx = sum(e38.embed(N, {i: e38.SX}) for i in range(N)) / 2
        m = 0.0 if N % 2 == 0 else 0.5
        dicke = (s.sz == m).astype(complex)
        dicke /= np.linalg.norm(dicke)
        rho, O = np.outer(dicke, dicke.conj()), np.diag((s.sz != m).astype(complex))
        Phi = e38.unitary_map(sl.expm(-1j * kap * Sx))
        uniform = symmetric([Phi] * n, s, rho, O)
        for t in range(grid):
            th = 2 * np.pi * (t + 0.5) / grid
            maps = [turned(Phi, s.Q, th * (k + 1)) for k in range(n)]
            formula = {"none": np.sin(n * th / 2) ** 2 / (n * np.sin(th / 2) ** 2), "cycle 2": 1 - np.cos(th)}
            for law in worst:
                worst[law] = max(worst[law], abs(expected(maps, s, rho, O, law, None) / uniform - formula[law]))
    return {k: float(v) for k, v in worst.items()}


def merged(parts):
    out = {l: dict(v) for l, v in parts[0].items()}
    for p in parts[1:]:
        for l, r in p.items():
            for k, v in r.items():
                out[l][k] = max(out[l][k], v) if k.startswith("max") else out[l][k] + v
    return out


def main(seed=4301, save=True):
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=7) as pool:  # four blocks of part 1 with 15 sequences for each N
        blocks = [pool.submit(part1, seed + 10 * b, 15) for b in range(4)]
        rest = [pool.submit(part2, seed + 1), pool.submit(part3, seed + 2), pool.submit(part4)]
        p1 = merged([b.result() for b in blocks])
        p2, p3, p4 = [r.result() for r in rest]
    r3 = {k: v["median ratio"] for k, v in p3.items()}
    rules = {
        "V1 no violation of statement B": sum(r["violations"] for r in p1.values()) == 0,
        "V2 statement A": bool(max(r["max |average - y_inf|"] for r in p2.values()) < 1e-10 and
                               min(r["smallest (largest error) / |y_inf - y_*|"] for r in p2.values()) >= 1 - 1e-9),
        "V3 order of the deviation": bool(abs(r3["all charges"] / 8 - 1) < 0.2 and abs(r3["charges +-1"] / 16 - 1) < 0.2),
        "V4 example": bool(max(p4.values()) < 1e-3)}
    res = {"rules": rules, "part 1": p1, "tests of part 1": sum(r["tests"] for r in p1.values()),
           "part 2": {l: {k: float(v) for k, v in r.items()} for l, r in p2.items()}, "part 3": p3, "part 4": p4}
    print(json.dumps(res, indent=1))
    if save:
        (RESULTS / "e43_turning_average.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(int(sys.argv[1]), save=False)  # pilot: other seed, nothing stored
    else:
        main()
