"""E44: order of the phases within a cycle, the symmetric order 0, pi, pi, 0 of decoupling against 0, pi

Setting as in E41. Step k runs the native step in the frame psi_k. A cycle of M steps has the phases beta + theta_r with
  r = 1, ..., M, and the offset beta is uniform on [0, 2 pi) and independent for every cycle. Item 1 of the cycle theorem,
  n osc(O) [eps_0 + (M - 1) eps_ch^2 / 2], uses only the offsets and holds for every order (theta_1, ..., theta_M).
Example. For intended steps equal to the identity, the error kappa S^x whose axis turns by theta per step, a Dicke state and the
  leakage, the error of second order relative to uniform phases is S(theta) = |sum_r exp(i (theta_r + r theta))|^2 / M:
  1 - cos(theta) for 0, pi and 2 sin^2(theta) (1 - cos(theta)) for 0, pi, pi, 0. The average over theta is 1 for both, and the
  second is smaller for |theta| < pi/4 and |theta| > 3 pi/4. If the sign of the error follows the order, the value is M.
  The order 0, pi, 0, pi with one offset per four steps, 2 cos^2(theta) (1 - cos(theta)), has the same length and the same
  phases as 0, pi, pi, 0 and separates the effect of the order from that of the length.

Part 1, example of Fig. 4(c) (N = 6 XY chain, Neel state, T = 4, second-order splitting, n = 32, error exp(-i kappa S^x) with
  kappa = 0.01 after every step, 1536 turning angles). Laws: none, 0 pi and 0 pi pi 0 without offset, 0 pi, 0 pi pi 0 and
  0 pi 0 pi with one offset per cycle, uniform phases. In addition the error of alternating size, kappa (1 +- 1/4) S^x, starting
  with either size. The error is the largest one over all z-diagonal observables with osc(O) = 1, relative to the intended
  circuit.
Part 2, the same for n = 8, 16, 32, 64 and kappa = 0.003, 0.01, 0.03 on 384 angles. The change of the error per step in the frame
  that moves with the intended evolution, d / g, is 0.55 for n = 8 and falls as 1/n. The rules W4 to W7 and W9 are applied
  to n = 16, 32, 64. n = 8 is reported next to them as a case of a fast change.
Part 3, the formulas of the example for N = 2 and 3, n = 8, kappa = 1e-4, 24 angles.
Part 4, item 1 for the order 0, pi, pi, 0 and for random orders of 2, 3 and 4 phases: random native steps of E38 and E41
  (coherent, incoherent and mixed errors of the sizes 0.02, 0.1, 0.4, repeated or varying), N = 1, 2, 3, four cycles, eight
  seeds, norms from below and repeated with converged norms as in E41.
Part 5, smallest error over n for the static errors A (kappa S^x) and B (kappa (S^x + 0.1 H)) of E41, both orders with the
  offset, seven kappa, n = 4, 8, ..., 400 and 24 larger multiples of 4 up to 4000.

Disclosed before the run (2026-12-23, earlier check): part 1 on 192 angles, starting with the larger size. Static
  error, alternating size, theta = pi, largest error over theta: 3.0e-4, 0.015, 0.22, 0.22 (0 pi), 3.6e-4, 0.0015, 0.021, 0.021
  (0 pi with offset), 2.8e-4, 3.2e-4, 9.4e-4, 0.115 at 0.5 pi (0 pi pi 0), 3.0e-4, 3.9e-4, 1.4e-3, 0.025 at 0.60 pi (0 pi pi 0 with
  offset), uniform 0.011. With the offset, 0 pi pi 0 was worse than 0 pi for 0.24 < |theta|/pi < 0.74. A test of the code with
  n = 8 and kappa = 0.02 showed no advantage of 0 pi pi 0 over 0 pi with the offset for coarse steps: static error 0.0027 and
  0.0022, alternating size 0.0031 to 0.0032 and 0.0029 to 0.0033, theta = pi 0.0064 and 0.020, worse for |theta| < 0.71 pi. n = 8 was
  added to part 2 and the control order 0 pi 0 pi to the laws after this test. The test was then repeated and gave 0.0027 to 0.0035
  (alternating size) and 0.034 (theta = pi) for the control order. The other values of n and kappa and parts 3 to 5 had not
  been run, apart from tests of the code with other seeds.
Rules, fixed before the run (W4 to W7 and W9 for n = 16, 32, 64):
  W1  reproduction: no control and 0 pi with the offset agree with the curves stored by E41 to 1e-9, and so does the value of
      uniform phases. The errors of 0 pi with the offset in part 5 agree with E41 to 1e-9 for the common n.
  W2  part 3: the ratios agree with the formulas to 1e-3, also for errors whose sign follows the order.
  W3  part 4: no violation of item 1.
  W4  with the offset, 0 pi pi 0 has less than half the error of 0 pi for the alternating size and for theta = pi, for every n
      and kappa.
  W5  with the offset, the largest error of 0 pi pi 0 over theta is 1.0 to 1.4 times that of 0 pi, for every n and kappa.
  W6  with the offset, 0 pi pi 0 is below 0 pi at every angle with |theta| <= 0.2 pi or |theta| >= 0.8 pi, for every n and kappa.
  W7  without the offset, the largest error of 0 pi pi 0 over theta is more than 3 times the error of uniform phases, for every n
      and kappa.
  W8  part 5: the smallest errors over n of the two orders differ by less than a factor of 1.5 for both errors and every kappa,
      and the exponent of 0 pi pi 0 for error A is 2.00 +- 0.15.
  W9  the order makes the difference and not the length: 0 pi 0 pi with one offset per four steps has a larger error than 0 pi
      with one offset per two steps for the alternating size and for theta = pi, for every n and kappa.
A rule that fails for some n or kappa limits the corresponding sentence to the cases that were computed and pass.
All numbers are reported whatever they are.
Run: python e44_phase_order.py from experiments/ (about a minute with twelve processes).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as sl
from scipy.io import savemat

import e41_phase_cycles as e41
import e43_turning_average as e43
from common import RESULTS, save_json

e38, PI = e41.e38, np.pi
SHORT, SYMMETRIC, REPEATED = (0.0, PI), (0.0, PI, PI, 0.0), (0.0, PI, 0.0, PI)
LAWS = {"none": ((0.0,), False), "0 pi": (SHORT, False), "0 pi pi 0": (SYMMETRIC, False),
        "0 pi, offset": (SHORT, True), "0 pi pi 0, offset": (SYMMETRIC, True), "0 pi 0 pi, offset": (REPEATED, True)}
SEEDS = range(4401, 4409)
STEPS, SIZES = (8, 16, 32, 64), (0.003, 0.01, 0.03)
GROWING = {"starting with the larger size": (1.25, 0.75), "starting with the smaller size": (0.75, 1.25)}


# ---------------------------------------------------------------------------------------------- parts 1 and 2
def with_offset(order, V0, W, theta, n):
    """Bit-string distribution for cycles with an independent uniform offset. W holds the errors of one period, whose length
    divides that of the cycle, and a common rotation of a cycle drops out, so all cycles have the same symmetric part."""
    B = np.eye(2 ** e41.N, dtype=complex)
    for r, p in enumerate(order):
        B = e41.rotated(W[r % len(W)], p + r * theta) @ V0 @ B
    return e41.averaged([B], n // len(order))


def without_offset(order, V0, W, theta, n):
    x = e41.PSI.astype(complex)
    for k in range(n):
        f = np.exp(1j * (order[k % len(order)] + k * theta) * e41.SZ)
        x = f * (W[k % len(W)] @ (f.conj() * (V0 @ x)))
    return np.abs(x) ** 2


def uniform(V0, W, n):
    r = np.outer(e41.PSI, e41.PSI.conj()).astype(complex)
    for k in range(n):
        V = W[k % len(W)] @ V0
        r = np.where(e41.P0, V @ r @ V.conj().T, 0)
    return np.real(np.diag(r))


def scan(task):
    """Errors of all laws against the turning angle, and for the error of alternating size."""
    n, kap, grid = task
    V0 = e38.step(n)
    ref = np.abs(np.linalg.matrix_power(V0, n) @ e41.PSI) ** 2
    dist = lambda p: float(np.abs(p - ref).sum())
    error = lambda s: sl.expm(-1j * kap * s * e38.GX)
    run = lambda law, W, th: dist((with_offset if LAWS[law][1] else without_offset)(LAWS[law][0], V0, W, th, n))
    curves = {law: np.array([run(law, [error(1)], 2 * PI * t / grid) for t in range(grid)]) for law in LAWS}
    alternating = {}
    for name, sizes in GROWING.items():
        W = [error(s) for s in sizes]
        alternating[name] = {**{law: run(law, W, 0.0) for law in LAWS}, "uniform": dist(uniform(V0, W, n))}
    change = e38.osc(V0 @ e38.GX @ V0.conj().T - e38.GX) / e38.osc(e38.GX)
    return curves, alternating, dist(uniform(V0, [error(1)], n)), float(change)


def table(result, grid):
    curves, alternating, uni, change = result
    size = np.abs((2 * np.arange(grid) / grid + 1) % 2 - 1)  # |theta| / pi
    out = {"d / g of the static error": change, "uniform": uni, "alternating size": alternating, "laws": {}}
    for law, y in curves.items():
        out["laws"][law] = {"static": float(y[0]), "theta = pi": float(y[grid // 2]), "largest": float(y.max()),
                            "largest at |theta|/pi": float(size[y.argmax()]), "average over theta": float(y.mean())}
    short, sym, rep = curves["0 pi, offset"], curves["0 pi pi 0, offset"], curves["0 pi 0 pi, offset"]
    span = lambda mask: [float(size[mask].min()), float(size[mask].max())] if mask.any() else None
    out["with offset, 0 pi pi 0 not below 0 pi for |theta|/pi in"] = span(sym >= short)
    out["with offset, 0 pi pi 0 not below uniform for |theta|/pi in"] = span(sym >= uni)
    out["with offset, 0 pi not below uniform for |theta|/pi in"] = span(short >= uni)
    out["without offset, 0 pi pi 0 not below uniform for |theta|/pi in"] = span(curves["0 pi pi 0"] >= uni)
    out["largest, 0 pi pi 0 over 0 pi, with offset"] = float(sym.max() / short.max())
    out["theta = pi, 0 pi pi 0 over 0 pi, with offset"] = float(sym[grid // 2] / short[grid // 2])
    out["static, 0 pi pi 0 over 0 pi, with offset"] = float(sym[0] / short[0])
    out["alternating size, 0 pi pi 0 over 0 pi, with offset"] = {
        k: v["0 pi pi 0, offset"] / v["0 pi, offset"] for k, v in alternating.items()}
    out["theta = pi, 0 pi 0 pi over 0 pi, with offset"] = float(rep[grid // 2] / short[grid // 2])
    out["alternating size, 0 pi 0 pi over 0 pi, with offset"] = {
        k: v["0 pi 0 pi, offset"] / v["0 pi, offset"] for k, v in alternating.items()}
    out["largest without offset, 0 pi pi 0 over uniform"] = float(curves["0 pi pi 0"].max() / uni)
    out["below 0 pi for |theta| <= 0.2 pi and >= 0.8 pi"] = bool(np.all((sym < short)[(size <= 0.2) | (size >= 0.8)]))
    return out


# ---------------------------------------------------------------------------------------------- part 3
def cycles_expected(maps, order, s, rho, O):
    """Expected output for native steps given as matrices, cycles with the given order and random offsets."""
    r = rho.reshape(-1)
    for k, Phi in enumerate(maps):
        r = e43.turned(Phi, s.Q, order[k % len(order)]) @ r
        if (k + 1) % len(order) == 0:
            r = np.where(s.q == 0, r, 0)
    return float(np.real(np.vdot(O.reshape(-1), r)))


def example(n=8, kap=1e-4, grid=24):
    formula = {SHORT: lambda t: 1 - np.cos(t), SYMMETRIC: lambda t: 2 * np.sin(t) ** 2 * (1 - np.cos(t)),
               REPEATED: lambda t: 2 * np.cos(t) ** 2 * (1 - np.cos(t))}
    names = {"0 pi": SHORT, "0 pi pi 0": SYMMETRIC, "0 pi 0 pi": REPEATED}
    worst = {name + tail: 0.0 for name in names for tail in ("", ", signs follow the order")}
    for N in (2, 3):
        s = e38.Charges(N)
        Sx = sum(e38.embed(N, {i: e38.SX}) for i in range(N)) / 2
        m = 0.0 if N % 2 == 0 else 0.5
        dicke = (s.sz == m).astype(complex)
        dicke /= np.linalg.norm(dicke)
        rho, O = np.outer(dicke, dicke.conj()), np.diag((s.sz != m).astype(complex))
        Phi = e38.unitary_map(sl.expm(-1j * kap * Sx))
        uni = e43.symmetric([Phi] * n, s, rho, O)
        for name, order in names.items():
            for t in range(grid):
                th = 2 * PI * (t + 0.5) / grid
                y = cycles_expected([e43.turned(Phi, s.Q, th * (k + 1)) for k in range(n)], order, s, rho, O)
                worst[name] = max(worst[name], abs(y / uni - formula[order](th)))
            y = cycles_expected([e43.turned(Phi, s.Q, order[k % len(order)]) for k in range(n)], order, s, rho, O)
            key = name + ", signs follow the order"
            worst[key] = max(worst[key], abs(y / uni - len(order)))
    return {k: float(v) for k, v in worst.items()}


# ---------------------------------------------------------------------------------------------- part 4
def order_error(rng, s, order, U, Phi, effort=e41.QUICK):
    """Largest error of a cycle and error of the whole sequence, 1->1 norms from below."""
    M, d2, worst = len(order), s.d ** 2, 0.0
    total, ideal = np.eye(d2), np.eye(d2)
    for c in range(len(U) // M):
        W, P = np.eye(d2), np.eye(d2)
        for r in range(M):
            W = U[c * M + r] @ W
            P = e43.turned(Phi[c * M + r], s.Q, order[r]) @ P
        B = np.where(s.Q == 0, P, 0)
        worst = max(worst, e41.norm_from_below(rng, B - W, s.d, *effort))
        total, ideal = B @ total, W @ ideal
    return worst, e41.norm_from_below(rng, total - ideal, s.d, *effort)


def item1(seed, trials=12, cycles=4):
    rng, rng2 = np.random.default_rng(seed), np.random.default_rng(seed + 1000)  # rng2 only for the repeated norms
    out = {k: {"tests": 0, "violations": 0, "repeated with converged norms": 0, "max cycle / bound": 0.0, "max sequence / bound": 0.0}
           for k in ("0 pi pi 0", "random orders")}
    for N in (1, 2, 3):
        s = e38.Charges(N)
        for t in range(trials):
            orders = [("0 pi pi 0", SYMMETRIC)] + [("random orders", tuple(rng.uniform(0, 2 * PI, M))) for M in (2, 3, 4)]
            for name, order in orders:
                M, e, same = len(order), float(rng.choice([0.02, 0.1, 0.4])), t % 2 == 0
                n = cycles * M
                pairs = [e38.native_step(rng, s, t % 4, e) for _ in range(1 if same else n)] * (n if same else 1)
                U, Phi = [p[0] for p in pairs], [p[1] for p in pairs]
                distinct = range(1 if same else n)

                def bracket_of(r, effort):
                    sym = lambda P: np.where(s.Q == 0, P, 0)
                    e0 = max(e41.norm_from_below(r, sym(Phi[k]) - U[k], s.d, *effort) for k in distinct)
                    ec = max(e41.norm_from_below(r, Phi[k] - sym(Phi[k]), s.d, *effort) for k in distinct)
                    return e0 + (M - 1) * ec ** 2 / 2

                o, bracket = out[name], bracket_of(rng, e41.QUICK)
                worst, total = order_error(rng, s, order, U, Phi)
                for effort, limit in ((e41.CONVERGED, 0.95), (e41.FULL, 1.0)):
                    if max(worst / M, total / n) > limit * bracket:
                        o["repeated with converged norms"] += effort is e41.CONVERGED
                        bracket, (worst, total) = bracket_of(rng2, effort), order_error(rng2, s, order, U, Phi, effort)
                o["tests"] += 2
                o["violations"] += int(worst > M * bracket * (1 + 1e-6) + 1e-11) + int(total > n * bracket * (1 + 1e-6) + 1e-11)
                o["max cycle / bound"] = max(o["max cycle / bound"], worst / (M * bracket))
                o["max sequence / bound"] = max(o["max sequence / bound"], total / (n * bracket))
    return out


# ---------------------------------------------------------------------------------------------- part 5
NS = np.unique(np.concatenate([np.arange(4, 401, 4), (e41.NS[e41.NS > 400] / 4).round().astype(int) * 4]))


def over_n(task):
    name, c = task
    kap, H = e41.KAPPAS[c], e41.H
    exact = np.abs(sl.expm(-1j * e41.T * H) @ e41.PSI) ** 2
    W = [sl.expm(-1j * kap * e41.ERRORS[name])]
    D = np.zeros((2, len(NS)))
    for m, n in enumerate(NS):
        V0 = e38.step(n)
        for l, order in enumerate((SHORT, SYMMETRIC)):
            D[l, m] = np.abs(with_offset(order, V0, W, 0.0, n) - exact).sum()
    return name, c, D


def main():
    t0 = time.time()
    fine, coarse = 1536, 384
    jobs = [(32, 0.01, fine)] + [(n, k, coarse) for n in STEPS for k in SIZES]
    tasks = [(name, c) for name in e41.ERRORS for c in range(len(e41.KAPPAS))]
    with ProcessPoolExecutor(max_workers=12) as pool:
        f5 = [pool.submit(over_n, t) for t in tasks]
        f1 = [pool.submit(scan, j) for j in jobs]
        f4 = [pool.submit(item1, seed) for seed in SEEDS]
        f3 = pool.submit(example)
        scans, p3 = [f.result() for f in f1], f3.result()
        print(f"parts 1 to 3 done ({time.time() - t0:.0f} s)", flush=True)
        r4 = [f.result() for f in f4]
        print(f"part 4 done ({time.time() - t0:.0f} s)", flush=True)
        r5 = [f.result() for f in f5]
    p4 = {k: {q: (max if "max" in q else sum)(r[k][q] for r in r4) for q in r4[0][k]} for k in r4[0]}
    p1 = table(scans[0], fine)
    p2 = {f"n = {n}, kappa = {k:g}": table(r, g) for (n, k, g), r in zip(jobs[1:], scans[1:])}

    old = np.load(RESULTS / "e41_phase_cycles.npz")
    e41_json = json.loads((RESULTS / "e41_phase_cycles.json").read_text(encoding="utf-8"))
    stored = {name: old[f"D_{name}"][2] for name in e41.ERRORS}  # errors of the cycles with M = 2
    common = [(m, int(np.where(e41.NS == n)[0][0])) for m, n in enumerate(NS) if n in e41.NS]
    gate = {"no control": float(np.abs(scans[0][0]["none"] - old["D_none"]).max()),
            "0 pi with offset": float(np.abs(scans[0][0]["0 pi, offset"] - old["D_cycle"]).max()),
            "uniform": abs(scans[0][2] - e41_json["part 3"]["uniform"]),
            "part 5, 0 pi with offset": float(max(abs(D[0, m] - stored[name][c, i]) for name, c, D in r5 for m, i in common))}
    p5, curves5 = {"n": NS.tolist(), "kappa": e41.KAPPAS.tolist()}, {}
    for name in e41.ERRORS:
        D = np.array([d for nm, c, d in sorted(r5, key=lambda x: x[1]) if nm == name])  # kappa, order, n
        best = D.min(axis=2)
        fit = lambda y: float(np.polyfit(np.log(e41.KAPPAS), np.log(y), 1)[0])
        curves5[f"D_{name}"] = D
        p5[name] = {"min_n D": {"0 pi": best[:, 0].tolist(), "0 pi pi 0": best[:, 1].tolist()},
                    "n of the minimum": {"0 pi": NS[D[:, 0].argmin(axis=1)].tolist(), "0 pi pi 0": NS[D[:, 1].argmin(axis=1)].tolist()},
                    "exponent": {"0 pi": fit(best[:, 0]), "0 pi pi 0": fit(best[:, 1])},
                    "0 pi pi 0 over 0 pi": (best[:, 1] / best[:, 0]).tolist()}
    ruled = [p1] + [r for (n, k, g), r in zip(jobs[1:], p2.values()) if n >= 16]
    ratios = np.concatenate([p5[name]["0 pi pi 0 over 0 pi"] for name in e41.ERRORS])
    rules = {
        "W1 reproduction of E41": max(gate.values()) < 1e-9,
        "W2 formulas of the example": max(p3.values()) < 1e-3,
        "W3 item 1 for every order": all(v["violations"] == 0 for v in p4.values()),
        "W4 alternating size and theta = pi": all(max(r["alternating size, 0 pi pi 0 over 0 pi, with offset"].values()) < 0.5
                                                  and r["theta = pi, 0 pi pi 0 over 0 pi, with offset"] < 0.5 for r in ruled),
        "W5 largest error over theta": all(1.0 <= r["largest, 0 pi pi 0 over 0 pi, with offset"] <= 1.4 for r in ruled),
        "W6 range of the angle": all(r["below 0 pi for |theta| <= 0.2 pi and >= 0.8 pi"] for r in ruled),
        "W7 without the offset": all(r["largest without offset, 0 pi pi 0 over uniform"] > 3 for r in ruled),
        "W8 smallest error over n": bool(ratios.max() < 1.5 and ratios.min() > 1 / 1.5 and abs(p5["A"]["exponent"]["0 pi pi 0"] - 2) <= 0.15),
        "W9 order, not length": all(min(r["alternating size, 0 pi 0 pi over 0 pi, with offset"].values()) > 1
                                     and r["theta = pi, 0 pi 0 pi over 0 pi, with offset"] > 1 for r in ruled)}
    save_json(RESULTS / "e44_phase_order.json", {"rules": {k: bool(v) for k, v in rules.items()}, "gate": gate, "part 1": p1, "part 2": p2,
                                                "part 3": p3, "part 4": p4, "part 5": p5})
    pack = {f"scan{i}_{law.replace(', ', '_').replace(' ', '')}": y for i, r in enumerate(scans) for law, y in r[0].items()}
    np.savez_compressed(RESULTS / "e44_phase_order.npz", jobs=np.array(jobs), n=NS, kappa=e41.KAPPAS, **pack, **curves5)
    closed = lambda y: np.append(y, y[0])
    savemat(RESULTS / "matlab" / "tac_order.mat", {
        "theta": 2 * PI * np.arange(fine + 1) / fine, "n": 32.0, "kappa": 0.01,
        "th_symmetric": closed(scans[0][0]["0 pi pi 0, offset"]), "th_symmetric_no_offset": closed(scans[0][0]["0 pi pi 0"])})
    for k, v in rules.items():
        print(f"{k}: {'pass' if v else 'FAIL'}")
    print(f"written results/e44_phase_order.json ({time.time() - t0:.0f} s)")


def pilot():
    """Test of the code with parameters outside the experiment. Nothing is stored."""
    t0 = time.time()
    print(table(scan((8, 0.02, 48)), 48))
    print(f"scan {time.time() - t0:.1f} s")
    print(example(n=4, kap=2e-4, grid=5), f"{time.time() - t0:.1f} s")
    print(item1(4491, trials=2), f"{time.time() - t0:.1f} s")


if __name__ == "__main__":
    pilot() if sys.argv[1:] == ["pilot"] else main()
