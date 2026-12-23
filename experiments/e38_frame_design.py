"""E38: random phase frames as a control law for a native step that breaks U(1): checks of two theorems and a design example

Setting. A digital simulator applies native steps Phi_k (channels) in place of symmetric intended steps U_k. The controller
chooses one global phase psi_k per step, and step k then runs Phi_k^(psi) = Ad_psi Phi_k Ad_{-psi} (a virtual frame
change). Phi_{k,0} is the charge-0 (symmetric) part of Phi_k, eps_0 = max_k ||Phi_{k,0} - U_k||_{1->1} and
eps_ch = max_k ||Phi_k - Phi_{k,0}||_{1->1}. Laws of the phases: none (psi_k = 0), random walk with increments of variance v
(the same as engineered collective dephasing for charge-0 states and outputs), independent uniform phases, and the
deterministic sequences 0, pi, 0, pi, ... ("alternating") and 0, pi/2, pi, 3pi/2, ... ("four-phase").

Theorem A (bound for a general native step). For charge-0 rho_0 and O and every v >= 0,
    |expected output - intended output| <= osc(O) [n eps_0 + eps_ch^2 R_n(v)],
    R_n(v) = sum_{m=1}^{n-1} (n - m) eta(m v),   eta(u) = min{1, (4/pi) exp(-u/2)}.
  Consequence (detection): |y(v) - y(v')| <= osc(O) eps_ch^2 [R_n(v) + R_n(v')].
Theorem B (optimal law). For a convex, closed and frame-invariant set of native steps that may differ from step to step,
  every deterministic sequence has the worst-case error of no control, no law is better than the worst symmetric native
  step, and independent uniform phases reach this value.

Part 1, random instances (N = 1, 2, 3; 60 sequences of 12 native steps for each N; half of them repeat one step).
  Norms ||.||_{1->1} are computed from below (alternating maximization over pure inputs), so a violation cannot be
  hidden by an overestimated norm. n = 2, 5, 12 and v = 0, 0.3, 1, 3, infinity.
Part 2, design example. N = 6 XY chain of E36/E37, H = sum over bonds (XX + YY)/2, Neel state, T = 4, second-order
  splitting into n steps, coherent native error exp(-i kappa sum_i sigma^x_i / 2) after every step. Error measure D: the
  largest error over all z-diagonal outputs with osc(O) = 1, i.e. the 1-norm distance of the bit-string distributions to
  the exact evolution. Guaranteed error: A_2/n^2 + n eps_0 + eps_ch^2 R_n, with A_2 = 2 T^3 (||[He,[He,Ho]]||/12 +
  ||[Ho,[Ho,He]]||/24) (Childs et al. 2021), eps_0 <= (N kappa)^2/2 and eps_ch <= N kappa + (N kappa)^2/2.
  n = 2 ... 400, seven values of kappa from 0.003 to 0.03, laws none, walk with v = 1.6 and uniform.
Part 3, errors whose direction turns from step to step. n = 32, kappa = 0.01, the x axis of the native error turns by the
  angle theta per step (theta = 0: static error; a turning axis is what a frame detuning produces). D is taken here to the
  intended circuit U^n. Laws none, alternating, four-phase, uniform; 96 values of theta. As an extra, the static error
  kappa sum over bonds (XX - YY)/2, which has |Q| = 2.

Disclosed before the run: a pilot of part 2 with first-order splitting and three kappa (none, walk, uniform) had been
seen, and a pilot of part 1 with the constant 2 in place of 4/pi and repeated steps only. Parts 2 (second order, seven
kappa) and 3 had not been run.
Rules, fixed before the run:
  R1  no violation of Theorem A or of the detection inequality in part 1.
  R2  independent phases from N + 1 equally spaced values reproduce the product of the symmetric parts to 1e-10.
  R3  the exponents of min_n D against kappa are 1.00 +- 0.10 without control and 1.33 +- 0.10 with uniform phases
      (the values 2p/(p+2) and 2p/(p+1) of the bound for order p = 2).
  R4  the step number that minimizes the bound gives D <= 1.5 min_n D for both laws and every kappa.
  R5  the largest D over theta agrees to 1% for none, alternating and four-phase, and the uniform law gives the same D at
      every theta (to 1e-10), below one third of that maximum.
  R6  D stays below the guaranteed error for every n, kappa and law of part 2.
All numbers are reported whatever they are.
Run: python e38_frame_design.py from experiments/ (a few minutes on one core).
"""

import itertools
import time

import numpy as np
import scipy.linalg as sl
from scipy.io import savemat

from common import RESULTS, save_json

SX, SY, SZ = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0]).astype(complex)
KAPPAS = np.geomspace(0.003, 0.03, 7)
NS = np.arange(2, 401)
V_WALK = 1.6


def embed(n, ops):
    M = np.eye(1)
    for k in range(n):
        M = np.kron(M, ops.get(k, np.eye(2)))
    return M


def eta(u):
    return 1.0 if u == 0 else 0.0 if np.isinf(u) else min(1.0, 4 / np.pi * np.exp(-u / 2))


def R(n, v):
    return sum((n - m) * eta(m * v if m * v > 0 else 0.0) for m in range(1, n))


def osc(O):
    w = np.linalg.eigvalsh(O)
    return (w[-1] - w[0]) / 2


# ---------------------------------------------------------------------------------------------- part 1
class Charges:
    def __init__(self, n):
        self.n, self.d = n, 2 ** n
        self.sz = np.real(np.diag(sum(embed(n, {i: SZ}) for i in range(n)))) / 2
        self.q = (self.sz[:, None] - self.sz[None, :]).round().astype(int).reshape(-1)
        self.Q = self.q[:, None] - self.q[None, :]
        self.blocks = [np.where(self.sz == m)[0] for m in np.unique(self.sz)]

    def dephase(self, v):
        return np.where(self.q == 0, 1.0, 0.0) if np.isinf(v) else np.exp(-v * self.q ** 2 / 2.0)


def unitary_map(V):
    return np.kron(V, V.conj())


def random_channel(rng, d, r):
    K = [rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)) for _ in range(r)]
    w, V = np.linalg.eigh(sum(k.conj().T @ k for k in K))
    T = V @ np.diag(w ** -0.5) @ V.conj().T
    return sum(np.kron(k @ T, (k @ T).conj()) for k in K)


def random_hermitian(rng, d):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return (A + A.conj().T) / 2


def norm_from_below(rng, M, d, iters=60, starts=6):
    """Lower bound of ||M||_{1->1} on Hermitian inputs, by alternating maximization over pure states."""
    best = 0.0
    for _ in range(starts):
        x = rng.normal(size=d) + 1j * rng.normal(size=d)
        x /= np.linalg.norm(x)
        val = 0.0
        for _ in range(iters):
            Y = (M @ np.outer(x, x.conj()).reshape(-1)).reshape(d, d)
            w, V = np.linalg.eigh((Y + Y.conj().T) / 2)
            val = np.abs(w).sum()
            H = (M.conj().T @ ((V * np.sign(w)) @ V.conj().T).reshape(-1)).reshape(d, d)
            w2, V2 = np.linalg.eigh((H + H.conj().T) / 2)
            x = V2[:, np.argmax(np.abs(w2))]
        best = max(best, val)
    return best


def native_step(rng, s, kind, e):
    """A random symmetric intended step and a native channel close to it."""
    V = np.zeros((s.d, s.d), complex)
    for b in s.blocks:
        z = rng.normal(size=(len(b),) * 2) + 1j * rng.normal(size=(len(b),) * 2)
        V[np.ix_(b, b)] = np.linalg.qr(z)[0]
    U = unitary_map(V)
    if kind in (0, 3):
        K = random_hermitian(rng, s.d)
        W = unitary_map(sl.expm(-1j * K * e / np.linalg.norm(K, 2)))
        Phi = W @ U if kind == 0 else ((1 - e / 3) * np.eye(s.d ** 2) + e / 3 * random_channel(rng, s.d, 2)) @ W @ U
    elif kind == 1:
        Phi = ((1 - e) * np.eye(s.d ** 2) + e * random_channel(rng, s.d, 2)) @ U
    else:
        Phi = (1 - e) * U + e * random_channel(rng, s.d, 3)
    return U, Phi


def part1():
    rng = np.random.default_rng(3801)
    out = {"sequences": 0, "tests": 0, "violations of Theorem A": 0, "violations of the detection inequality": 0,
           "max |error| / bound": 0.0, "max |charged part| / its bound": 0.0, "max |y(v) - y(v')| / bound": 0.0,
           "max deviation, N + 1 phases against symmetric parts": 0.0}
    vs = (0.0, 0.3, 1.0, 3.0, np.inf)
    for n_q in (1, 2, 3):
        s = Charges(n_q)
        d = s.d
        for trial in range(60):
            e = float(rng.choice([0.02, 0.1, 0.4]))
            repeat = trial % 2 == 0
            pairs = [native_step(rng, s, trial % 4, e) for _ in range(1 if repeat else 12)]
            pairs = pairs * 12 if repeat else pairs
            U = [p[0] for p in pairs]
            Phi = [p[1] for p in pairs]
            Phi0 = [P * (s.Q == 0) for P in Phi]
            todo = range(1) if repeat else range(12)
            e0 = max(norm_from_below(rng, Phi0[k] - U[k], d) for k in todo)
            ec = max(norm_from_below(rng, Phi[k] - Phi0[k], d) for k in todo)
            rho, O = np.zeros((d, d), complex), np.zeros((d, d), complex)
            for b in s.blocks:
                x = rng.normal(size=(len(b),) * 2) + 1j * rng.normal(size=(len(b),) * 2)
                rho[np.ix_(b, b)] = x @ x.conj().T * rng.random() ** 3
                O[np.ix_(b, b)] = random_hermitian(rng, len(b))
            rho, O = rho / np.trace(rho), O / osc(O)

            def output(maps, n, w=None):
                r = rho.reshape(-1)
                for k in range(n):
                    r = maps[k] @ r
                    r = r if w is None else w * r
                return float(np.real(np.vdot(O.reshape(-1), r)))

            for n in (2, 5, 12):
                target, sym = output(U, n), output(Phi0, n)
                y = {v: output(Phi, n, s.dephase(v)) for v in vs}
                for v in vs:
                    charged = ec ** 2 * R(n, v)
                    bound = n * e0 + charged
                    out["tests"] += 1
                    out["violations of Theorem A"] += int(abs(y[v] - target) > bound + 1e-9
                                                          or abs(y[v] - sym) > charged + 1e-9)
                    out["max |error| / bound"] = max(out["max |error| / bound"], abs(y[v] - target) / bound)
                    if charged > 0:
                        out["max |charged part| / its bound"] = max(out["max |charged part| / its bound"],
                                                                    abs(y[v] - sym) / charged)
                for a, b in itertools.combinations(vs, 2):
                    lim = ec ** 2 * (R(n, a) + R(n, b))
                    out["violations of the detection inequality"] += int(abs(y[a] - y[b]) > lim + 1e-9)
                    out["max |y(v) - y(v')| / bound"] = max(out["max |y(v) - y(v')| / bound"], abs(y[a] - y[b]) / lim)
            M = n_q + 1  # phases 2 pi l / M; four steps, so all M^4 sequences are averaged
            tot = 0.0
            for ls in itertools.product(range(M), repeat=4):
                maps = [np.exp(2j * np.pi * l / M * s.q)[:, None] * Phi[k] * np.exp(-2j * np.pi * l / M * s.q)[None, :]
                        for k, l in enumerate(ls)]
                tot += output(maps, 4) / M ** 4
            key = "max deviation, N + 1 phases against symmetric parts"
            out[key] = max(out[key], abs(tot - output(Phi0, 4)))
            out["sequences"] += 1
    return out


# ---------------------------------------------------------------------------------------------- parts 2 and 3
N = 6
BONDS_E, BONDS_O = [(0, 1), (2, 3), (4, 5)], [(1, 2), (3, 4)]
T = 4.0


def bond(i, j, sign=1):
    return (embed(N, {i: SX, j: SX}) + sign * embed(N, {i: SY, j: SY})) / 2


HE, HO = sum(bond(*b) for b in BONDS_E), sum(bond(*b) for b in BONDS_O)
GX = sum(embed(N, {i: SX}) for i in range(N)) / 2
GP = sum(bond(*b, sign=-1) for b in BONDS_E + BONDS_O)
SZ_TOT = np.real(np.diag(sum(embed(N, {i: SZ}) for i in range(N)))) / 2
QM = (SZ_TOT[:, None] - SZ_TOT[None, :]).round()
PSI = np.zeros(2 ** N, complex)
PSI[int("101010", 2)] = 1.0


def comm(a, b):
    return a @ b - b @ a


def step(n):
    a = T / n
    half = sl.expm(-0.5j * a * HO)
    return half @ sl.expm(-1j * a * HE) @ half


def run(V, n, mask):
    """Bit-string distribution after n noisy steps V, each followed by the elementwise factor mask (None: no control)."""
    if mask is None:
        x = PSI
        for _ in range(n):
            x = V @ x
        return np.abs(x) ** 2
    r = np.outer(PSI, PSI.conj())
    Vd = V.conj().T
    for _ in range(n):
        r = mask * (V @ r @ Vd)
    return np.real(np.diag(r))


def part2():
    exact = np.abs(sl.expm(-1j * T * (HE + HO)) @ PSI) ** 2
    A2 = 2 * T ** 3 * (np.linalg.norm(comm(HE, comm(HE, HO)), 2) / 12 + np.linalg.norm(comm(HO, comm(HO, HE)), 2) / 24)
    laws = {"none": (None, 0.0), "walk": (np.exp(-V_WALK * QM ** 2 / 2), V_WALK),
            "uniform": (np.where(QM == 0, 1.0, 0.0), np.inf)}
    trotter = np.array([np.abs(run(step(n), n, None) - exact).sum() for n in NS])
    D = np.zeros((len(laws), len(KAPPAS), len(NS)))
    B = np.zeros_like(D)
    for c, kap in enumerate(KAPPAS):
        W = sl.expm(-1j * kap * GX)
        e0, ec = (N * kap) ** 2 / 2, N * kap + (N * kap) ** 2 / 2
        for m, n in enumerate(NS):
            V = W @ step(n)
            for l, (mask, v) in enumerate(laws.values()):
                D[l, c, m] = np.abs(run(V, n, mask) - exact).sum()
                B[l, c, m] = A2 / n ** 2 + n * e0 + ec ** 2 * R(n, v)
    best = D.min(axis=2)
    n_best = NS[D.argmin(axis=2)]
    n_bound = NS[B.argmin(axis=2)]
    at_bound = np.take_along_axis(D, B.argmin(axis=2)[:, :, None], axis=2)[:, :, 0]
    names = list(laws)
    fit = {k: float(np.polyfit(np.log(KAPPAS), np.log(best[l]), 1)[0]) for l, k in enumerate(names)}
    fit_b = {k: float(np.polyfit(np.log(KAPPAS), np.log(B[l].min(axis=1)), 1)[0]) for l, k in enumerate(names)}
    res = {"A_2": float(A2), "max splitting error x n^2 (kappa = 0, n >= 8)": float((trotter * NS ** 2)[NS >= 8].max()),
           "kappa": KAPPAS.tolist(), "laws": names, "min_n D": best.tolist(), "n of the minimum": n_best.tolist(),
           "n that minimizes the bound": n_bound.tolist(), "D at that n": at_bound.tolist(),
           "bound at that n": B.min(axis=2).tolist(), "exponent of min_n D": fit, "exponent of min_n bound": fit_b,
           "max D / bound": {k: float((D[l] / B[l]).max()) for l, k in enumerate(names)},
           "eps_0 bound": ((N * KAPPAS) ** 2 / 2).tolist(), "eps_ch bound": (N * KAPPAS + (N * KAPPAS) ** 2 / 2).tolist()}
    return res, D, B, trotter


def part3(n=32, kap=0.01):
    V0 = step(n)
    ref = np.abs(np.linalg.matrix_power(V0, n) @ PSI) ** 2
    W = sl.expm(-1j * kap * GX)
    W2 = sl.expm(-1j * kap * GP)
    thetas = 2 * np.pi * np.arange(96) / 96
    phases = {"none": lambda k: 0.0, "alternating": lambda k: np.pi * k, "four-phase": lambda k: np.pi / 2 * k}

    def rotated(X, phi):
        return np.exp(1j * phi * SZ_TOT)[:, None] * X * np.exp(-1j * phi * SZ_TOT)[None, :]

    D = np.zeros((4, len(thetas)))
    for t, th in enumerate(thetas):
        for l, f in enumerate(phases.values()):
            x = PSI
            for k in range(n):
                x = rotated(W, th * k + f(k)) @ (V0 @ x)
            D[l, t] = np.abs(np.abs(x) ** 2 - ref).sum()
        r = np.outer(PSI, PSI.conj())
        for k in range(n):  # independent uniform phases: the charge-0 part after every step
            V = rotated(W, th * k) @ V0
            r = np.where(QM == 0, V @ r @ V.conj().T, 0.0)
        D[3, t] = np.abs(np.real(np.diag(r)) - ref).sum()
    pair = {}
    for name, f in phases.items():
        x = PSI
        for k in range(n):
            x = rotated(W2, f(k)) @ (V0 @ x)
        pair[name] = float(np.abs(np.abs(x) ** 2 - ref).sum())
    pair["uniform"] = float(np.abs(run(W2 @ V0, n, np.where(QM == 0, 1.0, 0.0)) - ref).sum())
    names = [*phases, "uniform"]
    res = {"n": n, "kappa": kap, "largest D over theta": {k: float(D[l].max()) for l, k in enumerate(names)},
           "smallest D over theta": {k: float(D[l].min()) for l, k in enumerate(names)},
           "D for the static error (theta = 0)": {k: float(D[l, 0]) for l, k in enumerate(names)},
           "theta/pi of the largest D": {k: float(thetas[D[l].argmax()] / np.pi) for l, k in enumerate(names)},
           "D for the static |Q| = 2 error": pair}
    return res, thetas, D


def main():
    t0 = time.time()
    p1 = part1()
    print(f"part 1 done ({time.time() - t0:.0f} s)", flush=True)
    p2, D, B, trotter = part2()
    print(f"part 2 done ({time.time() - t0:.0f} s)", flush=True)
    p3, thetas, D3 = part3()
    names = p2["laws"]
    ratio = np.array(p2["D at that n"]) / np.array(p2["min_n D"])
    top = [p3["largest D over theta"][k] for k in ("none", "alternating", "four-phase")]
    u = names.index("uniform")
    o = names.index("none")
    rules = {
        "R1 no violation": p1["violations of Theorem A"] == 0 and p1["violations of the detection inequality"] == 0,
        "R2 N + 1 phases": p1["max deviation, N + 1 phases against symmetric parts"] < 1e-10,
        "R3 exponents": abs(p2["exponent of min_n D"]["none"] - 1) <= 0.10
        and abs(p2["exponent of min_n D"]["uniform"] - 4 / 3) <= 0.10,
        "R4 step number from the bound": bool(ratio[[o, u]].max() <= 1.5),
        "R5 turning error": bool(max(top) / min(top) <= 1.01 and np.ptp(D3[3]) < 1e-10 and D3[3].max() < min(top) / 3),
        "R6 bound holds": max(p2["max D / bound"].values()) <= 1.0}
    p2["D at the chosen n / min_n D"] = {k: ratio[l].tolist() for l, k in enumerate(names)}
    save_json(RESULTS / "e38_frame_design.json", {"rules": rules, "part 1": p1, "part 2": p2, "part 3": p3})
    np.savez_compressed(RESULTS / "e38_frame_design.npz", n=NS, kappa=KAPPAS, D=D, bound=B, trotter=trotter,
                        theta=thetas, D_theta=D3)
    (RESULTS / "matlab").mkdir(exist_ok=True)
    savemat(RESULTS / "matlab" / "tac_design.mat",
            {"n": NS.astype(float), "kappa": KAPPAS, "D": D, "bound": B, "trotter": trotter, "theta": thetas,
             "D_theta": D3, "min_D": np.array(p2["min_n D"]), "n_bound": np.array(p2["n that minimizes the bound"], float),
             "D_at_n_bound": np.array(p2["D at that n"])})
    for k, v in rules.items():
        print(f"{k}: {'pass' if v else 'FAIL'}")
    print(f"written results/e38_frame_design.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
