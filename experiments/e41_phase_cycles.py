"""E41: short cycles of phases with a random offset, for native errors that change slowly from step to step

Setting as in E38. A digital simulator applies native steps Phi_k in place of symmetric intended steps U_k, and step k runs
Phi_k^(psi_k) = Ad_psi Phi_k Ad_{-psi}. The new law uses cycles of M steps. In cycle c the phases are
psi = alpha_c + 2 pi sigma_c (r - 1)/M, r = 1, ..., M, with independent offsets alpha_c, uniform on [0, 2 pi), and
independent directions sigma_c = +1 or -1. M = 2 gives the phases alpha_c, alpha_c + pi. n is a multiple of M.

Theorem C. (a) For every native step with ||Phi_{k,0} - U_k|| <= eps_0 and ||Phi_k - Phi_{k,0}|| <= eps_ch,
      |expected output - intended output| <= n osc(O) [eps_0 + (M - 1) eps_ch^2 / 2].
  (b) If U_k is unitary and Phi_k = exp(-i [K_k, .]) U_k with Hermitian K_k of charges |q| < M, osc(K_k) <= g,
      osc(P_0 K_k) <= g_0 and osc(U_{k+1}(K_k) - K_{k+1}) <= d,
      |...| <= n osc(O) [2 g_0 + (M^2 - 1) g d / 3 + 2 M (g_0 + M d / 4)^2 + (4/3) M^2 g^3].
  (b') For Phi_k = exp(G_k) U_k with GKSL generators G_k of charges |Q| < M and with the 1->1 norms gamma of G_k, gamma_0 of
      its charge-0 part and delta of its change, the bracket is
      gamma_0 + (M^2 - 1) gamma delta / 6 + (M/2) (gamma_0 + M delta / 4)^2 + M^2 gamma^3 / 6.

Part 1, random instances (N = 1, 2, 3 qubits, M = 2, 3, 4, four cycles, static and step-dependent errors, eight seeds).
  Norms of superoperators are computed from below, so an overestimated norm cannot hide a violation. The error of every
  cycle and of the whole sequence is compared with (a), (b) and (b').
Part 2, design example of E38 (N = 6 XY chain, Neel state, T = 4, second-order splitting, error exp(-i kappa K) after every
  step) for the laws none, uniform and cycle (M = 2). Error A: K = S^x, purely symmetry breaking. Error B: K = S^x + 0.1 H,
  which adds an over-rotation of the couplings, a symmetric error. n = 2, 4, ..., 400 and 24 larger values up to 4000,
  seven kappa. Guaranteed errors for osc(O) = 1: A_2/n^2 + n [2 g_0 + 2 g^2] (uniform), A_2/n^2 + n times the bracket of (b)
  with d <= (T/n) sum_j osc(i[H_j, kappa K]) (cycle), and without control A_2/n^2 plus the smaller of
  n (2 g_0 + 2 g^2) + n (n - 1) eps_ch^2 / 2, eps_ch = 2 osc(K_ch) + 4 g^2, and 2 n g.
Part 3, error axis that turns by the angle theta per step (n = 32, kappa = 0.01), laws none, alternating, uniform, cycle, on
  1536 angles, and the static error kappa sum over bonds (XX - YY)/2 with |q| = 2 (n = 36) for cycles with M = 2 and 3.
Part 4, closed-form values: loss of the guarantee when eps_0 is wrong by a factor, and the rule evaluated with the gate
  errors that the calibration of the E37 job reports (all errors taken as stochastic, 1->1 norm 2 r (d + 1)/d per gate).

Disclosed before the run (pilots, 2026-12-22): random tests of (a) and (b) for single cycles (1400 cases, no violation),
  error A with three kappa and n up to 2000, error B with weights 0.03, 0.1, 0.3 and three kappa, and part 3 for M = 2 on 96
  angles. The pilots gave exponents 0.97, 1.33, 1.93 (A) and 0.88, 0.71, 0.68 (B), and 2.5 to 2.8 for D at the n of the
  bound over min_n D with cycles, because D is flat for large n. (b'), M = 3 in part 3 and part 4 had not been run.
Rules, fixed before the run:
  S1  no violation of (a), (b) and (b') in part 1, for single cycles and for whole sequences.
  S2  error A: the exponent of min_n D against kappa is 1.00 +- 0.10 (none), 1.33 +- 0.10 (uniform), 2.00 +- 0.15 (cycle).
  S3  error B: min_n D without control is less than 2 times min_n D with the cycle at every kappa (small gain), and the
      exponent of every law lies below 1.
  S4  the n that minimizes the guaranteed error gives D <= 1.5 min_n D (none, uniform) and D <= 3.5 min_n D (cycle) for both
      errors, and for error A the cycle at its chosen n is below min_n D of the uniform law at every kappa.
  S5  D stays below the guaranteed error for every n, kappa, law and error of part 2.
  S6  part 3: the largest D of the cycle over theta is at most 2.2 times the uniform value, D of the cycle is below the uniform
      value at every theta for which d < g, and for theta = 0 it is below one tenth of the uniform value.
  S7  part 3, |q| = 2: the cycle with M = 3 is below one tenth of the uniform value, the one with M = 2 is not below it.
All numbers are reported whatever they are.
Changed after the first run: that run counted one violation of (a), which came from a norm eps_0 that the
  iteration from below had not converged (0.0359 instead of 0.0381). Every test whose ratio to the bound exceeds 0.95 is now
  repeated with 100 iterations and 12 starts for all norms (300 and 60 if the ratio still exceeds 1), on the same
  instances. Nothing else changed.
Run: python e41_phase_cycles.py from experiments/ (about a minute with twelve processes).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import ast
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as sl
from scipy.io import savemat

import e38_frame_design as e38
from common import RESULTS, save_json

SEEDS = range(4101, 4109)
WEIGHT_B = 0.1
NS = np.concatenate([np.arange(2, 401, 2),
                     np.unique((np.geomspace(410, 4000, 24) / 2).round().astype(int) * 2)])
KAPPAS = e38.KAPPAS
LAWS = ("none", "uniform", "cycle")


def bracket_coherent(M, g, g0, d):
    return 2 * g0 + (M * M - 1) * g * d / 3 + 2 * M * (g0 + M * d / 4) ** 2 + 4 / 3 * M * M * g ** 3


def bracket_gksl(M, c, c0, dl):
    return c0 + (M * M - 1) * c * dl / 6 + M / 2 * (c0 + M * dl / 4) ** 2 + M * M * c ** 3 / 6


# ---------------------------------------------------------------------------------------------- part 1
def dissipator(L):
    A, one = L.conj().T @ L, np.eye(len(L))
    return np.kron(L, L.conj()) - (np.kron(A, one) + np.kron(one, A.T)) / 2


def hamiltonian_map(K):
    one = np.eye(len(K))
    return -1j * (np.kron(K, one) - np.kron(one, K.T))


QUICK, CONVERGED, FULL = (25, 3), (100, 12), (300, 60)


def norm_from_below(rng, X, d, iters, starts):
    """The routine of e38 with the same random starts, all of them iterated at once."""
    x = np.array([rng.normal(size=d) + 1j * rng.normal(size=d) for _ in range(starts)])
    x /= np.linalg.norm(x, axis=1)[:, None]
    Xd, herm = X.conj().T, lambda A: (A + A.conj().transpose(0, 2, 1)) / 2
    for _ in range(iters):
        w, V = np.linalg.eigh(herm(((x[:, :, None] * x[:, None, :].conj()).reshape(starts, -1) @ X.T).reshape(starts, d, d)))
        Z = (V * np.sign(w)[:, None, :]) @ V.conj().transpose(0, 2, 1)
        w2, V2 = np.linalg.eigh(herm((Z.reshape(starts, -1) @ Xd.T).reshape(starts, d, d)))
        x = np.take_along_axis(V2, np.abs(w2).argmax(axis=1)[:, None, None], axis=2)[:, :, 0]
    return float(np.abs(w).sum(axis=1).max())


def sequence_error(rng, s, M, U, Phi, effort=QUICK):
    """Largest error of a cycle and error of the whole sequence, 1->1 norms from below, for cycles with random offsets."""
    d2, zero = s.d ** 2, s.Q == 0
    total, ideal, worst = np.eye(d2), np.eye(d2), 0.0
    for c in range(len(U) // M):
        W = np.eye(d2)
        for r in range(M):
            W = U[c * M + r] @ W
        B = np.zeros((d2, d2), complex)
        for sign in (1, -1):
            P = np.eye(d2)
            for r in range(M):
                f = np.exp(2j * np.pi * sign * r / M * s.q)
                P = (f[:, None] * Phi[c * M + r] * f.conj()[None, :]) @ P
            B += np.where(zero, P, 0) / 2
        worst = max(worst, norm_from_below(rng, B - W, s.d, *effort))
        total, ideal = B @ total, W @ ideal
    return worst, norm_from_below(rng, total - ideal, s.d, *effort)


def part1(seed, trials=12, cycles=4):
    rng, rng2 = np.random.default_rng(seed), np.random.default_rng(seed + 1000)  # rng2 only for the repeated norms
    keys = ("general", "coherent, (a)", "coherent, (b)", "GKSL, (a)", "GKSL, (b')")
    out = {k: {"tests": 0, "violations": 0, "repeated with converged norms": 0, "max cycle / bound": 0.0,
               "max sequence / bound": 0.0} for k in keys}

    def note(key, M, n, bracket_of, err, seq):
        o, (worst, total) = out[key], err
        bracket = bracket_of(rng, QUICK)
        for effort, limit in ((CONVERGED, 0.95), (FULL, 1.0)):
            if max(worst / M, total / n) > limit * bracket:
                o["repeated with converged norms"] += effort is CONVERGED
                bracket, (worst, total) = bracket_of(rng2, effort), sequence_error(rng2, *seq, effort)
        o["tests"] += 2
        o["violations"] += int(worst > M * bracket * (1 + 1e-6) + 1e-11) + int(total > n * bracket * (1 + 1e-6) + 1e-11)
        if bracket > 1e-9:
            o["max cycle / bound"] = max(o["max cycle / bound"], worst / (M * bracket))
            o["max sequence / bound"] = max(o["max sequence / bound"], total / (n * bracket))

    for n_q in (1, 2, 3):
        s = e38.Charges(n_q)
        qop = (s.sz[:, None] - s.sz[None, :]).round().astype(int)
        for M in (2, 3, 4):
            n = cycles * M
            for t in range(trials):
                ch0 = lambda X: np.where(s.Q == 0, X, 0)
                # general native steps, static or step dependent
                e = float(rng.choice([0.02, 0.1, 0.4]))
                same = t % 2 == 0
                pairs = [e38.native_step(rng, s, t % 4, e) for _ in range(1 if same else n)] * (n if same else 1)
                U, Phi = [p[0] for p in pairs], [p[1] for p in pairs]

                def bracket_a(maps, ideal):
                    def value(r, effort):
                        e0 = max(norm_from_below(r, ch0(p) - u, s.d, *effort) for p, u in zip(maps, ideal))
                        ec = max(norm_from_below(r, p - ch0(p), s.d, *effort) for p in maps)
                        return e0 + (M - 1) * ec ** 2 / 2
                    return value

                one = slice(0, 1 if same else n)
                value = bracket_a(Phi[one], U[one])(rng, QUICK)
                note("general", M, n, lambda r, effort: value if effort is QUICK else bracket_a(Phi[one], U[one])(r, effort),
                     sequence_error(rng, s, M, U, Phi), (s, M, U, Phi))
                # errors with a generator: a common part, a part that changes from step to step, a slow or fast rotation
                size = 10 ** rng.uniform(-2.5, -0.6)
                weight0, drift = rng.choice([0, 0.1, 1.0]), rng.choice([0, 0.05, 0.5, 2.0])
                H = np.where(qop == 0, e38.random_hermitian(rng, s.d), 0)
                H = H / max(e38.osc(H), 1e-9)
                Vs = [sl.expm(-1j * a * H) for a in rng.choice([0, 0.02, 0.2, 1.0]) * np.ones(n)]
                U = [e38.unitary_map(V) for V in Vs]

                def draw():
                    K = np.where(np.abs(qop) < M, e38.random_hermitian(rng, s.d), 0)
                    return np.where(qop == 0, weight0 * K, K)

                base, Ks = draw(), []
                for _ in range(n):
                    K = base + drift * draw()
                    Ks.append(K / max(e38.osc(K), 1e-9) * size)
                Phi = [e38.unitary_map(sl.expm(-1j * K)) @ u for K, u in zip(Ks, U)]
                g, g0 = max(map(e38.osc, Ks)), max(e38.osc(np.where(qop == 0, K, 0)) for K in Ks)
                d = max(e38.osc(Vs[k + 1] @ Ks[k] @ Vs[k + 1].conj().T - Ks[k + 1]) for k in range(n - 1))
                err = sequence_error(rng, s, M, U, Phi)
                note("coherent, (b)", M, n, lambda r, effort: bracket_coherent(M, g, g0, d), err, (s, M, U, Phi))
                note("coherent, (a)", M, n, bracket_a(Phi, U), err, (s, M, U, Phi))
                # the same with jump operators whose charges span at most M - 1

                def jump():
                    A = rng.normal(size=(s.d,) * 2) + 1j * rng.normal(size=(s.d,) * 2)
                    A = np.where((qop >= 0) & (qop < M), A, 0)
                    return np.where(qop == 0, weight0 * A, A)

                L0, share, Gs = jump(), rng.choice([0.1, 0.5, 1.0]), []
                for K in Ks:
                    L = L0 + drift * jump()
                    Gs.append((1 - share) * hamiltonian_map(K / size) + share * dissipator(L / np.linalg.norm(L, 2)))
                top = max(norm_from_below(rng, G, s.d, *QUICK) for G in Gs)
                Gs = [G * size / top for G in Gs]
                Phi = [sl.expm(G) @ u for G, u in zip(Gs, U)]

                def bracket_b(r, effort):
                    size_of = lambda X: norm_from_below(r, X, s.d, *effort)
                    c, c0 = max(size_of(G) for G in Gs), max(size_of(ch0(G)) for G in Gs)
                    dl = max(size_of(U[k + 1] @ Gs[k] @ U[k + 1].conj().T - Gs[k + 1]) for k in range(n - 1))
                    return bracket_gksl(M, c, c0, dl)

                value_b = bracket_b(rng, QUICK)
                err = sequence_error(rng, s, M, U, Phi)
                note("GKSL, (b')", M, n, lambda r, effort: value_b if effort is QUICK else bracket_b(r, effort), err, (s, M, U, Phi))
                note("GKSL, (a)", M, n, bracket_a(Phi, U), err, (s, M, U, Phi))
    return out


# ---------------------------------------------------------------------------------------------- part 2
N, T, PSI, SZ = e38.N, e38.T, e38.PSI, e38.SZ_TOT
P0 = e38.QM == 0
H = e38.HE + e38.HO
ERRORS = {"A": e38.GX, "B": e38.GX + WEIGHT_B * H}
PI_FRAME = np.exp(1j * np.pi * SZ)


def splitting_constant():
    c = e38.comm
    return 2 * T ** 3 * (np.linalg.norm(c(e38.HE, c(e38.HE, e38.HO)), 2) / 12
                         + np.linalg.norm(c(e38.HO, c(e38.HO, e38.HE)), 2) / 24)


def rotated(X, phi):
    f = np.exp(1j * phi * SZ)
    return f[:, None] * X * f.conj()[None, :]


def averaged(maps, repeats, state=None):
    """Bit-string distribution after repeats of the symmetric part of the average of the unitary maps."""
    r = np.outer(PSI, PSI.conj()) if state is None else state
    for _ in range(repeats):
        r = np.where(P0, sum(B @ r @ B.conj().T for B in maps) / len(maps), 0)
    return np.real(np.diag(r))


def sizes(name):
    """osc of K, of its symmetric and of its charged part, and sum over the splitting terms of osc(i[H_j, K]), for kappa = 1."""
    K = ERRORS[name]
    return (e38.osc(K), e38.osc(np.where(P0, K, 0)), e38.osc(np.where(P0, 0, K)),
            sum(e38.osc(1j * e38.comm(X, K)) for X in (e38.HE, e38.HO)))


def guaranteed(name, kap, n, A2):
    g, g0, gc, h = (kap * x for x in sizes(name))
    n = np.asarray(n, float)
    ec = 2 * gc + 4 * g ** 2
    sym = n * (2 * g0 + 2 * g ** 2)
    return {"none": A2 / n ** 2 + np.minimum(sym + n * (n - 1) / 2 * ec ** 2, 2 * n * g),
            "uniform": A2 / n ** 2 + sym,
            "cycle": A2 / n ** 2 + n * bracket_coherent(2, g, g0, T / n * h)}


def part2(task):
    name, c = task
    kap = KAPPAS[c]
    exact = np.abs(sl.expm(-1j * T * H) @ PSI) ** 2
    W = sl.expm(-1j * kap * ERRORS[name])
    Wpi = rotated(W, np.pi)
    D = np.zeros((3, len(NS)))
    for m, n in enumerate(NS):
        V0 = e38.step(n)
        V = W @ V0
        D[0, m] = np.abs(np.abs(np.linalg.matrix_power(V, n) @ PSI) ** 2 - exact).sum()
        D[1, m] = np.abs(averaged([V], n) - exact).sum()
        D[2, m] = np.abs(averaged([Wpi @ V0 @ V], n // 2) - exact).sum()
    return name, c, D


# ---------------------------------------------------------------------------------------------- part 3
def part3(n=32, kap=0.01, grid=1536):
    V0 = e38.step(n)
    ref = np.abs(np.linalg.matrix_power(V0, n) @ PSI) ** 2
    W = sl.expm(-1j * kap * e38.GX)
    th = 2 * np.pi * np.arange(grid) / grid
    none, cyc, change = np.zeros(grid), np.zeros(grid), np.zeros(grid)
    for t, a in enumerate(th):
        x = PSI
        for k in range(n):
            f = np.exp(1j * a * k * SZ)
            x = f * (W @ (f.conj() * (V0 @ x)))
        none[t] = np.abs(np.abs(x) ** 2 - ref).sum()
        # a common rotation of a cycle drops out with the random offset, so all cycles have the same symmetric part
        cyc[t] = np.abs(averaged([rotated(W, a + np.pi) @ V0 @ W @ V0], n // 2) - ref).sum()
        if t % 16 == 0:
            change[t] = e38.osc(V0 @ e38.GX @ V0.conj().T - rotated(e38.GX, a)) / e38.osc(e38.GX)
    change = np.interp(np.arange(grid), np.arange(0, grid + 1, 16), np.append(change[::16], change[0]))
    uniform = float(np.abs(averaged([W @ V0], n) - ref).sum())
    slow = change < 1
    signed = np.where(th > np.pi, th - 2 * np.pi, th)
    out = {"n": n, "kappa": kap, "uniform": uniform, "largest D over theta": {"none": float(none.max()), "cycle": float(cyc.max())},
           "D for theta = 0": {"none": float(none[0]), "alternating": float(none[grid // 2]), "cycle": float(cyc[0])},
           "theta/pi of the largest D of the cycle": float(th[cyc.argmax()] / np.pi),
           "cycle below uniform for |theta|/pi up to": float(np.abs(signed[cyc >= uniform]).min() / np.pi),
           "d < g for |theta|/pi up to": float(np.abs(signed[~slow]).min() / np.pi),
           "largest cycle / uniform where d < g": float(cyc[slow].max() / uniform)}
    pair = {}
    n2 = 36
    V0 = e38.step(n2)
    ref = np.abs(np.linalg.matrix_power(V0, n2) @ PSI) ** 2
    for label, G in (("|q| = 1", e38.GX), ("|q| = 2", e38.GP)):
        X = sl.expm(-1j * kap * G)
        row = {"none": np.abs(np.abs(np.linalg.matrix_power(X @ V0, n2) @ PSI) ** 2 - ref).sum(),
               "uniform": np.abs(averaged([X @ V0], n2) - ref).sum()}
        for M in (2, 3):
            maps = []
            for sign in (1, -1):
                B = np.eye(2 ** N)
                for r in range(M):
                    B = rotated(X, 2 * np.pi * sign * r / M) @ V0 @ B
                maps.append(B)
            row[f"cycle, M = {M}"] = np.abs(averaged(maps, n2 // M) - ref).sum()
        pair[label] = {k: float(v) for k, v in row.items()}
    out["static error, n = 36"] = pair
    return out, th, none, cyc, uniform


# ---------------------------------------------------------------------------------------------- part 4
def part4(A2):
    wrong = {}
    for p in (1, 2, 4):  # chosen n for eps_0 taken x times too large, guarantee A/n^p + n eps_0 relative to its minimum
        wrong[f"p = {p}"] = {str(x): (x ** (p / (p + 1)) / p + x ** (-1 / (p + 1))) / (1 / p + 1) for x in (0.1, 0.25, 0.5, 2, 4, 10)}
    out = {"guarantee over its minimum if eps_0 is taken x times too large": wrong}
    job = json.loads((RESULTS / "e37_job_B000-064.json").read_text(encoding="utf-8"))
    cal, ops = job["calibration"], job["ops"]
    per_step = {k: {g: v[g] / ast.literal_eval(k)[0] for g in ("cz", "sx")} for k, v in ops.items() if "neel" in k}
    assert all(v == {"cz": 10.0, "sx": 48.0} for v in per_step.values()), per_step
    cz, sx = sum(cal["cz"].values()), sum(cal["sx"])  # each bond has two CZ per step, each qubit eight sx
    e0 = 2 * (2 * 5 / 4) * cz + 8 * (2 * 3 / 2) * sx
    n = np.arange(2, 401)
    G = A2 / n ** 2 + n * e0
    out["rule with the gate errors of the E37 calibration"] = {
        "gates per step as stored": per_step, "eps_0 per step, stochastic errors": float(e0), "share of the CZ gates": float(5 * cz / e0),
        "n that minimizes A_2/n^2 + n eps_0": int(n[G.argmin()]), "guaranteed error at that n, osc(O) = 1": float(G.min())}
    return out


def main():
    t0 = time.time()
    A2 = splitting_constant()
    tasks = [(name, c) for name in ERRORS for c in range(len(KAPPAS))]
    with ProcessPoolExecutor(max_workers=12) as pool:
        f1 = [pool.submit(part1, seed) for seed in SEEDS]
        f2 = [pool.submit(part2, t) for t in tasks]
        f3 = pool.submit(part3)
        r1 = [f.result() for f in f1]
        print(f"part 1 done ({time.time() - t0:.0f} s)", flush=True)
        r2 = [f.result() for f in f2]
        print(f"part 2 done ({time.time() - t0:.0f} s)", flush=True)
        p3, th, none, cyc, uniform = f3.result()
    p1 = {}
    for key in r1[0]:
        p1[key] = {q: (max if "max" in q else sum)(r[key][q] for r in r1) for q in r1[0][key]}
    exact = np.abs(sl.expm(-1j * T * H) @ PSI) ** 2
    trotter = np.array([np.abs(np.abs(np.linalg.matrix_power(e38.step(n), n) @ PSI) ** 2 - exact).sum() for n in NS])
    even = np.arange(2, 4001, 2)
    p2, D, Bnd = {"A_2": float(A2), "kappa": KAPPAS.tolist(), "n up to": int(NS[-1])}, {}, {}
    for name in ERRORS:
        D[name] = np.zeros((3, len(KAPPAS), len(NS)))
        for nm, c, d in r2:
            if nm == name:
                D[name][:, c] = d
        Bnd[name] = np.array([[guaranteed(name, k, NS, A2)[law] for k in KAPPAS] for law in LAWS])
        row = {"osc K, K_0, K_ch, sum osc i[H_j, K] at kappa = 1": [float(x) for x in sizes(name)]}
        for l, law in enumerate(LAWS):
            best, at, chosen, value = D[name][l].min(axis=1), NS[D[name][l].argmin(axis=1)], [], []
            for c, k in enumerate(KAPPAS):
                b = guaranteed(name, k, even, A2)[law]
                i = int(np.abs(NS - even[b.argmin()]).argmin())  # the chosen n if it is on the grid, else the nearest value
                chosen.append(int(even[b.argmin()]))
                value.append(float(b.min()))
                row.setdefault("grid value used", {}).setdefault(law, []).append(int(NS[i]))
                row.setdefault("D at the chosen n", {}).setdefault(law, []).append(float(D[name][l, c, i]))
            row.setdefault("min_n D", {})[law] = best.tolist()
            row.setdefault("n of the minimum", {})[law] = at.tolist()
            row.setdefault("n that minimizes the guaranteed error", {})[law] = chosen
            row.setdefault("guaranteed error at that n", {})[law] = value
            fit = lambda y: float(np.polyfit(np.log(KAPPAS), np.log(y), 1)[0])
            row.setdefault("exponent of min_n D", {})[law] = fit(best)
            row.setdefault("exponent of D at the chosen n", {})[law] = fit(row["D at the chosen n"][law])
            row.setdefault("exponent of the guaranteed error", {})[law] = fit(value)
            row.setdefault("largest D / guaranteed error", {})[law] = float((D[name][l] / Bnd[name][l]).max())
            row.setdefault("D at the chosen n / min_n D", {})[law] = (np.array(row["D at the chosen n"][law]) / best).tolist()
        p2[name] = row
    p4 = part4(A2)
    a, b = p2["A"], p2["B"]
    within = lambda x, y, tol: abs(x - y) <= tol
    gain_b = np.array(b["min_n D"]["none"]) / np.array(b["min_n D"]["cycle"])
    p2["B"]["min_n D, none over cycle"] = gain_b.tolist()
    q2 = p3["static error, n = 36"]["|q| = 2"]
    rules = {
        "S1 no violation": all(v["violations"] == 0 for v in p1.values()),
        "S2 exponents, error A": within(a["exponent of min_n D"]["none"], 1, 0.10) and within(a["exponent of min_n D"]["uniform"], 4 / 3, 0.10)
        and within(a["exponent of min_n D"]["cycle"], 2, 0.15),
        "S3 small gain, error B": bool(gain_b.max() < 2) and max(b["exponent of min_n D"].values()) < 1,
        "S4 step number from the bound": all(max(r["D at the chosen n / min_n D"][law]) <= lim for r in (a, b)
                                             for law, lim in (("none", 1.5), ("uniform", 1.5), ("cycle", 3.5)))
        and all(x < y for x, y in zip(a["D at the chosen n"]["cycle"], a["min_n D"]["uniform"])),
        "S5 bound holds": max(max(r["largest D / guaranteed error"].values()) for r in (a, b)) <= 1,
        "S6 turning axis": p3["largest D over theta"]["cycle"] <= 2.2 * uniform and p3["largest cycle / uniform where d < g"] < 1
        and p3["D for theta = 0"]["cycle"] < uniform / 10,
        "S7 charge 2": q2["cycle, M = 3"] < q2["uniform"] / 10 and q2["cycle, M = 2"] >= q2["uniform"]}
    save_json(RESULTS / "e41_phase_cycles.json", {"rules": {k: bool(v) for k, v in rules.items()}, "part 1": p1, "part 2": p2,
                                                  "part 3": p3, "part 4": p4})
    np.savez_compressed(RESULTS / "e41_phase_cycles.npz", n=NS, kappa=KAPPAS, D_A=D["A"], D_B=D["B"], bound_A=Bnd["A"], bound_B=Bnd["B"],
                        trotter=trotter, theta=th, D_none=none, D_cycle=cyc)
    (RESULTS / "matlab").mkdir(exist_ok=True)
    half = len(th) // 2
    savemat(RESULTS / "matlab" / "tac_cycles.mat", {
        "n": NS.astype(float), "kappa": KAPPAS, "D_A": D["A"], "D_B": D["B"], "trotter": trotter,
        "min_A": np.array([a["min_n D"][x] for x in LAWS]), "min_B": np.array([b["min_n D"][x] for x in LAWS]),
        "n_A": np.array([a["n that minimizes the guaranteed error"][x] for x in LAWS], float),
        "at_A": np.array([a["D at the chosen n"][x] for x in LAWS]), "at_B": np.array([b["D at the chosen n"][x] for x in LAWS]),
        "theta": np.append(th, 2 * np.pi), "th_none": np.append(none, none[0]),
        "th_alt": np.append(np.roll(none, -half), none[half]), "th_cycle": np.append(cyc, cyc[0]), "th_uniform": uniform})
    for k, v in rules.items():
        print(f"{k}: {'pass' if v else 'FAIL'}")
    print(f"written results/e41_phase_cycles.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
