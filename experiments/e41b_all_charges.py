"""E41b: the cycle bound without a condition on the charges of the error

Theorem C (b) of E41 assumes errors K_k with charges |q| < M. The proof uses this only once, for the first-order terms of a
cycle that the phases 2 pi (r - 1)/M cancel. If K_k has parts whose charge is a nonzero multiple of M, these terms do not
cancel, the random offset still removes their first-order effect, and they enter through the square of the first-order sum.

Theorem C (b*). U_k unitary and symmetric, Phi_k = exp(-i [K_k, .]) U_k with any Hermitian K_k, osc(K_k) <= g,
  osc(P_0 K_k) <= g_0, osc(sum of P_q K_k over the charges q divisible by M, q = 0 included) <= g_M, and
  osc(U_{k+1}(K_k) - K_{k+1}) <= d. Then
    |expected output - intended output| <= n osc(O) [2 g_0 + (M^2 - 1) g d / 3 + 2 M (g_M + M d / 4)^2 + (4/3) M^2 g^3].
  For |q| < M, g_M = g_0 and this is (b).

Instances: (qubits, M) = (2, 2), (3, 2), (3, 3), the cases in which a nonzero charge is divisible by M, four cycles, errors
  that are static or change from step to step, the part with charges divisible by M scaled by 0.1, 1 or 10, 48 trials per case
  and seed, eight seeds. The bound (a) holds for these errors as well and is tested on the same instances. Norms from below,
  repeated with more iterations if the ratio to the bound exceeds 0.95, as in E41.
Rule, fixed before the run: no violation of (b*), for single cycles and for whole sequences. Then the theorem is stated without
  the condition on the charges. With a violation that persists for converged norms, the paper keeps |q| < M.
Not run before: this family of errors. The case |q| < M is covered by E41 (8640 tests).
Run: python e41b_all_charges.py from experiments/ (less than a minute with eight processes).
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as sl

import e38_frame_design as e38
from common import RESULTS, save_json
from e41_phase_cycles import CONVERGED, FULL, QUICK, norm_from_below, sequence_error

SEEDS = range(4201, 4209)
CASES = ((2, 2), (3, 2), (3, 3))


def bracket(M, g, g0, gM, d):
    return 2 * g0 + (M * M - 1) * g * d / 3 + 2 * M * (gM + M * d / 4) ** 2 + 4 / 3 * M * M * g ** 3


def run(seed, trials=48, cycles=4):
    rng, rng2 = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    out = {}
    for n_q, M in CASES:
        s = e38.Charges(n_q)
        qop = (s.sz[:, None] - s.sz[None, :]).round().astype(int)
        n = cycles * M
        for _ in range(trials):
            size = 10 ** rng.uniform(-2.5, -0.6)
            weight0, weightM = rng.choice([0, 0.1, 1.0]), rng.choice([0.1, 1.0, 10.0])
            drift, turn = rng.choice([0, 0.05, 0.5, 2.0]), rng.choice([0, 0.02, 0.2, 1.0])
            H = np.where(qop == 0, e38.random_hermitian(rng, s.d), 0)
            V = sl.expm(-1j * turn * H / max(e38.osc(H), 1e-9))
            U = [e38.unitary_map(V)] * n

            def draw():
                K = e38.random_hermitian(rng, s.d)
                return np.where(qop == 0, weight0, np.where(qop % M == 0, weightM, 1.0)) * K

            base, Ks = draw(), []
            for _ in range(n):
                K = base + drift * draw()
                Ks.append(K / e38.osc(K) * size)
            Phi = [e38.unitary_map(sl.expm(-1j * K)) @ u for K, u in zip(Ks, U)]
            g = max(map(e38.osc, Ks))
            g0 = max(e38.osc(np.where(qop == 0, K, 0)) for K in Ks)
            gM = max(e38.osc(np.where(qop % M == 0, K, 0)) for K in Ks)
            d = max(e38.osc(V @ Ks[k] @ V.conj().T - Ks[k + 1]) for k in range(n - 1))

            def bracket_a(r, effort):
                sym = [np.where(s.Q == 0, p, 0) for p in Phi]
                e0 = max(norm_from_below(r, p - u, s.d, *effort) for p, u in zip(sym, U))
                ec = max(norm_from_below(r, p - q, s.d, *effort) for p, q in zip(Phi, sym))
                return e0 + (M - 1) * ec ** 2 / 2

            err = sequence_error(rng, s, M, U, Phi)
            for key, bound in (("(b*)", lambda r, effort: bracket(M, g, g0, gM, d)), ("(a)", bracket_a)):
                o = out.setdefault(f"N = {n_q}, M = {M}, {key}", {"tests": 0, "violations": 0, "repeated": 0,
                                                                 "max cycle / bound": 0.0, "max sequence / bound": 0.0})
                b, (worst, total) = bound(rng, QUICK), err
                for effort, limit in ((CONVERGED, 0.95), (FULL, 1.0)):
                    if max(worst / M, total / n) > limit * b:
                        o["repeated"] += effort is CONVERGED
                        b, (worst, total) = bound(rng2, effort), sequence_error(rng2, s, M, U, Phi, effort)
                o["tests"] += 2
                o["violations"] += int(worst > M * b * (1 + 1e-6) + 1e-11) + int(total > n * b * (1 + 1e-6) + 1e-11)
                o["max cycle / bound"] = max(o["max cycle / bound"], worst / (M * b))
                o["max sequence / bound"] = max(o["max sequence / bound"], total / (n * b))
    return out


if __name__ == "__main__":
    start = time.time()
    with ProcessPoolExecutor(8) as pool:
        parts = list(pool.map(run, SEEDS))
    total = {}
    for part in parts:
        for key, o in part.items():
            t = total.setdefault(key, dict.fromkeys(o, 0))
            for name, value in o.items():
                t[name] = max(t[name], value) if name.startswith("max") else t[name] + value
    for key, o in total.items():
        print(key, o)
    b = [o for key, o in total.items() if "(b*)" in key]
    result = {"cases": total, "tests of (b*)": sum(o["tests"] for o in b), "violations of (b*)": sum(o["violations"] for o in b),
              "largest ratio of (b*)": max(max(o["max cycle / bound"], o["max sequence / bound"]) for o in b),
              "seeds": [SEEDS.start, SEEDS.stop - 1]}
    print("rule passed:", result["violations of (b*)"] == 0)
    save_json(RESULTS / "e41b_all_charges.json", result)
    print(f"{time.time() - start:.0f} s")
