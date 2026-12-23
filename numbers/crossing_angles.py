"""Angles at which two phase laws have the same error, and the step numbers that minimize the bounds, from the stored arrays.

No simulation is run. Run: python crossing_angles.py from numbers/ (seconds). Writes crossing_angles.json.
"""
import json
from pathlib import Path

import numpy as np

root, out = str(Path(__file__).resolve().parents[1]), Path(__file__).resolve().parent / "crossing_angles.json"
e41 = json.load(open(root + "/results/e41_phase_cycles.json", encoding="utf-8"))
z = np.load(root + "/results/e41_phase_cycles.npz")
w = np.load(root + "/results/e44_phase_order.npz")

# d/g of the static error kappa S^x for the circuit of E38 with n = 32 steps, at the turning angle theta = t pi
sx = np.array([[0, 1], [1, 0]]); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1])


def emb(ops, n=6):
    M = np.eye(1)
    for k in range(n):
        M = np.kron(M, ops.get(k, np.eye(2)))
    return M


def bond(i):
    return (emb({i: sx, i + 1: sx}) + emb({i: sy, i + 1: sy})) / 2


def ex(H, t):
    val, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * t * val)) @ V.conj().T


def osc(A):
    val = np.linalg.eigvalsh(A)
    return (val[-1] - val[0]) / 2


He, Ho, a = bond(0) + bond(2) + bond(4), bond(1) + bond(3), 4 / 32
V0 = ex(Ho, a / 2) @ ex(He, a) @ ex(Ho, a / 2)
G = sum(emb({i: sx}) for i in range(6)) / 2
S = np.real(np.diag(sum(emb({i: sz}) for i in range(6)))) / 2


def dg(t):
    f = np.exp(1j * t * np.pi * S)
    return osc(V0 @ G @ V0.conj().T - f[:, None] * G * f.conj()[None, :]) / osc(G)


lo, hi = 0.2, 0.5
for _ in range(50):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if dg(m) < 1 else (lo, m)
boundary = lo

u = e41["part 3"]["uniform"]
x = z["theta"] / np.pi
N = len(x)
none, cyc = z["D_none"], z["D_cycle"]
alt = np.roll(none, -N // 2)


def cross(f, xx):
    h = len(xx) // 2 + 1
    return [float(xx[i] + (xx[i + 1] - xx[i]) * f[i] / (f[i] - f[i + 1])) for i in range(h - 1) if f[i] * f[i + 1] < 0]


sym, two = w["scan0_0pipi0_offset"], w["scan0_0pi_offset"]
y = 2 * np.arange(len(sym)) / len(sym)


def bounds_A(kappa):
    """Guaranteed errors of E41 (error A) on every integer n, not only the even n of the stored run."""
    A2, T = e41["part 2"]["A_2"], 4
    g, g0, gc, h = (kappa * v for v in e41["part 2"]["A"]["osc K, K_0, K_ch, sum osc i[H_j, K] at kappa = 1"])
    n = np.arange(2, 4001, 1.0)
    ec = 2 * gc + 4 * g * g
    s = n * (2 * g0 + 2 * g * g)
    none_b = A2 / n ** 2 + np.minimum(s + n * (n - 1) / 2 * ec ** 2, 2 * n * g)
    uni_b = A2 / n ** 2 + s
    return {"none": int(n[none_b.argmin()]), "uniform": int(n[uni_b.argmin()])}


j = {"d<g boundary theta/pi": float(boundary),
     "d/g at 0.33 pi": float(dg(0.33)),
     "sup cycle/uniform for |theta| < boundary": float(max(np.interp(boundary, x, cyc), cyc[x <= boundary].max(),
                                                        np.interp(2 - boundary, x, cyc), cyc[x >= 2 - boundary].max()) / u),
     "cycle/uniform at 0.33 pi": float(np.interp(0.33, x, cyc) / u),
     "none = uniform at theta/pi": cross(none - u, x),
     "none = cycle at theta/pi": cross(none - cyc, x),
     "alternating = cycle at theta/pi": cross(alt - cyc, x),
     "time-symmetric = M2 at theta/pi": cross(sym - two, y),
     "integer n minimizing the bound, error A, kappa index 3": bounds_A(float(z["kappa"][3]))}
json.dump(j, open(out, "w", encoding="utf-8"), indent=1)
print(json.dumps(j, indent=1))
