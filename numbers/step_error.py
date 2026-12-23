"""Error of a native step from the reported gate errors, the number of steps that minimizes the bound, and the ideal circuit of E37.

The circuit of E37 with 16 steps is transpiled for a local fake backend with the layout and the gates of ibm_aachen (line 100 to
105), the gates per step are counted, and the calibration stored with the run gives eps_0 = 0.0545. The bound A_2 / n^2 + n eps_0 of
the design example is then evaluated, with A_2 = 86.1 from the commutator bound. The script also computes the second-order responses of
the ideal circuit and their largest fraction of the bounds.

Run: python step_error.py from numbers/ (needs qiskit and qiskit-ibm-runtime, no account, under a minute). Writes step_error.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import e36_ibm_selection_rule as e36
import e37_frame_twirled_selection_rule as e37
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import XXPlusYYGate
from qiskit_ibm_runtime.fake_provider import FakeFez

line = [100, 101, 102, 103, 104, 105]
be = FakeFez()
out = {}
tq = transpile(e37.template(16, "neel"), be, optimization_level=1, initial_layout=line, seed_transpiler=1)
sx = {q: 0 for q in line}; cz = {}
for it in tq.data:
    ph = [tq.find_bit(x).index for x in it.qubits]
    if it.operation.name == "sx": sx[ph[0]] += 1
    if it.operation.name == "cz":
        k = "%d-%d" % tuple(sorted(ph)); cz[k] = cz.get(k, 0) + 1
out["ops16"] = dict(tq.count_ops()); out["sx_per_step_per_qubit"] = {q: v / 16 for q, v in sx.items()}
out["cz_per_step"] = {k: v / 16 for k, v in cz.items()}
for name, inject in (("xy_only", False),):
    qc = QuantumCircuit(6)
    for b in e36.BONDS:
        qc.append(XXPlusYYGate(0.5), list(b))
    t = transpile(qc, be, optimization_level=1, initial_layout=line, seed_transpiler=1)
    out[name] = dict(t.count_ops())
cal = json.load(open(ROOT / "results" / "e37_job_B000-064.json"))["calibration"]
e_cz = sum(v * 2 * cal["cz"][k] * 5 / 4 for k, v in out["cz_per_step"].items())
e_sx = sum(out["sx_per_step_per_qubit"][q] * 2 * cal["sx"][i] * 3 / 2 for i, q in enumerate(line))
out["eps0_cz"], out["eps0_sx"], out["eps0"] = e_cz, e_sx, e_cz + e_sx
# A_2 from the commutator bound (second order, He in the middle), error at osc(O)=1 is 2 ||U - V||
X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]])
def emb(P, i): return np.kron(np.kron(np.eye(2 ** i), P), np.eye(2 ** (5 - i)))
bond = lambda i: (emb(X, i) @ emb(X, i + 1) + emb(Y, i) @ emb(Y, i + 1)) / 2
He = bond(0) + bond(2) + bond(4); Ho = bond(1) + bond(3)
com = lambda a, b: a @ b - b @ a
nrm = lambda a: np.linalg.norm(a, 2)
T = 4
W = T ** 3 * (nrm(com(He, com(He, Ho))) / 12 + nrm(com(Ho, com(Ho, He))) / 24)
W2 = T ** 3 * (nrm(com(Ho, com(Ho, He))) / 12 + nrm(com(He, com(He, Ho))) / 24)
out["A2_candidates"] = [2 * W, 2 * W2]
for A2 in (86.1,):
    for e0 in (out["eps0"], 0.054):
        b = {n: A2 / n ** 2 + n * e0 for n in range(5, 40)}
        n = min(b, key=b.get)
        out[f"bound e0={e0:.6f}"] = dict(n=n, value=b[n], nstar=(2 * A2 / e0) ** (1 / 3), at15=b[15])
# ideal second-order ratios (exact Gaussian average) and largest ideal response over the smaller bound
def sim(n, v, th):
    return e36.simulate(dict(state="neel", basis="z", n=n, s2=v, th=th, eps=0.0, eta=0.0))[0]
ev = {}
frac = []
for n, v in ((8, 0.0), (16, 0.0), (16, 1.6), (16, 6.4)):
    x = {t: sim(n, v, t) for t in (0.0, 0.04, -0.04)}
    ev[(n, v)] = {o: (x[0.04][o] + x[-0.04][o]) / 2 - x[0.0][o] for o in ("L", "ms", "zz")}
    psi = n / 2 + sum((n - m) * math.exp(-v / 2) ** m for m in range(1, n))
    small = min(36 * 0.0016 * psi, n * 0.24)
    for t in (0.04, -0.04):
        for o, osc in (("L", .5), ("ms", 1.), ("zz", 1.)):
            frac.append((abs(x[t][o] - x[0.0][o]) / osc / small, n, v, t, o))
out["ideal_ratio"] = {o: [ev[(16, v)][o] / ev[(16, 0.0)][o] for v in (1.6, 6.4)] for o in ("L", "ms", "zz")}
out["ideal_max_frac"] = max(frac)
x = sim(16, 0.0, 0.0)
out["ideal_n16"] = {o: x[o] for o in ("L", "ms", "zz")}
# first sequence check of the no-control arm: are its phases random?
out["plain_s2=0_phases_all_zero"] = bool(np.all(e36.phases("main", 16, 0.0) == 0) and np.all(e36.phases("main", 8, 0.0) == 0) and np.all(e37.frames(16, "plain") == 0))
S = e37.settings()
out["settings"] = dict(total=len(S), no_random_phase=sum(1 for s in S if s["arm"] == "plain" and s["s2"] == 0),
                       walk_only=sum(1 for s in S if s["arm"] == "plain" and s["s2"] > 0), uniform=sum(1 for s in S if s["arm"] == "twirl"))
json.dump(out, open(Path(__file__).resolve().parent / "step_error.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
