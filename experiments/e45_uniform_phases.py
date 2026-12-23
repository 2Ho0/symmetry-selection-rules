"""E45, the two settings that the paper uses: no control and uniform phases on 24 lines of six qubits.

Run on 2026-12-23 on ibm_aachen and ibm_pittsburgh, on twelve disjoint lines of six qubits per device at the same time, in two jobs per
device, with 128 phase sequences per setting and 64 shots per sequence. The run had 18 settings. This repository holds the counts
without phases and with independent uniform phases after n = 8 and 16 steps. The other settings (cycles of phases, randomized
compiling, phase ramps and an injected rotation) will be reported separately.

Circuit. The qubits 1, 3, 5 of a line start in |1>. Step k applies the XY layer of E37, exp(-i A (XX + YY) / 2) with A = 0.25 on the
bonds (0,1), (2,3), (4,5) and then on (1,2), (3,4), between two virtual rotations of all qubits, R(psi_k) XY R(-psi_k). Without control
psi_k = 0, with uniform phases the psi_k are independent and uniform on [0, 2 pi). Within groups of n sequences the phase of every step
is shifted by 0 or pi after a Hadamard matrix, which leaves it uniform. Lines have their own draws. Each bond is
(V_lo x V_up) CZ (Rx(A) x Rx(A)) CZ (V_lo x V_up)^+, where V_lo = Rx(-pi/2) and V_up, a rotation by 120 degrees about (1, 1, 1), take one
sx pulse each. A step uses 40 sx and 10 CZ in both settings, which differ only in the angles of the virtual rz rotations.

Statistics. The unit is the line. The error of the staggered magnetization m_s is the absolute deviation of the mean over the 128
sequences of a line from the value of the ideal circuit, 0.2208 for n = 8 and -0.6854 for n = 16. Differences between the settings are
taken line by line and tested over the twelve lines of a device with t intervals.

Rules. The comparison of the errors of m_s had no decision rule. One rule of the run, fixed before it, concerned these two settings:
G0, the leakage after 16 steps is lower with uniform phases, L(none) - L(U) > 0 with a one-sided 95% t bound over the lines. It was met
on both devices. A line would have been left out if its leakage with randomized compiling after 8 steps had exceeded 0.5, which did
not happen.

Modes
  python e45_uniform_phases.py          statistics from the stored counts, writes results/e45_uniform_phases.json (numpy, scipy)
  python e45_uniform_phases.py check    builds the circuits of all lines (qiskit) and compares their probabilities with those of
                                        the ideal circuit, for the sequences 0, 1, 29, 70 and 127
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e36_ibm_selection_rule as e36  # noqa: E402
from e36_ibm_selection_rule import A, BONDS, N, PC, RESULTS, ZV, step_unitaries  # noqa: E402

SEED, M_INST, SHOTS = 45, 128, 64
BACKENDS = ("ibm_aachen", "ibm_pittsburgh")
SETTINGS = [(law, n) for n in (8, 16) for law in ("none", "U")]
MS_IDEAL = {8: 0.2208, 16: -0.6854}
D, PI = 2 ** N, np.pi
EVEN, ODD = BONDS[:3], BONDS[3:]
SZ = N // 2 - PC                                                  # total S^z of the outcomes
MS = (ZV * (-1.0) ** np.arange(N)).mean(1)                        # staggered magnetization of the outcomes


# ----------------------------------------------------------------------------------------------- phases and circuits


def frames(law, n, line):
    """Virtual phases psi_k (sequences, steps) of one line (index 0..11)."""
    from scipy.linalg import hadamard

    if law == "none":
        return np.zeros((M_INST, n))
    base = np.random.default_rng([SEED, line, n, 1]).uniform(0, 2 * PI, (M_INST // n, n))
    sign = PI * (hadamard(n) < 0)
    return (base[:, None] + sign[None]).reshape(M_INST, n)


I2 = np.eye(2, dtype=complex)
PX = np.array([[0, 1], [1, 0]], complex)
PZ = np.diag([1.0, -1.0]).astype(complex)


def rx(t):
    return np.array([[np.cos(t / 2), -1j * np.sin(t / 2)], [-1j * np.sin(t / 2), np.cos(t / 2)]])


def one_sx(v):
    """(a, c) with v = Rz(c) SX Rz(a) up to a phase, for |v_00| = |v_01|."""
    a = np.angle(1j * v[0, 1] / v[0, 0])
    return float(a), float(np.angle(v[1, 1] / v[0, 0]) - a)


def two_sx(v):
    """(a, b, c) with v = Rz(c) SX Rz(b) SX Rz(a) up to a phase, for a matrix without zeros."""
    th = 2 * np.arctan2(abs(v[1, 0]), abs(v[0, 0]))
    return float(np.angle(-v[0, 1] / v[0, 0])), float(th + PI), float(np.angle(v[1, 0] / v[0, 0]) + PI)


_n = (PX + np.array([[0, -1j], [1j, 0]]) + PZ) / np.sqrt(3)
V = {"lo": rx(-PI / 2), "up": np.cos(PI / 3) * I2 - 1j * np.sin(PI / 3) * _n}
ROLE = {0: {}, 1: {}}                                             # parity of the bond layer -> {qubit: role}
for _p, _bonds in enumerate((EVEN, ODD)):
    for _i, _j in _bonds:
        ROLE[_p][_i], ROLE[_p][_j] = "lo", "up"
LAST = {q: (1 if q in ROLE[1] else 0) for q in range(N)}          # parity of the last bond of every qubit in a step


def program(n):
    """Pulse program of one line: ("u", kind, step, {qubit: basis changes}) and ("cz", bonds)."""
    pre = [{q: V[r].conj().T for q, r in ROLE[p].items()} for p in (0, 1)]
    post = [{q: V[r] for q, r in ROLE[p].items()} for p in (0, 1)]
    out = []
    for k in range(n):
        out.append(("u", "start" if k == 0 else "border", k,
                    {q: ((pre[0][q] @ (PX if q % 2 else I2),) if k == 0 else (post[LAST[q]][q], pre[0][q])) for q in range(N)}))
        out.append(("cz", EVEN))
        out.append(("u", "mid", k, {q: (rx(A),) for q in range(N)}))
        out.append(("cz", EVEN))
        out.append(("u", "swap", k, {q: (post[0][q], pre[1][q]) for q in ROLE[1]}))
        out.append(("cz", ODD))
        out.append(("u", "mid", k, {q: (rx(A),) for q in ROLE[1]}))
        out.append(("cz", ODD))
    out.append(("u", "end", n, {q: (post[LAST[q]][q],) for q in range(N)}))
    return out


def natural_angles(kind, mats):
    """[angles of the virtual rotations before each sx] and the rotation after the last sx, without phases."""
    if kind == "mid":
        a, b, c = two_sx(mats[0])
        return [a, b], c
    pairs = [one_sx(m) for m in mats]
    if len(pairs) == 1:
        return [pairs[0][0]], pairs[0][1]
    return [pairs[0][0], pairs[1][0] + pairs[0][1]], pairs[1][1]


def template(n, lines, num_qubits):
    """Circuit on all lines (rz, sx, cz, measure) with the parameters w<line>[k] = psi_{k-1} - psi_k."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector

    cr = [ClassicalRegister(N, f"c{i}") for i in range(len(lines))]
    qc = QuantumCircuit(QuantumRegister(num_qubits, "q"), *cr)
    w = [ParameterVector(f"w{i}", n) for i in range(len(lines))]
    carry = np.zeros((len(lines), N))
    for x in program(n):
        for i, line in enumerate(lines):
            if x[0] == "cz":
                for u, v in x[1]:
                    qc.cz(line[u], line[v])
                continue
            _, kind, k, mats = x
            for q, m in mats.items():
                before, after = natural_angles(kind, m)
                for j, ang in enumerate(before):
                    ang += carry[i, q] if j == 0 else 0.0
                    if kind == "border" and j == 1:
                        ang = w[i][k] + ang
                    qc.rz(ang, line[q])
                    qc.sx(line[q])
                carry[i, q] = after
    qc.barrier([q for line in lines for q in line])
    for i, line in enumerate(lines):
        for q in range(N):
            qc.measure(line[q], cr[i][q])
    return qc


def bind_values(circ, law, n, n_lines):
    """Parameter array (sequences, parameters) in the order of circ.parameters."""
    psi, cols = [frames(law, n, i) for i in range(n_lines)], []
    for p in circ.parameters:
        i, k = p.name[1:-1].split("[")
        cols.append(psi[int(i)][:, int(k) - 1] - psi[int(i)][:, int(k)])
    return np.stack(cols, 1)


def ideal_probs(law, n, line):
    """z probabilities (sequences, 2^N) of the ideal circuit, written without the pulse program."""
    xy = np.eye(D, dtype=complex)
    for g in step_unitaries(0.0, 0.0):
        xy = g @ xy
    st = np.zeros((M_INST, D), complex)
    st[:, e36.NEEL] = 1
    psi = frames(law, n, line)
    for k in range(n):
        ph = np.exp(-1j * psi[:, k, None] * SZ)
        st = ((st * ph.conj()) @ xy.T) * ph
    return np.abs(st) ** 2


def circuit_probs(circ, values, lines):
    """Probabilities (lines, sequences, 2^N) of a circuit with bound values, line by line. Fails if a gate leaves the lines."""
    where = {p: (i, q) for i, line in enumerate(lines) for q, p in enumerate(line)}
    par = {p: j for j, p in enumerate(circ.parameters)}
    index = {q: i for i, q in enumerate(circ.qubits)}
    st = np.zeros((len(lines), len(values), D), complex)
    st[..., 0] = 1
    bit = [((np.arange(D) >> q) & 1).astype(bool) for q in range(N)]
    for it in circ.data:
        name, op = it.operation.name, it.operation
        pos = [where[index[q]] for q in it.qubits]
        if name == "barrier":
            continue
        i, q = pos[0]
        if name == "measure":
            assert circ.find_bit(it.clbits[0]).registers == [(circ.cregs[i], q)], "measure map"
        elif name == "rz":
            a = op.params[0]
            if hasattr(a, "parameters") and a.parameters:
                (p,) = a.parameters
                a = float(a.bind({p: 0.0})) + values[:, par[p]]
            st[i] *= np.exp(0.5j * np.asarray(a, float).reshape(-1, 1) * np.where(bit[q], 1, -1))
        elif name == "sx":
            st[i] = (1 + 1j) / 2 * st[i] + (1 - 1j) / 2 * st[i][:, np.arange(D) ^ (1 << q)]
        elif name == "cz":
            i2, q2 = pos[1]
            assert i == i2 and abs(q - q2) == 1, "CZ off the bonds of a line"
            st[i] *= np.where(bit[q] & bit[q2], -1, 1)
        else:
            raise ValueError(f"gate {name}")
    return np.abs(st) ** 2


def check(inst=(0, 1, 29, 70, 127)):
    """Largest difference between the probabilities of the circuits and of the ideal circuit."""
    for name in BACKENDS:
        lines, worst = json.loads((RESULTS / f"e45_run_{name}.json").read_text())["lines"], 0.0
        for n in (8, 16):
            qc = template(n, lines, 156)
            ops = qc.count_ops()
            assert (ops["sx"], ops["cz"]) == (40 * n * len(lines), 10 * n * len(lines))
            for law in ("none", "U"):
                p = circuit_probs(qc, bind_values(qc, law, n, len(lines))[list(inst)], lines)
                for i in range(len(lines)):
                    q = ideal_probs(law, n, i)
                    assert abs((q @ MS).mean() - MS_IDEAL[n]) < 5e-5 and q[:, SZ != 0].max() < 1e-12
                    worst = max(worst, float(np.abs(p[i] - q[list(inst)]).max()))
        print(f"{name}: largest difference of a probability {worst:.1e}", "pass" if worst < 1e-9 else "FAIL")


# ----------------------------------------------------------------------------------------------- statistics


def tstat(v):
    from scipy.stats import t

    v = np.asarray(v, float)
    k, m = len(v), float(np.mean(v))
    se = float(np.std(v, ddof=1) / np.sqrt(k))
    return dict(mean=m, se=se, CI95=[m - t.ppf(0.975, k - 1) * se, m + t.ppf(0.975, k - 1) * se],
                LCB95=m - t.ppf(0.95, k - 1) * se, lines=np.round(v, 5).tolist())


def analyse():
    out = {}
    for name in BACKENDS:
        z = np.load(RESULTS / f"e45_uniform_phases_{name}.npz")
        counts = dict(zip([str(k) for k in z["settings"]], z["counts"]))
        assert set(counts) == {f"{law}|{n}" for law, n in SETTINGS}
        assert all(c.shape == (12, M_INST, D) and (c.sum(-1) == SHOTS).all() for c in counts.values())
        p = {k: c / SHOTS for k, c in counts.items()}
        leak = {k: v[..., SZ != 0].sum(-1).mean(1) for k, v in p.items()}
        err = {k: np.abs((v @ MS).mean(1) - MS_IDEAL[int(k.split("|")[1])]) for k, v in p.items()}
        out[name] = dict(ms_error={k: tstat(v) for k, v in err.items()}, leakage={k: tstat(v) for k, v in leak.items()},
                         ms_error_difference={f"none-U|{n}": tstat(err[f"none|{n}"] - err[f"U|{n}"]) for n in (8, 16)},
                         leakage_difference={f"none-U|{n}": tstat(leak[f"none|{n}"] - leak[f"U|{n}"]) for n in (8, 16)})
        out[name]["G0"] = bool(out[name]["leakage_difference"]["none-U|16"]["LCB95"] > 0)
        a, b, d = (out[name][x][y] for x, y in (("ms_error", "none|16"), ("ms_error", "U|16"), ("ms_error_difference", "none-U|16")))
        print(f"{name}: error of m_s after 16 steps {a['mean']:.3f} without control, {b['mean']:.3f} with uniform phases, difference "
              f"{d['mean']:.3f} [{d['CI95'][0]:.3f}, {d['CI95'][1]:.3f}], lower on {sum(x > 0 for x in d['lines'])} of 12 lines, "
              f"G0 {'met' if out[name]['G0'] else 'not met'}")
    (RESULTS / "e45_uniform_phases.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    check() if "check" in sys.argv[1:] else analyse()
