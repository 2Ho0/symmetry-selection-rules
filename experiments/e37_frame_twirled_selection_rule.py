"""E37 (the hardware run of the paper): the U(1) selection rule on a superconducting processor after the native step is
made symmetric by a virtual-frame twirl.

Status: drafted 2026-12-17, secondary rules T4b, T6, T7 and B added 2026-12-18, recorded in version control on 2026-12-19
before the first job.

Why. In E36 (ibm_aachen) the native Trotter step broke U(1) strongly: the leakage L0 fell from
0.71 to 0.36 (n = 16) when random global phases were added, which a symmetric native channel cannot do (Lemma 2),
and the first-order response of L to a charge-1 injection was 7.8 times the second-order one, so H1a failed and
H2-H4 could not be tested. The fall of L0 itself shows that the native errors follow the virtual frame. An
exploratory simulation showed that a coherent phase error of 0.02 rad at each CZ, which is
symmetric where it acts, already breaks H1a, because the XY gate is built from CZ and basis changes.

Question. Does a virtual-frame twirl of the XY layer, which adds no pulse, remove the native charge-breaking part
of the step on hardware, so that (i) the leakage shows no first-order response to a charge-1 injection (Theorem 2),
(ii) the native sector changes no longer depend on the engineered dephasing (Lemma 2), and then (iii) collective
dephasing suppresses the second-order response (Theorems 4 and 6), while (iv) a symmetric imperfection is not
suppressed (Corollary 6.1)? Secondary questions: does the suppression follow the predicted curve in s2 (T4b), does it
carry over to the charge-0 observables ms and zz (T6), do engineered dephasing and the twirl lower the error of ms
against the ideal circuit and not only the leakage (T7), and do the bounds hold on hardware, and how tight are they (B)?
Prior work. Random global Sz rotations between Trotter steps were proposed by Tran et al. (PRX Quantum 2, 010323, 2021)
and run on trapped ions by Nguyen et al. (PRX Quantum 3, 020324, 2022), who found no significant reduction of the leakage and
attributed this to noise without correlation in time (this sentence was corrected for the publication). T7 tests whether the
error of an observable falls on this device.

Circuit (N = 6 qubits on a line). Initial state Neel (qubits 1, 3, 5 in |1>) or the tilted product state of E36.
After the preparation, Rz(psi_0) on every qubit. Step k = 0..n-1:
  1. XY layer on bonds (0,1), (2,3), (4,5), then (1,2), (3,4): XXPlusYYGate(2 a), a = 0.25 (1 + eps).
  2. R(theta, psi_k) on every qubit, exp(-i theta (cos psi_k X + sin psi_k Y) / 2).
  3. Rz(w_k) on every qubit, w_k = phi_k - psi_k + psi_{k+1}, with psi_n = 0.
Moving the frames through the circuit, step k equals Rz(phi_k) Rx(theta) [Rz(-psi_k) XY Rz(psi_k)], so the ideal
circuit is the E36 circuit for every psi (Rz on every qubit commutes with XY). An error of the XY layer that follows
the virtual frame is conjugated by Rz(psi_k), and averaging over psi_k removes its parts of nonzero charge. The
injection R and the engineered phases phi_k are outside the frame and act as in E36. The errors of the injection
pulses themselves are not twirled.
Arms: "plain", psi = 0 (the same template and pulses), and "twirl". Twirl frames: for each n, 32 base sequences
psi_k ~ Uniform[0, 2 pi), independent per step (seed [37, n]), each used four times with every psi_k shifted by
j pi / 2, j = 0..3 (instances 4 g + j). Within a group the shifts cancel every first-order term of charge q != 0 mod 4
exactly. phi_k ~ Normal(0, s2), the E36 phases (seed 36), one draw per instance. Settings with equal n share psi and
phi instance by instance, so they are paired.
Settings (23), 128 instances each, 64 shots per instance (8192 per setting):
  both arms: Neel n = 8, s2 = 0, theta in {0, +-2 theta1} (H1a); tilt n = 8, s2 = 0, theta = +-theta1 (H1b);
             Neel n = 16, theta = 0, s2 in {0, 6.4} (S5).
  twirl arm only: Neel n = 16, s2 in {0, 6.4}, theta = +-2 theta1 (H2); Neel n = 16, s2 in {0, 6.4}, eps = 0.15 (H3);
                  Neel n = 16, s2 = 1.6, theta in {0, +-2 theta1} (T4b).
  theta1 = 0.02. Measurement in the z basis. H2 uses 2 theta1 (E36 used theta1) so that its denominator stays resolved
  when L0 is near 0.4: the symmetric noise model of E36 (CAL_DEFAULT) gives D_even(0) = 0.17 at 2 theta1 against
  0.056 at theta1, and the ideal circuit 0.32 against 0.106.
Statistics: per instance the observables of E36 (L, the probability outside the initial sector, and ms); every
statistic is a mean over the 128 instances, and its interval comes from resampling the 32 groups of four (4000
resamples, seed 37, percentile intervals). UCB95 and LCB95 are one-sided 95% bounds, CI95 two-sided.
UCB95_abs is the 95% quantile of the absolute resampled value.

Rules, twirl arm (the tests):
  T1 (selection rule): Neel n = 8: UCB95_abs(D_odd(2 theta1)) <= 0.25 D_even(2 theta1) and LCB95(D_even(2 theta1)) > 0,
     with D_odd = [L(+) - L(-)] / 2 and D_even = [L(+) + L(-)] / 2 - L(0) (the E36 H1a rule).
  T2 (positive control): tilt n = 8: CI95 of D_odd(theta1) of L excludes 0.
  The selection rule is supported on hardware, under the twirl, if T1 and T2 hold.
  T3 (native breaking removed): S5 = L0(n = 16, s2 = 0) - L0(n = 16, s2 = 6.4), UCB95_abs(S5_twirl) <= 0.05.
  T4 (Zeno suppression of a charge-1 imperfection, n = 16): R(6.4) = D_even(6.4) / D_even(0) at 2 theta1.
     Supported if UCB95(R(6.4)) <= 0.5 and CI95 of D_even(0) excludes 0. Prediction 0.136 (ideal circuit, exact average over
     phases; 0.134 with the 128 phase draws used here) and 0.135 (symmetric noise model of E36); the gate-level
     predictions are in results/e37_predictions.json.
  T5 (a symmetric imperfection is not protected, n = 16, observable ms): R_eps(6.4) = D_eps(6.4) / D_eps(0), with
     D_eps = ms(eps1) - ms(0). Supported if CI95 of R_eps(6.4) lies in [0.6, 1.4], LCB95(R_eps(6.4) - R(6.4)) >= 0.5,
     and CI95 of D_eps(0) and of D_even(0) excludes 0. Ideal prediction 1 exactly.
  T4 and T5 are claimed only if T1 holds; otherwise they are reported and not claimed.
Secondary rules, twirl arm (claimed only if T1 holds; reported whatever the outcome):
  T4b (Zeno curve): R(1.6) = D_even(1.6) / D_even(0) of L at 2 theta1, n = 16. Supported if LCB95(D_even(0) -
     D_even(1.6)) > 0, |R(1.6) - 0.256| <= 0.1 + 2 SE (SE the bootstrap standard deviation of R(1.6); 0.256 is the
     ideal value with the phase draws used here, 0.2558), and CI95 of D_even(0) excludes 0. Reported: R(1.6) - R(6.4)
     with its interval. At 8192 shots per setting SE is about 0.05-0.11, so this rule checks the suppression at
     s2 = 1.6 and agreement with the curve only within about +-0.2 to +-0.3. A first version also required
     LCB95(R(1.6) - R(6.4)) > 0; its power was 0.28-0.54 (--power 100, before any hardware run), so it is reported only.
  T6 (charge-0 observables): the T4 rule applied to ms, R_ms(6.4) = D_even^ms(6.4) / D_even^ms(0). Supported if
     UCB95(R_ms(6.4)) <= 0.5 and CI95 of D_even^ms(0) excludes 0. R_zz(6.4) is reported. Ideal 0.121 (ms), 0.101 (zz).
  B (bounds): for every twirl Neel setting with theta != 0 (n = 8, s2 = 0; n = 16, s2 in {0, 1.6, 6.4}), each sign,
     and O in {L, ms, zz}: UCB95_abs(Delta) <= the symmetry-resolved bound of E36 (bounds(), discrete Theorem 4 with
     c_1 = exp(-s2 / 2)), Delta = O(theta) - O(0) at the same s2. Supported if all 24 comparisons hold. Reported:
     the generic bound, and the tightness |Delta| / min(resolved, generic) of every comparison. The resolved bound
     exceeds the generic one, and exceeds osc(O), when s2 = 0 (3.69 against 1.92 for L, n = 16): it is informative
     only with dephasing (0.249 for L at s2 = 6.4).
Secondary rule, both arms (claimed only if P2 detects native breaking):
  T7 (accuracy): e(arm, s2) = mean ms - ms_ideal at n = 16, theta = 0, with ms_ideal = -0.6854 (independent of s2
     and of the frames). Gains are differences of |e|. Supported if LCB95(|e_plain(0)| - |e_plain(6.4)|) > 0 and
     LCB95(|e_plain(0)| - |e_twirl(0)|) > 0. Reported: every e and |e_twirl(0)| - |e_plain(6.4)| and |e_twirl(0)| -
     |e_twirl(6.4)| (both predicted near 0, since the dephasing removes the same native part that the twirl removes,
     and nothing else at theta = 0). E36 (exploratory, not preregistered): e fell from +0.597 to +0.302 between s2 = 0
     and 6.4.
Rules, plain arm (the control, the same pulses without frames):
  P1: the T1 rule applied to the plain arm. Prediction from E36: fails.
  P2: S5_plain is called detected if CI95 excludes 0. Prediction from E36: detected.
  The twirl is said to remove the native breaking if P2 detects it and T3 holds.
Reported whatever the outcome: every statistic above for both arms, L0 of every theta = 0 setting, the spread of
D_odd between instances and between groups, and the plain-arm L0 next to the E36 values (descriptive: E36 used
another compilation, 39 against 48 sx per step, and ran on another calibration).
Statements allowed if T1 and T2 hold: on ibm_aachen, after the frame twirl, the leakage shows no first-order response
to a charge-1 injection within the bound, and its second-order response is resolved. Not allowed in any case: that
the processor itself is U(1) symmetric, or that the twirl symmetrizes the injection pulses.

Predictions (P3): results/e37_predictions.json from --predict, written before the run: the ideal circuit
and an exact density-matrix simulation of the transpiled templates on the best FakeFez line by the E36 rule (FakeFez
gate noise, readout error of the line applied classically) without and with one coherent error added after every gate of a type: a phase of 0.05 rad on
both qubits after each CZ ("czz", close to the E36 pattern), an over-rotation of 0.02 rad after each sx ("sx"), and a
conditional phase of 0.05 rad on each CZ ("cphase"). Power (--power 100): pass rates of every rule on multinomial counts
drawn from those simulations (every instance simulated, so the spread of frames and phases is included):
  model    T1    T2    T3    T4    T5    T4b   T6    T7    B     P1    P2
  gate     0.99  1.00  1.00  1.00  1.00  1.00  1.00  0.01  1.00  1.00  0.07
  czz      0.86  1.00  1.00  0.92  0.82  0.99  0.87  1.00  1.00  0.00  1.00
  sx       1.00  1.00  1.00  1.00  1.00  1.00  1.00  0.98  1.00  0.99  1.00
  cphase   0.93  1.00  1.00  1.00  0.99  1.00  0.96  1.00  1.00  0.00  1.00
  P2 under the gate model (S5 = 0) is a false detection rate, 0.07 in 100 runs against a nominal 0.05 (0.10 in the
  run before the three T4b settings were added, whose draws differ): the percentile bootstrap over 32 groups is
  somewhat narrow, so P2 and the two-sided rules are read with that in mind. T7 under the gate model (no native
  breaking, gain 0) is likewise a false pass rate, 0.01.
Checks before any submission: P1, each template has 10 n CZ gates, no swap, gates only on the line, only rz, sx, x,
cz and measure, and every frame parameter kept after transpilation; P2b, transpiled circuits bound with twirl frames
against the numpy model of the ideal circuit, largest probability difference <= 1e-9.

Device. ibm_aachen, line [100, ..., 105] (the E36 line) if each of its CZ errors is below 0.01 at submission, else the
best 6-qubit line by the E36 score. Optimization level 1, seed_transpiler 1. Sampler options set explicitly: no
dynamical decoupling, no server-side twirling, qubits reset between shots, classified readout, max_execution_time
120 s per job, default rep_delay. Execution: one job per block of 64 instances (16 groups) with all 23 settings, that
is 1472 bound circuits of 64 shots; the pub order is a fixed permutation (seed [37, first instance]), stored with the
job and checked when the counts are decoded; the first block runs alone (the first --submit stops after one job) and
its usage is checked before the second. A block refused with error 6073 is split in halves down to 8
instances. Estimated QPU time about 60 s.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e36_ibm_selection_rule as e36  # noqa: E402
from e36_ibm_selection_rule import (  # noqa: E402
    A, BONDS, EPS1, M_INST, N, THETA1, TILT, apply_readout, best_line, calibration_of, configure, observables, phases,
    pure_probs, safe, service)

ROOT, RESULTS = e36.ROOT, e36.RESULTS
CACHE = RESULTS / "e37_parts"  # simulation caches, not committed
SEED = 37
BACKEND = "ibm_aachen"
E36_LINE = [100, 101, 102, 103, 104, 105]
S2 = (0.0, 6.4)
S2_MID = 1.6  # the intermediate dephasing of the Zeno curve (T4b), twirl arm only
R_MID_PRED = 0.256  # ideal R(S2_MID) with the phase draws used here (0.2558)
MS_IDEAL_16 = -0.6854  # ideal ms of the Neel state after 16 steps, theta = 0 (independent of s2 and of the frames)
ARMS = ("plain", "twirl")
UNIT = 64
GROUP = 4
BLOCK = 64
MIN_BLOCK = 8
CAP = 120
TEMPLATES = ((8, "neel"), (8, "tilt"), (16, "neel"))
MODELS = {"gate": None, "czz": ("czz", 0.05), "sx": ("sx", 0.02), "cphase": ("cphase", 0.05)}


# ----------------------------------------------------------------------------------------------- design


def settings():
    out = []

    def add(arm, test, state, n, s2, th=0.0, eps=0.0):
        out.append(dict(key=(arm, state, n, s2, th, eps), arm=arm, test=test, tpl="main", state=state, basis="z",
                        n=n, s2=s2, th=th, eps=eps, eta=0.0))

    for arm in ARMS:
        for th in (0.0, 2 * THETA1, -2 * THETA1):
            add(arm, "H1a", "neel", 8, 0.0, th)
        for th in (THETA1, -THETA1):
            add(arm, "H1b", "tilt", 8, 0.0, th)
        for s2 in S2:
            add(arm, "S5", "neel", 16, s2)
    for s2 in S2:
        for th in (2 * THETA1, -2 * THETA1):
            add("twirl", "H2", "neel", 16, s2, th)
        add("twirl", "H3", "neel", 16, s2, eps=EPS1)
    for th in (0.0, 2 * THETA1, -2 * THETA1):
        add("twirl", "T4b", "neel", 16, S2_MID, th)
    return out


def kstr(s):
    return str(s["key"])


def frames(n, arm):
    """Twirl frames (M_INST, n): 32 base sequences, each shifted by j pi / 2 for instances 4 g + j. Zero for plain."""
    if arm == "plain":
        return np.zeros((M_INST, n))
    base = np.random.default_rng([SEED, n]).uniform(0.0, 2 * np.pi, (M_INST // GROUP, n))
    return (base[:, None, :] + (2 * np.pi / GROUP) * np.arange(GROUP)[None, :, None]).reshape(M_INST, n)


def template(n, state):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter, ParameterVector
    from qiskit.circuit.library import XXPlusYYGate

    a, th, f0 = Parameter("a"), Parameter("th"), Parameter("f0")
    w, psi = ParameterVector("w", n), ParameterVector("psi", n)
    qc = QuantumCircuit(N, N)
    for i in range(1, N, 2):
        qc.x(i)
    if state == "tilt":
        for i in range(N):
            qc.r(TILT[0], TILT[1], i)
    for i in range(N):
        qc.rz(f0, i)
    for k in range(n):
        for b in BONDS:
            qc.append(XXPlusYYGate(2 * a), list(b))
        for i in range(N):
            qc.r(th, psi[k], i)
        for i in range(N):
            qc.rz(w[k], i)
    qc.measure(range(N), range(N))
    return qc


def bind_values(circ, s):
    """Parameter array (M_INST, P) in the order of circ.parameters."""
    n = s["n"]
    ph, ps = phases("main", n, s["s2"]), frames(n, s["arm"])
    w = ph - ps + np.concatenate([ps[:, 1:], np.zeros((M_INST, 1))], 1)
    cols = []
    for p in circ.parameters:
        name = p.name
        if name == "a":
            cols.append(np.full(M_INST, A * (1 + s["eps"])))
        elif name == "th":
            cols.append(np.full(M_INST, s["th"]))
        elif name == "f0":
            cols.append(ps[:, 0])
        elif name.startswith("w["):
            cols.append(w[:, int(name[2:-1])])
        elif name.startswith("psi["):
            cols.append(ps[:, int(name[4:-1])])
        else:
            raise ValueError(name)
    return np.stack(cols, 1)


# ----------------------------------------------------------------------------------------------- transpilation


def transpile_all(be, line):
    from qiskit import transpile

    tpls = {}
    for n, state in TEMPLATES:
        tq = transpile(template(n, state), be, optimization_level=1, initial_layout=line, seed_transpiler=1)
        ops = dict(tq.count_ops())
        phys = sorted({tq.find_bit(q).index for it in tq.data if it.operation.name == "cz" for q in it.qubits})
        names = {p.name for p in tq.parameters}
        want = {"a", "th", "f0"} | {f"w[{k}]" for k in range(n)} | {f"psi[{k}]" for k in range(n)}
        ok = (ops.get("cz", 0) == 10 * n and "swap" not in ops and phys == sorted(line) and names == want
              and set(ops) <= {"rz", "sx", "x", "cz", "measure", "barrier"})
        tpls[(n, state)] = dict(circ=tq, p1=ok, ops=ops, dur=tq.estimate_duration(be.target, unit="s"))
    return tpls


def small_circuit(tq, line):
    """The transpiled circuit restricted to the line (measurements dropped), qubit i = line[i]."""
    from qiskit import QuantumCircuit

    pos = {p: i for i, p in enumerate(line)}
    small = QuantumCircuit(N)
    for it in tq.data:
        name = it.operation.name
        phys = [tq.find_bit(q).index for q in it.qubits]
        if name == "measure":
            assert pos[phys[0]] == tq.find_bit(it.clbits[0]).index, "measure map"
            continue
        if name == "barrier":
            continue
        assert all(p in pos for p in phys), f"gate {name} off the line"
        small.append(it.operation, [pos[p] for p in phys])
    return small


def check_transpiled(tpls, line, inst=(0, 1, 2, 3, 70)):
    """P2b: transpiled circuits bound with the frames of both arms against the numpy model of the ideal circuit."""
    from qiskit.quantum_info import Statevector

    worst = 0.0
    for key, t in tpls.items():
        small = small_circuit(t["circ"], line)
        mine = [s for s in settings() if (s["n"], s["state"]) == key]
        mine = sorted(mine, key=lambda s: (s["arm"] != "twirl", -(s["s2"] > 0), -abs(s["th"]), -abs(s["eps"])))[:4]
        for s in mine:
            vals = bind_values(t["circ"], s)
            for m in inst:
                pq = Statevector(small.assign_parameters(dict(zip(t["circ"].parameters, vals[m])))).probabilities()
                pn = pure_probs(s, phases("main", s["n"], s["s2"])[m])
                worst = max(worst, float(np.max(np.abs(pq - pn))))
    return worst


def line_for(be):
    """The E36 line if every CZ on it has error < 0.01, else the best line by the E36 score."""
    t = be.target
    try:
        cz = [t["cz"][(u, v)].error for u, v in zip(E36_LINE[:-1], E36_LINE[1:])]
        ro = [t["measure"][(q,)].error for q in E36_LINE]
        if all(c is not None and c < 0.01 for c in cz):
            return list(E36_LINE), float(sum(cz) + np.mean(ro)), "E36 line"
    except (KeyError, TypeError, AttributeError):
        pass
    cost, line = best_line(be)
    return line, float(cost), "best line"


# ----------------------------------------------------------------------------------------------- analysis


def per_instance(raw):
    """{key: {obs: (M_INST,)}} from counts or probabilities (M_INST, 2^N)."""
    out = {}
    for k, c in raw.items():
        c = np.asarray(c, float)
        p = c / c.sum(1, keepdims=True)
        o = [observables(x) for x in p]
        out[k] = {name: np.array([d[name] for d in o]) for name in ("L", "ms", "zz", "L_up", "L_dn")}
    return out


def analyse(raw, n_boot=4000, quiet=False):
    """Statistics and rules T1-T5, P1, P2 as fixed in the docstring."""
    inst = per_instance(raw)
    g = M_INST // GROUP
    idx = np.random.default_rng(SEED).integers(0, g, (n_boot, g))

    def val(arm, state, n, s2, th=0.0, eps=0.0, obs="L"):
        return inst[str((arm, state, n, s2, th, eps))][obs]

    def stat(v):
        gm = v.reshape(g, GROUP).mean(1)
        return float(v.mean()), gm[idx].mean(1)

    def summ(st):
        p, b = st
        return dict(value=p, CI95=np.quantile(b, [0.025, 0.975]).tolist(), LCB95=float(np.quantile(b, 0.05)),
                    UCB95=float(np.quantile(b, 0.95)), UCB95_abs=float(np.quantile(np.abs(b), 0.95)))

    def ratio(a, b):
        return a[0] / b[0], a[1] / b[1]

    def excl0(sm):
        return sm["CI95"][0] > 0 or sm["CI95"][1] < 0

    def deven(s2, obs="L"):  # twirl arm, Neel, n = 16, 2 theta1, per instance
        return (val("twirl", "neel", 16, s2, 2 * THETA1, obs=obs) + val("twirl", "neel", 16, s2, -2 * THETA1, obs=obs)) / 2 \
            - val("twirl", "neel", 16, s2, obs=obs)

    rep = dict(settings=len(inst))
    for arm in ARMS:
        l0, lp, lm = (val(arm, "neel", 8, 0.0, th) for th in (0.0, 2 * THETA1, -2 * THETA1))
        odd, even = (lp - lm) / 2, (lp + lm) / 2 - l0
        so, se = summ(stat(odd)), summ(stat(even))
        rep[f"{arm} H1a"] = dict(D_odd_2th1=so, D_even_2th1=se,
                                 sd_D_odd_instances=float(odd.std()),
                                 sd_D_odd_groups=float(odd.reshape(g, GROUP).mean(1).std()),
                                 supported=bool(so["UCB95_abs"] <= 0.25 * se["value"] and se["LCB95"] > 0))
        tp, tm = val(arm, "tilt", 8, 0.0, THETA1), val(arm, "tilt", 8, 0.0, -THETA1)
        st = summ(stat((tp - tm) / 2))
        rep[f"{arm} H1b"] = dict(D_odd_th1=st, supported=bool(excl0(st)))
        a0, a6 = val(arm, "neel", 16, 0.0), val(arm, "neel", 16, 6.4)
        s5 = summ(stat(a0 - a6))
        rep[f"{arm} S5"] = dict(S5=s5, detected=bool(excl0(s5)), removed=bool(s5["UCB95_abs"] <= 0.05))
        rep[f"{arm} L0"] = {"n=8 s2=0": float(l0.mean()), "n=16 s2=0": float(a0.mean()), "n=16 s2=6.4": float(a6.mean())}
    rep["T1"] = rep["twirl H1a"]["supported"]
    rep["T2"] = rep["twirl H1b"]["supported"]
    rep["selection_rule_supported"] = bool(rep["T1"] and rep["T2"])
    rep["T3"] = rep["twirl S5"]["removed"]
    rep["P1"] = rep["plain H1a"]["supported"]
    rep["P2"] = rep["plain S5"]["detected"]
    rep["twirl_removes_native_breaking"] = bool(rep["P2"] and rep["T3"])
    de = {}
    for s2 in S2:
        l0, lp, lm = (val("twirl", "neel", 16, s2, th) for th in (0.0, 2 * THETA1, -2 * THETA1))
        de[s2] = stat((lp + lm) / 2 - l0)
    r = ratio(de[6.4], de[0.0])
    d0 = summ(de[0.0])
    rep["T4_detail"] = dict(D_even_0=d0, D_even_6p4=summ(de[6.4]), R_6p4=summ(r))
    rep["T4"] = bool(rep["T4_detail"]["R_6p4"]["UCB95"] <= 0.5 and excl0(d0))
    dp = {s2: stat(val("twirl", "neel", 16, s2, eps=EPS1, obs="ms") - val("twirl", "neel", 16, s2, obs="ms"))
          for s2 in S2}
    re = ratio(dp[6.4], dp[0.0])
    diff = (re[0] - r[0], re[1] - r[1])
    rs, dd, e0 = summ(re), summ(diff), summ(dp[0.0])
    rep["T5_detail"] = dict(D_eps_0=e0, D_eps_6p4=summ(dp[6.4]), R_eps_6p4=rs, R_eps_minus_R=dd)
    rep["T5"] = bool(rs["CI95"][0] >= 0.6 and rs["CI95"][1] <= 1.4 and dd["LCB95"] >= 0.5 and excl0(e0) and excl0(d0))
    # T4b (Zeno curve): R(S2_MID) against the ideal prediction, and below R(0) = 1 and above R(6.4)
    de[S2_MID] = stat(deven(S2_MID))
    rm = ratio(de[S2_MID], de[0.0])
    rms, gap = summ(rm), summ((rm[0] - r[0], rm[1] - r[1]))
    drop = summ((de[0.0][0] - de[S2_MID][0], de[0.0][1] - de[S2_MID][1]))
    se = float(np.std(rm[1]))
    rep["T4b_detail"] = dict(D_even_mid=summ(de[S2_MID]), R_mid=rms, R_mid_pred=R_MID_PRED, SE=se, R_mid_minus_R=gap,
                             D_even_0_minus_mid=drop)
    rep["T4b"] = bool(drop["LCB95"] > 0 and abs(rm[0] - R_MID_PRED) <= 0.1 + 2 * se and excl0(d0))
    # T6 (the same suppression for the charge-0 observables ms and zz; the rule uses ms)
    t6 = {}
    for o in ("ms", "zz"):
        dd6 = {s2: stat(deven(s2, o)) for s2 in S2}
        t6[o] = dict(D_even_0=summ(dd6[0.0]), D_even_6p4=summ(dd6[6.4]), R_6p4=summ(ratio(dd6[6.4], dd6[0.0])))
    rep["T6_detail"] = t6
    rep["T6"] = bool(t6["ms"]["R_6p4"]["UCB95"] <= 0.5 and excl0(t6["ms"]["D_even_0"]))
    # B (bounds on hardware): every twirl Neel setting with theta != 0, each sign, O in L, ms, zz
    checks = []
    for n, s2 in ((8, 0.0), (16, 0.0), (16, S2_MID), (16, 6.4)):
        for th in (2 * THETA1, -2 * THETA1):
            for o in ("L", "ms", "zz"):
                st = summ(stat(val("twirl", "neel", n, s2, th, obs=o) - val("twirl", "neel", n, s2, obs=o)))
                b = e36.bounds(dict(th=th, eta=0.0, s2=s2, n=n), o)
                checks.append(dict(n=n, s2=s2, th=th, obs=o, delta=st["value"], UCB95_abs=st["UCB95_abs"],
                                   resolved=b["resolved"], generic=b["generic"],
                                   holds=bool(st["UCB95_abs"] <= b["resolved"]),
                                   tightness=abs(st["value"]) / min(b["resolved"], b["generic"])))
    rep["B_detail"] = checks
    rep["B"] = all(c["holds"] for c in checks)
    # T7 (accuracy): absolute error of the mean ms against the ideal circuit, Neel n = 16, theta = 0
    err = {(arm, s2): stat(val(arm, "neel", 16, s2, obs="ms") - MS_IDEAL_16) for arm in ARMS for s2 in S2}
    ab = {k: (abs(v[0]), np.abs(v[1])) for k, v in err.items()}

    def gain(x, y):
        return summ((ab[x][0] - ab[y][0], ab[x][1] - ab[y][1]))

    t7 = {f"{a} s2={s}": summ(v) for (a, s), v in err.items()}
    t7["dephasing gain, plain(0) - plain(6.4)"] = gd = gain(("plain", 0.0), ("plain", 6.4))
    t7["twirl gain, plain(0) - twirl(0)"] = gt = gain(("plain", 0.0), ("twirl", 0.0))
    t7["twirl(0) - plain(6.4)"] = gain(("twirl", 0.0), ("plain", 6.4))
    t7["twirl(0) - twirl(6.4)"] = gain(("twirl", 0.0), ("twirl", 6.4))
    rep["T7_detail"] = t7
    rep["T7"] = bool(gd["LCB95"] > 0 and gt["LCB95"] > 0)
    rep["T7_claimed"] = rep["P2"]
    rep["T4_T5_claimed"] = rep["T1"]
    if not quiet:
        report(rep)
    return rep


def report(rep):
    for arm in ARMS:
        h, t, s = rep[f"{arm} H1a"], rep[f"{arm} H1b"], rep[f"{arm} S5"]
        o, e = h["D_odd_2th1"], h["D_even_2th1"]
        print(f"{arm:5s} H1a: D_odd {o['value']:+.4f} (UCB95_abs {o['UCB95_abs']:.4f}), D_even {e['value']:+.4f} "
              f"(LCB95 {e['LCB95']:+.4f}) -> {'pass' if h['supported'] else 'FAIL'} | H1b D_odd {t['D_odd_th1']['value']:+.4f} "
              f"{np.round(t['D_odd_th1']['CI95'], 4).tolist()} -> {'pass' if t['supported'] else 'FAIL'} | S5 "
              f"{s['S5']['value']:+.4f} {np.round(s['S5']['CI95'], 4).tolist()} | L0 "
              f"{ {k: round(v, 3) for k, v in rep[f'{arm} L0'].items()} }")
    d4, d5 = rep["T4_detail"], rep["T5_detail"]
    print(f"T1 {rep['T1']}, T2 {rep['T2']} (selection rule {rep['selection_rule_supported']}), T3 {rep['T3']}, "
          f"P1 {rep['P1']}, P2 {rep['P2']}")
    print(f"T4 {rep['T4']}: R(6.4) {d4['R_6p4']['value']:.3f} (UCB95 {d4['R_6p4']['UCB95']:.3f}), D_even(0) "
          f"{d4['D_even_0']['value']:+.4f} {np.round(d4['D_even_0']['CI95'], 4).tolist()} | T5 {rep['T5']}: R_eps(6.4) "
          f"{d5['R_eps_6p4']['value']:.3f} {np.round(d5['R_eps_6p4']['CI95'], 3).tolist()}, R_eps - R LCB95 "
          f"{d5['R_eps_minus_R']['LCB95']:.3f} | T4/T5 claimed: {rep['T4_T5_claimed']}")
    d4b, d6, d7 = rep["T4b_detail"], rep["T6_detail"], rep["T7_detail"]
    print(f"T4b {rep['T4b']}: R(1.6) {d4b['R_mid']['value']:.3f} {np.round(d4b['R_mid']['CI95'], 3).tolist()} "
          f"(ideal {R_MID_PRED}, SE {d4b['SE']:.3f}) | T6 {rep['T6']}: R_ms(6.4) {d6['ms']['R_6p4']['value']:.3f} "
          f"(UCB95 {d6['ms']['R_6p4']['UCB95']:.3f}), R_zz(6.4) {d6['zz']['R_6p4']['value']:.3f}")
    print(f"T7 {rep['T7']}: " + ", ".join(f"{k} {v['value']:+.3f} {np.round(v['CI95'], 3).tolist()}" for k, v in d7.items()))
    ch = rep["B_detail"]
    print(f"B {rep['B']}: {sum(c['holds'] for c in ch)}/{len(ch)} hold; tightness |Delta| / min(bound) per (n, s2), L: "
          + ", ".join(f"({c['n']}, {c['s2']}) {c['tightness']:.3f}" for c in ch if c["obs"] == "L" and c["th"] > 0))


# ----------------------------------------------------------------------------------------------- simulation


def dress(circ, kind, mag):
    """Add a fixed coherent error after every gate of one type (it follows the virtual frame, as gate errors do)."""
    from qiskit.circuit.library import UnitaryGate

    if kind is None:
        return circ
    c, s = np.cos(mag / 2), np.sin(mag / 2)
    rz = np.diag([np.exp(-1j * mag / 2), np.exp(1j * mag / 2)])
    gate, u = {"sx": ("sx", np.array([[c, -1j * s], [-1j * s, c]])), "czz": ("cz", np.kron(rz, rz)),
               "cphase": ("cz", np.diag([1, 1, 1, np.exp(1j * mag)]))}[kind]
    new = circ.copy_empty_like()
    for it in circ.data:
        new.append(it.operation, it.qubits, it.clbits)
        if it.operation.name == gate:
            new.append(UnitaryGate(u), it.qubits)
    return new


def sim_probs(model):
    """{key: (M_INST, 2^N)} exact density-matrix probabilities of every instance: FakeFez gate noise plus the coherent
    error of the model, readout error of the line applied classically. Cached in results/e37_parts/."""
    f = CACHE / f"sim_{model}.npz"
    out = {}
    if f.exists():
        z = np.load(f)
        out = {k: z[k] for k in z.files}
    missing = [s for s in settings() if kstr(s) not in out]
    if not missing:
        return {kstr(s): out[kstr(s)] for s in settings()}
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeFez

    be = FakeFez()
    _, line = best_line(be)
    tpls = transpile_all(be, line)
    ro = float(np.mean([be.target["measure"][(q,)].error for q in line]))
    sim = AerSimulator(method="density_matrix", noise_model=NoiseModel.from_backend(be))
    kind = MODELS[model]
    t0 = time.time()
    for key in tpls:
        if not any((s["n"], s["state"]) == key for s in missing):
            continue
        c = dress(tpls[key]["circ"].remove_final_measurements(inplace=False), *(kind or (None, 0)))
        c.save_probabilities(qubits=line)
        for s in missing:
            if (s["n"], s["state"]) != key:
                continue
            v = bind_values(c, s)
            res = sim.run(c, parameter_binds=[{p: list(v[:, j]) for j, p in enumerate(c.parameters)}]).result()
            out[kstr(s)] = np.array([apply_readout(np.array(res.data(i)["probabilities"]), (ro, ro))
                                     for i in range(M_INST)])
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(f, **out)
    print(f"simulated {len(missing)} settings of model {model} on {be.name} line {line} in {time.time() - t0:.0f} s")
    return {kstr(s): out[kstr(s)] for s in settings()}


def ideal_probs():
    return {kstr(s): np.array([pure_probs(s, phases("main", s["n"], s["s2"])[m]) for m in range(M_INST)])
            for s in settings()}


def headline(rep):
    h = {}
    for arm in ARMS:
        h[f"{arm} D_odd(2th1)"] = round(rep[f"{arm} H1a"]["D_odd_2th1"]["value"], 4)
        h[f"{arm} D_even(2th1)"] = round(rep[f"{arm} H1a"]["D_even_2th1"]["value"], 4)
        h[f"{arm} H1a rule"] = rep[f"{arm} H1a"]["supported"]
        h[f"{arm} D_odd tilt(th1)"] = round(rep[f"{arm} H1b"]["D_odd_th1"]["value"], 4)
        h[f"{arm} S5"] = round(rep[f"{arm} S5"]["S5"]["value"], 4)
        h[f"{arm} L0"] = {k: round(v, 4) for k, v in rep[f"{arm} L0"].items()}
    h["twirl R(6.4)"] = round(rep["T4_detail"]["R_6p4"]["value"], 4)
    h["twirl D_even(0) n=16"] = round(rep["T4_detail"]["D_even_0"]["value"], 4)
    h["twirl R_eps(6.4)"] = round(rep["T5_detail"]["R_eps_6p4"]["value"], 4)
    h["twirl D_eps(0)"] = round(rep["T5_detail"]["D_eps_0"]["value"], 4)
    h["twirl R(1.6)"] = round(rep["T4b_detail"]["R_mid"]["value"], 4)
    h["twirl R_ms(6.4)"] = round(rep["T6_detail"]["ms"]["R_6p4"]["value"], 4)
    h["twirl R_zz(6.4)"] = round(rep["T6_detail"]["zz"]["R_6p4"]["value"], 4)
    h["ms error"] = {k: round(v["value"], 4) for k, v in rep["T7_detail"].items()}
    h["bound tightness max"] = round(max(c["tightness"] for c in rep["B_detail"]), 4)
    h["bound tightness n=16 s2=6.4 L"] = round(max(c["tightness"] for c in rep["B_detail"]
                                                   if c["n"] == 16 and c["s2"] == 6.4 and c["obs"] == "L"), 4)
    return h


def predict():
    """Expected statistics (no shot noise) for the ideal circuit and each simulated model. Writes
    results/e37_predictions.json."""
    out = dict(models={k: (None if v is None else dict(kind=v[0], rad=v[1])) for k, v in MODELS.items()})
    probs = dict(ideal=ideal_probs(), **{m: sim_probs(m) for m in MODELS})
    for m, p in probs.items():
        rep = analyse({k: v * UNIT for k, v in p.items()}, n_boot=200, quiet=True)
        out[m] = headline(rep)
        print(m, json.dumps(out[m]))
    path = RESULTS / "e37_predictions.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {path.relative_to(ROOT)}")


def power(reps=100):
    """Pass rates of the rules on multinomial counts (UNIT shots per instance) drawn from the simulated probabilities
    of every instance, so the spread between instances (frames, phases) is included."""
    rows = {}
    for m in MODELS:
        p = sim_probs(m)
        tally = {}
        for r in range(reps):
            rng = np.random.default_rng([SEED, 1000 + r])
            raw = {k: np.array([rng.multinomial(UNIT, x / x.sum()) for x in v]) for k, v in p.items()}
            rep = analyse(raw, n_boot=1000, quiet=True)
            for k in ("T1", "T2", "selection_rule_supported", "T3", "T4", "T5", "T4b", "T6", "T7", "B", "P1", "P2"):
                tally.setdefault(k, []).append(rep[k])
        rows[m] = {k: float(np.mean(v)) for k, v in tally.items()}
        print(f"{m:7s} " + ", ".join(f"{k} {v:.2f}" for k, v in rows[m].items()) + f"  ({reps} synthetic runs)", flush=True)
    return rows


# ----------------------------------------------------------------------------------------------- hardware


def label_of(a, b):
    return f"B{a:03d}-{b:03d}"


def job_file(label):
    return RESULTS / f"e37_job_{label}.json"


def raw_file(label):
    return RESULTS / f"e37_raw_{label}.npz"


def blocks_done():
    out = []
    for f in sorted(RESULTS.glob("e37_raw_B*-*.npz")):
        a, b = (int(x) for x in f.stem.split("_B")[1].split("-"))
        out.append((a, b, label_of(a, b)))
    return out


def todo():
    """Instance ranges still without raw counts, in blocks of BLOCK, partly covered blocks split in halves, so that no
    instance is measured twice. Stops if a submitted job has no raw counts yet."""
    covered = np.zeros(M_INST, bool)
    for a, b, _ in blocks_done():
        covered[a:b] = True
    for f in RESULTS.glob("e37_job_B*-*.json"):
        if "failed6073" not in f.stem and not raw_file(json.loads(f.read_text())["label"]).exists():
            sys.exit(f"{f.name} has no raw counts: run --retrieve first; nothing submitted")
    out = []

    def add(a, b):
        if covered[a:b].all():
            return
        if not covered[a:b].any():
            out.append((a, b, label_of(a, b)))
            return
        h = (a + b) // 2
        add(a, h)
        add(h, b)

    for a in range(0, M_INST, BLOCK):
        add(a, min(a + BLOCK, M_INST))
    return out


def index_of(a):
    sets = settings()
    return [sets[k] for k in np.random.default_rng([SEED, a]).permutation(len(sets))]


def build_pubs(index, tpls, a, b):
    out = []
    for s in index:
        tq = tpls[(s["n"], s["state"])]["circ"]
        out.append((tq, bind_values(tq, s)[a:b]))
    return out


def decode(index, res, a, b):
    raw = {}
    for s, r in zip(index, res):
        bits = r.data.c
        assert bits.shape == (b - a,), bits.shape
        c = np.zeros((b - a, 2 ** N))
        for j in range(b - a):
            for k, v in bits.get_counts(j).items():
                c[j, int(k, 2)] += v
        assert (c.sum(1) == UNIT).all(), f"{kstr(s)}: shots per instance {sorted(set(c.sum(1)))}"
        raw[kstr(s)] = c.tolist()
    return raw


def prepare(be, line=None):
    """Line (the given one, else by line_for), transpiled templates, P1 and P2b; exits if a check fails."""
    if line is None:
        line, score, how = line_for(be)
    else:
        score, how = None, "line of the earlier blocks"
    tpls = transpile_all(be, line)
    if not all(v["p1"] for v in tpls.values()):
        sys.exit(f"P1 failed {[(k, v['ops']) for k, v in tpls.items() if not v['p1']]}: nothing submitted")
    worst = check_transpiled(tpls, line)
    if worst > 1e-9:
        sys.exit(f"P2b failed ({worst:.1e}): nothing submitted")
    return line, score, how, tpls, worst


def dry_run(name):
    be = service().backend(name)
    line, score, how, tpls, worst = prepare(be)
    rep = getattr(be, "default_rep_delay", None) or 250e-6
    sec = sum(M_INST * UNIT * (rep + tpls[(s["n"], s["state"])]["dur"] + 2e-6) for s in settings())
    print(f"{name}: {how} {line}, score {score:.4f}, pending jobs {be.status().pending_jobs}, rep_delay {rep * 1e6:.0f} us")
    for k, v in tpls.items():
        print(f"  template {k}: {v['ops']}, sx per step {v['ops'].get('sx', 0) / k[0]:.1f}, "
              f"duration {v['dur'] * 1e6:.1f} us, P1 pass")
    print(f"  P2b: largest difference {worst:.1e}")
    cal = safe(calibration_of, be, line)
    print(f"  calibration of the line: {cal if isinstance(cal, str) else 'read'}")
    nb = len(range(0, M_INST, BLOCK))
    print(f"  {nb} jobs of {BLOCK * len(settings())} bound circuits x {UNIT} shots, {len(settings()) * M_INST * UNIT} "
          f"shots in all, about {sec:.0f} s plus about 5 s per job; cap {CAP} s per job. Nothing was submitted.")


def submit(name, max_jobs=None):
    if os.environ.get("E37_APPROVED") != "yes":
        sys.exit("E37_APPROVED=yes is not set: the user approves the QPU time after reviewing --dry-run")
    if name != BACKEND:
        sys.exit(f"the preregistered device is {BACKEND}; nothing submitted")
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.exceptions import RuntimeJobFailureError

    be = service().backend(name)
    done_meta = [json.loads(f.read_text()) for f in sorted(RESULTS.glob("e37_job_B*-*.json")) if "failed" not in f.stem]
    line, score, how, tpls, worst = prepare(be, done_meta[0]["line"] if done_meta else None)
    if not done_meta and max_jobs is None:
        max_jobs = 1
        print("first block runs alone (preregistered): check its QPU usage, then run --submit again for the rest")
    base = dict(backend=name, line=line, line_rule=how, score=score, p2b_worst=worst,
                ops={str(k): v["ops"] for k, v in tpls.items()}, calibration=safe(calibration_of, be, line),
                default_rep_delay=getattr(be, "default_rep_delay", None), dt=be.dt, shots_per_bound_circuit=UNIT,
                max_execution_time=CAP)
    pending = todo()
    print(f"blocks still to run: {[t[2] for t in pending]}")
    done = 0
    while pending:
        a, b, label = pending.pop(0)
        if raw_file(label).exists():
            continue
        if max_jobs is not None and done >= max_jobs:
            print(f"stopped after {done} new job(s) (--max-jobs); {label} and later blocks not submitted")
            return
        if job_file(label).exists():
            sys.exit(f"{job_file(label)} exists without raw counts: run --retrieve first")
        sampler = configure(SamplerV2(mode=be), CAP)
        index = index_of(a)
        job = sampler.run(build_pubs(index, tpls, a, b), shots=UNIT)
        meta = dict(base, label=label, instances=[a, b], options=str(sampler.options), job_id=job.job_id(),
                    submitted=time.strftime("%Y-%m-%dT%H:%M:%S"), pub_order=[kstr(s) for s in index])
        job_file(label).write_text(json.dumps(meta, indent=1, default=str))
        print(f"submitted {label}, job {job.job_id()} on {name}, line {line}; waiting for the result")
        try:
            collect(job, meta)
            done += 1
        except RuntimeJobFailureError as ex:
            if "6073" in str(ex) and b - a > MIN_BLOCK:
                job_file(label).rename(RESULTS / f"e37_job_{label}_failed6073_{meta['job_id']}.json")
                h = (a + b) // 2
                pending[:0] = [(a, h, label_of(a, h)), (h, b, label_of(h, b))]
                print(f"{label} refused by the control hardware (6073): split into {label_of(a, h)}, {label_of(h, b)}")
                continue
            raise


def collect(job, meta):
    res = job.result()
    a, b = meta["instances"]
    index = index_of(a)
    if meta.get("pub_order") != [kstr(s) for s in index]:
        sys.exit(f"{meta['label']}: the stored pub order differs from settings(); raw counts not decoded")
    raw = decode(index, res, a, b)
    out = raw_file(meta["label"])
    if out.exists():
        sys.exit(f"{out} exists: not overwritten")
    np.savez_compressed(out, raw=json.dumps(raw), meta=json.dumps(meta, default=str))
    print(f"raw counts saved to {out}")
    extra = dict(usage_seconds=safe(job.usage), metrics=safe(job.metrics))
    (RESULTS / f"e37_job_metrics_{meta['label']}.json").write_text(json.dumps(extra, indent=1, default=str))
    print(f"QPU usage of {meta['label']}: {extra['usage_seconds']} s")
    finish()


def retrieve():
    for f in sorted(RESULTS.glob("e37_job_B*-*.json")):
        if "failed" in f.stem:
            continue
        meta = json.loads(f.read_text())
        if raw_file(meta["label"]).exists():
            continue
        from qiskit_ibm_runtime.exceptions import RuntimeJobFailureError

        job = service().job(meta["job_id"])
        print(f"{meta['label']} job {meta['job_id']}: {job.status()}")
        try:
            collect(job, meta)
        except RuntimeJobFailureError as ex:
            if "6073" not in str(ex):
                raise
            f.rename(RESULTS / f"e37_job_{meta['label']}_failed6073_{meta['job_id']}.json")
            print(f"{meta['label']} was refused (6073): job file renamed; --submit splits the block")


def finish():
    """Merge the saved blocks; analyse only when every instance of every setting is covered exactly once."""
    cover = np.zeros(M_INST, int)
    raw = {}
    for a, b, label in blocks_done():
        cover[a:b] += 1
        for k, v in json.loads(str(np.load(raw_file(label))["raw"])).items():
            raw.setdefault(k, np.zeros((M_INST, 2 ** N)))[a:b] = np.array(v)
    if not (cover == 1).all():
        print(f"instances covered: {int((cover > 0).sum())}/{M_INST} (overlap: {bool((cover > 1).any())}); "
              f"analysis waits for all blocks")
        return None
    missing = [kstr(s) for s in settings() if kstr(s) not in raw]
    if missing:
        sys.exit(f"settings without counts: {missing}")
    shots = {k: int(v.sum()) for k, v in raw.items()}
    rep = analyse(raw)
    rep["blocks"] = [x[2] for x in blocks_done()]
    rep["shots_per_setting"] = sorted(set(shots.values()))
    (RESULTS / "e37_results.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"wrote results/e37_results.json (blocks {rep['blocks']}, shots per setting {rep['shots_per_setting']})")
    return rep


def fake():
    """Smoke test of the whole pipeline on a local fake backend (Aer with its noise model), all 128 instances."""
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeFez

    be = FakeFez()
    line, score, how, tpls, worst = prepare(be)
    print(f"fake backend {be.name}, {how} {line}, P1 pass, P2b {worst:.1e}")
    raw, t0 = {}, time.time()
    for a in range(0, M_INST, BLOCK):
        index = index_of(a)
        res = SamplerV2(mode=be).run(build_pubs(index, tpls, a, a + BLOCK), shots=UNIT).result()
        for k, v in decode(index, res, a, a + BLOCK).items():
            raw.setdefault(k, np.zeros((M_INST, 2 ** N)))[a:a + BLOCK] = np.array(v)
    print(f"{len(raw)} settings x {M_INST} instances simulated in {time.time() - t0:.0f} s")
    analyse(raw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--predict", action="store_true")
    g.add_argument("--power", type=int, metavar="REPS")
    g.add_argument("--check", action="store_true", help="P1 and P2b on the local FakeFez backend")
    g.add_argument("--dry-run", metavar="BACKEND")
    g.add_argument("--fake", action="store_true")
    g.add_argument("--submit", metavar="BACKEND")
    g.add_argument("--retrieve", action="store_true")
    g.add_argument("--analyse", action="store_true")
    ap.add_argument("--max-jobs", type=int)
    args = ap.parse_args()
    if args.predict:
        predict()
    elif args.power:
        power(args.power)
    elif args.check:
        from qiskit_ibm_runtime.fake_provider import FakeFez

        ln, sc, hw, tp, wo = prepare(FakeFez())
        print(f"FakeFez {hw} {ln}: P1 pass, P2b {wo:.1e}, ops {[(k, v['ops']) for k, v in tp.items()]}")
    elif args.dry_run:
        dry_run(args.dry_run)
    elif args.fake:
        fake()
    elif args.submit:
        submit(args.submit, args.max_jobs)
    elif args.retrieve:
        retrieve()
    elif args.analyse:
        finish()
