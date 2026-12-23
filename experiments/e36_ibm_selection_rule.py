"""E36 (first hardware run): the U(1) selection rule, Zeno suppression and the charge of an imperfection,
tested on a superconducting processor with engineered collective dephasing.

Status: the rules below were recorded in version control on 2026-12-17 before any hardware run. The main rule H1 failed,
because the leakage responded to the injected rotation at first order (results/e36_results.json), and E37 was designed in
response.

Question. The theory predicts, for a charge-0 initial state and charge-0 observables of a U(1)-symmetric reference:
(i) a symmetry-breaking imperfection acts only at second order (Theorem 2), (ii) collective dephasing damps it, with the
bound of Theorems 4 and 6, (iii) a symmetric imperfection acts at first order and is not protected at all
(Corollary 6.1, Theorem 5), and (iv) under a scan of collective dephasing, sector-changing rates that do not
depend on gamma_c come from symmetric imperfections and rates that fall with gamma_c from symmetry-breaking ones. This run
tests (i)-(iv) on a digital XY chain, injecting imperfections of known size and charge.

Scope. The theorems hold for collective dephasing of any origin. Trapped-ion simulators have it natively. A superconducting processor is not expected to have it, so here it is engineered by random
global frame changes, and this run does not test whether a device protects itself. It tests the statements (i)-(iv)
with known imperfections and a known gamma_c, that is, engineered collective dephasing as a protection protocol with a
certified bound. Block E measures how much collective dephasing the processor has natively, so that the two platforms
can be compared on the same footing (Lemma 3).

Circuit (N = 6 qubits on a line, chosen as stated under "Device"). Initial state: Neel, qubits 1, 3, 5 in |1>
(one magnetization sector, so charge 0 as a superoperator). One step k = 1..n:
  1. XY layer on bonds (0,1), (2,3), (4,5), then on (1,2), (3,4): G = exp(-i a (XX + YY) / 2), a = A = 0.25,
     built as XXPlusYYGate(2 a). Symmetric (charge 0).
  2. Injection kappa: Rx(theta) on every qubit, i.e. exp(-i theta H_X) with H_X = sum_i X_i / 2. Pure charge +-1.
  3. Collective dephasing: Rz(phi_k) on every qubit, phi_k ~ Normal(0, s2), drawn independently per step and instance.
     On IBM hardware Rz is a frame change, so this step adds no error. Averaged over instances, the step multiplies the
     charge-q part of the state by c_q = exp(-s2 q^2 / 2), the discrete form of Lemma 1 with gamma_c dt = s2 / 4.
Measurement in the z basis (x basis for one control). Other imperfections, each in its own block: symmetric
over-rotation epsilon (a -> a (1 + epsilon), charge 0) and anisotropy eta (XXMinusYYGate(2 eta) after each XY gate,
charge +-2). Every parameter (a, theta, eta, phi_k) is a circuit parameter, so all settings of one template run the same
transpiled circuit and differ only in rotation angles.

Observables from z snapshots, all charge 0: leakage L = P(popcount != 3) (also L_up, L_dn for popcount > 3, < 3),
staggered magnetization ms = mean_i (-1)^i Z_i, nearest-neighbour ZZ = mean_i Z_i Z_{i+1}, mean Z. From x snapshots:
mean X (charge +-1). Responses are differences between settings of the same template: Delta(theta) = <O>(theta) -
<O>(0), with odd and even parts D_odd = [Delta(theta) - Delta(-theta)] / 2 and D_even = [Delta(theta) + Delta(-theta)] / 2.
Readout error is a linear map on outcome probabilities, so it rescales but does not create a response, and the
measured observable keeps charge 0 and osc <= osc(O).

Design (full version; minimal version in brackets). theta1 = 0.02, epsilon1 = 0.15, eta1 = 0.04,
s2 in S2 = (0, 0.1, 0.4, 1.6, 6.4). M = 128 random-phase instances per setting, the same phases for every setting
with equal (template, n, s2) (common random numbers). Settings with s2 = 0 also use 128 identical bindings.
  Block A, n = 8, s2 = 0, theta in {0, +-theta1, +-2 theta1}: Neel z, tilted z, Neel x. 8192 shots each.
          [minimal: Neel z and tilted z only]
          Tilted state: R(pi/8, pi/4) on every qubit after the Neel preparation, a rotation about (X + Y)/sqrt 2.
          It has charge +-1 parts, so the selection rule does not apply to it.
  Block B, Neel z, n in {8, 16}, s2 in S2, theta in {0, +-theta1}. 8192 shots (n = 8), 16384 shots (n = 16), and
          32768 for n = 16, s2 = 0, the common denominator of the ratios of H2 and H3.
          [minimal: n = 16, s2 in {0, 1.6, 6.4}]
  Block C, Neel z, n = 16, s2 in S2, epsilon = epsilon1, theta = 0. 16384 shots. Reference: Block B, theta = 0.
          [minimal: s2 in {0, 6.4}]
  Block D (optional, descriptive), anisotropy template, n = 16, s2 in {0, 0.1, 1.6}, eta in {0, +-eta1}. 8192 shots.
          [minimal: omitted]
  Block E (native dephasing, in both versions), on qubits 0..3 of the same line. GHZ_q, q in {1, 2, 3, 4}: prepare
          (|0..0> + |1..1>)/sqrt 2 on qubits 0..q-1 (charge q coherence) with H and a CX ladder, wait tau in
          {0, 20, 40, 80} us with two X echo pulses on all q qubits (delay tau/4, X, delay tau/2, X, delay tau/4,
          barriers in between so the pulses stay at tau = 0), undo the ladder, measure qubit 0 in the x or the y
          basis. Single-qubit echo of each of qubits 1, 2, 3 alone (the others idle in |0>), same delays and bases.
          56 circuits (32 GHZ, 24 echo), 4096 shots each, no parameters. C(tau) = sqrt(<X>^2 + <Y>^2),
          D_q(tau) = -ln[C_q(tau) / C_q(0)] for GHZ_q, d_i(tau) the same for qubit i alone (d_0 = D_1). For Gaussian
          phase noise of any spectrum, D_q = sum_{i<q} d_i + sum_{i<j<q} 2 cov_ij, so the excess
          X_q = D_q - sum_{i<q} d_i vanishes for uncorrelated noise whatever the T2 of each qubit, and
          X_q = b q (q - 1) for an equal covariance between all pairs (b = cov). Relaxation enters d_i and D_q
          equally and cancels in X_q. The correlated fraction is b / mean(d_i), the phase correlation coefficient.

Bounds (Proposition 3 of the paper).
Assume that each native step is a weakly symmetric channel. For the Neel state, a charge-0 observable O and the
injection kappa:
  generic (Theorem 1 / Duhamel form):  |Delta_n| <= n theta N osc(O),
  symmetry-resolved (discrete Theorem 4):  |Delta_n| <= N^2 osc(O) theta^2 Psi_n(c_1),
  Psi_n(c) = n / 2 + sum_{m=1}^{n-1} (n - m) c^m.
osc(L) = 1/2, osc(ms) = osc(ZZ) = 1.

Fixed before the run.
Pre-run checks (all must pass, otherwise nothing is submitted):
  P1. Every transpiled template has exactly 10 n CZ gates (20 n for the anisotropy template), no SWAP, and the chosen
      line as its physical layout. Every Block E circuit has 2 (q - 1) CZ gates on its own q qubits of the line, no
      SWAP, its 2 q echo pulses, and one measurement on the intended qubit.
  P2. For 12 settings, including s2 > 0 with fixed phases, the qiskit Statevector of the bound circuit gives z
      probabilities equal to the numpy model of this file to 1e-9. This checks the gate conventions and the qubit order.
  P2b. At submission, on the real target: every transpiled template, bound for up to 3 settings (s2 > 0 and the
      injections first) and instances 0 and 5, restricted to the line, gives probabilities equal to the numpy model
      to 1e-9, with the measurement of qubit i into bit i. This checks that transpilation kept the intended circuit.
  P3. The prediction files results/e36_predictions.json (--predict: ideal circuit and symmetric noise model) and
      results/e36_predictions_gate.json (--gate-model: gate-level noise of a fake backend, exact density matrix,
      32 instances) were written before the run.
Confidence intervals: every statistic is computed per instance (paired across settings by the common phases) and
  resampled over the 128 instances, 4000 bootstrap resamples, seed 36, percentile intervals. UCB95 and LCB95 are one-sided
  95% bounds, and CI95 is the two-sided 95% interval.
H1 (selection rule, Block A, observable L).
  H1a: Neel, UCB95(|D_odd(2 theta1)|) <= 0.25 * D_even(2 theta1) and LCB95(D_even(2 theta1)) > 0.
  H1b: tilted state, CI95 of D_odd(theta1) excludes 0.
  H1 is supported if H1a and H1b both hold. Secondary: H1c, Neel in the x basis, CI95 of D_odd(theta1) of mean X
  excludes 0. Reported whatever the outcome: D_even(2 theta1) / D_even(theta1) (pilot prediction 3.7), and D_odd and
  D_even of ms and ZZ.
H2 (Zeno suppression of a charge-1 imperfection, Block B, n = 16, observable L).
  R(s2) = D_even(s2) / D_even(0). Supported if UCB95(R(6.4)) <= 0.5 and CI95 of the denominator D_even(0)
  excludes 0 (a ratio over an unresolved denominator is not used). The pilot predictions, R(1.6) = 0.23 and
  R(6.4) = 0.11, do not depend on the native noise model (ideal 0.229 and 0.109, noise model 0.227 and 0.108).
  Secondary: |R(s2) - R_pred(s2)| <= 0.1 + 2 SE for every s2, for n = 16 and n = 8, with R_pred from the ideal circuit.
  Power on synthetic counts from the noise model (--power 40): 1.00 for this rule, 0.93 for the same rule at s2 = 1.6.
H3 (a symmetric imperfection is not protected, Block C against Block B, n = 16, observable ms).
  R_eps(s2) = D_eps(s2) / D_eps(0), with D_eps the response of ms to epsilon1, predicted to equal 1 exactly for any
  symmetric native noise (pilot D_eps(0) = +0.23). Supported if CI95 of R_eps(6.4) lies within [0.6, 1.4] and
  LCB95(R_eps(6.4) - R(6.4)) >= 0.5, with R(6.4) of H2 (pilot prediction 0.11), and CI95 of both denominators,
  D_eps(0) and D_even(0), excludes 0: the same dephasing suppresses the
  charge-1 response and leaves the symmetric one. Reported: R_eps for every s2, and the ratio of D_even of ms for kappa
  (pilot 0.11 at s2 = 6.4, too noisy for a rule at these shots). epsilon1 = 0.15 because the n = 16 response of ms
  changes sign near epsilon = 0.08, so 0.10 would give a small and unstable denominator.
H4 (bounds hold on hardware, Blocks A and B, Neel z).
  For every setting with theta != 0, each sign of theta separately, and O in {L, ms, ZZ}: UCB95(|Delta|) <= the
  symmetry-resolved bound. Supported if every comparison holds. Reported whatever the outcome: the gain generic / resolved
  and the tightness |Delta| / resolved for every setting.
H5 (native symmetry breaking, exploratory with a stated rule, Block B with theta = 0, n = 16).
  S5 = L0(s2 = 0) - L0(s2 = 6.4). Native charge-breaking sector changes are called detected if CI95(S5) excludes 0.
  A symmetric native channel predicts S5 = 0 exactly (Lemma 2). Reported whatever the outcome: S5, the same difference
  for L_up, L_dn, ms, ZZ and mean Z, and the equivalent per-step rotation delta_eq = theta1 sqrt(S5 / [D_even(0) -
  D_even(6.4)]), or its upper bound if S5 is not resolved.
Block D is descriptive: D_even of L for eta against s2 (the pilot predicts a rise from s2 = 0 to 0.1, then a fall), and
  the larger UCB95(|Delta|) of the two signs against the bound with g = 5 eta1 and c_2 = exp(-2 s2).
E (native collective dephasing, Block E). b by least squares through 0 of X_q on q (q - 1), q = 2, 3, 4, at the
  longest tau in {20, 40, 80} us at which C_4(tau) / C_4(0) >= 0.25 (below that the contrast nears the shot-noise
  floor and sqrt(<X>^2 + <Y>^2) is biased up). If no tau qualifies, E is undetermined. Parametric bootstrap of the
  counts (binomial, 4000 resamples, seed 36). Native collective dephasing is called detected if LCB95(b) > 0
  (one-sided, 90% interval). UCB95(b) < 0 is reported as anticorrelated noise, not as detection. Prediction for
  uncorrelated noise: X_q = 0 and b = 0. Calibration (--calibrate-e 200) on synthetic data with a different T2 for
  each qubit, drawn in 60-400 us: false detection 9/200, detection 198/200 at a correlated fraction of 0.1 and
  200/200 at 0.2, no undetermined case. Reported whatever the outcome: D_q, d_i, X_q, b and the correlated fraction
  at every tau, and the effective rates gamma_loc = a / (2 tau), gamma_col = b / (2 tau) with a = mean(d_i) - b, and
  gamma_c* = gamma_col + gamma_loc / 6 of Lemma 3 for a homogeneous dephasing matrix on the line, compared with the
  engineered rate s2 / (4 dt) of Block B.
If H1a fails, native noise has a charge-1 part at the level tested. H2-H4 are then reported but not claimed as tests of
the statements of the theory. All numbers are reported whatever they are. Deviations from this text are listed below.

Device. Among ibm_pittsburgh, ibm_aachen, ibm_kingston and ibm_boston, take the backend with at most 20 pending jobs and
the lowest score on its best 6-qubit line (sum of CZ errors on the line plus the mean readout error) at submission time.
Optimization level 1, seed_transpiler 1, no twirling, no dynamical decoupling, no readout mitigation, default rep_delay.
Two jobs on the same backend and line. Job E (Block E, 56 circuits, 4096 shots each) runs first: it is small and
checks the whole path on the device before the large job. Job AD (Blocks A-D) follows on the line of job E. Within a
job the pubs are in a fixed random order (seed 36). One shot count per job (per-pub shots are deprecated in
qiskit-ibm-runtime): in job AD every bound circuit runs 64 shots, and a setting with 128 or 256 shots per instance
binds each instance 2 or 4 times in a row. Sampler options are set explicitly: no dynamical decoupling, no gate or
measurement twirling, init_qubits, classified readout, and max_execution_time 300 s (E) and 900 s (AD) as a cap on
QPU time. No readout mitigation, default rep_delay. The job id is stored as soon as the job exists, the raw counts
before any analysis, then the calibration of the used qubits and the job usage.
Deviation (2026-12-17, after the rules had been recorded and after job E, before any Blocks A-D data): job AD as one
job of 10,496 bound circuits was refused by the control hardware (error 6073, 3 s of QPU time). Blocks A-D now run
as one job per block of 16 instances (instances 0-15, 16-31, ...), each with every setting of Blocks A-D, in a random
order seeded by [36, first instance], cap 180 s per job. A block refused with error 6073 is split in halves (down to
4 instances). Every paired comparison is between settings of the same instance, so it stays within one job, and drift
between jobs enters the spread between instances, which the bootstrap over instances includes. The analysis is
unchanged.

Credentials are never in this repository. --dry-run and --submit read the API key file named by the environment variable
IBM_KEY_FILE and the instance named by IBM_INSTANCE. --submit also requires E36_APPROVED=yes, set by the user after
reviewing the --dry-run estimate.

Modes: --predict (numpy only), --check (P2, needs qiskit), --gate-model (gate-level noise, Aer, local), --power REPS,
--dry-run BACKEND (read-only: transpiles, P1, time estimate), --fake (whole pipeline on a local fake backend with Aer, no
network), --submit BACKEND --part E|AD, --retrieve --part E|AD (fetch a submitted job again), --analyse (all saved
parts), --calibrate-e REPS (false and true detection of rule E on synthetic data).
Add --minimal to any mode to use the minimal design.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

N = 6
A = 0.25
THETA1, EPS1, ETA1 = 0.02, 0.15, 0.04
S2 = (0.0, 0.1, 0.4, 1.6, 6.4)
M_INST = 128
SEED = 36
TILT = (np.pi / 8, np.pi / 4)
OSC = {"L": 0.5, "ms": 1.0, "zz": 1.0}
BACKENDS = ("ibm_pittsburgh", "ibm_aachen", "ibm_kingston", "ibm_boston")
REP_DELAY = 250e-6  # assumed for the time estimate; the default of the chosen backend is stored with the data
GHZ_Q = (1, 2, 3, 4)
GHZ_TAU_US = (0, 20, 40, 80)
GHZ_SHOTS = 4096
UNIT = 64  # shots per bound circuit in the Blocks A-D job (one shot count per job: per-pub shots are deprecated upstream)
PART_SHOTS = {"E": GHZ_SHOTS, "AD": UNIT}  # two jobs: Block E first (small, checks the whole path), then Blocks A-D
PART_CAP = {"E": 300, "AD": 180}  # max_execution_time in QPU seconds per job, a cap on what a job can cost the account
AD_BLOCK = 16  # instances per Blocks A-D job: one job of all 10,496 bound circuits failed with error 6073 (control memory)
AD_MIN_BLOCK = 4  # a block refused with error 6073 is split in halves down to this size
GHZ_FLOOR = 0.25  # Block E uses the longest tau at which C_4(tau) / C_4(0) >= GHZ_FLOOR


# ----------------------------------------------------------------------------------------------- design


def settings(minimal=False):
    """List of settings. Keys: block, tpl (template), state, basis, n, s2, th, eps, eta, shots."""
    out = []

    def add(block, tpl, state, basis, n, s2, th=0.0, eps=0.0, eta=0.0, shots=8192):
        key = (tpl, state, basis, n, s2, th, eps, eta)
        if any(o["key"] == key for o in out):
            return
        out.append(dict(key=key, block=block, tpl=tpl, state=state, basis=basis, n=n, s2=s2, th=th, eps=eps, eta=eta,
                        shots=shots))

    pairs = [("neel", "z"), ("tilt", "z")] + ([] if minimal else [("neel", "x")])
    for state, basis in pairs:
        for th in (0, THETA1, -THETA1, 2 * THETA1, -2 * THETA1):
            add("A", "main", state, basis, 8, 0.0, th=th)
    for n in ((16,) if minimal else (8, 16)):
        for s2 in ((0.0, 1.6, 6.4) if minimal else S2):
            for th in (0, THETA1, -THETA1):
                add("B", "main", "neel", "z", n, s2, th=th, shots=(32768 if s2 == 0 else 16384) if n == 16 else 8192)
    for s2 in ((0.0, 6.4) if minimal else S2):
        add("C", "main", "neel", "z", 16, s2, eps=EPS1, shots=16384)
    if not minimal:
        for s2 in (0.0, 0.1, 1.6):
            for eta in (0, ETA1, -ETA1):
                add("D", "aniso", "neel", "z", 16, s2, eta=eta)
    return out


def phases(tpl, n, s2):
    """Common random phases (M_INST, n) for every setting with equal (template, n, s2)."""
    if s2 == 0:
        return np.zeros((M_INST, n))
    seed = [SEED, n, int(round(s2 * 1000)), 1 if tpl == "aniso" else 0]
    return np.random.default_rng(seed).normal(0.0, np.sqrt(s2), (M_INST, n))


# ----------------------------------------------------------------------------------------------- numpy model

I2 = np.eye(2)
PX = np.array([[0, 1], [1, 0]], complex)
PY = np.array([[0, -1j], [1j, 0]])
PZ = np.diag([1.0, -1.0]).astype(complex)
D = 2 ** N
BITS = (np.arange(D)[:, None] >> np.arange(N)[None, :]) & 1  # bit i of index a = qubit i (qiskit order)
PC = BITS.sum(1)
ZV = 1 - 2 * BITS
QQ = PC[:, None] - PC[None, :]
NEEL = int(sum(1 << i for i in range(1, N, 2)))


def op(single):
    out = np.array([[1.0 + 0j]])
    for k in range(N):
        out = np.kron(out, single.get(N - 1 - k, I2))
    return out


def expmh(h, t):
    w, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * t * w)) @ v.conj().T


HX = sum(op({i: PX}) for i in range(N)) / 2
BONDS = [(i, i + 1) for i in range(0, N - 1, 2)] + [(i, i + 1) for i in range(1, N - 1, 2)]
XXPYY = {b: (op({b[0]: PX, b[1]: PX}) + op({b[0]: PY, b[1]: PY})) / 2 for b in BONDS}
XXMYY = {b: (op({b[0]: PX, b[1]: PX}) - op({b[0]: PY, b[1]: PY})) / 2 for b in BONDS}
PAULI2 = {b: [op({b[0]: p, b[1]: q}) for p in (I2, PX, PY, PZ) for q in (I2, PX, PY, PZ)] for b in BONDS}


def initial_state(state):
    psi = np.zeros(D, complex)
    psi[NEEL] = 1
    if state == "tilt":
        ang, ax = TILT
        gen = (np.cos(ax) * PX + np.sin(ax) * PY) / 2
        psi = op({i: expmh(gen, ang) for i in range(N)}) @ psi
    return psi


def step_unitaries(eps, eta):
    return [expmh(A * (1 + eps) * XXPYY[b], 1.0) @ expmh(eta * XXMYY[b], 1.0) for b in BONDS]


def observables(p):
    stag = (ZV * ((-1.0) ** np.arange(N))).mean(1)
    return dict(L=p[PC != N // 2].sum(), L_up=p[PC > N // 2].sum(), L_dn=p[PC < N // 2].sum(), ms=p @ stag,
                zz=p @ (ZV[:, :-1] * ZV[:, 1:]).mean(1), mz=p @ ZV.mean(1))


def apply_readout(p, ro):
    if not ro:
        return p
    p01, p10 = ro
    t = np.array([[1 - p01, p10], [p01, 1 - p10]])
    pt = p.reshape([2] * N)
    for ax in range(N):  # tensor axis N-1-i is qubit i; the map is the same on every qubit
        pt = np.moveaxis(np.tensordot(t, pt, axes=([1], [ax])), 0, ax)
    return pt.reshape(D)


def simulate(s, noise=None):
    """Exact average over the random phases (density matrix with the dephasing mask). noise: dict(p2, g1, gphi, ro)."""
    psi = initial_state(s["state"])
    rho = np.outer(psi, psi.conj())
    gates = step_unitaries(s["eps"], s["eta"])
    w = expmh(HX, s["th"])
    damp = np.exp(-s["s2"] * QQ ** 2 / 2)
    for _ in range(s["n"]):
        for b, g in zip(BONDS, gates):
            rho = g @ rho @ g.conj().T
            if noise:
                rho = (1 - noise["p2"]) * rho + noise["p2"] * sum(P @ rho @ P.conj().T for P in PAULI2[b]) / 16
        if noise:
            for i in range(N):
                k0 = op({i: np.array([[1, 0], [0, np.sqrt(1 - noise["g1"])]])})
                k1 = op({i: np.array([[0, np.sqrt(noise["g1"])], [0, 0]])})
                rho = k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T
                zi = op({i: PZ})
                rho = (1 - noise["gphi"] / 2) * rho + noise["gphi"] / 2 * zi @ rho @ zi
        rho = w @ rho @ w.conj().T
        rho = rho * damp
    if s["basis"] == "x":
        h = op({i: np.array([[1, 1], [1, -1]]) / np.sqrt(2) for i in range(N)})
        rho = h @ rho @ h.conj().T
    p = apply_readout(np.clip(np.real(np.diag(rho)), 0, None), noise.get("ro") if noise else None)
    return observables(p / p.sum()), p / p.sum()


def pure_probs(s, phis):
    """z (or x) probabilities of one instance with fixed phases, no noise (used by check P2)."""
    psi = initial_state(s["state"])
    gates = step_unitaries(s["eps"], s["eta"])
    w = expmh(HX, s["th"])
    for k in range(s["n"]):
        for g in gates:
            psi = g @ psi
        psi = w @ psi
        psi = np.exp(-1j * phis[k] * (N / 2 - PC)) * psi  # Rz(phi) on every qubit: exp(-i phi Z / 2) per qubit
    if s["basis"] == "x":
        psi = op({i: np.array([[1, 1], [1, -1]]) / np.sqrt(2) for i in range(N)}) @ psi
    return np.abs(psi) ** 2


def psi_n(n, c):
    m = np.arange(1, n)
    return n / 2 + float(np.sum((n - m) * c ** m))


def bounds(s, obs):
    """Generic and symmetry-resolved bounds on |Delta| for the injection of setting s (Neel state only)."""
    if s["th"]:
        g = abs(s["th"]) * N / 2  # per-step integral of ||dH||, dH = H_X
        c = np.exp(-s["s2"] / 2)
    elif s["eta"]:
        g = abs(s["eta"]) * len(BONDS)  # ||(XX - YY)/2|| = 1 per bond
        c = np.exp(-2 * s["s2"])
    else:
        return None
    return dict(generic=2 * s["n"] * g * OSC[obs], resolved=4 * g ** 2 * OSC[obs] * psi_n(s["n"], c))


def noise_from_calibration(cal):
    """Symmetric noise model from calibration medians: CZ error, sx error, T1, T2, readout, step duration (s)."""
    p2 = 1 - (1 - cal["cz"]) ** 2 * (1 - cal["sx"]) ** 12
    g1 = 1 - np.exp(-cal["t_step"] / cal["t1"])
    tphi = 1 / max(1 / cal["t2"] - 1 / (2 * cal["t1"]), 1e-12)
    gphi = 1 - np.exp(-cal["t_step"] / tphi)
    return dict(p2=p2, g1=g1, gphi=gphi, ro=(0.5 * cal["ro"], 1.5 * cal["ro"]))


# ibm_pittsburgh medians read on 2026-12-17 (read-only query); step duration from the transpiled n = 16 template.
CAL_DEFAULT = dict(cz=0.0015, sx=0.0002, t1=292e-6, t2=315e-6, ro=0.0044, t_step=11.9e-6 / 16)


def responses(vals, sets, obs):
    """D_odd, D_even (or Delta for eps) for every injected setting, from a dict key -> observable dict."""
    out = []
    for s in sets:
        if not (s["th"] or s["eps"] or s["eta"]):
            continue
        base = [o for o in sets if o["tpl"] == s["tpl"] and o["state"] == s["state"] and o["basis"] == s["basis"]
                and o["n"] == s["n"] and o["s2"] == s["s2"] and not (o["th"] or o["eps"] or o["eta"])][0]
        delta = vals[s["key"]][obs] - vals[base["key"]][obs]
        out.append((s, delta))
    return out


def predict(minimal):
    sets = settings(minimal)
    noise = noise_from_calibration(CAL_DEFAULT)
    pred = {"ideal": {}, "noisy": {}}
    for s in sets:
        pred["ideal"][str(s["key"])] = simulate(s)[0]
        pred["noisy"][str(s["key"])], p = simulate(s, noise)
        pred["noisy"][str(s["key"])]["_probs"] = p.tolist()
    rows = []
    for model in ("ideal", "noisy"):
        vals = {s["key"]: pred[model][str(s["key"])] for s in sets}
        for obs in ("L", "ms", "zz", "mz", "L_up", "L_dn"):
            for s, d in responses(vals, sets, obs):
                b = bounds(s, obs) if obs in OSC and s["state"] == "neel" and s["basis"] == "z" else None
                rows.append(dict(model=model, obs=obs, block=s["block"], state=s["state"], basis=s["basis"], n=s["n"],
                                 s2=s["s2"], th=s["th"], eps=s["eps"], eta=s["eta"], delta=float(d), bounds=b))
    summary = headline(rows)
    out = dict(minimal=minimal, noise=noise, calibration=CAL_DEFAULT, settings=[{k: v for k, v in s.items() if k != "key"}
               for s in sets], rows=rows, headline=summary, budget=budget(sets),
               block_E_independent_noise=dict(D_q_equal_T2=ghz_predict(), excess_X_q=0.0, b=0.0))
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / ("e36_predictions_minimal.json" if minimal else "e36_predictions.json")
    path.write_text(json.dumps(out, indent=1, default=float))
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"budget: {out['budget']}")
    print(f"wrote {path.relative_to(ROOT)}")


def headline(rows):
    def get(model, obs, block, n, s2, th=0.0, eps=0.0, state="neel", basis="z"):
        for r in rows:
            if (r["model"], r["obs"], r["block"], r["n"], r["s2"], r["th"], r["eps"], r["state"], r["basis"]) == \
                    (model, obs, block, n, s2, th, eps, state, basis):
                return r["delta"]
        return np.nan

    h = {}
    for model in [m for m in ("ideal", "noisy", "gate") if any(r["model"] == m for r in rows)]:
        dp, dm = get(model, "L", "A", 8, 0.0, 2 * THETA1), get(model, "L", "A", 8, 0.0, -2 * THETA1)
        d1p, d1m = get(model, "L", "A", 8, 0.0, THETA1), get(model, "L", "A", 8, 0.0, -THETA1)
        h[f"{model} H1a Neel L: D_odd(2th1), D_even(2th1), D_even ratio"] = (
            round((dp - dm) / 2, 6), round((dp + dm) / 2, 5), round((dp + dm) / (d1p + d1m), 3))
        tp, tm = get(model, "L", "A", 8, 0.0, THETA1, state="tilt"), get(model, "L", "A", 8, 0.0, -THETA1, state="tilt")
        h[f"{model} H1b tilted L: D_odd(th1), D_even(th1)"] = (round((tp - tm) / 2, 5), round((tp + tm) / 2, 5))
        xp, xm = get(model, "mz", "A", 8, 0.0, THETA1, basis="x"), get(model, "mz", "A", 8, 0.0, -THETA1, basis="x")
        h[f"{model} H1c Neel mean X: D_odd(th1)"] = round((xp - xm) / 2, 5)
        de = lambda obs, s2: (get(model, obs, "B", 16, s2, THETA1) + get(model, obs, "B", 16, s2, -THETA1)) / 2
        h[f"{model} H2 R_L(s2) n=16"] = [round(de("L", s2) / de("L", 0.0), 3) for s2 in S2]
        h[f"{model} H3 R_eps_ms(s2), R_kap_ms(s2) n=16"] = (
            [round(get(model, "ms", "C", 16, s2, eps=EPS1) / get(model, "ms", "C", 16, 0.0, eps=EPS1), 3) for s2 in S2],
            [round(de("ms", s2) / de("ms", 0.0), 3) for s2 in S2])
    return h


def budget(sets):
    shots = sum(s["shots"] for s in sets)
    dur = {8: 7.0e-6, 16: 11.9e-6, 24: 16.8e-6}  # transpiled durations on ibm_pittsburgh, 2026-12-17
    sec = sum(s["shots"] * (REP_DELAY + dur[s["n"]] * (1.7 if s["tpl"] == "aniso" else 1.0) + 2e-6) for s in sets)
    sec_e = sum(g["shots"] * (REP_DELAY + g["tau"] * 1e-6 + 3e-6) for g in ghz_settings())
    return dict(settings=len(sets), shots=shots, seconds_without_service_overhead=round(sec, 1),
                block_E=dict(circuits=len(ghz_settings()), shots=GHZ_SHOTS * len(ghz_settings()), seconds=round(sec_e, 1)))


# ----------------------------------------------------------------------------------------------- qiskit side


def template(n, state, basis, tpl):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter, ParameterVector
    from qiskit.circuit.library import XXMinusYYGate, XXPlusYYGate

    a, th, eta = Parameter("a"), Parameter("th"), Parameter("eta")
    phi = ParameterVector("phi", n)
    qc = QuantumCircuit(N, N)
    for i in range(1, N, 2):
        qc.x(i)
    if state == "tilt":
        for i in range(N):
            qc.r(TILT[0], TILT[1], i)
    for k in range(n):
        for b in BONDS:
            qc.append(XXPlusYYGate(2 * a), list(b))
            if tpl == "aniso":
                qc.append(XXMinusYYGate(2 * eta), list(b))
        for i in range(N):
            qc.rx(th, i)  # Rx(th) = exp(-i th X / 2), so the layer is exp(-i th H_X) with H_X = sum X / 2
        for i in range(N):
            qc.rz(phi[k], i)
    if basis == "x":
        qc.h(range(N))
    qc.measure(range(N), range(N))
    return qc


def bind_values(circ, s):
    """Parameter array (M_INST, P) in the order of circ.parameters."""
    ph = phases(s["tpl"], s["n"], s["s2"])
    cols = []
    for p in circ.parameters:
        name = p.name
        if name == "a":
            cols.append(np.full(M_INST, A * (1 + s["eps"])))
        elif name == "th":
            cols.append(np.full(M_INST, s["th"]))
        elif name == "eta":
            cols.append(np.full(M_INST, s["eta"]))
        elif name.startswith("phi["):
            cols.append(ph[:, int(name[4:-1])])
        else:
            raise ValueError(name)
    return np.stack(cols, 1)


def check_p2():
    """P2: qiskit Statevector of bound circuits against the numpy model."""
    from qiskit.quantum_info import Statevector

    sets = settings()
    picks = [s for s in sets if s["block"] == "A"][:6] + [s for s in sets if s["basis"] == "x"][1:2] + \
            [s for s in sets if s["s2"] > 0][:3] + [s for s in sets if s["block"] in ("C", "D") and s["s2"] > 0][:2]
    worst = 0.0
    for s in picks:
        qc = template(s["n"], s["state"], s["basis"], s["tpl"]).remove_final_measurements(inplace=False)
        vals = bind_values(qc, s)[3]
        bound = qc.assign_parameters(dict(zip(qc.parameters, vals)))
        p_q = Statevector(bound).probabilities()
        p_n = pure_probs(s, phases(s["tpl"], s["n"], s["s2"])[3])
        worst = max(worst, float(np.max(np.abs(p_q - p_n))))
    print(f"P2: max |p_qiskit - p_numpy| over {len(picks)} settings = {worst:.2e} ->", "pass" if worst < 1e-9 else "FAIL")
    return worst < 1e-9


def service():
    from qiskit_ibm_runtime import QiskitRuntimeService

    kf, inst = os.environ.get("IBM_KEY_FILE"), os.environ.get("IBM_INSTANCE")
    if not kf or not inst:
        sys.exit("set IBM_KEY_FILE and IBM_INSTANCE (credentials are never stored in this repository)")
    key = json.load(open(os.path.expanduser(kf)))["apikey"]
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=key, instance=inst)


def best_line(be):
    t = be.target
    cz = {q: p.error for q, p in t["cz"].items() if p is not None and p.error is not None}
    ro = {q[0]: p.error for q, p in t["measure"].items() if p is not None and p.error is not None}
    adj = {}
    for u, v in cz:
        adj.setdefault(u, set()).add(v)
    best = [np.inf, None]

    def dfs(path, cost):
        if len(path) == N:
            c = cost + sum(ro.get(q, 1.0) for q in path) / N
            if c < best[0]:
                best[:] = [c, list(path)]
            return
        for w in adj.get(path[-1], ()):
            if w not in path and cz.get((path[-1], w), 1.0) < 0.01:
                dfs(path + [w], cost + cz[(path[-1], w)])

    for q in range(be.num_qubits):
        dfs([q], 0.0)
    return best


def check_transpiled(sets, tpls, line, per_template=3):
    """P2b: the transpiled (ISA) circuits, bound and restricted to the line, against the numpy model. Several settings
    per template, instances 0 and 5. Returns the largest probability difference."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    worst = 0.0
    for key, t in tpls.items():
        tq = t["circ"]
        mine = [s for s in sets if (s["n"], s["state"], s["basis"], s["tpl"]) == key]
        mine = sorted(mine, key=lambda s: (-(s["s2"] > 0), -abs(s["th"]), -abs(s["eps"]), -abs(s["eta"])))[:per_template]
        pos = {p: i for i, p in enumerate(line)}
        small = QuantumCircuit(N)
        for inst in tq.data:
            name = inst.operation.name
            phys = [tq.find_bit(q).index for q in inst.qubits]
            if name == "measure":
                assert pos[phys[0]] == tq.find_bit(inst.clbits[0]).index, "measure map"
                continue
            if name == "barrier":
                continue
            assert all(p in pos for p in phys), f"gate {name} off the line"
            small.append(inst.operation, [pos[p] for p in phys])
        for s in mine:
            vals = bind_values(tq, s)
            for m in (0, 5):
                bound = small.assign_parameters(dict(zip(tq.parameters, vals[m]))) if small.parameters else small
                pq = Statevector(bound).probabilities()
                pn = pure_probs(s, phases(s["tpl"], s["n"], s["s2"])[m])
                worst = max(worst, float(np.max(np.abs(pq - pn))))
    return worst


def transpile_all(be, line, minimal):
    from qiskit import transpile

    sets = settings(minimal)
    tpls = {}
    for s in sets:
        k = (s["n"], s["state"], s["basis"], s["tpl"])
        if k not in tpls:
            tq = transpile(template(*k), be, optimization_level=1, initial_layout=line, seed_transpiler=1)
            ops = dict(tq.count_ops())
            ok = ops.get("cz", 0) == (20 if s["tpl"] == "aniso" else 10) * s["n"] and "swap" not in ops
            phys = sorted({tq.find_bit(q).index for inst in tq.data if inst.operation.name == "cz" for q in inst.qubits})
            ok = ok and phys == sorted(line)
            tpls[k] = dict(circ=tq, p1=ok, cz=ops.get("cz", 0), dur=tq.estimate_duration(be.target, unit="s"))
    return sets, tpls


def calibration_of(be, line):
    t = be.target
    return dict(backend=be.name, line=line,
                t1=[t.qubit_properties[q].t1 for q in line], t2=[t.qubit_properties[q].t2 for q in line],
                readout=[t["measure"][(q,)].error for q in line],
                cz={f"{u}-{v}": t["cz"][(u, v)].error for u, v in zip(line[:-1], line[1:])},
                sx=[t["sx"][(q,)].error for q in line])


def dry_run(name, minimal):
    be = service().backend(name)
    cost, line = best_line(be)
    sets, tpls = transpile_all(be, line, minimal)
    gtpls = transpile_ghz(be, line)
    rep = getattr(be, "default_rep_delay", None) or REP_DELAY
    sec = sum(s["shots"] * (rep + tpls[(s["n"], s["state"], s["basis"], s["tpl"])]["dur"] + 2e-6) for s in sets)
    sec_e = sum(g["shots"] * (rep + gtpls[g["key"]]["dur"] + 2e-6) for g in ghz_settings())
    print(f"{name}: line {line}, score {cost:.4f}, pending jobs {be.status().pending_jobs}, dt {be.dt * 1e9:.3f} ns, "
          f"default rep_delay {rep * 1e6:.0f} us")
    for k, v in tpls.items():
        print(f"  template {k}: cz {v['cz']}, duration {v['dur'] * 1e6:.1f} us, P1 {'pass' if v['p1'] else 'FAIL'}")
    print(f"  Block E: {len(gtpls)} circuits, P1 {'pass' if all(v['p1'] for v in gtpls.values()) else 'FAIL'}, "
          f"longest {max(v['dur'] for v in gtpls.values()) * 1e6:.1f} us")
    print(f"  P2b (transpiled circuits against the numpy model): largest difference "
          f"{check_transpiled(sets, tpls, line):.1e}")
    cal = safe(calibration_of, be, line)
    print(f"  calibration of the line: {cal if isinstance(cal, str) else 'read'}")
    bound = sum(M_INST * reps_of(s) for s in sets)
    print(f"  job E: {len(gtpls)} circuits x {GHZ_SHOTS} shots, about {sec_e:.0f} s, cap {PART_CAP['E']} s")
    print(f"  job AD: {len(sets)} settings, {bound} bound circuits x {UNIT} shots = {sum(s['shots'] for s in sets)} "
          f"shots, about {sec:.0f} s plus the per-circuit overhead, cap {PART_CAP['AD']} s")
    print(f"  total about {sec + sec_e:.0f} s of QPU time before overhead. Nothing was submitted.")


def reps_of(s):
    """Bound copies per instance: a setting with s["shots"] shots runs each of its M_INST instances
    s["shots"] / (M_INST UNIT) times with UNIT shots (1, 2 or 4)."""
    r, rest = divmod(s["shots"], M_INST * UNIT)
    assert r >= 1 and rest == 0, s["key"]
    return r


def counts_array(pub_result, reps, m_inst=M_INST):
    """(m_inst, 2^N) counts from one pub result whose bindings are each instance repeated reps times in a row."""
    bits = pub_result.data.c
    assert bits.shape == (m_inst * reps,), bits.shape
    out = np.zeros((m_inst, D))
    for j in range(m_inst * reps):
        for b, c in bits.get_counts(j).items():
            out[j // reps, int(b, 2)] += c
    return out


# ----------------------------------------------------------------------------------------------- Block E (native dephasing)


def ghz_settings():
    """GHZ_q on qubits 0..q-1 of the line (site 0), and the single-qubit echo of each of qubits 1..3 alone (site i),
    which gives the uncorrelated prediction sum_i d_i for every q without assuming equal T2."""
    ghz = [dict(key=("ghz", q, tau, basis), block="E", q=q, site=0, tau=tau, basis=basis, shots=GHZ_SHOTS)
           for q in GHZ_Q for tau in GHZ_TAU_US for basis in ("x", "y")]
    echo = [dict(key=("echo", i, tau, basis), block="E", q=1, site=i, tau=tau, basis=basis, shots=GHZ_SHOTS)
            for i in range(1, max(GHZ_Q)) for tau in GHZ_TAU_US for basis in ("x", "y")]
    return ghz + echo


def ghz_template(q, tau_us, basis, dt, align, site=0):
    """GHZ on qubits site..site+q-1 of the line, two echo pulses (CPMG-2) inside a delay tau, disentangle, measure qubit
    site in the x or y basis. <X> + i<Y> of that qubit is the coherence between |0..0> and |1..1> (charge q), up to
    readout. q = 1 is the plain echo of one qubit, with the other qubits idle in |0>."""
    from qiskit import QuantumCircuit

    quarter = int(align * round(tau_us * 1e-6 / 4 / dt / align))
    qs = list(range(site, site + q))
    qc = QuantumCircuit(N, 1)  # delay tau/4, X, delay tau/2, X, delay tau/4
    qc.h(site)
    for i in qs[:-1]:
        qc.cx(i, i + 1)
    for part, pulse in ((quarter, True), (2 * quarter, True), (quarter, False)):
        qc.barrier(qs)
        if part:
            qc.delay(part, qs, unit="dt")
        if pulse:
            qc.barrier(qs)
            qc.x(qs)
    qc.barrier(qs)
    for i in reversed(qs[:-1]):
        qc.cx(i, i + 1)
    if basis == "y":
        qc.sdg(site)
    qc.h(site)
    qc.measure(site, 0)
    return qc, quarter


def transpile_ghz(be, line):
    from qiskit import transpile

    t = be.target
    align = max(16, t.granularity or 1, t.pulse_alignment or 1, t.acquire_alignment or 1)
    out = {}
    for g in ghz_settings():
        qc, quarter = ghz_template(g["q"], g["tau"], g["basis"], be.dt, align, g["site"])
        tq = transpile(qc, be, optimization_level=1, initial_layout=line, seed_transpiler=1)
        ops = dict(tq.count_ops())
        phys = {tq.find_bit(x).index for inst in tq.data if inst.operation.name == "cz" for x in inst.qubits}
        meas = [tq.find_bit(inst.qubits[0]).index for inst in tq.data if inst.operation.name == "measure"]
        ok = ops.get("cz", 0) == 2 * (g["q"] - 1) and "swap" not in ops and \
            phys <= set(line[g["site"]:g["site"] + g["q"]]) and ops.get("x", 0) >= 2 * g["q"] and \
            meas == [line[g["site"]]]
        out[g["key"]] = dict(circ=tq, p1=ok, cz=ops.get("cz", 0), tau_dt=4 * quarter,
                             dur=tq.estimate_duration(be.target, unit="s"))
    return out


def ghz_predict(cal=None):
    """Independent (uncorrelated) dephasing and relaxation: the echo coherence of GHZ_q falls as the product of the
    single-qubit echo coherences, D_q(tau) = sum_{i<q} d_i(tau), so the excess X_q = 0 and b = 0 for any T2 of the
    single qubits. The table gives D_q(tau) for equal T2 (the median reported value)."""
    cal = cal or CAL_DEFAULT
    return {f"q={q} tau={tau}": float(q * tau * 1e-6 / cal["t2"]) for q in GHZ_Q for tau in GHZ_TAU_US}


def analyse_ghz(graw, n_boot=4000):
    """graw: key -> (n0, n). d_i(tau) = single-qubit echo decay of qubit i (i = 0 is GHZ_1), D_q(tau) = GHZ_q decay,
    excess X_q = D_q - sum_{i<q} d_i = b q (q - 1) for Gaussian phase noise with equal covariance b between qubits
    (b = 0 for uncorrelated noise, whatever the T2 of each qubit). b by least squares through 0 over q = 2..4.
    Decision at the longest tau with C_4(tau) / C_4(0) >= GHZ_FLOOR. Parametric bootstrap on the counts."""
    rng = np.random.default_rng(SEED)
    keys = [g["key"] for g in ghz_settings()]
    if any(str(k) not in graw for k in keys):
        return None
    n0 = np.array([graw[str(k)][0] for k in keys], float)
    nn = np.array([graw[str(k)][1] for k in keys], float)
    boot = np.vstack([n0, rng.binomial(nn.astype(int), n0 / nn, (n_boot, len(keys)))])  # row 0 = data
    ev = 2 * boot / nn - 1  # <X> or <Y> per circuit
    pos = {k: j for j, k in enumerate(keys)}

    def coh(kind, j, tau):
        return np.sqrt(ev[:, pos[(kind, j, tau, "x")]] ** 2 + ev[:, pos[(kind, j, tau, "y")]] ** 2)

    def dec(kind, j, tau):
        return -np.log(np.clip(coh(kind, j, tau) / coh(kind, j, 0), 1e-6, None))

    def summ(x):
        return dict(value=float(x[0]), CI95=np.quantile(x[1:], [0.025, 0.975]).tolist(),
                    LCB95=float(np.quantile(x[1:], 0.05)), UCB95=float(np.quantile(x[1:], 0.95)))

    qmax = max(GHZ_Q)
    kq = np.array([q * (q - 1) for q in GHZ_Q[1:]], float)
    rep = {"C_ghz": {f"q={q} tau={tau}": float(coh("ghz", q, tau)[0]) for q in GHZ_Q for tau in GHZ_TAU_US},
           "C_echo": {f"i={i} tau={tau}": float(coh("echo", i, tau)[0]) for i in range(1, qmax) for tau in GHZ_TAU_US},
           "ratio_q4": {f"tau={tau}": float(coh("ghz", qmax, tau)[0] / coh("ghz", qmax, 0)[0]) for tau in GHZ_TAU_US[1:]}}
    for tau in GHZ_TAU_US[1:]:
        d = np.stack([dec("ghz", 1, tau)] + [dec("echo", i, tau) for i in range(1, qmax)], 1)  # (boot+1, qmax)
        dq = np.stack([dec("ghz", q, tau) for q in GHZ_Q], 1)
        xq = np.stack([dq[:, j] - d[:, :q].sum(1) for j, q in enumerate(GHZ_Q) if q > 1], 1)
        b = xq @ kq / (kq @ kq)
        dbar = d.mean(1)
        a = dbar - b  # D_q = a q + b q^2 for equal single-qubit decay dbar
        rates = dict(gamma_loc=summ(a / (2 * tau * 1e-6)), gamma_col=summ(b / (2 * tau * 1e-6)),
                     gamma_c_star_N6=summ(b / (2 * tau * 1e-6) + a / (2 * tau * 1e-6) / N))
        rep[f"tau={tau}"] = dict(D_q=[float(x) for x in dq[0]], d_i=[float(x) for x in d[0]],
                                 excess_X_q=[float(x) for x in xq[0]], residual_X_q=[float(x) for x in xq[0] - b[0] * kq], b=summ(b), mean_single=summ(dbar),
                                 correlated_fraction=summ(b / dbar), effective_rates_per_s=rates)
    valid = [tau for tau in GHZ_TAU_US[1:] if rep["ratio_q4"][f"tau={tau}"] >= GHZ_FLOOR]
    rep["tau_used"] = max(valid) if valid else None
    if rep["tau_used"] is None:
        rep["native_collective_detected"] = None  # undetermined: every GHZ_4 contrast below the floor
        rep["anticorrelated"] = None
    else:
        bb = rep[f"tau={rep['tau_used']}"]["b"]
        rep["native_collective_detected"] = bool(bb["LCB95"] > 0)
        rep["anticorrelated"] = bool(bb["UCB95"] < 0)
    return rep


def index_of(part, sets, start=None):
    """Pub order of job part "E" (Block E) or "AD" (Blocks A-D), a fixed random permutation (seed 36, and the first
    instance of the block for a Blocks A-D job), so that drift during a job is not aligned with s2, theta, epsilon, q or
    tau. --retrieve rebuilds the same order."""
    kind, items = ("ghz", ghz_settings()) if part == "E" else ("main", sets)
    seed = SEED if start is None else [SEED, start]
    return [(kind, items[k]) for k in np.random.default_rng(seed).permutation(len(items))]


def build_pubs(index, tpls, gtpls, inst=(0, M_INST)):
    """Pubs without their own shots. Blocks A-D: instances inst[0]..inst[1]-1, each bound reps_of(s) times in a row,
    UNIT shots per bound circuit. Block E: no parameters, GHZ_SHOTS per circuit."""
    pubs = []
    for kind, s in index:
        if kind == "main":
            tq = tpls[(s["n"], s["state"], s["basis"], s["tpl"])]["circ"]
            pubs.append((tq, np.repeat(bind_values(tq, s)[inst[0]:inst[1]], reps_of(s), axis=0)))
        else:
            pubs.append((gtpls[s["key"]]["circ"],))
    return pubs


def run_part(sampler, part, sets, tpls, gtpls, shots):
    index = index_of(part, sets)
    return sampler.run(build_pubs(index, tpls, gtpls), shots=shots), index


def decode(index, res, m_inst=M_INST):
    raw, graw = {}, {}
    for (kind, s), r in zip(index, res):
        if kind == "main":
            raw[str(s["key"])] = counts_array(r, reps_of(s), m_inst).tolist()
        else:
            c = r.data.c.get_counts()
            graw[str(s["key"])] = [int(c.get("0", 0)), int(sum(c.values()))]
    return raw, graw


def report_ghz(graw):
    rep = analyse_ghz(graw)
    if rep is None:
        return rep
    tau = rep["tau_used"]
    if tau is None:
        print(f"E: undetermined, C_4/C_4(0) = {rep['ratio_q4']} all below {GHZ_FLOOR}")
        return rep
    t = rep[f"tau={tau}"]
    verdict = {True: "detected", False: "not detected"}[rep["native_collective_detected"]]
    print(f"E at tau = {tau} us: D_q {[round(x, 3) for x in t['D_q']]}, d_i {[round(x, 3) for x in t['d_i']]}, "
          f"excess {[round(x, 3) for x in t['excess_X_q']]}, b {t['b']['value']:.4f} (LCB95 {t['b']['LCB95']:.4f}, "
          f"UCB95 {t['b']['UCB95']:.4f}), correlated fraction {t['correlated_fraction']['value']:.3f}, "
          f"native collective dephasing {verdict}{', anticorrelated' if rep['anticorrelated'] else ''}")
    return rep


def fake(minimal):
    """Smoke test of the whole pipeline on a local fake backend (Aer with its noise model), 8 shots per instance."""
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeFez

    be = FakeFez()
    cost, line = best_line(be)
    sets, tpls = transpile_all(be, line, minimal=True)
    gtpls = transpile_ghz(be, line)
    ok = all(v["p1"] for v in tpls.values()) and all(v["p1"] for v in gtpls.values())
    print(f"fake backend {be.name}, line {line}, P1 {'pass' if ok else 'FAIL'}")
    t0 = time.time()
    job_e, index_e = run_part(SamplerV2(mode=be), "E", sets, tpls, gtpls, shots=1024)
    job_a, index_a = run_part(SamplerV2(mode=be), "AD", sets, tpls, gtpls, shots=8)
    _, graw = decode(index_e, job_e.result())
    raw, _ = decode(index_a, job_a.result())
    print(f"{len(raw) + len(graw)} settings simulated in {time.time() - t0:.0f} s; analysis of the smoke-test counts:")
    analyse_counts(raw, sets, save=None)
    report_ghz(graw)


def configure(sampler, cap):
    """Stated explicitly so that no server default changes the circuits: no dynamical decoupling (it would add
    pulses inside the Block E delays and the idle times), no gate or measurement twirling, qubits reset between
    shots, classified (0/1) readout. rep_delay is the backend default and is stored with the data."""
    o = sampler.options
    o.dynamical_decoupling.enable = False
    o.twirling.enable_gates = False
    o.twirling.enable_measure = False
    o.execution.init_qubits = True
    o.execution.meas_type = "classified"
    o.max_execution_time = cap
    return sampler


def job_file(part):
    return RESULTS / f"e36_job_{part}.json"


def raw_file(part):
    return RESULTS / f"e36_raw_{part}.npz"


def safe(fn, *a):
    try:
        return fn(*a)
    except Exception as ex:  # metadata only: never stop a submission or lose a job id over it
        return f"unavailable: {type(ex).__name__}: {ex}"


def ad_label(a, b):
    return f"AD{a:03d}-{b:03d}"


def ad_blocks():
    """(first, last + 1, label) of every Blocks A-D job whose raw counts are saved."""
    out = []
    for f in sorted(RESULTS.glob("e36_raw_AD*-*.npz")):
        a, b = (int(x) for x in f.stem.split("_AD")[1].split("-"))
        out.append((a, b, ad_label(a, b)))
    return out


def ad_todo():
    """Instance ranges of Blocks A-D still without raw counts: blocks of AD_BLOCK, a partly covered block split in
    halves, so that no instance is measured twice. Stops if a submitted job has no raw counts yet."""
    covered = np.zeros(M_INST, bool)
    for a, b, _ in ad_blocks():
        covered[a:b] = True
    for f in RESULTS.glob("e36_job_AD*-*.json"):
        if "failed6073" not in f.stem and not raw_file(json.loads(f.read_text())["part"]).exists():
            sys.exit(f"{f.name} has no raw counts: run --retrieve --part AD first; nothing submitted")
    out = []

    def add(a, b):
        if covered[a:b].all():
            return
        if not covered[a:b].any():
            out.append((a, b, ad_label(a, b)))
            return
        h = (a + b) // 2
        add(a, h)
        add(h, b)

    for a in range(0, M_INST, AD_BLOCK):
        add(a, min(a + AD_BLOCK, M_INST))
    return out


def submit(name, minimal, part, max_jobs=None):
    """Submit Block E (one job) or Blocks A-D (one job per block of AD_BLOCK instances, every setting in each). The job
    id is written as soon as a job exists, the raw counts before any analysis."""
    if os.environ.get("E36_APPROVED") != "yes":
        sys.exit("E36_APPROVED=yes is not set: the user approves the QPU time after reviewing --dry-run")
    if part == "E" and job_file("E").exists():
        sys.exit(f"{job_file('E')} exists: Block E was already submitted, use --retrieve --part E")
    if part == "AD" and not raw_file("E").exists():
        sys.exit("Block E (--part E) runs and is checked first; nothing submitted")
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.exceptions import RuntimeJobFailureError

    be = service().backend(name)
    if part == "AD":
        meta_e = json.loads(job_file("E").read_text())
        if meta_e["backend"] != name:
            sys.exit(f"Block E ran on {meta_e['backend']}; nothing submitted")
        cost, line = None, meta_e["line"]
    else:
        cost, line = best_line(be)
    sets, tpls = transpile_all(be, line, minimal)
    gtpls = transpile_ghz(be, line)
    if not (all(v["p1"] for v in tpls.values()) and all(v["p1"] for v in gtpls.values())):
        sys.exit("P1 failed: nothing submitted")
    worst = check_transpiled(sets, tpls, line)
    if worst > 1e-9:
        sys.exit(f"P2b failed ({worst:.1e}): nothing submitted")
    base = dict(backend=name, line=line, score=cost, minimal=minimal, p2b_worst=worst,
                calibration=safe(calibration_of, be, line), default_rep_delay=getattr(be, "default_rep_delay", None),
                dt=be.dt, step_s={str(n): tpls[(n, "neel", "z", "main")]["dur"] / n for n in (8, 16)},
                shots_per_bound_circuit=PART_SHOTS[part], max_execution_time=PART_CAP[part])
    if part == "E":
        base["ghz_tau_dt"] = {str(k): v["tau_dt"] for k, v in gtpls.items()}
        todo = [(None, None, "E")]
    else:
        todo = ad_todo()
        print(f"Blocks A-D still to run: {[t[2] for t in todo]}")
    done = 0
    while todo:
        a, b, label = todo.pop(0)
        if raw_file(label).exists():
            continue
        if max_jobs is not None and done >= max_jobs:
            print(f"stopped after {done} new job(s) (--max-jobs); {label} and later blocks not submitted")
            return
        if job_file(label).exists():
            sys.exit(f"{job_file(label)} exists without raw counts: run --retrieve --part {part} first")
        sampler = configure(SamplerV2(mode=be), PART_CAP[part])
        index = index_of(part, sets, a)
        pubs = build_pubs(index, tpls, gtpls, (a, b)) if part == "AD" else build_pubs(index, tpls, gtpls)
        job = sampler.run(pubs, shots=PART_SHOTS[part])
        meta = dict(base, part=label, instances=None if a is None else [a, b], options=str(sampler.options),
                    job_id=job.job_id(), submitted=time.strftime("%Y-%m-%dT%H:%M:%S"))
        job_file(label).write_text(json.dumps(meta, indent=1, default=str))
        print(f"submitted {label}, job {job.job_id()} on {name}, line {line}; waiting for the result")
        try:
            collect(job, index, meta, label)
            done += 1
        except RuntimeJobFailureError as ex:
            if part == "AD" and "6073" in str(ex) and b - a > AD_MIN_BLOCK:
                job_file(label).rename(RESULTS / f"e36_job_{label}_failed6073_{meta['job_id']}.json")
                h = (a + b) // 2
                todo[:0] = [(a, h, ad_label(a, h)), (h, b, ad_label(h, b))]
                print(f"{label} refused by the control hardware (6073): split into {ad_label(a, h)} and {ad_label(h, b)}")
                continue
            raise


def collect(job, index, meta, label):
    """Wait for the job, save the raw counts first, then analyse every saved part."""
    res = job.result()
    inst = meta.get("instances")
    raw, graw = decode(index, res, M_INST if not inst else inst[1] - inst[0])
    out = raw_file(label)
    if out.exists():
        sys.exit(f"{out} exists: not overwritten")
    np.savez_compressed(out, raw=json.dumps(raw), graw=json.dumps(graw), meta=json.dumps(meta, default=str))
    print(f"raw counts saved to {out}")
    extra = dict(usage_seconds=safe(job.usage), metrics=safe(job.metrics))
    (RESULTS / f"e36_job_metrics_{label}.json").write_text(json.dumps(extra, indent=1, default=str))
    print(f"QPU usage of {label}: {extra['usage_seconds']} s")
    finish()


def retrieve(part):
    """Fetch every submitted job of the part whose raw counts are missing, by the ids in results/e36_job_*.json, and
    rebuild the pub order (seeded)."""
    files = [job_file("E")] if part == "E" else sorted(RESULTS.glob("e36_job_AD*-*.json"))
    for f in files:
        if "failed6073" in f.stem:
            continue
        meta = json.loads(f.read_text())
        label = meta["part"]
        if raw_file(label).exists():
            continue
        job = service().job(meta["job_id"])
        print(f"{label} job {meta['job_id']}: {job.status()}")
        inst = meta.get("instances")
        collect(job, index_of(part, settings(meta["minimal"]), None if not inst else inst[0]), meta, label)


EXPECTED = ("H1a", "H1b", "H1", "H2", "H3", "H4", "H5")


def finish():
    """Analyse whatever parts are saved and write results/e36_results.json."""
    raw, graw, metas = {}, {}, {}
    if raw_file("E").exists():
        z = np.load(raw_file("E"))
        graw = json.loads(str(z["graw"]))
        metas["E"] = json.loads(str(z["meta"]))
    blocks = ad_blocks()
    covered = np.zeros(M_INST, int)
    for a, b, label in blocks:
        z = np.load(raw_file(label))
        covered[a:b] += 1
        for k, v in json.loads(str(z["raw"])).items():
            raw.setdefault(k, np.zeros((M_INST, D)))[a:b] = np.array(v)
        metas.setdefault("AD", json.loads(str(z["meta"])))
    if blocks and not (covered == 1).all():
        print(f"Blocks A-D: instances covered {int((covered > 0).sum())} of {M_INST}; analysed when all are in")
        metas.pop("AD", None)
    rep = {"parts": sorted(metas), "AD_blocks": [x[2] for x in blocks]}
    if "AD" in metas:
        minimal = metas["AD"]["minimal"]
        rep.update(analyse_counts(raw, settings(minimal)))
        expected = EXPECTED + (() if minimal else ("H1c_secondary", "D_descriptive"))
        rep["missing_rules"] = [k for k in expected if k not in rep]
        if rep["missing_rules"]:
            print("MISSING RULES (data or analysis problem):", rep["missing_rules"])
    if "E" in metas:
        rep["E"] = report_ghz(graw)
        e, step = rep["E"], metas["E"].get("step_s", {}).get("16")
        if e and e["tau_used"] is not None and isinstance(step, float):
            rep["E_vs_engineered"] = dict(
                native_gamma_c_star_per_s=e[f"tau={e['tau_used']}"]["effective_rates_per_s"]["gamma_c_star_N6"],
                engineered_gamma_c_per_s={str(s2): s2 / (4 * step) for s2 in S2}, step_s=step)
    (RESULTS / "e36_results.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


# ----------------------------------------------------------------------------------------------- analysis


def per_instance(counts):
    """(M_INST, n_obs) observable means per instance from (M_INST, 2^N) counts."""
    p = counts / counts.sum(1, keepdims=True)
    return {k: np.array([observables(pi)[k] for pi in p]) for k in ("L", "L_up", "L_dn", "ms", "zz", "mz")}


def analyse_counts(raw, sets, n_boot=4000, save=None):
    """Bootstrap over instances (the same index vector for every setting, which pairs settings with equal phases and
    is an ordinary bootstrap for independent ones). Prints and returns the H1-H5 statistics as fixed in the docstring."""
    rng = np.random.default_rng(SEED)
    inst = {str(s["key"]): per_instance(np.array(raw[str(s["key"])])) for s in sets if str(s["key"]) in raw}
    idx = rng.integers(0, M_INST, (n_boot, M_INST))
    every = np.arange(M_INST)

    def find(**kw):
        for s in sets:
            if all(s[k] == v for k, v in kw.items()) and str(s["key"]) in inst:
                return s
        return None

    def m(s, obs, i):
        return inst[str(s["key"])][obs][i].mean()

    def stat(fn):
        """Point value, bootstrap values; fn maps an index vector to a number (NaN if a setting is missing)."""
        try:
            return fn(every), np.array([fn(i) for i in idx])
        except TypeError:
            return None

    def summ(st):
        if st is None:
            return None
        p, b = st
        return dict(value=float(p), CI95=np.quantile(b, [0.025, 0.975]).tolist(), LCB95=float(np.quantile(b, 0.05)),
                    UCB95=float(np.quantile(b, 0.95)), UCB95_abs=float(np.quantile(np.abs(b), 0.95)))

    def sets_for(state, basis, n, s2, tpl="main", eps=0.0, eta=0.0):
        base = dict(tpl=tpl, state=state, basis=basis, n=n, s2=s2, eps=0.0, eta=0.0)
        return lambda th=0.0, eps=eps, eta=eta: find(**dict(base, th=th, eps=eps, eta=eta))

    def d_odd(g, th, obs):
        sp, sm = g(th), g(-th)
        return None if not (sp and sm) else stat(lambda i: (m(sp, obs, i) - m(sm, obs, i)) / 2)

    def d_even(g, th, obs, key="th"):
        s0 = g()
        sp, sm = (g(th), g(-th)) if key == "th" else (g(eta=th), g(eta=-th))
        if not (s0 and sp and sm):
            return None
        return stat(lambda i: (m(sp, obs, i) + m(sm, obs, i)) / 2 - m(s0, obs, i))

    def ratio(a, b):
        return None if a is None or b is None else (a[0] / b[0], a[1] / b[1])

    rep = {}
    # H1
    ga, gt, gx = sets_for("neel", "z", 8, 0.0), sets_for("tilt", "z", 8, 0.0), sets_for("neel", "x", 8, 0.0)
    do, de, de1 = d_odd(ga, 2 * THETA1, "L"), d_even(ga, 2 * THETA1, "L"), d_even(ga, THETA1, "L")
    if do and de:
        so, se = summ(do), summ(de)
        rep["H1a"] = dict(D_odd_2th1=so, D_even_2th1=se,
                          supported=bool(so["UCB95_abs"] <= 0.25 * se["value"] and se["LCB95"] > 0))
        rep["H1_reported"] = dict(D_even_ratio=summ(ratio(de, de1)),
                                  **{f"{k}_{o}": summ(f(ga, 2 * THETA1, o)) for o in ("ms", "zz")
                                     for k, f in (("D_odd", d_odd), ("D_even", d_even))})
    dt = d_odd(gt, THETA1, "L")
    if dt:
        st = summ(dt)
        rep["H1b"] = dict(D_odd_th1=st, supported=bool(st["CI95"][0] > 0 or st["CI95"][1] < 0))
    dx = d_odd(gx, THETA1, "mz")
    if dx:
        sx = summ(dx)
        rep["H1c_secondary"] = dict(D_odd_th1_meanX=sx, supported=bool(sx["CI95"][0] > 0 or sx["CI95"][1] < 0))
    if "H1a" in rep and "H1b" in rep:
        rep["H1"] = bool(rep["H1a"]["supported"] and rep["H1b"]["supported"])
    # H2 and H3, n = 16
    g16 = {s2: sets_for("neel", "z", 16, s2) for s2 in S2}
    dl = {s2: d_even(g16[s2], THETA1, "L") for s2 in S2}
    def resolved(st):  # a ratio is used only if CI95 of its denominator excludes 0
        q = summ(st)["CI95"]
        return bool(q[0] > 0 or q[1] < 0)

    if dl[0.0] is not None:
        rL = {s2: summ(ratio(dl[s2], dl[0.0])) for s2 in S2 if dl[s2] is not None}
        den = resolved(dl[0.0])
        rep["H2"] = dict(R_L=rL, D_even_L={s2: summ(dl[s2]) for s2 in S2 if dl[s2] is not None},
                         denominator_resolved=den, supported=bool(den and 6.4 in rL and rL[6.4]["UCB95"] <= 0.5))

        def r_pred(n, s2):  # ideal circuit, exact average over the phases
            def de_(x):
                return sum(w * simulate(dict(state="neel", basis="z", n=n, s2=x, th=t, eps=0.0, eta=0.0))[0]["L"]
                           for t, w in ((THETA1, 0.5), (-THETA1, 0.5), (0.0, -1.0)))
            return float(de_(s2) / de_(0.0))

        sec = {}
        for n in (8, 16):
            gn = {s2: sets_for("neel", "z", n, s2) for s2 in S2}
            dn = {s2: d_even(gn[s2], THETA1, "L") for s2 in S2}
            if dn[0.0] is None:
                continue
            for s2 in S2[1:]:
                if dn[s2] is not None:
                    r = ratio(dn[s2], dn[0.0])
                    se, pr = float(np.std(r[1])), r_pred(n, s2)
                    sec[f"n={n} s2={s2}"] = dict(R=float(r[0]), R_pred=pr, SE=se, holds=bool(abs(r[0] - pr) <= 0.1 + 2 * se))
        rep["H2"]["secondary"] = dict(checks=sec, supported=bool(sec) and all(v["holds"] for v in sec.values()))
    dms = {s2: d_even(g16[s2], THETA1, "ms") for s2 in S2}

    def d_eps(s2):
        s0, se_ = g16[s2](), g16[s2](eps=EPS1)
        return None if not (s0 and se_) else stat(lambda i: m(se_, "ms", i) - m(s0, "ms", i))

    deps = {s2: d_eps(s2) for s2 in S2}
    if None not in (deps[0.0], deps.get(6.4), dms[0.0], dms.get(6.4), dl[0.0], dl.get(6.4)):
        re_, rk = ratio(deps[6.4], deps[0.0]), ratio(dms[6.4], dms[0.0])
        rl = ratio(dl[6.4], dl[0.0])
        diff = (re_[0] - rl[0], re_[1] - rl[1])
        sre, sdf = summ(re_), summ(diff)
        rep["H3"] = dict(R_eps_6p4=sre, R_L_6p4=summ(rl), difference_R_eps_minus_R_L=sdf,
                         R_eps={s2: summ(ratio(deps[s2], deps[0.0])) for s2 in S2 if deps[s2] is not None},
                         R_kap_ms_6p4_reported=summ(rk),
                         D_eps_ms={s2: summ(deps[s2]) for s2 in S2 if deps[s2] is not None},
                         D_even_ms_kappa={s2: summ(dms[s2]) for s2 in S2 if dms[s2] is not None},
                         denominators_resolved=bool(resolved(deps[0.0]) and resolved(dl[0.0])),
                         supported=bool(resolved(deps[0.0]) and resolved(dl[0.0]) and 0.6 <= sre["CI95"][0] and
                                        sre["CI95"][1] <= 1.4 and sdf["LCB95"] >= 0.5))
    # H4: every Neel z kappa setting of the main template, each sign, O in L, ms, zz
    checks = []
    for s in sets:
        if s["tpl"] != "main" or s["state"] != "neel" or s["basis"] != "z" or not s["th"] or str(s["key"]) not in inst:
            continue
        s0 = sets_for("neel", "z", s["n"], s["s2"])()
        for o in ("L", "ms", "zz"):
            st = summ(stat(lambda i, s=s, s0=s0, o=o: m(s, o, i) - m(s0, o, i)))
            b = bounds(s, o)
            checks.append(dict(n=s["n"], s2=s["s2"], th=s["th"], obs=o, delta=st["value"], UCB95_abs=st["UCB95_abs"],
                               resolved=b["resolved"], generic=b["generic"], holds=bool(st["UCB95_abs"] <= b["resolved"]),
                               gain_generic_over_resolved=b["generic"] / b["resolved"],
                               tightness=abs(st["value"]) / b["resolved"]))
    if checks:
        rep["H4"] = dict(checks=checks, supported=all(c["holds"] for c in checks))
    # H5: native, theta = 0, n = 16
    if g16[0.0]() and g16[6.4]():
        a0, a6 = g16[0.0](), g16[6.4]()
        diffs = {o: summ(stat(lambda i, o=o: m(a0, o, i) - m(a6, o, i))) for o in ("L", "L_up", "L_dn", "ms", "zz", "mz")}
        d5 = diffs["L"]
        if dl[0.0] is not None and dl[6.4] is not None:
            ref = dl[0.0][0] - dl[6.4][0]
            top = max(d5["value"], d5["UCB95"]) if not (d5["CI95"][0] > 0) else d5["value"]
            d5["delta_eq_or_upper_bound"] = float(THETA1 * np.sqrt(max(top, 0) / ref)) if ref > 0 else None
        rep["H5"] = dict(S5_and_others=diffs, detected=bool(d5["CI95"][0] > 0 or d5["CI95"][1] < 0))
    # Block D, descriptive
    gd = {s2: sets_for("neel", "z", 16, s2, tpl="aniso") for s2 in (0.0, 0.1, 1.6)}
    dd = {s2: summ(d_even(gd[s2], ETA1, "L", key="eta")) for s2 in gd}
    dbound = {}
    for s2 in gd:
        s0, sp, sm = gd[s2](), gd[s2](eta=ETA1), gd[s2](eta=-ETA1)
        if s0 and sp and sm:
            st = [summ(stat(lambda i, x=x, s0=s0: m(x, "L", i) - m(s0, "L", i))) for x in (sp, sm)]
            b = bounds(sp, "L")  # g = 5 eta, c_2 = exp(-2 s2)
            dbound[s2] = dict(UCB95_abs_max_sign=max(x["UCB95_abs"] for x in st), resolved=b["resolved"],
                              generic=b["generic"])
    if any(v is not None for v in dd.values()):
        rep["D_descriptive"] = dict(D_even_L_eta=dd, bound_check=dbound)
    for k, v in rep.items():
        if k == "H4":
            print("H4", "supported" if v["supported"] else "NOT supported", f"({sum(c['holds'] for c in v['checks'])}/"
                  f"{len(v['checks'])} comparisons hold)")
        else:
            print(k, json.dumps(v, default=float)[:400])
    # Noise floor (reported, no rule): the key responses from instances 0-63 and 64-127 separately.
    half = {}
    for name, g_, obs, kw in (("D_even_L_n16_s2=0", g16[0.0], "L", "th"), ("D_eps_ms_n16_s2=0", g16[0.0], "ms", "eps")):
        s0, s1 = g_(), (g_(THETA1) if kw == "th" else g_(eps=EPS1))
        s2_ = g_(-THETA1) if kw == "th" else None
        if s0 and s1 and (s2_ or kw == "eps"):
            f = (lambda i: (m(s1, obs, i) + m(s2_, obs, i)) / 2 - m(s0, obs, i)) if kw == "th" else \
                (lambda i: m(s1, obs, i) - m(s0, obs, i))
            half[name] = [float(f(np.arange(0, M_INST // 2))), float(f(np.arange(M_INST // 2, M_INST)))]
    if half:
        rep["split_half_reported"] = half
        print("split_half_reported", json.dumps(half))
    if save:
        Path(save).write_text(json.dumps(rep, indent=1, default=float))
    return rep


def gate_model(minimal, instances=32):
    """Exact density-matrix simulation of the transpiled templates with the gate-level noise model of a local fake
    backend (FakeFez: depolarizing and thermal relaxation after every gate, readout error). Unlike the numpy model, it
    lets relaxation act inside the decomposed XY gates, where the frame is rotated, so it can contain charge-breaking
    parts at the level of the logical step. Writes results/e36_predictions_gate[_minimal].json."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    from qiskit_ibm_runtime.fake_provider import FakeFez

    be = FakeFez()
    cost, line = best_line(be)
    sets, tpls = transpile_all(be, line, minimal)
    nm = NoiseModel.from_backend(be)
    sim = AerSimulator(method="density_matrix", noise_model=nm)
    vals, t0 = {}, time.time()
    for s in sets:
        c = tpls[(s["n"], s["state"], s["basis"], s["tpl"])]["circ"].remove_final_measurements(inplace=False)
        c.save_probabilities(qubits=line)
        v = bind_values(c, s)[:instances]
        res = sim.run(c, parameter_binds=[{p: list(v[:, j]) for j, p in enumerate(c.parameters)}]).result()
        p = np.mean([res.data(k)["probabilities"] for k in range(instances)], 0)
        vals[s["key"]] = observables(p)  # readout error of the noise model is not in save_probabilities
    rows = []
    for obs in ("L", "ms", "zz", "mz", "L_up", "L_dn"):
        for s, d in responses(vals, sets, obs):
            rows.append(dict(model="gate", obs=obs, block=s["block"], state=s["state"], basis=s["basis"], n=s["n"],
                             s2=s["s2"], th=s["th"], eps=s["eps"], eta=s["eta"], delta=float(d)))
    native = {f"n={s['n']} s2={s['s2']}": {k: float(v) for k, v in vals[s["key"]].items()} for s in sets
              if s["tpl"] == "main" and s["state"] == "neel" and s["basis"] == "z" and not (s["th"] or s["eps"])}
    h = headline(rows)
    out = dict(backend=be.name, line=line, instances=instances, rows=rows, native=native, headline=h,
               seconds=round(time.time() - t0))
    path = RESULTS / ("e36_predictions_gate_minimal.json" if minimal else "e36_predictions_gate.json")
    path.write_text(json.dumps(out, indent=1, default=float))
    for k, v in h.items():
        if k.startswith("gate"):
            print(f"{k}: {v}")
    for k, v in native.items():
        print(f"native {k}: L {v['L']:.4f} L_up {v['L_up']:.4f} ms {v['ms']:+.4f}")
    print(f"wrote {path.relative_to(ROOT)} in {out['seconds']} s")


def power(minimal, reps=20):
    """Pass rates of the decision rules on synthetic counts drawn from the symmetric noise model (multinomial shots,
    the same probabilities for every instance, so the spread between instances is left out)."""
    pred = json.loads((RESULTS / ("e36_predictions_minimal.json" if minimal else "e36_predictions.json")).read_text())
    sets = settings(minimal)
    probs = {}
    noise = noise_from_calibration(CAL_DEFAULT)
    for s in sets:
        probs[str(s["key"])] = simulate(s, noise)[1]
    tally = {}
    for r in range(reps):
        rng = np.random.default_rng(1000 + r)
        raw = {k: rng.multinomial(next(s["shots"] for s in sets if str(s["key"]) == k) // M_INST, p, size=M_INST)
               for k, p in probs.items()}
        rep = analyse_counts(raw, sets, n_boot=1000) if r == 0 else _quiet(analyse_counts, raw, sets, n_boot=1000)
        for k in ("H1a", "H1b", "H1c_secondary", "H2", "H3", "H4"):
            if k in rep:
                tally.setdefault(k, []).append(rep[k]["supported"])
        if "H2" in rep:
            tally.setdefault("H2 secondary", []).append(rep["H2"]["secondary"]["supported"])
        if "H5" in rep:
            tally.setdefault("H5 false detection", []).append(rep["H5"]["detected"])
        for label, frac in (("E false detection (independent noise)", 0.0), ("E detection at correlated fraction 0.2", 0.2)):
            graw = synthetic_ghz(rng, frac)
            tally.setdefault(label, []).append(bool(analyse_ghz(graw, n_boot=1000)["native_collective_detected"]))
    print({k: f"{np.mean(v):.2f} of {len(v)}" for k, v in tally.items()}, "| predictions file:", pred["budget"])


def synthetic_ghz(rng, frac, contrast=0.95, t2_range=(60e-6, 400e-6)):
    """Counts for Block E with a different T2 on each of the four qubits (drawn uniformly in t2_range) and a phase
    correlation coefficient frac between every pair: d_i = tau / T2_i, D_q = sum_{i<q} d_i + 2 frac sum_{i<j<q}
    sqrt(d_i d_j). A random phase per circuit tests the x/y combination."""
    t2 = rng.uniform(*t2_range, max(GHZ_Q))
    graw = {}
    for g in ghz_settings():
        d = g["tau"] * 1e-6 / t2[g["site"]:g["site"] + g["q"]]
        dq = d.sum() + 2 * frac * sum(np.sqrt(d[i] * d[j]) for i in range(len(d)) for j in range(i + 1, len(d)))
        amp = contrast * (1 - 0.003) ** (2 * (g["q"] - 1)) * np.exp(-dq)
        phi = 0.3 * g["q"]  # a fixed phase per circuit pair (x and y share it)
        ev = amp * (np.cos(phi) if g["basis"] == "x" else np.sin(phi))
        graw[str(g["key"])] = [int(rng.binomial(g["shots"], (1 + ev) / 2)), g["shots"]]
    return graw


def calibrate_ghz(reps=200):
    """False detection of rule E on synthetic data without correlation, and detection at fractions 0.1 and 0.2."""
    out = {}
    for frac in (0.0, 0.1, 0.2):
        det, und = [], 0
        for r in range(reps):
            rep = analyse_ghz(synthetic_ghz(np.random.default_rng(5000 + r), frac), n_boot=1000)
            und += rep["tau_used"] is None
            det.append(bool(rep["native_collective_detected"]))
        out[f"frac={frac}"] = dict(detected=f"{sum(det)}/{reps}", undetermined=und)
    print("E calibration:", out)
    return out


def _quiet(fn, *a, **k):
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ----------------------------------------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--predict", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--dry-run", metavar="BACKEND")
    g.add_argument("--fake", action="store_true")
    g.add_argument("--submit", metavar="BACKEND")
    g.add_argument("--power", type=int, metavar="REPS")
    g.add_argument("--gate-model", action="store_true")
    g.add_argument("--analyse", action="store_true")
    g.add_argument("--calibrate-e", type=int, metavar="REPS")
    g.add_argument("--retrieve", action="store_true")
    ap.add_argument("--minimal", action="store_true")
    ap.add_argument("--part", choices=("E", "AD"))
    ap.add_argument("--max-jobs", type=int, help="with --submit --part AD: submit at most this many new blocks")
    args = ap.parse_args()
    if args.predict:
        predict(args.minimal)
    elif args.gate_model:
        gate_model(args.minimal)
    elif args.analyse:
        finish()
    elif args.power:
        power(args.minimal, args.power)
    elif args.calibrate_e:
        calibrate_ghz(args.calibrate_e)
    elif args.retrieve:
        retrieve(args.part or sys.exit("--retrieve needs --part E or AD"))
    elif args.check:
        check_p2()
    elif args.dry_run:
        dry_run(args.dry_run, args.minimal)
    elif args.fake:
        fake(args.minimal)
    elif args.submit:
        submit(args.submit, args.minimal, args.part or sys.exit("--submit needs --part E or AD"), args.max_jobs)
