"""E39 (post hoc reanalysis of the stored E37 counts, no new hardware run)

The E37 counts on ibm_aachen were taken and judged under the preregistered rules of e37_frame_twirled_selection_rule.py.
This script asks four further questions of the same counts. None of them was preregistered, and the numbers below were
first seen in an exploratory calculation, so everything here is exploratory and there is no decision rule.
  A. Postselection. The common way to use a conserved charge is to discard shots that end outside the initial sector.
     How large is the error of m_s and of zz at n = 16, theta = 0 with and without this postselection, for no control,
     engineered dephasing (v = 6.4), uniform frames, and both? The error is taken against the ideal circuit.
  B. A lower bound on the charged part of the native step. Theorem A of E38 gives, for charge-0 state and output,
     |y(v) - y(v')| <= osc(O) eps_ch^2 [R_n(v) + R_n(v')], so the preregistered statistic S5 = L(v = 0) - L(v = 6.4) of the
     plain arm bounds eps_ch from below. A charged part of the prepared state with trace norm x changes each output by
     at most x osc(O); the bound is given for x = 0 and for x = 0.05.
  C. The 24 comparisons of measured responses with the bound, normalized by osc(O), next to the ideal circuit. The
     bound for the injected field is the one fixed in E36/E37 (4 g^2 Psi_n(c_1) with g = 3 theta). A response cannot
     exceed 2 osc(O), so a bound above 2 is not informative.
  D. Variance. With 64 shots per phase sequence, the variance of a mean over sequences against that of the same number
     of shots with one sequence per shot.
Intervals: the E37 bootstrap over the 32 groups of four instances (4000 resamples, seed 37), 95% percentile intervals.
Run: python e39_hardware_reanalysis.py from experiments/ (seconds).
"""

import glob
import json

import numpy as np
from scipy.io import savemat

import e36_ibm_selection_rule as e36
import e37_frame_twirled_selection_rule as e37
from common import RESULTS, save_json
from e38_frame_design import R

OBS = ("L", "ms", "zz")
OSC = {"L": 0.5, "ms": 1.0, "zz": 1.0}


def load():
    raw = {}
    for f in sorted(glob.glob(str(RESULTS / "e37_raw_B*-*.npz"))):
        for k, v in json.loads(str(np.load(f)["raw"])).items():
            raw.setdefault(k, []).append(np.array(v, float))
    return {k: np.concatenate(v) for k, v in raw.items()}


def key(arm, n, s2, th=0.0):
    return str((arm, "neel", n, s2, th, 0.0))


def main():
    raw = load()
    val = {o: np.array([e36.observables(row)[o] for row in np.eye(e36.D)]) for o in OBS}
    sector = e36.PC == e36.PC[e36.NEEL]
    idx = np.random.default_rng(37).integers(0, 32, (4000, 32))
    ci = lambda b: [float(x) for x in np.quantile(b, [0.025, 0.975])]
    groups = lambda c: c.reshape(32, 4, -1).sum(1)
    ideal16 = e36.simulate(dict(state="neel", basis="z", n=16, s2=0.0, th=0.0, eps=0.0, eta=0.0))[0]

    post = {}
    for arm, s2, name in (("plain", 0.0, "none"), ("plain", 6.4, "dephasing v = 6.4"), ("twirl", 0.0, "uniform frames"),
                          ("twirl", 6.4, "uniform frames and dephasing")):
        g = groups(raw[key(arm, 16, s2)])
        kept = (g * sector).sum() / g.sum()
        row = {"shots kept": float(kept), "shots kept CI95": ci((g * sector).sum(1)[idx].sum(1) / g.sum(1)[idx].sum(1))}
        for o in ("ms", "zz"):
            for lab, w in (("raw", g), ("postselected", g * sector)):
                num, den = w @ val[o], w.sum(1)
                e = num.sum() / den.sum() - ideal16[o]
                row[f"{o} error {lab}"] = float(e)
                row[f"{o} error {lab} CI95"] = ci(num[idx].sum(1) / den[idx].sum(1) - ideal16[o])
        post[name] = row

    lower = {"R_16(0)": R(16, 0.0), "R_16(6.4)": R(16, 6.4)}
    for arm in ("plain", "twirl"):
        for o in OBS:
            d = (raw[key(arm, 16, 0.0)] - raw[key(arm, 16, 6.4)]) @ val[o] / 64
            d = d.reshape(32, 4).mean(1)
            b = np.abs(d[idx].mean(1))
            den = OSC[o] * (R(16, 0.0) + R(16, 6.4))
            root = lambda x: float(np.sqrt(max(x, 0.0) / den))
            lower[f"{arm} {o}"] = {
                "difference": float(d.mean()), "one-sided 95% lower limit of |difference|": float(np.quantile(b, 0.05)),
                "eps_ch at least": root(abs(d.mean())), "eps_ch at least, 95% limit": root(np.quantile(b, 0.05)),
                "eps_ch at least, 95% limit, charged state part 0.05": root(np.quantile(b, 0.05) - 2 * 0.05 * OSC[o])}

    table, th = [], 0.04
    for n, s2 in ((8, 0.0), (16, 0.0), (16, 1.6), (16, 6.4)):
        row = {"n": n, "v": s2, "bound / osc(O)": e36.bounds(dict(th=th, eta=0.0, s2=s2, n=n), "ms")["resolved"],
               "first-order bound / osc(O)": e36.bounds(dict(th=th, eta=0.0, s2=s2, n=n), "ms")["generic"]}
        sim = {t: e36.simulate(dict(state="neel", basis="z", n=n, s2=s2, th=t, eps=0.0, eta=0.0))[0] for t in (0.0, th)}
        for o in OBS:
            both = [((raw[key("twirl", n, s2, t)] - raw[key("twirl", n, s2)]) @ val[o] / 64).reshape(32, 4).mean(1) / OSC[o]
                    for t in (th, -th)]
            row[o] = {"+theta": float(both[0].mean()), "-theta": float(both[1].mean()),
                      "+theta CI95": ci(both[0][idx].mean(1)), "-theta CI95": ci(both[1][idx].mean(1)),
                      "largest |response|": float(max(abs(x.mean()) for x in both)),
                      "ideal circuit": float((sim[th][o] - sim[0.0][o]) / OSC[o])}
        table.append(row)
    largest = max(r[o]["largest |response|"] / min(r["bound / osc(O)"], 2.0) for r in table for o in OBS)
    largest_b = max(r[o]["largest |response|"] / r["bound / osc(O)"] for r in table for o in OBS)

    var = {}
    for arm, s2 in (("plain", 0.0), ("plain", 6.4), ("twirl", 0.0), ("twirl", 6.4)):
        c = raw[key(arm, 16, s2)]
        p = c.sum(0) / c.sum()
        for o in ("L", "ms"):
            shot = (p @ val[o] ** 2 - (p @ val[o]) ** 2) / 64
            var[f"{arm} v={s2:g} {o}"] = float((c @ val[o] / 64).var(ddof=1) / shot)

    save_json(RESULTS / "e39_hardware_reanalysis.json",
              {"ideal m_s and zz at n = 16": {o: float(ideal16[o]) for o in ("ms", "zz")}, "A. postselection": post,
               "B. lower bound on eps_ch": lower, "C. responses and bounds, theta = +-0.04": table,
               "C. largest |response| / min(bound, 2 osc)": largest, "C. largest |response| / bound": largest_b,
               "D. variance of a 64-shot instance / shot variance": var})
    # arrays of the hardware figure: the preregistered statistics are read from the E37 result file
    r = json.load(open(RESULTS / "e37_results.json"))
    pick = lambda d: [d["value"], *d["CI95"]]
    pred = json.load(open(RESULTS / "e37_predictions.json"))["ideal"]
    # ideal circuit, exact Gaussian average: second-order response of L at n = 16 relative to v = 0 (curve of the figure)
    grid = np.concatenate([np.arange(0, 2, 0.1), np.arange(2, 7.01, 0.25)])
    even = []
    for v in grid:
        x = {t: e36.simulate(dict(state="neel", basis="z", n=16, s2=v, th=t, eps=0.0, eta=0.0))[0]["L"]
             for t in (0.0, 0.04, -0.04)}
        even.append((x[0.04] + x[-0.04]) / 2 - x[0.0])
    savemat(RESULTS / "matlab" / "tac_hardware.mat", {
        "odd": np.array([pick(r[f"{a} H1a"]["D_odd_2th1"]) for a in ("plain", "twirl")]),
        "even": np.array([pick(r[f"{a} H1a"]["D_even_2th1"]) for a in ("plain", "twirl")]),
        "odd_tilt": np.array([pick(r[f"{a} H1b"]["D_odd_th1"]) for a in ("plain", "twirl")]),
        "v": np.array([0.0, 1.6, 6.4]),
        "resp_field": np.array([pick(r["T4_detail"]["D_even_0"]), pick(r["T4b_detail"]["D_even_mid"]),
                                pick(r["T4_detail"]["D_even_6p4"])]),
        "resp_field_ms": np.array([pick(r["T6_detail"]["ms"]["D_even_0"]), pick(r["T6_detail"]["ms"]["D_even_6p4"])]),
        "ratio_field": np.array([pick(r["T4b_detail"]["R_mid"]), pick(r["T4_detail"]["R_6p4"])]),
        "ratio_ms": np.array(pick(r["T6_detail"]["ms"]["R_6p4"])), "ratio_zz": np.array(pick(r["T6_detail"]["zz"]["R_6p4"])),
        "ratio_sym": np.array(pick(r["T5_detail"]["R_eps_6p4"])),
        "ideal_ratio": np.array([pred["twirl R(1.6)"], pred["twirl R(6.4)"]]),
        "ideal_v": grid, "ideal_curve": np.array(even) / even[0],
        "ms_raw": np.array([[row["ms error raw"], *row["ms error raw CI95"]] for row in post.values()]),
        "ms_post": np.array([[row["ms error postselected"], *row["ms error postselected CI95"]] for row in post.values()]),
        "kept": np.array([row["shots kept"] for row in post.values()])})
    print("written results/e39_hardware_reanalysis.json and results/matlab/tac_hardware.mat")


if __name__ == "__main__":
    main()
