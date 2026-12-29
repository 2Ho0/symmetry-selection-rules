"""Numbers of the experimental section, recomputed from the stored counts of E37 without the modules of this repository.

Run: python hardware_numbers.py from numbers/ (seconds). Writes hardware_numbers.json.
"""
import glob
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
R = str(HERE.parent / "results") + "/"
OUT = HERE / "hardware_numbers.json"
N, D = 6, 64
bits = np.array([[(k >> i) & 1 for i in range(N)] for k in range(D)])   # qubit i = bit i
z = 1 - 2 * bits
PC = bits.sum(1)
val = dict(L=(PC != 3).astype(float), ms=(z * (-1.0) ** np.arange(N)).mean(1), zz=(z[:, :-1] * z[:, 1:]).mean(1))

def load(pat):
    raw, meta = {}, []
    for f in sorted(glob.glob(R + pat)):
        d = np.load(f)
        for k, v in json.loads(str(d["raw"])).items():
            raw.setdefault(k, []).append(np.array(v, float))
    return {k: np.concatenate(v) for k, v in raw.items()}

raw = load("e37_raw_B*-*.npz")
idx = np.random.default_rng(37).integers(0, 32, (4000, 32))
q = lambda b, p=(0.025, 0.975): [float(x) for x in np.quantile(b, p)]
K = lambda arm, n, s2, th=0.0, eps=0.0, st="neel": str((arm, st, n, s2, th, eps))
inst = lambda key, o: raw[key] @ val[o] / raw[key].sum(1)

def stat(v):
    g = v.reshape(32, 4).mean(1)
    b = g[idx].mean(1)
    return dict(value=float(v.mean()), lo=q(b)[0], hi=q(b)[1], boot=b)

def pub(s):
    return {k: v for k, v in s.items() if k != "boot"}

out = {}
out["shots"] = dict(instances=sorted({v.shape[0] for v in raw.values()}), per_instance=sorted({int(x) for v in raw.values() for x in v.sum(1)}),
                    settings=len(raw))
ideal = dict(ms=None)
for arm in ("plain", "twirl"):
    for s2 in (0.0, 6.4):
        for o in ("L", "ms", "zz"):
            out[f"{arm} {s2} {o} n16"] = pub(stat(inst(K(arm, 16, s2), o)))
    out[f"{arm} L0 n8"] = pub(stat(inst(K(arm, 8, 0.0), "L")))
    lp, lm, l0 = (inst(K(arm, 8, 0.0, t), "L") for t in (0.04, -0.04, 0.0))
    out[f"{arm} odd8"] = pub(stat((lp - lm) / 2))
    out[f"{arm} even8"] = pub(stat((lp + lm) / 2 - l0))
# one member of each group, t interval
lp, lm, l0 = (inst(K("twirl", 8, 0.0, t), "L").reshape(32, 4) for t in (0.04, -0.04, 0.0))
odd = (lp - lm) / 2
t2, t1 = stats.t.ppf(0.975, 31), stats.t.ppf(0.95, 31)
mem = []
for j in range(4):
    x = odd[:, j]; se = x.std(ddof=1) / math.sqrt(32)
    mem.append(dict(value=float(x.mean()), lo=float(x.mean() - t2 * se), hi=float(x.mean() + t2 * se),
                    onesided_abs=float(abs(x.mean()) + t1 * se)))
out["members"] = mem
# walk-only difference
s5 = (inst(K("plain", 16, 0.0), "L") - inst(K("plain", 16, 6.4), "L"))
out["S5 plain"] = pub(stat(s5))
g5 = s5.reshape(32, 4).mean(1)
low = g5.mean() - t1 * g5.std(ddof=1) / math.sqrt(32)

def Rn(n, v):
    eta = lambda u: min(1.0, 4 / math.pi * math.exp(-u / 2))
    return sum((n - m) * eta(m * v) for m in range(1, n))

out["S5 plain"]["t_low"] = float(low)
out["R16"] = [Rn(16, 0.0), Rn(16, 6.4)]
den = 0.5 * (Rn(16, 0.0) + Rn(16, 6.4))
out["eps_ch"] = math.sqrt(low / den)
out["eps_ch_charged"] = math.sqrt((low - 0.05) / den)
# second-order responses and ratios
def even16(s2, o):
    return (inst(K("twirl", 16, s2, 0.04), o) + inst(K("twirl", 16, s2, -0.04), o)) / 2 - inst(K("twirl", 16, s2), o)
for o in ("L", "ms", "zz"):
    base = stat(even16(0.0, o))
    for s2 in (1.6, 6.4):
        if (s2 == 1.6) and K("twirl", 16, 1.6) not in raw:
            continue
        cur = stat(even16(s2, o))
        r = cur["boot"] / base["boot"]
        out[f"ratio {o} {s2}"] = dict(value=cur["value"] / base["value"], lo=q(r)[0], hi=q(r)[1],
                                      lcb95=float(np.quantile(r, 0.05)))
# variance of the mean over the 64 shots of a sequence, divided by the variance of shot noise alone, after 16 steps without
# inserted rotation; the four sequences of a group differ by a common shift, so the groups are resampled
def variance_ratio(c, o):
    p = c.sum(0) / c.sum()
    shot = (p @ val[o] ** 2 - (p @ val[o]) ** 2) / 64
    return (c @ val[o] / 64).var(ddof=1) / shot
for name, arm, s2 in (("none", "plain", 0.0), ("walk", "plain", 6.4), ("uniform", "twirl", 0.0)):
    c = raw[K(arm, 16, s2)].reshape(32, 4, D)
    for o in ("L", "ms"):
        b = [variance_ratio(c[i].reshape(128, D), o) for i in idx]
        out[f"variance over shot noise {o} {name}"] = dict(value=float(variance_ratio(c.reshape(128, D), o)), lo=q(b)[0], hi=q(b)[1])
# errors against the ideal circuit, all shots and postselected
sector = (PC == 3).astype(float)
exact = json.load(open(R + "e39_hardware_reanalysis.json"))["ideal m_s and zz at n = 16"]
for name, arm, s2 in (("none", "plain", 0.0), ("walk", "plain", 6.4), ("uniform", "twirl", 0.0), ("both", "twirl", 6.4)):
    g = raw[K(arm, 16, s2)].reshape(32, 4, D).sum(1)
    num, d = (g @ sector), g.sum(1)
    out[f"kept {name}"] = dict(value=float(num.sum() / d.sum()), lo=q(num[idx].sum(1) / d[idx].sum(1))[0], hi=q(num[idx].sum(1) / d[idx].sum(1))[1])
    for o in ("ms", "zz"):
        for lab, w in (("raw", g), ("post", g * sector)):
            num, d = w @ val[o], w.sum(1)
            e = num.sum() / d.sum() - exact[o]
            b = num[idx].sum(1) / d[idx].sum(1) - exact[o]
            out[f"err {o} {lab} {name}"] = dict(value=float(e), lo=q(b)[0], hi=q(b)[1])
# 24 responses against the bounds
def psi_n(n, c):
    return n / 2 + sum((n - m) * c ** m for m in range(1, n))
checks, bnds = [], {}
for n, v in ((8, 0.0), (16, 0.0), (16, 1.6), (16, 6.4)):
    second = 36 * 0.04 ** 2 * psi_n(n, math.exp(-v / 2)); first = n * 6 * 0.04
    bnds[f"{n} {v}"] = dict(second=second, first=first)
    for t in (0.04, -0.04):
        for o, osc in (("L", 0.5), ("ms", 1.0), ("zz", 1.0)):
            s = stat(inst(K("twirl", n, v, t), o) - inst(K("twirl", n, v), o))
            ucbabs = float(np.quantile(np.abs(s["boot"]), 0.95))
            checks.append(dict(n=n, v=v, th=t, o=o, frac=abs(s["value"]) / osc / min(second, first),
                               holds=bool(ucbabs <= osc * min(second, first))))
out["bounds"] = bnds
out["n_checks"] = len(checks)
out["n_hold"] = sum(c["holds"] for c in checks)
out["max_frac"] = max(c["frac"] for c in checks)
out["max_frac_at"] = max(checks, key=lambda c: c["frac"])
# calibration
cal = [json.load(open(R + f"e37_job_{b}.json"))["calibration"] for b in ("B000-064", "B064-128")]
assert cal[0] == cal[1]
c = cal[0]
out["cal"] = dict(ro=[min(c["readout"]), max(c["readout"])], t=[min(c["t1"] + c["t2"]) * 1e3, max(c["t1"] + c["t2"]) * 1e3],
                  cz=[min(c["cz"].values()), max(c["cz"].values())], sx=[min(c["sx"]), max(c["sx"])])
json.dump(out, open(OUT, "w"), indent=1)
for k, v in out.items():
    print(k, v)
