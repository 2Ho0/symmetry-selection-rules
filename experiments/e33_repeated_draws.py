"""E33: the example of E1 on 21 random instances.

The paper states by which factors collective dephasing with gamma_c = 2 J0 reduces the largest error of Z2 Z3 for a Hamiltonian
imperfection of charge +-1 and of charge +-2, for one instance and for the range over 21 instances. E1 is run here with
new random fields and new random imperfections: e33_seedpatch adds k * 1,000,003 to every seed of the script (k = 0 reproduces E1).

Run: python e33_repeated_draws.py [k ...] from experiments/ (one to three minutes per instance on one core, 21 instances by default).
Writes results/e33_repeated_draws.json for the full set. With a list of k it only compares these instances with the stored file.
"""

import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parents[1] / "results" / "e33_repeated_draws.json"
O, P1, P2 = "O0 = Z2 Z3 (q=0)", "P1 (|q|=1)", "P2 (|q|=2)"
KEYS = {"|q|=2, gamma_c=0": f"gc=0.0 | {P2} | {O}", "|q|=2, gamma_c=2": f"gc=2.0 | {P2} | {O}",
        "|q|=1, gamma_c=0": f"gc=0.0 | {P1} | {O}", "|q|=1, gamma_c=2": f"gc=2.0 | {P1} | {O}"}


def instance(k):
    import e33_seedpatch

    with tempfile.TemporaryDirectory() as tmp:
        e33_seedpatch.apply(k, tmp)                               # before E1 is imported
        import e1_charge_anatomy as e1

        data, flags = e1.run()
        m = e1.metrics(data, flags)["max_delta_eps0.04"]
    return [m[key] for key in KEYS.values()]


if __name__ == "__main__":
    ks = [int(x) for x in sys.argv[1:]] or list(range(21))
    with ProcessPoolExecutor(max_workers=min(len(ks), max(1, (os.cpu_count() or 2) // 2)), max_tasks_per_child=1) as ex:
        rows = list(ex.map(instance, ks))
    new = {name: [r[i] for r in rows] for i, name in enumerate(KEYS)}
    if len(sys.argv) > 1:
        old = json.loads(OUT.read_text(encoding="utf-8"))["largest error of Z2 Z3 for 0 <= t <= 20 and |dH| = 0.04"]
        for name, v in new.items():
            print(name, "largest relative deviation from the stored values", max(abs(x / old[name][k] - 1) for x, k in zip(v, ks)))
        sys.exit(0)
    f = {q: [a / b for a, b in zip(new[f"|q|={q}, gamma_c=0"], new[f"|q|={q}, gamma_c=2"])] for q in (1, 2)}
    OUT.write_text(json.dumps({"instances k": ks, "largest error of Z2 Z3 for 0 <= t <= 20 and |dH| = 0.04": new,
                               "range of the reduction, |q|=1": [min(f[1]), max(f[1])],
                               "range of the reduction, |q|=2": [min(f[2]), max(f[2])]}, indent=1), encoding="utf-8")
    print("reduction by a factor of", {q: (round(min(v), 1), round(max(v), 1)) for q, v in f.items()})
