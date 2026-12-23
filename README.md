# Symmetry selection rules and random phase control in open quantum simulators

Code, hardware counts and decision rules of the paper

> Hoyeong Lee and Joongheon Kim, *Symmetry Selection Rules and Random Phase Control in Open Quantum Simulators*.

The full reference will be added after publication.

## Contents

| Folder | Content |
|---|---|
| `src/qerr/` | small library: charge sectors, Lindblad evolution, error bounds |
| `experiments/` | one script per simulation or hardware run. The text at the top of each script states the question, the setting and the rules |
| `experiments/matlab/` | the script that draws the result figures from the stored arrays |
| `numbers/` | scripts that recompute the numbers of the paper that are not stored by an experiment script |
| `results/` | stored results, raw hardware counts, calibration data and job information |
| `tests/` | tests of the library |

## Where the results of the paper come from

| In the paper | Script | Results |
|---|---|---|
| Section III-C, tightness for a Dicke state | `e38b_dicke_tightness.py` | printed |
| Section VI-A and Fig. 3, errors by charge | `e1_charge_anatomy.py`, `tac_figdata.py` | `e1_charge_anatomy.json` |
| Section VI-A, range over 21 random instances | `e33_repeated_draws.py` | `e33_repeated_draws.json` |
| Section VI-A, symmetry-breaking field against spin flips | `e8_symmetry_classes.py` | `e8_symmetry_classes.json` |
| Section VI-B, tests of Theorems 2 and 3 | `e38_frame_design.py`, `e43_turning_average.py` | `e38_frame_design.json`, `e43_turning_average.json` |
| Section VI-B, tests of Theorem 4, Fig. 4(a) and (b) | `e41_phase_cycles.py`, `e41b_all_charges.py` | `e41_phase_cycles.json`, `e41b_all_charges.json` |
| Section VI-B, tests of Proposition 2, random Pauli errors in Fig. 4(b) | `e43_turning_average.py`, `e42_phase_tradeoff.py` | `e43_turning_average.json`, `e42_phase_tradeoff.json` |
| Section VI-B, turning angles in Fig. 4(c), time-symmetric cycles | `e41_phase_cycles.py`, `e44_phase_order.py` | `e41_phase_cycles.json`, `e44_phase_order.json` |
| Section VI-B, angles at which two laws have the same error | `numbers/crossing_angles.py` | `numbers/crossing_angles.json` |
| Section VII, first run without uniform phases | `e36_ibm_selection_rule.py` | `e36_*` |
| Section VII and Fig. 5, the run on six qubits | `e37_frame_twirled_selection_rule.py`, `e39_hardware_reanalysis.py`, `e39b_sampling_identities.py`, `numbers/hardware_numbers.py` | `e37_*`, `e39*`, `numbers/hardware_numbers.json` |
| Section VII, later run on 24 lines | `e45_uniform_phases.py` | `e45_*` |
| Section VII, error of a native step and number of steps | `numbers/step_error.py` | `numbers/step_error.json` |

## Reproduce

Python 3.11 with the packages of `requirements.txt`. Only the scripts that build circuits need qiskit.

```bash
pip install -r requirements.txt
python -m pytest                       # tests of the library
cd experiments
python e45_uniform_phases.py           # any script of the table, run from this folder
```

The scripts overwrite the files of `results/`. Most of them take seconds to several minutes. `e8_symmetry_classes.py` and
`e38_frame_design.py` take ten minutes or more, and `e33_repeated_draws.py` takes about an hour on one core. The figures are drawn in MATLAB with `tac_figures` in `experiments/matlab`, from the arrays in `results/matlab`.

The statistics of the hardware runs are recomputed from the stored counts, without an account:

```bash
python e36_ibm_selection_rule.py --analyse
python e37_frame_twirled_selection_rule.py --analyse
```

A new hardware run needs an account of the IBM Quantum Platform. The scripts read the name of a file with the API key and the name of the
instance from the environment variables `IBM_KEY_FILE` and `IBM_INSTANCE`. No credentials are stored here.

## Hardware runs

| Run | Date | Device | Content |
|---|---|---|---|
| E36 | 2026-12-17 | ibm_aachen, qubits 100 to 105 | injected errors of known charge with engineered dephasing, without uniform phases. The main rule failed |
| E37 | 2026-12-19 | ibm_aachen, qubits 100 to 105 | the same with uniform phases around the native steps, the run of Fig. 5 |
| E45 | 2026-12-23 | ibm_aachen and ibm_pittsburgh, twelve lines of six qubits each | no control and uniform phases. The run had further settings, which will be reported separately |

The rules of the hardware runs and of the simulations E38 and E41 to E44 are in the text at the top of the scripts. They were
recorded in version control before the runs. For this repository, remarks on internal notes were removed from these texts and one
sentence on prior work in E37 was corrected. The rules, the predictions and the code are unchanged. The scripts for E45 and for the repeated
instances of E1 are shortened versions of the original ones and were checked against them. The numbers of E39 and E39b were evaluated after
the run and have no rules.

## Names in the scripts

The scripts were written before the final numbering of the paper.

| In the scripts | In the paper |
|---|---|
| Theorem 1 of E36, Theorem A of E1 and E8 | Lemma 2 and the bound for arbitrary perturbations that follows from it |
| Theorems 2, 4, 5 and 6 of E36 and E37, Theorems B1 and B3 of E1, Theorem B6 of E8 | Theorem 1 |
| Lemma 1 of E36 | Lemma 3 |
| Lemma 2 of E36 and E37 | Corollaries 1 and 3 |
| Corollary 6.1 of E36 and E37 | Corollary 1 |
| discrete Theorem 4 of E36 and E37 | Proposition 3 |
| Theorems A and B of E38 | Theorems 2 and 3 |
| the detection inequality of E38, part B of E39 | Corollary 3 |
| Theorem C of E41 and E41b | Theorem 4 |
| Statement A of E43 | Theorem 3 |
| Statement B of E43, relation T of E42 | Proposition 2 |
| twirl, frame twirl, uniform frames | uniform phases |
| walk, engineered dephasing with s2 = v | random walk of the phases, or additional phase of variance v |
| plain arm | without uniform phases, that is, no control or the walk |

Theorem 3, Theorem B2 and Lemma 3 of the scripts, which concern charged observables and the dephasing matrix of a device, have no counterpart
in the paper.

## Use of AI

The authors used Claude (Anthropic) to write the code, as stated in the paper.

## License

Code: MIT License, see `LICENSE`. Data in `results/` and `numbers/`: Creative Commons Attribution 4.0 International, see `LICENSE-DATA.md`.
