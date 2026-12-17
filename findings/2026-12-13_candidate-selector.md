# Candidate selector for the first baseline active-learning round

**Date:** 2026-12-13. **Tool:** `03lammps_MD/select_candidates.py`. **Status:** 63 proposed frames; no DFT run; choice not yet agreed with Jing.

## Purpose
Pick frames from the failed baseline MD that show the model's failure before the trajectory becomes unphysical. Near the LAMMPS crash the atoms are already in configurations that are useless as training data.

## How it selects
For each start it reads the trajectory only up to the first O–Au distance below 2.0 Å, then takes:
- **Onset frames** at −100, −50, −20, 0, +20, +50 and +100 fs around the first persistent dissociation.
- **Approach frames:** the last frame before contact in which the sinking O is still at or above 2.5, 2.4, 2.3, 2.2, 2.1 and 2.0 Å. If two levels give the same frame, it is kept once and labelled with the higher level.

Each frame records its start, step, time, reason, sinking-O ID, distances, and the IDs and H counts of ionised O atoms. With `--score` it adds the 5-member committee's force spread. The long-range term is identical for every member, so it cancels in the spread.

## Results
| Start | Onset frames | Approach frames | Total | Closest sinking O–Au (Å) |
|---|---|---|---|---|
| 00 | 7 | 5 | 12 | 2.00 |
| 01 | 7 | 6 | 13 | 2.05 |
| 02 | 7 | 5 | 12 | 2.10 |
| 03 | 7 | 6 | 13 | 2.04 |
| 04 | 7 | 6 | 13 | 2.01 |
| **All** | **35** | **28** | **63** | |

| Group | Frames | Committee max-atom force std (meV/Å) |
|---|---|---|
| Reference frames before onset (not candidates) | 60 | 71–204 |
| Candidates before onset (intact water) | 15 | 77–151 |
| Candidates from onset on (ionised) | 48 | 624–2016 |

## Interpretation
1. The 48 ionised candidates all have at least 3 times the largest disagreement seen before onset, so the committee would also choose them over normal frames.
2. The 15 pre-onset candidates look ordinary to the committee and would not be picked by it. They are included on purpose: they show the model the intact side of the reaction.
3. The set contains OH/O close to gold, which none of the packaged DFT sets has (their closest H-deficient O is at 3.19 Å).
4. The total is close to the 58 plateau frames in the original package, but these frames are more redundant.

## What it means for the thesis
This is a hand-designed, failure-driven selection: it needs a failed run and knowledge of how it failed. It is a useful reference to compare with committee ranking and the information-guided method on the same trajectories, ideally at the same number of DFT calculations.

## Caveats
- **Redundancy:** frames in a group are often 10–50 fs apart, so 63 frames hold far fewer independent configurations: 5 starts × 2 events. Thin before DFT.
- The 2.0 Å cutoff, the 0.2 ps persistence, the offsets and the distance levels are my choices, to be confirmed with Jing. Onset times did not change with 0.1 or 0.5 ps persistence.
- Approach frames already contain several ionised waters (up to 9 ionised O atoms in start 04), so some may be too far from realistic configurations to be good training data.
- DFT convergence for these charge-separated structures has not been tested.
- All candidates come from one model seed.

## Sources
- Input: `03lammps_MD/runs/baseline/start_00..04/dump.out` (MD jobs 143484–143488).
- Command: `python 03lammps_MD/select_candidates.py baseline --score` (login node, about 4 min).
- Output: `03lammps_MD/candidates/baseline/`: `candidates.csv`, `candidates.xyz` (structures; not tracked by Git), `events.csv`, `reference.csv`.
- Committee members: `02MACE_training/baseline`, `02MACE_training/committee/baseline_s1..s4` (jobs 68987–68990).
- Background: [dissociation before contact](2026-12-13_dissociation-before-contact.md).

## Open questions
- Which frames does Jing want to label, how many, and with what minimum spacing?
- Should DFT wait until the H_transfer MD shows whether the packaged data already fix the dissociation?
- Is it better to label fewer approach frames and add OH-near-gold structures that are otherwise intact?
