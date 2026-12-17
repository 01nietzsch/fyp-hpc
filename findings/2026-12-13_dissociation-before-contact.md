# Baseline MD: water dissociates before the O–Au contact

**Date:** 2026-12-13. **Model:** baseline (original AIMD data only, seed 0). **Runs:** 5 starts, 400 K NVT, 0.5 fs step, 100 ps planned, jobs 143484–143488. Frames every 20 steps (10 fs).

## Question
All five baseline runs crashed. LAMMPS stopped at 12–78 ps, but an O atom had already sunk into the gold within 1.6–6.8 ps. What goes wrong first?

## Definitions (screening choices, not reaction rates)
- **Ionised frame:** each H is assigned to its nearest O; the frame is ionised if any O does not have exactly 2 H.
- **Dissociation onset:** first frame of an ionised stretch lasting at least 20 dumps (0.2 ps). Requiring 10 or 50 dumps gives the same onsets.
- **Contact:** first frame with any O–Au distance below 2.0 Å. The shortest O–Au distance in all 908 DFT frames is 2.25 Å.
- **Collapse:** first thermo line with T > 800 K or potential energy more than 15 eV from its early median.

## Results
| Start | Onset (ps) | O that loses H at onset, and its O–Au (Å) | O that later sinks | Sinking O loses its H (ps) | Contact (ps) | H on it at contact | T/PE collapse (ps) | LAMMPS stopped (ps) |
|---|---|---|---|---|---|---|---|---|
| 00 | 0.34 | 213, 3.39 | 213 | 0.34 | 1.58 | 0 | 56.1 | 57 |
| 01 | 0.23 | 253, 2.67 | 253 | 0.23 | 2.33 | 0 | 23.9 | 78 |
| 02 | 1.38 | 205, 11.02 | 226 | 6.75 | 6.82 | 1 | 9.5 | 26.5 |
| 03 | 5.74 | 249, 3.39 | 259 | 6.28 | 6.76 | 1 | 56.6 | 57 |
| 04 | 3.52 | 236, 12.39 | 249 | 3.84 | 6.29 | 0 | 10.6 | 12 |

(Atom IDs are 1-based LAMMPS IDs. "Sinking O loses its H" is the start of the last unbroken stretch with fewer than 2 H.)

- No start is ionised at step 0. From onset to contact, every sampled frame is ionised in all five starts.
- The O that sinks always has fewer than 2 H at contact.
- In starts 00 and 01 the O that dissociates first is the one that sinks. In 02, 03 and 04 a different O sinks. In 02 and 04 the first dissociation is far from the gold (11–12 Å).

### Short O–Au dips before dissociation
Dissociation comes before *contact below 2.0 Å*, but not always before the first O–Au distance outside the DFT range:

| Start | Frames with O–Au < 2.25 Å before onset | Lowest O–Au before onset |
|---|---|---|
| 00 | 1 | 2.247 Å at 0.18 ps (O253) |
| 01 | 0 | 2.547 Å |
| 02 | 0 | 2.379 Å |
| 03 | 4 | **2.146 Å at 5.54 ps (O259, the O that later sinks)** |
| 04 | 1 | 2.249 Å at 2.03 ps (O213) |

Starts 00 and 04 only touch the limit. Start 03 is a real excursion, 0.2 ps before onset, by the same O that sinks later, while it was still intact. It recovered.

### What the DFT data cover
| Set | Frames | Ionised frames | Closest H-deficient O to Au (Å) |
|---|---|---|---|
| original train pool | 475 | 2 | 3.19 |
| original test | 333 | 0 | – |
| H_transfer pool | 42 | 23 | 5.8 |
| plateau pool | 58 | 0 | – |

### Committee disagreement (max-atom force std, 5 baseline seeds, meV/Å)
| Start | Before onset, 12 frames: mean (range) | 20–100 fs before onset | Onset to +100 fs | Approach to contact |
|---|---|---|---|---|
| 00 | 121 (87–181) | 98–146 | 818–964 | 749–1076 |
| 01 | 89 (71–119) | 78–115 | 718–854 | 914–1202 |
| 02 | 108 (73–204) | 77–96 | 712–2016 | 832–1061 |
| 03 | 108 (83–158) | 113–151 | 654–1299 | 911–1170 |
| 04 | 103 (72–142) | 85–132 | 624–1273 | 871–1717 |

In the 48 ionised candidate frames, the atom with the largest disagreement is an H in 43 and an O in 5.

## Interpretation
1. The order in all five runs is: persistent dissociation → an H-deficient O near the gold → that O sinks below 2.0 Å → temperature/energy collapse → LAMMPS stops.
2. This is consistent with a gap in the training data: the baseline has seen almost no ionised water and no H-deficient O close to gold.
3. The H_transfer data target the first step only. Their H-deficient O atoms are at least 5.8 Å from gold, so OH or O near gold stays uncovered. **Prediction to test:** H_transfer MD dissociates later or less often, but if it does dissociate, an O may still sink.
4. The committee separates ionised from intact frames clearly, but gives no early warning in the 100 fs before onset: those values sit inside the normal range.

## What it means for the thesis
- Dissociation onset is an earlier failure metric than contact or the LAMMPS crash time. Report all three.
- The committee baseline detects this failure once it has happened; it does not anticipate it. A method that flags risk before onset would be a real improvement.
- With the plateau result (committee flags 3 % of plateau frames while 52 % are "bad"; job 143398 and the report), there are now two distinct cases to compare against: one the committee sees clearly, one it mostly misses.

## Caveats
- The same order in 5/5 runs is not proof of cause. Start 03 shows that an intact O can also get too close to gold.
- In start 02 the sinking O loses its H only about 60–70 fs before contact, when it is already at about 2.7–2.9 Å and approaching. There, losing the H may be part of sinking, not a separate earlier step.
- Nearest-O assignment does not prove a chemically separate OH/H3O pair. No DFT was run on these frames, so "unphysical" rests on the DFT data coverage and the speed of dissociation, not on a direct check.
- One model seed, five starts with fixed velocity seeds, 10 fs sampling: events shorter than that are missed.
- The committee was scored on selected frames, not every frame, and measures only residual-MACE disagreement: all members share the frozen charge-response model.

## Sources
- Trajectories: `03lammps_MD/runs/baseline/start_00..04/dump.out` (jobs 143484–143488).
- Onsets and contact: `03lammps_MD/select_candidates.py` → `03lammps_MD/candidates/baseline/{events,candidates,reference}.csv` (login node).
- Collapse times: `03lammps_MD/find_collapse.py` → `03lammps_MD/baseline_collapse.csv`.
- DFT coverage and the pre-onset dips: one-off checks on 13 Dec, not saved as scripts. The dips reuse `scan()` from `select_candidates.py`.
- Committee members: `02MACE_training/baseline` and `committee/baseline_s1..s4` (jobs 68987–68990).

## Open questions
- Does the H_transfer model delay or remove the dissociation, and does an O still sink?
- Is dissociation caused by the missing data or by too little training? MD with `baseline_more_epochs` would separate the two.
- What does DFT give for the energy and forces at onset and for OH close to gold?
- Does disagreement averaged over a local region, or a descriptor distance, rise earlier than the max-atom std?
