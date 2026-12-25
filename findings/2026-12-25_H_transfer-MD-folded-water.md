# H_transfer MD: water no longer dissociates first; it folds shut

**Date:** 2026-12-25. **Runs:** H_transfer model, 5 starts, same structures, velocity seeds and settings as baseline (400 K, 0.5 fs, frames every 10 fs), jobs 316847–316851. Starts 00, 02, 04 crashed (`Lost atoms`, exit 1). Starts 01 and 03 were still running and are analysed up to 9.25 and 10.0 ps.

## Question
Does the H-transfer data delay the baseline's failure (dissociation, then an O sinking into Au)? If not, what fails?

## Definitions (screening choices)
- **Onset** (some O without exactly 2 H for ≥ 0.2 ps) and **contact** (O–Au < 2.0 Å): as on 13 Dec. The new script reproduces all ten baseline times (five onsets, five contacts).
- **Folding:** any H–H distance below 1.0 Å. In all 908 DFT frames the shortest H–H is 1.288 Å and the smallest H–O–H angle 81.6° (median about 105.6°).
- Only the first 10 ps of each run is compared.

## Results
| Start | Baseline onset (ps) | Baseline contact (ps) | H_transfer folding (ps) | H_transfer onset (ps) | H_transfer contact (ps) | T > 800 K (ps) | Last thermo (ps) |
|---|---|---|---|---|---|---|---|
| 00 | 0.34 | 1.58 | **7.57** | 7.65 | 7.65 | 7.65 | 8.15, crashed |
| 01 | 0.23 | 2.33 | none | none | none | none | 9.25, running |
| 02 | 1.38 | 6.82 | **6.17** | 6.26 | 6.25 | 6.25 | 6.70, crashed |
| 03 | 5.74 | 6.76 | none | none | none | none | 10.0, running |
| 04 | 3.52 | 6.29 | **3.14** | 3.24 | 3.35 | 3.25 | 3.40, crashed |

- Before folding, no H_transfer frame is ionised, in any start.
- In all three crashes the first H–H pair below 1.0 Å belongs to one water molecule. It appears 80–100 fs before dissociation. By the end 12–15 H–H pairs are below 1.0 Å, so it spreads to many molecules.
- Baseline before contact: shortest H–H 1.29–1.34 Å, no folding in any start. (Start 02 has one short H–H at 9.47 ps, after its collapse, between different molecules.)
- H_transfer start 03 dips to O–Au 2.157 Å without dissociating; start 01 stays at or above 2.309 Å.

### Sequence in start 00 (closest approach in each frame)
| Time (ps) | H–H (Å) | H–Au (Å) | O–Au (Å) | Max force (eV/Å) |
|---|---|---|---|---|
| 7.55 | 1.38 | 1.76 | 2.73 | 3.4 |
| 7.57 | 0.90 | 1.76 | 2.77 | 4.2 |
| 7.60 | 0.58 | 1.65 | 2.65 | 7.4 |
| 7.62 | 0.38 | 1.47 | 2.46 | 27 |
| 7.64 | 0.30 | 1.14 | 2.09 | 106 |
| 7.65 | 0.52 | 0.40 | 1.95 | 385 |

### Folding one water with each model
Real MD frame 0.15 ps before folding, same water that folds; O–H lengths fixed, angle closed from 104°. Total energy change in eV (residual MACE + long-range term):

| Case | Angle (H–H) | H_transfer | more_epochs (control) | baseline | baseline seeds 1–4 (range) |
|---|---|---|---|---|---|
| start_00 | 60° (1.06 Å) | 0.57 | 0.47 | 0.88 | 0.30 to 0.83 |
| | 40° (0.74 Å) | 0.87 | 0.94 | 1.27 | 1.29 to 1.46 |
| start_02 | 60° (1.06 Å) | −0.37 | −0.31 | 0.36 | −0.57 to 0.08 |
| | 40° (0.73 Å) | **−0.88** | **−0.59** | 0.17 | 0.01 to 0.45 |
| start_04 | 60° (1.08 Å) | −0.12 | −0.07 | 0.80 | −0.26 to 0.33 |
| | 40° (0.74 Å) | **−0.73** | **−0.43** | 0.52 | 0.23 to 0.62 |

For scale, a harmonic estimate with a textbook gas-phase bending constant (about 4.4 eV/rad²) gives roughly +1.3 eV at 60° and +2.7 eV at 40°. This is a rough guide, not a DFT result.

## Interpretation
1. **Dissociation no longer comes first.** Over the same first 10 ps, all five baseline runs dissociated spontaneously; no H_transfer run did before folding. This fits the aim of the H-transfer data. It does not show the problem is solved: three runs were cut short by folding.
2. **A different failure replaced it:** H–O–H folding → very large forces → dissociation, H–Au and O–Au contact and heating, almost together. O sinking is now a consequence, not the route.
3. **Likely cause: a false low-energy region at small angles.** In two of three cases the H_transfer model puts a folded water 0.7–0.9 eV *below* a normal one. No DFT frame goes below 81.6°, so nothing in the data forbids it.
4. **The H-transfer data are probably not to blame.** The control, trained longer on the original data only, has the same region (−0.4 to −0.6 eV). Longer training is the shared factor. **Prediction to test:** `baseline_more_epochs` MD also folds. The dissociation benefit cannot be credited to the data either until that MD is run.
5. All models are too soft here. Baseline seed 1 also goes negative at 60° (down to −0.57 eV), so the original model is not safe, only less exposed.

## What it means for the thesis
- Test errors did not warn of this. H_transfer and the control have *lower* test force error than baseline (31.2 and 30.5 vs 36.2 meV/Å), yet H_transfer fails in a new way. MD stability must be reported alongside MAE.
- Active learning fixes the hole it samples and can expose another. This is a concrete case for valuing candidates by where the model is unconstrained.
- The 63 proposed baseline frames contain no folded water before contact, so they would not fix this. A second round needs bent-water frames.
- The 16 benchmark fine-tunes also continue from the baseline with extra epochs, so they may share this region. Running the angle scan on each is a cheap extra check.

## Caveats
- No DFT on folded waters. "False" rests on the data coverage and the rough bending estimate.
- The scan is rigid (one water, fixed bond lengths, fixed surroundings). In start_00 it shows no well, although that run folds, so motion of the neighbours must matter there.
- One H_transfer seed, five starts, three failures. Two runs are unfinished and may still fail.
- Order is resolved only to 10 fs. Onset, contact and heating within 10–20 fs of each other cannot be ordered.
- The onset rule needs 0.2 ps of ionised frames; the crashed runs last 0.2–0.5 ps after it.

## Sources
- `03lammps_MD/md_events.py` → `H_transfer_vs_baseline_events.csv` (all events); `md_closeup.py` (frame-by-frame table); `dft_hh_check.py` (DFT ranges); `angle_scan.py` → `angle_scan.csv` (totals, 7 models × 3 cases × 8 angles). All on the login node.
- Trajectories: `03lammps_MD/runs/{baseline,H_transfer}/start_00..04/dump.out`. Response model: `response_best.ckpt`.

## Open questions
- Do starts 01 and 03 survive, and if not, do they fold or dissociate?
- Does `baseline_more_epochs` MD fold too?
- What does DFT give for the scanned geometries? They are ready-made single points; ask Jing.
- Would a few bent-water frames, or a short-range H–H repulsion, close the hole? The second changes the model setup, so it needs Jing's agreement.
- Does any uncertainty score rise before folding starts?
