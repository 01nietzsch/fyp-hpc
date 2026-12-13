# What this exercise does and does not reproduce

The hypothesis is that targeted DFT labels can improve residual-force training
around H-transfer and persistent high-dipole interfacial configurations. The
historical trajectory improvements were not monotonic or guaranteed across seeds.
Do not claim the new original-only baseline must crash at a specific time, or that
100 ps without failure establishes long-time stability.

Historical paths for provenance, not runtime dependencies:

- Fixed response: `learn_EF/add_tensile/response_model`, best epoch 98.
- Original alpha-0.35 residual: `learn_EF/add_tensile/residual_alpha_0d35`.
- H-transfer additions: `residual_alpha_0d35_Htransfer` then
  `residual_alpha_0d35_Htransfer_continue100` under the same directory.
- Subsequent historical close contacts:
  `residual_alpha_0d35_Htransfer_close_contact_continue200`.
- Plateau additions:
  `residual_alpha_0d35_Htransfer_close_contact_plateau_continue100`.

Those residual stages used compressed/tensile data in the baseline, 100 additional
close-contact points in an intermediate stage, and different random validation
splits. This handoff bundles those categories in `data/optional_distortions`, but
excludes them from the default training sequence and fixed validation selections.
Their inclusion in previous trainings does not establish that they are needed.
First test original AIMD -> H transfer -> plateau active learning; optional data
can be tested separately later. Exact historical replication would also require
the original splits and stage schedule.

The 42 H-transfer examples are six initial O-O environments with seven constrained
H positions each. Only one H is moved per frame. The scan coordinate in the
generation metadata is xi = d(O2-H) - d(O1-H); earlier energy-profile figures often
plotted its negative, d(H-O1) - d(H-O2). Do not confuse the two signs or swap O IDs.

The 58 AL points are DFT-calculated frames selected from two failing MD runs:
30 from close_contact_continue200 and 28 from Htransfer_continue100. They include
the climb into and the high-dipole plateau, not only perfectly flat sections.
See `data/active_learning/selection_metadata.csv`. No unlabeled manually rotated
water geometries and no later `water_orientation2` selections are silently added.

## Success criteria

Compare held-out original E/F and category diagnostics before/after adding data.
Check H-transfer relative-energy profiles and force direction, not just norms.
For plateau waters check restoring-force projections and persistent orientation.
In MD compare five matched starts and report failure/censoring times, transient
versus persistent H switching, contacts, pre-plateau O/H density and geometric
dipole. Use the same thermostat, dt, drift correction and model LR definition.
Report variation across starts and separately across training seeds when available.

The fixed response model is itself imperfect. This exercise does not assess
uncertainty in the response branch; an ensemble of residual MACE models with that
same fixed response only assesses disagreement in the residual prediction.
