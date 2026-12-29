# Reproducing the paper

Run `python tools/verify_release.py` from the project root. The verifier checks
[SHA-256 hashes](analysis_checksums.json) and recomputes the principal counts,
rates and paired point differences from case records. All paths below are
relative to this directory unless linked elsewhere.

## Evidence map

| Paper | Input records | What to check |
|---|---|---|
| Figs. 1–4 | [Verifier](../src/verification/), [provenance](../src/provenance/), [unit tests](../tests/) | Scope projection, lineage, spatial diagnosis and policy. The illustrations are explanatory. |
| Table I and Table II | [Experiment configs](../configs/experiments/), [prompt manifest](../data/prompts/source_manifest.csv) | Notation, settings, eligibility and split membership |
| Sec. V-B, whole-frame baselines | [Baseline summary](baseline_replication/summary_500.json), [comparison](baseline_replication/comparison_500.json) | WAM and PixelSeal replication on 500 SDXL images |
| Fig. 5 | [Original centered](centered_cropping/sdxl/detection.json), [extension](case_records/crop_extension.csv) | Nine levels across 600 sources. The bit distribution uses the matched count divided by 32. |
| Fig. 6 and Table III | [Original placements](crop_placement/original/audit_rows.jsonl), [extension](case_records/crop_extension.csv), [curves](crop_placement/pooled/) | 32,400 recorded crops. Derive 5,400 mask-aware choices by minimum retention among left, right, top and bottom, in that tie order. |
| Fig. 7 | [Registry](../data/metadata/spatial_support_registry.json), [cases](case_records/spatial_support.csv), [curves and differences](spatial_support/pooled/) | 21,600 cases. Use the intersection of detected sources for each contrast. The subject vs. energy-matched contrast uses 583. |
| Fig. 8 | [Edit mask cases](case_records/edit_masks.jsonl), [summaries](inpainting/approximate/) | 12,600 cases from 600 sources. Aggregate four dilation radii and four directions for each shift magnitude separately. |
| Table IV | [SDXL](region_aware_audit/sdxl/rows.jsonl), [PixArt](region_aware_audit/pixart/audit_rows.jsonl), [six placements](region_aware_audit/placement/audit_rows.jsonl), [mask-aware](region_aware_audit/placement/analysis/mask_aware_rows.json), [exact LaMa](inpainting/exact/audit.csv) | Restrict to sources detected before editing. Among 2,671 six-placement escapes, 1,704 have low retention and 241 have low regional signal. The remaining 726 are unresolved. |
| Table V | [Calibration records and 12 candidates](calibration/), [locked test](locked_test/) | Re-evaluate the full grid with and without the two overlapping prompts. Apply the selected pair to locked pixel tests. The clean-negative count is checked against the archived report. |
| Table VI | Table IV records and [operating points](case_records/table_vi.csv) | Recompute the three operating points on 734, 904 and 896 strict escapes. Honest controls use all 800 mild edits and 200 heavy crops. |
| Table VII | [Mild controls](benign_editing/mild/audit.csv), [centered crops](benign_editing/centered/audit_honest.csv) | Recalculate both all-source and initially detectable counts. |
| Sec. V-C2 | [Grid diagnostics](region_aware_audit/diagnostics/), [lineage](provenance_lineage/), [SDXL boxes](region_aware_audit/sdxl_analysis/), [PixArt boxes](region_aware_audit/pixart_analysis/) | Mask and box comparisons, 1,638 escapes in the resolution analysis, lineage continuity |
| Sec. V-C3 | [Affine](affine_transformation/original/), [two-step](multistep_editing/original/), [manifest matrix](source_claims/manifest_matrix/), [disclosure](source_claims/ai_disclosure/) | 19/146 affine diagnoses, two-step failures and 792 broken links, 8,000 manifests and 1,200 disclosure records |
| Sec. V-C4 | [Declared geometry](geometry_declaration/stress_test/), [authorization](geometry_declaration/editor_trust/) | 2,400 declaration records. Four cases leave review and two enter. Unauthorized geometry has a separate route. |
| Sec. V-C5 | [Verifier timings](runtime_benchmark/rows.jsonl) | First pass, repeat mean, repeat P95 and region plus policy time |

Fig. 2(b) uses `c1_0005_top_rho050` in the six-placement records. The crop
retains 0.38% of the signed region and matches 17/32 bits. Fig. 2(c) uses
source 0062 in the exact LaMa CSV. Its score changes from 0.9640 to 0.0002
and the edited message matches 10/32 bits.

## Uncertainty

For the Table IV six-placement interval, [source_draws.csv](case_records/source_draws.csv)
contains 2,000 rows of 198 zero-based indices. Each index selects one source in
ascending order of eligible SDXL image index, with all 48 nonzero edits together.
The verifier sums diagnoses and escapes separately within every resample and
takes the 2.5th and 97.5th percentiles of their ratios. The matrix contains no
outcomes. To regenerate the indices with NumPy, use the seed and replicate
count from the [placement configuration](../configs/experiments/provenance_placement_cohort.json).

```python
import numpy as np
draws = np.random.default_rng(20261006).integers(0, 198, size=(2000, 198))
np.savetxt("source_draws.csv", draws, fmt="%d", delimiter=",")
```

Other interval endpoints come from the accompanying summaries. The standard-library
check validates their files and recomputes the plotted point estimates. The
[statistical scripts](../src/statistics/) contain the original interval procedures.
