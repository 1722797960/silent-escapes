# Data and access

The [source manifest](data/prompts/source_manifest.csv) contains 1,300 rows.
The 700 original records comprise 500 SDXL and 200 PixArt-alpha images.
The extension adds 200 calibration and 400 locked-test sources. The locked test
shares no prompt with the original or calibration sets. The [overlap audit](data/prompts/prompt_overlap.csv)
identifies the two calibration prompts also used for original SDXL generation.

## Analysis populations

- The original signed experiments use 200 sources per generator. At least
  24 matching bits before editing qualify 198 SDXL and 196 PixArt-alpha sources.
- Figs. 5–8 pool 200 original SDXL sources with the 400 locked-test sources.
  The pooled figures reuse these observations. Do not add them again when
  counting independent images. The baseline crop and mask cohorts retain 593
  sources. Fig. 7 determines eligibility separately for each embedding.
- The locked test measures message loss under fixed claims. The signed audit
  also verifies the manifest transition. See the [result map](results/README.md).
- A threshold of 0.05 for retention and 0.50 for probability defines the
  benchmark. Calibration chooses 0.20 and 0.70 for the locked test.

## Compact records

| File under `results/case_records/` | Rows | Key and interpretation |
|---|---:|---|
| `crop_extension.csv` | 25,200 | Source, family, severity and method. Centered severity is a per-side fraction. Placement severity is removed area. |
| `spatial_support.csv` | 21,600 | Source, embedding condition and removed area. The zero-removal row defines eligibility for each condition. |
| `edit_masks.jsonl` | 12,600 | Source and mask variant. Each record reports pre-edit matches, post-edit matches, regional probability and overlap statistics. |
| `source_draws.csv` | 2,000 | Source resampling indices for the six-placement interval |
| `table_vi.csv` | 5 | Denominators and event counts at three benchmark operating points |

The [support registry](data/metadata/spatial_support_registry.json) links
600 identifiers to their cohort, generator and split. The original crop files
use image names with four-digit indices. The extension uses the source IDs
from the prompt manifests.

All match counts refer to 32 bits. Retention is the fraction of original
signed support surviving the crop. Regional probability averages the sigmoid
of the WAM spatial output over the projected region. The archived fields
`logit_in_region` and `logit_in_region_after` in the audit rows already
store this probability. Applying sigmoid again would change the threshold.
The stored label `signal-suppressed` corresponds to `LOW-REGION-SIGNAL`.
A low score alone does not identify the edit mechanism.

## Exclusions

This distribution omits model weights, generated images, signed derivatives,
binary mask collections, spatial detector caches and private credentials.
Image filenames and digests identify inputs used for full experiments.
The offline checks rely on numeric observations and signed-audit records.
See [model acquisition](ckpts/README.md) and the [reproduction guide](REPRODUCIBILITY.md)
for the separate full pipeline.
