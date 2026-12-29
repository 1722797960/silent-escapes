# Datasets, Prompt Manifests, and Local Layout

The generated image corpora and binary segmentation masks are deterministic and
large (~11.6 GB), so they are excluded from Git and regenerated locally using the
commands in [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md). All prompt manifests,
deterministic seeds, split assignments, and reference content hashes are
committed here so every cohort split and prompt-disjointness claim can be
audited directly on CPU.

## Committed prompt and split manifests

- [`prompts/source_manifest.csv`](prompts/source_manifest.csv): complete 1,300-row
  prompt and split index covering the **500** original SDXL images (including
  the **200** localized SDXL subset), **200** original localized PixArt-alpha
  images, **200** calibration prompts (100 SDXL + 100 PixArt-alpha), and **400**
  locked-test prompts (200 SDXL + 200 PixArt-alpha). Across the two original
  200-image localized cohorts, **197** index-aligned pairs share matching
  generation indices and prompts spanning **185** distinct PartiPrompts entries.
- [`prompts/extension_manifest.csv`](prompts/extension_manifest.csv): the
  600-prompt extension draw (seed `5400`, 300 distinct prompts per generator).
- [`prompts/prompt_overlap.csv`](prompts/prompt_overlap.csv) and
  [`metadata/calibration_without_overlap.txt`](metadata/calibration_without_overlap.txt):
  records the only two calibration prompts (`v54_pixart_alpha_0053`,
  `v54_pixart_alpha_0061`) whose text also appeared in the original SDXL corpus
  (`original_sdxl_0073`, `original_sdxl_0071`), together with the 198-source
  overlap-excluded calibration filter. All **400** locked-test prompts have
  **zero** overlap with both the original and calibration sets.
- [`prompts/reconstruction.md`](prompts/reconstruction.md): documentation of
  stratified PartiPrompts sampling (seed `42`; per-image generation seed
  `42 + image_index`).
- [`metadata/original_subjects.json`](metadata/original_subjects.json): RGB and
  32-bit payload hashes of the 200 original subject-watermarked SDXL assets.
- [`metadata/first_batch.txt`](metadata/first_batch.txt) and
  [`metadata/remaining_calibration.txt`](metadata/remaining_calibration.txt):
  deterministic batch-partition lists used during staged calibration checks.

## Expected local directories for full image generation

```text
data/
  prompts/               committed PartiPrompts manifests and split tables
  metadata/              committed cohort hashes and calibration filter lists
  originals_500/         500 generated SDXL 1.0 images (1024x1024, ignored by Git)
  masks_200/             SAM ViT-B masks for the 200-image original SDXL cohort
  pixart_200/            200 generated PixArt-alpha images (1024x1024)
  masks_pixart_200/      SAM ViT-B masks for the 200-image original PixArt-alpha cohort
  extension/             600 calibration + locked-test images and SAM masks
  derived/               local watermarked, signed, and edited intermediates
```
