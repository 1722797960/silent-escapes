# Reproduction guide

## 1. Offline audit

From the repository root, run `python tools/verify_release.py` with Python
3.10 or newer. This is a read-only audit based on the standard library.
Run `python -m unittest` for the separate unit test suite. The symlink isolation
test skips only when Windows denies the privilege to create directory links.

## 2. Experiment map

The [results index](results/README.md) maps every table and figure to its
published records and verification method. The offline check uses compact
scalar records and the relative paths in `configs/reproduction/`.
The five configurations there describe the public inputs. The source registry
retains only cohort, generator, split and identity. Its hash and those of
relocated inputs refer to the distributed files.

The sections below describe the full research pipeline, dispatched cleanly
through `python run.py <group> <command>` across the 14 modular experiment
groups in `experiments/*/commands.json`. Run new GPU experiments in a separate
working copy to keep the audited records immutable. Obtain
[model weights](ckpts/README.md), check [data requirements](DATA.md),
and use `setup_env.sh` and `tools/generate_demo_credentials.py`.

All reported experiments ran on an instance allocated three NVIDIA GeForce RTX
3080 Ti GPUs, 18 vCPUs, and 12 GB RAM from a shared eight-GPU host. Individual
experiment commands used one assigned GPU. The exact software stack and the
directly measured extension timings are recorded in
`results/benign_editing/centered/environment.json`.

## 3. Fixed experimental settings

- WAM decoding threshold: `t = 0.75` (`24/32` bits)
- WAM payload: 32 bits; PixelSeal payload: 256 bits
- SAM model: ViT-B
- Position-aware crop areas: `rho = 0.0, 0.1, ..., 0.8`
- Crop policies: center, four edge anchors, random, and mask-aware
- Spatial-support control: SAM subject, compact exact-area random, native full
  frame, and per-image squared-error energy-matched full frame; shared message
  and WAM candidate
- Original placement seed: `20260928`. Six-placement cluster seed: `20261006`
- Bootstrap resamples: 2,000
- Benchmark thresholds: `0.05` region-retention floor and `0.50` mean regional
  watermark probability threshold; calibrated thresholds: `(0.20, 0.70)`
- Resize filter: LANCZOS
- LaMa condition: `big-lama`, exact signed SAM mask, zero dilation
- Benign edits: PNG re-save, JPEG Q90, 90% resize round trip, and a 1%
  geometry-only safe crop
- Benign geometric-cost controls: centered 10% and 20% per-side crops
- Lineage ablation: crop `c = 0.40`; propagated, ancestor-only, and cut-chain
  manifest topologies; 200 assets per condition
- Manifest semantics matrix: eight pixel conditions x 200 assets x five manifest
  conditions (`8,000` records); 24/32 integer message-match boundary; detector
  inference forbidden during manifest and policy evaluation
- C2PA 2.4 AI Disclosure compatibility matrix: six conditions x 200 assets
  (`1,200` manifests)
- Geometry trust: structurally valid crop geometry is consumed only under the
  `trusted-editor` policy; untrusted valid geometry is routed to
  `review-untrusted-geometry`

## 4. Dataset preparation

Generate the fixed-seed SDXL set and SAM masks:

```bash
python src/generation/image_gen.py --num-samples 500 --output-dir data/originals_500 --device cuda
python run.py generalization sam_segment \
  --input-dir data/originals_500 \
  --output-dir data/masks_200 \
  --num-images 200 \
  --ckpt ckpts/sam/sam_vit_b_01ec64.pth
```

PixArt-alpha generation is split into prompt encoding and image synthesis:

```bash
python run.py generalization encode_pixart_prompts
python run.py generalization generate_pixart
```

## 5. Whole-image replication and regional escape curves

Whole-image WAM and PixelSeal baselines (`results/baseline_replication/`) are
registered under `baseline_replication`:

```bash
python run.py baseline_replication
```

Centered regional survival curves (`results/centered_cropping/`):

```bash
python run.py centered_cropping regional \
  --input-dir data/originals_500 \
  --mask-dir data/masks_200 \
  --output-dir results/centered_cropping/sdxl \
  --ckpt ckpts/wam_mit.pth \
  --params-json ckpts/params.json
```

## 6. Region-aware audit and C2PA SDK verification

First generate disposable research credentials:

```bash
python tools/generate_demo_credentials.py
```

Run the staged region-aware pipeline and independent SDK verification:

```bash
python run.py centered_cropping run_region_pipeline --stage all --num-images 200
python run.py baseline_replication recompute_region_retention --e2e-dir results/centered_cropping/sdxl_signed
python src/verification/independent_verify.py \
  --output-json results/centered_cropping/sdxl_signed/independent_verification.json
```

## 7. Position-aware cropping and pooled 600-source analysis

Original six-placement crop generation, auditing, and pooled 600-source
summarization (`results/crop_placement/`):

```bash
python run.py position_aware_cropping placement_attack_suite --config configs/experiments/placement.json
python run.py position_aware_cropping placement_audit --config configs/experiments/placement.json
python run.py position_aware_cropping placement_summarize --config configs/experiments/placement.json
python run.py position_aware_cropping summarize_pooled_crop --config configs/reproduction/pooled_crop.json
```

## 8. Paired WAM spatial-support and distortion-matched controls

Original 200-source and pooled 600-source spatial-support experiments
(`results/spatial_support/`):

```bash
python run.py spatial_support granularity_control_embed \
  --config configs/experiments/support_energy.json \
  --output-dir results/spatial_support/original --device cuda
python run.py spatial_support granularity_control_detect \
  --config configs/experiments/support_energy.json \
  --experiment-dir results/spatial_support/original \
  --condition subject_region --import-c1
for condition in random_compact_equal_area fullframe_native fullframe_energy_matched clean_reference; do
  python run.py spatial_support granularity_control_detect \
    --config configs/experiments/support_energy.json \
    --experiment-dir results/spatial_support/original \
    --condition "$condition" --device cuda
done
python run.py spatial_support granularity_control_summarize \
  --config configs/experiments/support_energy.json \
  --experiment-dir results/spatial_support/original
python run.py spatial_support verify_support_native \
  --config configs/experiments/support_energy.json \
  --experiment-dir results/spatial_support/original
python run.py spatial_support summarize_spatial_support_grid_integer
```

## 9. Size-preserving LaMa inpainting and approximate edit masks

Exact-mask LaMa inpainting (`results/inpainting/exact/`) and pooled 600-source
approximate edit-mask evaluation (`results/inpainting/approximate/`):

```bash
python run.py inpainting inpainting_lama \
  --lama-source /path/to/lama/source \
  --model-dir /path/to/big-lama \
  --pilot-count 200 --device cuda:0
python run.py inpainting inpainting_resign --c2pa-python /path/to/c2pa/python
python run.py inpainting inpainting_audit --c2pa-python /path/to/c2pa/python --device cuda:0
python run.py inpainting summarize_inpainting
python run.py inpainting summarize_approx_mask
```

## 10. Honest edits and clean negatives

Mild honest edits (`results/benign_editing/mild/`) and honest 10%/20% centered
crops (`results/benign_editing/centered/`):

```bash
python run.py benign_editing benign_controls_generate --output-dir results/benign_editing/mild --pilot-count 200
python run.py benign_editing benign_controls_resign --experiment-dir results/benign_editing/mild --c2pa-python /path/to/c2pa/python
python run.py benign_editing benign_controls_audit --experiment-dir results/benign_editing/mild --c2pa-python /path/to/c2pa/python --device cuda:0
python run.py benign_editing summarize_benign_controls --experiment-dir results/benign_editing/mild

python run.py benign_editing benign_centered_crops prepare --c2pa-python /path/to/c2pa/python
python run.py centered_cropping audit_region \
  --e2e-dir results/benign_editing/centered \
  --output-json results/benign_editing/centered/audit.json \
  --crop-fracs 0.10,0.20 --device cuda:0
python run.py baseline_replication recompute_region_retention \
  --e2e-dir results/benign_editing/centered \
  --input-json results/benign_editing/centered/audit.json \
  --output-json results/benign_editing/centered/audit_retention.json
python run.py benign_editing benign_centered_crops summarize
```

## 11. Threshold calibration and prompt-disjoint locked test

```bash
python run.py threshold_calibration select_thresholds
python run.py generalization analyze_locked_test
python run.py generalization audit_locked_test_report
```

Committed records are stored under `results/calibration/` and
`results/locked_test/`.

## 12. Lineage continuity, manifest matrix, and C2PA 2.4 AI Disclosure

```bash
python run.py provenance_lineage lineage_ablation --num-images 200 --c2pa-python /path/to/c2pa/python
python run.py source_claims provenance_cache_inventory
python run.py source_claims provenance_cache_warm --device cuda --resume
python run.py source_claims provenance_cache_finalize
python run.py source_claims provenance_manifest_matrix_cohort \
  --config configs/experiments/provenance_manifest_matrix.json \
  --output-dir results/source_claims/manifest_matrix --phase parents --resume
python run.py source_claims provenance_manifest_matrix_cohort \
  --config configs/experiments/provenance_manifest_matrix.json \
  --output-dir results/source_claims/manifest_matrix --phase matrix --resume
python run.py source_claims provenance_manifest_matrix_cohort \
  --config configs/experiments/provenance_manifest_matrix.json \
  --output-dir results/source_claims/manifest_matrix --phase summarize --resume
python run.py source_claims provenance_ai_disclosure_matrix
```

## 13. Signed-chain audits, affine/two-step chains, and editor trust

Signed-chain centered and six-placement evaluations
(`results/region_aware_audit/{sdxl,pixart,placement}/`), affine transformations
(`results/affine_transformation/original/`), two-step edit chains
(`results/multistep_editing/original/`), and declared-geometry / editor-trust
stress tests (`results/geometry_declaration/{stress_test,editor_trust}/`):

```bash
python run.py centered_cropping provenance_centered_cache
python run.py centered_cropping provenance_centered_verified
python run.py centered_cropping provenance_sdxl_analysis

python run.py generalization provenance_pixart_cohort --phase freeze
python run.py generalization provenance_pixart_cohort_audit --phase audit --resume
python run.py generalization provenance_pixart_analysis

python run.py position_aware_cropping provenance_placement_cohort --phase freeze
python run.py position_aware_cropping provenance_placement_cohort_audit --resume
python run.py position_aware_cropping provenance_placement_cohort_verify --resume
python run.py position_aware_cropping provenance_placement_cohort_analysis

python run.py affine_transformation
python run.py multistep_editing

python run.py geometry_declaration provenance_geometry_lie_cohort
python run.py geometry_declaration provenance_geometry_trust_ablation \
  --input-rows results/geometry_declaration/stress_test/rows.jsonl \
  --output-dir results/geometry_declaration/editor_trust
```

## 14. Verifier runtime benchmark

```bash
CUDA_VISIBLE_DEVICES=0 python run.py runtime_benchmark benchmark_provenance \
  --config configs/experiments/provenance_benchmark.json \
  --mode full \
  --output-dir results/runtime_benchmark
```

The released run (`results/runtime_benchmark/`) contains 400 unique signed cases
and 1,200 timed verdicts (`224.4 ms` first-pass mean, `131.5 ms` repeat-pass
mean, `153.3 ms` P95, and `0.54 ms` mean for regional projection and policy
evaluation).
