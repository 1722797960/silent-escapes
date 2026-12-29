# Protocol-v2 verifier benchmark

Rows: 1200; unique cases: 400; verdict matches: 1200/1200.
First-pass throughput: 4.456 images/s; repeat-pass steady-state throughput: 7.604 images/s.
Model startup: 4891.222 ms.

| Cohort | Stage | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---|---:|---:|---:|
| first_pass | manifest_and_lineage_ms | 144.817 | 144.024 | 202.797 |
| first_pass | image_preprocess_ms | 53.330 | 54.462 | 61.258 |
| first_pass | wam_inference_ms | 25.605 | 25.792 | 27.097 |
| first_pass | region_and_policy_ms | 0.649 | 0.692 | 0.765 |
| first_pass | end_to_end_ms | 224.438 | 225.470 | 288.693 |
| repeat_passes | manifest_and_lineage_ms | 65.976 | 66.205 | 79.703 |
| repeat_passes | image_preprocess_ms | 43.468 | 43.908 | 50.757 |
| repeat_passes | wam_inference_ms | 21.498 | 21.141 | 23.047 |
| repeat_passes | region_and_policy_ms | 0.542 | 0.563 | 0.651 |
| repeat_passes | end_to_end_ms | 131.512 | 132.261 | 153.275 |
