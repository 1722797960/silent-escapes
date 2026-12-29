# Prompt provenance and split checks

The [source manifest](source_manifest.csv) associates each generated image
identifier with its prompt, PartiPrompts row and evaluation split. Dataset
indices start at zero. The [dataset revision](https://huggingface.co/datasets/nateraw/parti-prompts/tree/944b156abfdad7627c3221b5ec4f6a6fb060a197)
and sampling seeds identify the original prompt population.

## Original cohorts

The SDXL run retained the first 50 prompts and appended draws 50 through 499
from the [500-prompt sampling procedure](../../src/generation/image_gen_extend.py)
with seed 42. The archived list contained 497 entries. Replaying the selection
rule recovered entries 0071, 0072 and 0073 at dataset indices 1543, 176 and
322. The reason those rows were absent from the list is unknown.

The PixArt run used the first 200 entries available at generation time.
It includes indices 0200–0202 in place of 0071–0073. Joining the original
cohorts by source index and prompt gives 197 pairs spanning 185 distinct
PartiPrompts rows. Use the manifest mapping when linking audit indices.

## Calibration and locked testing

The [extension manifest](extension_manifest.csv) preserves the sampled split
(seed 5400). Two calibration prompts also appear in original SDXL. The
[overlap audit](prompt_overlap.csv) identifies both. The [calibration
directory](../../results/calibration/) contains
the complete grid and the repeat selection excluding those prompts. The
[locked test](../../results/locked_test/)
uses 400 distinct prompts disjoint from both other cohorts.
