# Silent Escapes

**The Granularity Gap Between Localized Watermarks and Region-Agnostic Provenance Auditing**

Cropping or inpainting can remove a localized watermark while a valid edit
record still omits the artificial intelligence (AI) origin of the surviving
pixels. This benchmark measures such silent escapes and evaluates a region-aware
Coalition for Content Provenance and Authenticity (C2PA) verifier that
distinguishes substantial loss of the signed region from a weak residual signal
in the retained region.

## Quick Start

Clone the repository and use Python 3.10 or later. The offline check uses only
the Python standard library and requires no GPU, model weights, credentials, or
network access:

~~~bash
git clone https://github.com/1722797960/silent-escapes.git
cd silent-escapes
python tools/verify_release.py
~~~

The command validates all release SHA-256 checksums, checks all 14 experiment
command registries, and recomputes the principal counts, rates, confidence
intervals, and curve points for Tables III–VII and Figs. 5–8 from compact
case-level records. See the [results index](results/README.md) for exact input
files and denominators.

Run the CPU unit test suite (`145` tests):

~~~bash
python -m unittest
~~~

Explore the 14 modular experiment groups (`132` registered commands) or run full
GPU workflows (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md)):

~~~bash
python run.py
~~~

## Main results

| Measurement | Result | Population |
|---|---|---|
| Loss after removing 40% of the area | 19.9% center, 58.3% mask-aware | 593 eligible pooled sources |
| Subject vs. energy-matched full-frame loss at 80% removal | 59.3% vs. 29.1%, paired difference −30.0 pp | 583 jointly eligible for the difference |
| Spatial diagnosis of strict escapes | 1,945/2,671 (72.8%, 95% CI 70.1–75.7%) | Six placements on the original signed SDXL cohort |
| Diagnosis under calibrated thresholds | 624/632 (98.7%) | Locked pixel-only test, mask-aware crop and exact inpainting |
| Honest-edit reviews at benchmark thresholds | 1/792 mild vs. 67/198 heavy | Initially detectable original SDXL sources |

The signed audit and locked pixel test use different edits and eligibility
rules. The two diagnostic rates measure different populations. An evidence
review indicates a change in regional evidence and does not establish intent.

## Repository layout

```text
run.py                           unified CLI dispatcher across 14 experiment groups
setup_env.sh                     single-environment installer for full GPU reproduction
src/                             modular generation, segmentation, watermarking, editing, provenance, verification, statistics, and visualization code
experiments/                     14 experiment-category command registries (commands.json)
configs/                         domain configs, per-experiment configs (experiments/), and public reproduction configs (reproduction/)
data/                            committed PartiPrompts manifests, split tables, and cohort metadata
results/                         compact case-level audit records, 4x3 threshold grid, and paper summaries
tests/                           unit and regression tests for provenance, geometry, and review policy
tools/                           offline CPU release verifiers and disposable demo credential generator
manifests/                       C2PA manifest templates
requirements/                    dependency specifications and lockfile
third_party/watermark-anything/  vendored WAM inference code and licenses
ckpts/README.md                  third-party model checkpoint guide
DATA.md                          included vs. excluded artifact policy
REPRODUCIBILITY.md               step-by-step reproduction commands
DESIGN.md                        threat model, controls, and protocol invariants
SECURITY.md                      trust boundaries and responsible-use policy
```

## Environment & credentials

Reference experimental host:

- Ubuntu 22.04.3 LTS (`18` vCPUs, `12` GB RAM, `3 x` NVIDIA GeForce RTX 3080 Ti,
  one GPU per inference process)
- Python 3.10, PyTorch 2.5.1 / 2.6.0 (`cu124`), `c2pa-python==0.37.10`
- Models: SDXL 1.0, PixArt-$\alpha$, SAM ViT-B, WAM, PixelSeal, Big-LaMa
  (acquisition details in [`ckpts/README.md`](ckpts/README.md))

No private signing key is committed. For end-to-end signing reproduction,
generate disposable self-signed ECDSA P-256 research credentials locally
(ignored by Git):

```bash
python tools/generate_demo_credentials.py
```

## Responsible use & ethical scope

All benchmark prompts come from public datasets and all manifests are signed
offline with disposable research certificates. Because this release includes a
detector-free mask-aware crop recipe for controlled evaluation, it is provided
strictly for defensive research and scientific replication; private signing keys
and turnkey provenance-laundering interfaces are excluded.

## License

Project code is released under the MIT License; vendored third-party modules
retain their original licenses (see [`LICENSE`](LICENSE) and
`third_party/watermark-anything/`).
