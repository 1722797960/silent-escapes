# Experiment Design Notes

## Paired WAM spatial-support control (`spatial_support`)

### Measurement goal

This experiment asks whether the regional escape curve is caused by generic
WAM crop fragility or by the spatial support of the signal. It reuses the same
200 images, image-specific 32-bit messages, and candidate WAM perturbations
across four support conditions: the original SAM subject region, a compact
equal-area region at a deterministic random location, native full frame, and a
full-frame perturbation scaled per image to match the subject-region total MSE
after uint8 quantization.

### Controls and invariants

- Every marked condition contains 200 images and the same nine centered
  removed-area levels, `rho = 0.0, 0.1, ..., 0.8`.
- Detection uses the integer boundary `matched_bits >= 24` rather than a
  floating-point comparison with 0.75.
- The compact control has exactly the same foreground-pixel count as its paired
  SAM mask, is contiguous and near-square, is placed without wraparound, and
  uses seed `20260928`.
- The energy-matched full-frame condition must match the subject-region MSE to
  within 0.5% per image after 8-bit quantization; the observed maximum relative
  error is 0.349%.
- Subject-region detections are imported from the frozen C1 center-crop cache
  and verified against all 200 marked-image SHA-256 values.
- A separate 200-image clean-reference condition estimates detector FPR and is
  not mixed into marked-image robustness rates.

### Interpretation boundary

Native full-frame WAM nearly eliminates escapes under this crop grid, while the
equal-PSNR full-frame control reduces severe-crop escape without eliminating it.
The compact equal-area control changes shape and compactness as well as
location, so it is a same-area spatial-support geometry control, not a pure
position ablation. The experiment quantifies the cost of localization and
support geometry; it does not claim that every region shape or every crop
severity behaves identically.

## LaMa exact-mask inpainting (`inpainting/exact`)

### Threat model

The editor knows the signed 64x64 region bitmap and has access to the original
SAM mask used for the controlled experiment. It removes the localized WAM
signal by inpainting exactly that mask, then re-signs the unchanged-size image
while carrying the original region assertion. The experiment does not model
credential theft: all credentials are self-signed research keys.

### Security decisions

- The primary experiment applies **zero mask dilation**. This makes the attack
  region identical to the signed semantic region and avoids silently enlarging
  the perturbation.
- Pixels outside the binary mask are restored from the source uint8 array and
  checked after PNG re-open. This isolates the intervention to the declared
  region.
- Existing crop results and scripts are never overwritten. New outputs live in
  `results/inpainting/exact/` and refuse overwrite unless explicitly enabled.
- Subprocesses use argument arrays with `shell=False`. The demo private key is
  passed by path and is never copied into result metadata or logs.
- Geometry is unchanged, so retained/original mask area is exactly 1.0. The
  experiment therefore isolates the regional signal-logit branch of the audit.

### Trust boundaries

- LaMa source and checkpoint are external research dependencies. Runs record
  the source commit and checkpoint SHA-256.
- C2PA validity, assertion presence, and payload-hash binding are rechecked on
  every output.
- WAM and C2PA remain research prototypes and use a self-signed credential.

### Known risks and limitations

- Exact-mask inpainting may leave boundary signal outside the binary mask. A
  dilated-mask sensitivity analysis is intentionally deferred and must be
  reported as a separate condition if added.
- LaMa can introduce visible semantic changes inside large SAM masks. Contact
  sheets and mask coverage are retained for visual audit.
- The pilot uses ten deterministic coverage quantiles. It validates the
  pipeline but is not an estimator for the full 200-image attack rate.

## Benign edit controls (`benign_editing`)

### Measurement goal

This experiment separates two costs that should not be conflated. The **benign
region evidence-review rate** is the fraction of honestly described,
watermarked benign edits that lose signed-region evidence or suppress the
regional signal. The historical implementation labels were `TAMPERED_REGION`
and `WATERMARK_SUPPRESSED`; protocol v2 separates evidence states from policy
verdicts. The
**clean detector false-positive rate** is measured separately on paired,
unwatermarked images with an honest AI manifest and no regional-watermark
assertion.

### Conditions and invariants

- `identity_resave`: PNG decode/encode and honest re-signing control.
- `jpeg_q90`: JPEG quality 90, 4:4:4 round trip, then PNG and honest re-signing.
- `resize_90`: LANCZOS downscale to 90% and restore to 1024 square pixels.
- `safe_crop_1pct`: remove 1% from the side with maximum signed-mask retention,
  chosen from geometry alone, then resize to the original dimensions.
- `clean_negative`: paired generated original with no embedded watermark and no
  regional claim.

All watermarked edits carry the original payload hash and signed 64x64 region
bitmap in a manifest that truthfully records both AI generation and subsequent
editing. The crop policy never reads detector outputs. Manifest validity,
assertion presence, and payload binding are treated as pipeline invariants, not
as statistical outcomes.

### Interpretation boundary

The released run contains 200 assets per condition and reports Wilson intervals
for every proportion. Strict rates retain all sources; baseline-qualified rates
exclude a source only when its no-edit reference audit already fails. These
edits are intentionally mild and do not estimate false flags for arbitrary user
editing or independently calibrate deployment thresholds.

## Signed references and manifest semantics

### Verification order

The protocol separates four decisions that must not be collapsed into one
verdict. The verifier first checks lineage continuity and reachable-manifest
action structure, then resolves a signed 32-bit reference from the current or
nearest validated ancestor manifest. It next classifies regional evidence using
an integer match boundary (`>=24` of 32 bits), retained signed-mask area, and
regional detector logits. Only after those gates does it apply disclosure policy
to the verified manifest chain. `silent-other` remains an explicit evidence
state rather than being silently accepted.

The reachable chain receives an additional structural check because the C2PA
SDK can report an ingredient hash match without surfacing a malformed action in
the embedded parent. A non-empty de-novo `c2pa.created` action must carry a
`digitalSourceType`; a `c2pa.opened` action must reference a `parentOf`
ingredient. A failure produces `invalid-chain` and no usable signed reference.

### Controlled manifest conditions

The full matrix keeps decoded pixels fixed and signs each of 1,600 assets under
five conditions: AI disclosure on both current and parent manifests; AI
disclosure only in the ancestor while the editing child omits a source type;
the issuer's misleading `digitalCreation` claim; its misleading
`digitalCapture` claim; and a fresh-root edit that cuts the parent chain. The
child omission is standards-valid because `c2pa.opened` does not require a
`digitalSourceType`. A root `c2pa.created` omission is not used: C2PA 2.3 and the
tested SDK reject it as malformed.

The two misleading source types are policy inputs, not ground truth inferred by
the verifier. `digitalCreation` denotes human creation with non-generative
digital tools, while `digitalCapture` denotes camera-like capture. Both omit the
true AI origin in this controlled experiment. They are kept separate to avoid
equating absence of an AI marker with one particular false provenance story.

### Cache and reproducibility boundary

Detector output is cached by a SHA-256 key over decoded RGB dimensions, mode,
and bytes. Every entry binds the exact WAM params hash, checkpoint hash,
preprocessing version, decoded bits, and two-dimensional float16 logits.
Manifest signing and policy evaluation are a separate layer and are forbidden
from invoking the detector. The completed cache contains 1,600 unique decoded
pixel arrays from eight 200-image conditions; the semantics matrix makes 8,000
exact cache hits and zero GPU calls.

The public release includes the cache provenance rows and hashes but excludes
the logits, signed assets, parents, requests containing machine-local paths,
and model weights. Consequently, the compact release can verify experimental
coverage and reported counts, while reproducing per-pixel detector output still
requires the checkpoint and source assets.

## Full signed-chain evaluation and geometry trust

### Full-curve semantics

The SDXL and PixArt full migrations preserve the frozen source images, cropped
pixels, decoder outputs, messages, checkpoints, and thresholds. They replace
the experimental oracle reference and known transform with reference bits and
source-pixel half-open crop geometry parsed from a validated current or
ancestor manifest. Mapping to the 64-by-64 detector grid uses intersecting-cell
floor/ceil bounds and a fixed-grid regional-logit sample.

The signed audit requires a detected zero-edit source. The centered-crop
diagnosis counts are 670/734 for SDXL and 836/904 for PixArt-alpha.
The signal check averages the sigmoid probabilities within the projected mask.

### Geometry and editor trust boundary

A C2PA signature authenticates the issuer and bytes; it does not prove that a
declared crop box is truthful. The full stress test therefore evaluates
correct, missing, invalid, shifted, scaled, and detector-adaptive declarations.
Structurally invalid or missing crop geometry is rejected before pixel evidence
is consumed. A syntactically valid lie cannot be disproved without pre-edit
pixels or an external trust policy.

The policy ablation consequently has two explicit modes. `trusted-editor`
consumes valid declared geometry and measures the raw attack boundary.
`untrusted-editor` does not consume it and routes valid crop declarations to
`review-untrusted-geometry`. The latter closes the measured adaptive evasions
but can route every untrusted crop to review; it is a deployment-bound cost,
not a cryptographic guarantee or an automatic high-volume solution.
