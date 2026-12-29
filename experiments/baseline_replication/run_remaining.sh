#!/usr/bin/env bash
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY=${C2PA_PY:-$REPO_ROOT/venvs/c2pa/bin/python}
echo "=== [1/4] attacks ==="
for att in jpeg_q80 crop10 social; do
  echo "--- attack $att"
  $PY "$REPO_ROOT/run.py" baseline_replication watermark_attack --input-dir outputs_500_wam --output-dir outputs_500_wam_attack_$att --attack $att
done
echo "=== [2/4] sign ==="
$PY "$REPO_ROOT/run.py" baseline_replication sign_images outputs_500_wam outputs_500_wam_signed_ai --manifest-template manifests/manifest_ai.json --cert certs/ec_chain.pem --key certs/ec_key.pem
$PY "$REPO_ROOT/run.py" baseline_replication sign_images outputs_500_wam outputs_500_wam_signed_human --manifest-template manifests/manifest_human_edited.json --cert certs/ec_chain.pem --key certs/ec_key.pem
for att in jpeg_q80 crop10 social; do
  $PY "$REPO_ROOT/run.py" baseline_replication sign_images outputs_500_wam_attack_$att outputs_500_wam_signed_attack_${att}_human --manifest-template manifests/manifest_human_edited.json --cert certs/ec_chain.pem --key certs/ec_key.pem
done
echo "=== [3/4] verify ==="
$PY "$REPO_ROOT/run.py" baseline_replication verify_images outputs_500_wam_signed_ai --output-json results_500/verification_wam_ai.json
$PY "$REPO_ROOT/run.py" baseline_replication verify_images outputs_500_wam_signed_human --output-json results_500/verification_wam_human.json
for att in jpeg_q80 crop10 social; do
  $PY "$REPO_ROOT/run.py" baseline_replication verify_images outputs_500_wam_signed_attack_${att}_human --output-json results_500/verification_wam_attack_${att}.json
done
echo "=== [4/4] detect ==="
META=outputs_500_wam/watermark_metadata.json
run_detect () {
  $PY "$REPO_ROOT/run.py" baseline_replication wam_detect --watermarked-dir "$1" --metadata-path "$META" --output-json "$2" --ckpt ckpts/wam_mit.pth --params-json ckpts/params.json --device cuda
}
run_detect outputs_500_wam results_500/wm_not_signed.json
run_detect outputs_500_wam_signed_ai results_500/wm_signed_ai.json
run_detect outputs_500_wam_signed_human results_500/wm_signed_human.json
for att in jpeg_q80 crop10 social; do
  run_detect outputs_500_wam_signed_attack_${att}_human results_500/wm_attack_${att}_human.json
done
echo "=== pipeline done ==="
