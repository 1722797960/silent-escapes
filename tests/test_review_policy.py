"""Server CPU-only tests for review policy and immutable cache replay."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from provenance_common import chain_semantics, classify_evidence, policy_verdict
from review_policy import decide_review_policy


class ReviewPolicyTests(unittest.TestCase):
    def decide(self, **changes):
        inputs = dict(lineage="ancestor", reference="signed-ancestor",
                      evidence="region-removed", semantics="no-ai-disclosure-in-chain")
        inputs.update(changes)
        return decide_review_policy(**inputs)

    def test_missing_disclosure_is_reviewed_in_both_modes(self):
        for mode in ("strict", "disclosure-conditioned"):
            for evidence in ("region-removed", "signal-suppressed"):
                with self.subTest(mode=mode, evidence=evidence):
                    self.assertTrue(self.decide(mode=mode, evidence=evidence)["requires_review"])

    def test_disclosed_loss_keeps_evidence_without_default_review(self):
        for evidence in ("region-removed", "signal-suppressed"):
            default = self.decide(evidence=evidence, semantics="ai-disclosed-in-chain")
            strict = self.decide(mode="strict", evidence=evidence, semantics="ai-disclosed-in-chain")
            self.assertEqual(default["policy_verdict"], "ai-disclosed-evidence-loss")
            self.assertEqual(default["evidence"], strict["evidence"])
            self.assertTrue(default["evidence_anomaly"])
            self.assertFalse(default["requires_review"])
            self.assertTrue(strict["requires_review"])

    def test_strict_matches_existing_policy_for_known_semantics(self):
        for lineage in ("current", "ancestor", "discontinuity", "invalid-chain", "no-manifest"):
            for semantics in ("ai-disclosed-in-chain", "no-ai-disclosure-in-chain"):
                for evidence in ("message-detected", "region-removed", "signal-suppressed", "silent-other",
                                 "no-reference", "not-evaluated-untrusted-geometry", "not-evaluated-invalid-geometry"):
                    with self.subTest(lineage=lineage, semantics=semantics, evidence=evidence):
                        result = self.decide(mode="strict", lineage=lineage, semantics=semantics, evidence=evidence)
                        self.assertEqual(result["policy_verdict"], policy_verdict(
                            lineage=lineage, semantics=semantics, evidence=evidence))

    def test_disclosure_cannot_bypass_input_gates(self):
        conditions = [
            ({"lineage": "discontinuity"}, "discontinuity"),
            ({"lineage": "invalid-chain"}, "invalid-chain"),
            ({"manifest_valid": False}, "invalid-chain"),
            ({"lineage": "no-manifest"}, "no-reference"),
            ({"reference": "no-reference"}, "no-reference"),
            ({"geometry_gate": "reject-invalid"}, "geometry-rejected"),
            ({"geometry_gate": "reject-missing"}, "geometry-rejected"),
            ({"geometry_trust_gate": "schema-rejected"}, "geometry-rejected"),
            ({"geometry_trust_gate": "review-untrusted"}, "review-untrusted-geometry"),
        ]
        for mode in ("strict", "disclosure-conditioned"):
            for inputs, expected in conditions:
                with self.subTest(mode=mode, inputs=inputs):
                    self.assertEqual(self.decide(mode=mode, semantics="ai-disclosed-in-chain", **inputs)["policy_verdict"], expected)

    def test_schema_precedes_authorization(self):
        self.assertEqual(self.decide(geometry_gate="reject-missing", geometry_trust_gate="review-untrusted")["policy_verdict"], "geometry-rejected")

    def test_unknown_disclosure_is_not_an_exemption(self):
        for mode in ("strict", "disclosure-conditioned"):
            self.assertEqual(self.decide(mode=mode, semantics="unknown")["policy_verdict"], "review-unknown-disclosure")

    def test_silent_other_is_not_renamed_as_consistent(self):
        for semantics in ("ai-disclosed-in-chain", "no-ai-disclosure-in-chain"):
            self.assertEqual(self.decide(evidence="silent-other", semantics=semantics)["policy_verdict"], "silent-other")

    def test_detection_still_checks_disclosure(self):
        self.assertTrue(self.decide(evidence="message-detected")["source_conflict"])
        self.assertEqual(self.decide(evidence="message-detected", semantics="ai-disclosed-in-chain")["policy_verdict"], "consistent-synthetic")

    def test_ancestor_disclosure_and_unreachable_ai(self):
        ai = {"assertion_store": {"c2pa.actions.v2": {"actions": [{"action": "c2pa.created", "digitalSourceType": "trainedAlgorithmicMedia"}]}}}
        child = {"assertion_store": {"c2pa.actions.v2": {"actions": [{"action": "c2pa.opened", "ingredientIds": ["parent"]}]},
                  "c2pa.ingredient.v3": {"relationship": "parentOf", "activeManifest": {"url": "self#jumbf=/c2pa/parent"}}}}
        detail = {"active_manifest": "child", "manifests": {"child": child, "parent": ai}}
        self.assertEqual(chain_semantics(detail, manifest_valid=True), "ai-disclosed-in-chain")
        self.assertFalse(self.decide(semantics=chain_semantics(detail, manifest_valid=True))["requires_review"])
        root = {"assertion_store": {"c2pa.actions.v2": {"actions": [{"action": "c2pa.created", "digitalSourceType": "digitalCapture"}]}}}
        detail = {"active_manifest": "root", "manifests": {"root": root, "unreachable": ai}}
        self.assertEqual(chain_semantics(detail, manifest_valid=True), "no-ai-disclosure-in-chain")

    def test_unknown_fields_rejected_and_inputs_unchanged(self):
        for field, value in (("mode", "all-clear"), ("semantics", "AI"), ("evidence", "tampered-region"),
                             ("reference", "oracle-evaluation-only"), ("lineage", "invented")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.decide(**{field: value})
        data = dict(lineage="ancestor", reference="signed-ancestor", evidence="signal-suppressed",
                    semantics="ai-disclosed-in-chain")
        before = copy.deepcopy(data)
        decide_review_policy(**data)
        self.assertEqual(data, before)
        with self.assertRaises(TypeError):
            self.decide(manifest_valid="true")

    def test_integer_and_signal_boundaries_unchanged(self):
        common = dict(reference_state="signed-ancestor", required_matches=24)
        self.assertEqual(classify_evidence(**common, match_count=24, region_retention=0.0, logit_in_region=0.0), "message-detected")
        self.assertEqual(classify_evidence(**common, match_count=23, region_retention=0.049, logit_in_region=0.9), "region-removed")
        self.assertEqual(classify_evidence(**common, match_count=23, region_retention=0.05, logit_in_region=0.499), "signal-suppressed")
        self.assertEqual(classify_evidence(**common, match_count=23, region_retention=0.05, logit_in_region=0.5), "silent-other")

    def test_replay_output_refuses_overwrite_and_outside_root(self):
        from review_policy_reclassify import reserve_output
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results/source_claims/policy").mkdir(parents=True)
            output = reserve_output(root, "results/source_claims/policy/test")
            self.assertTrue(output.is_dir())
            with self.assertRaises(FileExistsError):
                reserve_output(root, "results/source_claims/policy/test")
            with self.assertRaises(ValueError):
                reserve_output(root, "results/protocol_v2/old")
            with self.assertRaises(ValueError):
                reserve_output(root, "../outside")

    def test_cached_row_not_changed_by_context_extraction(self):
        from review_policy_reclassify import contexts
        row = dict(case_id="x", lineage="ancestor", reference="signed-ancestor",
                   semantics="ai-disclosed-in-chain", manifest_valid=True,
                   conditions={"trusted-editor": {"evidence": "signal-suppressed",
                               "policy_verdict": "review-signal-suppression",
                               "geometry_trust_gate": "trusted"}})
        before = json.dumps(row, sort_keys=True)
        list(contexts("pixart", row, {}))
        self.assertEqual(json.dumps(row, sort_keys=True), before)

    def test_output_symlink_cannot_escape_repository(self):
        from review_policy_reclassify import reserve_output
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "repository"
            (root / "results/source_claims").mkdir(parents=True)
            outside = base / "outside"
            outside.mkdir()
            try:
                (root / "results/source_claims/policy").symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                if getattr(exc, "winerror", None) == 1314:
                    self.skipTest("Windows requires permission to create a directory symlink")
                raise
            with self.assertRaises(ValueError):
                reserve_output(root, "results/source_claims/policy/escape")
            self.assertFalse((outside / "escape").exists())


if __name__ == "__main__":
    unittest.main()
