"""Policy tests for the C2PA 2.4 AI Disclosure assertion."""
from __future__ import annotations

import unittest

from provenance_common import AI_DISCLOSURE_LABEL, chain_semantics


def created(source_type: str) -> dict:
    return {
        "action": "c2pa.created",
        "digitalSourceType": f"http://cv.iptc.org/newscodes/digitalsourcetype/{source_type}",
    }


def manifest(*, source_type: str | None = None, disclosure: dict | None = None,
             parent: str | None = None) -> dict:
    if parent:
        actions = [{"action": "c2pa.opened"}]
    else:
        actions = [created(source_type or "digitalCreation")]
    store: dict = {"c2pa.actions.v2": {"actions": actions}}
    if disclosure is not None:
        store[AI_DISCLOSURE_LABEL] = disclosure
    if parent:
        store["c2pa.ingredient.v3"] = {
            "relationship": "parentOf",
            "activeManifest": {"url": f"self#jumbf=/c2pa/{parent}"},
        }
    return {"assertion_store": store}


def detailed(active: str, manifests: dict) -> dict:
    return {"active_manifest": active, "manifests": manifests, "validation_results": {}}


class AiDisclosurePolicyTests(unittest.TestCase):
    def test_current_disclosure_complements_non_ai_source_type(self) -> None:
        data = detailed(
            "root",
            {"root": manifest(
                source_type="digitalCreation",
                disclosure={"modelType": "c2pa.types.model.huggingface.diffusers"},
            )},
        )
        self.assertEqual(chain_semantics(data, manifest_valid=True), "ai-disclosed-in-chain")

    def test_ancestor_disclosure_is_scanned(self) -> None:
        data = detailed(
            "child",
            {
                "child": manifest(parent="parent"),
                "parent": manifest(
                    source_type="trainedAlgorithmicMedia",
                    disclosure={"modelType": "c2pa.types.model.huggingface.diffusers"},
                ),
            },
        )
        self.assertEqual(chain_semantics(data, manifest_valid=True), "ai-disclosed-in-chain")

    def test_malformed_disclosure_does_not_satisfy_policy(self) -> None:
        data = detailed(
            "root",
            {"root": manifest(source_type="digitalCreation", disclosure={"modelName": "SDXL"})},
        )
        self.assertEqual(
            chain_semantics(data, manifest_valid=True),
            "no-ai-disclosure-in-chain",
        )

    def test_existing_digital_source_type_remains_supported(self) -> None:
        data = detailed(
            "root",
            {"root": manifest(source_type="trainedAlgorithmicMedia")},
        )
        self.assertEqual(chain_semantics(data, manifest_valid=True), "ai-disclosed-in-chain")


if __name__ == "__main__":
    unittest.main()
