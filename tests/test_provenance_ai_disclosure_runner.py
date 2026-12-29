from __future__ import annotations

import unittest

from provenance_ai_disclosure_matrix import (
    expected_parent_semantics,
    parent_profile,
    select_cases,
)


class SelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.datasets = [f"dataset-{index}" for index in range(8)]
        self.cases = [
            {"dataset": dataset, "dataset_index": index, "case_id": f"{dataset}-{index}"}
            for dataset in self.datasets
            for index in range(30)
        ]
        self.config = {
            "pilot_per_dataset": {
                dataset: 3 if index < 4 else 2
                for index, dataset in enumerate(self.datasets)
            },
            "full_per_dataset": 25,
            "expected_pilot_cases": 20,
            "expected_full_cases": 200,
        }

    def test_pilot_is_stratified_and_has_twenty_cases(self) -> None:
        selected = select_cases(self.cases, self.config, "pilot")
        self.assertEqual(len(selected), 20)
        self.assertEqual(len({row["dataset"] for row in selected}), 8)

    def test_full_has_twenty_five_cases_per_dataset(self) -> None:
        selected = select_cases(self.cases, self.config, "full")
        self.assertEqual(len(selected), 200)
        for dataset in self.datasets:
            self.assertEqual(sum(row["dataset"] == dataset for row in selected), 25)

    def test_parent_profile_separates_assertion_variants(self) -> None:
        plain = {"parent_semantics": "digital-creation", "parent_ai_disclosure": None}
        disclosed = {"parent_semantics": "digital-creation", "parent_ai_disclosure": "sdxl"}
        self.assertNotEqual(parent_profile(plain), parent_profile(disclosed))

    def test_parent_semantics_does_not_inherit_current_disclosure(self) -> None:
        condition = {
            "parent_semantics": "capture",
            "parent_ai_disclosure": None,
            "current_ai_disclosure": "sdxl",
            "expected_semantics": "ai-disclosed-in-chain",
        }
        self.assertEqual(
            expected_parent_semantics(condition), "no-ai-disclosure-in-chain"
        )


if __name__ == "__main__":
    unittest.main()
