from __future__ import annotations

import unittest
from pathlib import Path

from benchmark_provenance import sample_cases, summarize_rows


def fake_rows(prefix: str) -> list[dict]:
    rows = []
    for fraction in (0.0, 0.1):
        for image_index in range(4):
            case_id = f"{prefix}_{int(fraction * 100):02d}_{image_index:04d}"
            base = {
                "case_id": case_id,
                "crop_frac": fraction,
                "image_index": image_index,
                "match_count": 30,
            }
            if prefix == "sdxl":
                base.update(raw_evidence="message-detected", trusted_policy_verdict="integrity-clash")
            else:
                base.update(
                    evidence="message-detected",
                    conditions={"trusted-editor": {"policy_verdict": "integrity-clash"}},
                )
            rows.append(base)
    return rows


class BenchmarkTests(unittest.TestCase):
    def test_sampling_is_balanced_and_disjoint(self) -> None:
        specs = {
            "sdxl": {"signed_dir": "sdxl", "rows": "unused"},
            "pixart": {"signed_dir": "pixart", "rows": "unused"},
        }
        cases = sample_cases(
            {"sdxl": fake_rows("sdxl"), "pixart": fake_rows("pixart")},
            crop_fracs=(0.0, 0.1),
            per_fraction=2,
            seed=7,
            root=Path("unused"),
            dataset_specs=specs,
        )
        self.assertEqual(len(cases), 8)
        for dataset in ("sdxl", "pixart"):
            subset = [case for case in cases if case["dataset"] == dataset]
            self.assertEqual({case["crop_frac"] for case in subset}, {0.0, 0.1})
            self.assertEqual(len({case["image_index"] for case in subset}), 4)

    def test_summary_requires_matching_finite_timings(self) -> None:
        row = {
            "dataset": "sdxl",
            "case_id": "case",
            "crop_frac": 0.1,
            "verdict_matches_baseline": True,
            "manifest_and_lineage_ms": 2.0,
            "image_preprocess_ms": 3.0,
            "wam_inference_ms": 4.0,
            "region_and_policy_ms": 1.0,
            "end_to_end_ms": 10.5,
            "peak_gpu_allocated_bytes": 10,
            "peak_gpu_reserved_bytes": 20,
            "peak_process_rss_bytes": 30,
        }
        summary = summarize_rows([row, {**row, "end_to_end_ms": 11.5}])
        self.assertEqual(summary["measurement_rows"], 2)
        self.assertEqual(summary["unique_cases"], 1)
        self.assertEqual(summary["verdict_matches"], 2)
        self.assertAlmostEqual(summary["stage_ms"]["end_to_end_ms"]["median_p50"], 11.0)

    def test_repeated_passes_define_steady_state(self) -> None:
        base = {
            "dataset": "sdxl",
            "case_id": "case",
            "crop_frac": 0.1,
            "verdict_matches_baseline": True,
            "manifest_and_lineage_ms": 1.0,
            "image_preprocess_ms": 1.0,
            "wam_inference_ms": 1.0,
            "region_and_policy_ms": 1.0,
            "peak_gpu_allocated_bytes": 0,
            "peak_gpu_reserved_bytes": 0,
            "peak_process_rss_bytes": 0,
        }
        rows = [
            {**base, "repetition": 0, "end_to_end_ms": 20.0},
            {**base, "repetition": 1, "end_to_end_ms": 10.0},
            {**base, "repetition": 2, "end_to_end_ms": 12.0},
        ]
        summary = summarize_rows(rows)
        self.assertEqual(summary["steady_state_rows"], 2)
        self.assertEqual(summary["cohorts"]["first_pass"]["rows"], 1)
        self.assertAlmostEqual(
            summary["stage_ms"]["end_to_end_ms"]["median_p50"], 11.0
        )

    def test_invalid_timing_is_rejected(self) -> None:
        row = {
            "dataset": "sdxl",
            "case_id": "case",
            "crop_frac": 0.1,
            "verdict_matches_baseline": True,
            "manifest_and_lineage_ms": -1.0,
            "image_preprocess_ms": 1.0,
            "wam_inference_ms": 1.0,
            "region_and_policy_ms": 1.0,
            "end_to_end_ms": 2.0,
            "peak_gpu_allocated_bytes": 0,
            "peak_gpu_reserved_bytes": 0,
            "peak_process_rss_bytes": 0,
        }
        with self.assertRaises(ValueError):
            summarize_rows([row])


if __name__ == "__main__":
    unittest.main()
