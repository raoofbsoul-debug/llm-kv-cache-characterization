
#!/usr/bin/env python3
"""
Validate the archived KV-cache characterization experiments.

Checks:
  1. Expected raw and paired record counts
  2. Uniqueness and completeness of paired measurements
  3. Raw-to-paired runtime consistency
  4. Paired speedup calculations
  5. Summary sample counts and primary means
  6. Confirmatory paired t-test statistics

This script reads archived CSV files without modifying them.
No GPU or model download is required.
"""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scipy import stats


EXPERIMENTS = [
    ("qwen/context_sweep", "qwen3b_context_sweep", 30, 15),
    ("smollm/context_sweep", "smollm3_3b_context_sweep", 30, 15),
    ("qwen/confirmatory_30runs", "qwen3b_fp16_2048_30runs", 60, 30),
    ("smollm/confirmatory_30runs", "smollm3_3b_fp16_2048_30runs", 60, 30),
]

EXPECTED_T_TESTS = {
    "qwen3b_fp16_2048_30runs": (
        1625.645000,
        1.786307872575e-73,
    ),
    "smollm3_3b_fp16_2048_30runs": (
        2577.206801,
        2.808105730805e-79,
    ),
}

SUMMARY_FIELDS = {
    "Mean_Time_s": "Time_s",
    "Mean_Tokens_per_sec": "Tokens_per_sec",
    "Mean_Peak_Allocated_GiB": "Peak_Allocated_GiB",
    "Mean_Peak_Reserved_GiB": "Peak_Reserved_GiB",
}


def read_csv(path):
    with path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as stream:
        return list(csv.DictReader(stream))


def normalize_cache(value):
    value = str(value).strip().lower()

    if value in {"true", "on", "1", "cache on"}:
        return "ON"

    if value in {"false", "off", "0", "cache off"}:
        return "OFF"

    raise ValueError(f"Unknown cache condition: {value!r}")


def close(a, b, tolerance=1e-5):
    return math.isclose(
        float(a),
        float(b),
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


class Validator:
    def __init__(self):
        self.errors = []
        self.raw_total = 0
        self.pair_total = 0

    def fail(self, experiment, message):
        self.errors.append(f"{experiment}: {message}")
        print(f"  FAIL: {message}")

    def validate_experiment(
        self, results_root, folder, name, raw_expected, pair_expected
    ):
        directory = results_root / folder
        raw_suffix = "_raw.csv" if "30runs" in name else "_runs.csv"

        paths = {
            "raw": directory / (name + raw_suffix),
            "paired": directory / (name + "_paired.csv"),
            "summary": directory / (name + "_summary.csv"),
        }

        print(f"\n{'=' * 70}")
        print(f"EXPERIMENT: {name}")
        print("=" * 70)

        for label, path in paths.items():
            if not path.is_file():
                self.fail(name, f"Missing {label} file: {path}")
                return

        try:
            raw = read_csv(paths["raw"])
            paired = read_csv(paths["paired"])
            summary = read_csv(paths["summary"])
        except (OSError, UnicodeError, csv.Error) as exc:
            self.fail(name, f"Cannot read CSV: {exc}")
            return

        self.raw_total += len(raw)
        self.pair_total += len(paired)

        if len(raw) != raw_expected:
            self.fail(
                name,
                f"Raw count {len(raw)} != {raw_expected}",
            )

        if len(paired) != pair_expected:
            self.fail(
                name,
                f"Pair count {len(paired)} != {pair_expected}",
            )

        try:
            self.check_measurements(name, raw, paired)
            self.check_summary(name, raw, summary)

            if name in EXPECTED_T_TESTS:
                self.check_statistics(name, paired)

        except (ValueError, KeyError, TypeError, ZeroDivisionError,
                statistics.StatisticsError) as exc:
            self.fail(name, f"Invalid or inconsistent data: {exc}")

        print(f"  Raw records: {len(raw)}")
        print(f"  Paired records: {len(paired)}")

    def check_measurements(self, name, raw, paired):
        measurements = defaultdict(list)

        for row in raw:
            key = (
                int(row.get("Context_Length") or
                    row.get("Prompt_Tokens") or 2048),
                int(row["Pair"]),
                normalize_cache(row["KV_Cache"]),
            )
            measurements[key].append(float(row["Time_s"]))

        expected_keys = set()
        speedups = []

        for row in paired:
            context = int(row.get("Context_Length") or 2048)
            pair = int(row["Pair"])

            off = float(row["Cache_OFF_Time_s"])
            on = float(row["Cache_ON_Time_s"])

            if off <= 0 or on <= 0:
                self.fail(name, f"Nonpositive runtime in pair {pair}")
                continue

            for condition, recorded in [
                ("OFF", off),
                ("ON", on),
            ]:
                key = (context, pair, condition)

                if key in expected_keys:
                    self.fail(name, f"Duplicate paired key: {key}")

                expected_keys.add(key)
                observed = measurements.get(key, [])

                if len(observed) != 1:
                    self.fail(
                        name,
                        f"Expected one raw measurement for {key}, "
                        f"found {len(observed)}",
                    )
                elif not close(observed[0], recorded, 1e-6):
                    self.fail(
                        name,
                        f"Raw-to-paired runtime mismatch: {key}",
                    )

            calculated_speedup = off / on
            reported_speedup = float(row["Speedup"])

            if not close(calculated_speedup, reported_speedup):
                self.fail(
                    name,
                    f"Speedup mismatch in pair {pair}",
                )

            speedups.append(calculated_speedup)

        if set(measurements) != expected_keys:
            extra = set(measurements) - expected_keys
            missing = expected_keys - set(measurements)
            if extra:
                self.fail(
                    name,
                    f"{len(extra)} raw keys lack paired entries",
                )
            if missing:
                self.fail(
                    name,
                    f"{len(missing)} paired keys lack raw entries",
                )

        if speedups:
            print(
                f"  Mean paired speedup: "
                f"{statistics.mean(speedups):.6f}x"
            )

    def check_summary(self, name, raw, summary):
        groups = defaultdict(list)

        for row in raw:
            context = int(row.get("Context_Length") or
                          row.get("Prompt_Tokens") or 2048)

            key = (context, normalize_cache(row["KV_Cache"]))
            groups[key].append(row)

        seen_groups = set()

        for row in summary:
            context = int(row.get("Context_Length") or 2048)
            condition = normalize_cache(
                row.get("KV_Cache") or row.get("Condition")
            )
            key = (context, condition)

            if key in seen_groups:
                self.fail(name, f"Duplicate summary group: {key}")

            seen_groups.add(key)
            observations = groups.get(key, [])

            if not observations:
                self.fail(name, f"Missing raw group: {key}")
                continue

            if int(row["N"]) != len(observations):
                self.fail(name, f"Summary N mismatch: {key}")

            for summary_field, raw_field in SUMMARY_FIELDS.items():
                if summary_field not in row:
                    self.fail(
                        name,
                        f"Missing summary column: {summary_field}",
                    )
                    continue

                computed = statistics.mean(
                    float(obs[raw_field])
                    for obs in observations
                )
                reported = float(row[summary_field])

                if not close(computed, reported):
                    self.fail(
                        name,
                        f"Summary mismatch: {key}, {summary_field}",
                    )

        if seen_groups != set(groups):
            self.fail(name, "Summary group coverage mismatch")

    def check_statistics(self, name, paired):
        off = [
            float(row["Cache_OFF_Time_s"])
            for row in paired
        ]
        on = [
            float(row["Cache_ON_Time_s"])
            for row in paired
        ]

        result = stats.ttest_rel(
            off, on, alternative="two-sided"
        )

        expected_t, expected_p = EXPECTED_T_TESTS[name]

        if not close(result.statistic, expected_t, 1e-4):
            self.fail(name, "Paired t statistic mismatch")

        if not math.isclose(
            result.pvalue,
            expected_p,
            rel_tol=1e-4,
            abs_tol=0.0,
        ):
            self.fail(name, "Paired t-test p-value mismatch")

        print(f"  Paired t statistic: {result.statistic:.6f}")
        print(f"  Paired t p-value: {result.pvalue:.12e}")

    def run(self, results_root):
        for folder, name, n_raw, n_pairs in EXPERIMENTS:
            self.validate_experiment(
                results_root, folder, name, n_raw, n_pairs
            )

        if self.raw_total != 180:
            self.fail(
                "TOTAL",
                f"Expected 180 raw records, found {self.raw_total}",
            )

        if self.pair_total != 90:
            self.fail(
                "TOTAL",
                f"Expected 90 pairs, found {self.pair_total}",
            )

        print(f"\n{'=' * 70}")
        print("FINAL VALIDATION REPORT")
        print("=" * 70)
        print(f"Raw measurements: {self.raw_total}/180")
        print(f"Paired comparisons: {self.pair_total}/90")
        print(f"Validation errors: {len(self.errors)}")

        if self.errors:
            print("\nRESULT: FAIL")
            return 1

        print("\nRESULT: PASS")
        return 0


def main():
    parser = argparse.ArgumentParser(
        description="Validate KV-cache research datasets."
    )
    default_root = Path(__file__).resolve().parents[1] / "results"

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=default_root,
        help="Directory containing the archived experiment results.",
    )
    args = parser.parse_args()

    validator = Validator()
    return validator.run(args.results_dir.resolve())


if __name__ == "__main__":
    sys.exit(main())
