"""Recompute published December 2026 comparisons from the public observations."""

import csv
from pathlib import Path
from statistics import mean, median
import unittest


RECIPES = Path(__file__).resolve().parents[1] / "recipes"
FLARE = RECIPES / "deepseek-v4.1-flash/4x-rtx-pro-6000-blackwell/benchmarks"
MAMMOTH = RECIPES / "mammoth-1/1x-rtx-pro-6000-blackwell/benchmarks"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def midpoint(samples, field):
    return median(float(row[field]) for row in samples)


class DecemberMeasurements(unittest.TestCase):
    def test_flare_repeat_rates(self):
        streams = rows(FLARE / "streams.csv")
        self.assertEqual(len(streams), 30 * 18)
        self.assertEqual(sum(r["phase"] == "delayed" for r in streams), 18)
        for stage, serial_rate, group_rate in (
            ("tuned", 594.5, 1892.4),
            ("restored", 593.1, 1909.5),
        ):
            with self.subTest(stage=stage):
                sample = [r for r in streams if r["phase"] == "repeat"
                          and r["run"].startswith(stage) and r["task"] != "warmup"]
                serial = [r for r in sample if r["clients"] == "1"]
                groups = [r for r in sample if r["clients"] == "8"]
                self.assertEqual((len(serial), len(groups)), (45, 6))
                for row in sample:
                    self.assertEqual(int(row["output_tokens"]), 512 * int(row["clients"]))
                tokens = sum(int(r["output_tokens"]) - 1 for r in serial)
                seconds = sum(float(r["decode_ms"]) for r in serial) / 1000
                self.assertAlmostEqual(tokens / seconds, serial_rate, places=1)
                self.assertAlmostEqual(mean(float(r["wall_tok_s"]) for r in groups),
                                       group_rate, places=1)

    def test_exact_repeats(self):
        pairs = rows(FLARE / "prefix.csv")
        self.assertEqual(len(pairs), 27)
        for row in pairs:
            self.assertLessEqual(int(row["first_cached"]), 1)
            self.assertEqual(row["input_tokens"], row["repeat_cached"])
            self.assertEqual((row["first_correct"], row["repeat_correct"]), ("1", "1"))
        long = [r for r in pairs if r["stage"] == "restored" and int(r["input_tokens"]) >= 128000]
        self.assertEqual(len(long), 3)
        self.assertEqual(midpoint(long, "first_ttft_ms"), 2405.5)
        self.assertEqual(midpoint(long, "repeat_ttft_ms"), 59.63)

    def test_reasoning_and_tool_pairs(self):
        reasoning = rows(FLARE / "reasoning.csv")
        self.assertEqual(len({(r["round"], r["task"]) for r in reasoning}), 48)
        self.assertEqual(sum(int(r["low_ms"]) < int(r["default_ms"]) for r in reasoning), 35)
        self.assertEqual(sum(int(r["default_exact"]) for r in reasoning), 48)
        self.assertEqual(sum(int(r["low_exact"]) for r in reasoning), 47)
        tools = rows(FLARE / "tools.csv")
        self.assertEqual(len(tools), 36)
        self.assertTrue(all(r["correct_of_3"] == "3" for r in tools))

    def test_grouping_with_shared_input(self):
        measured = [r for r in rows(MAMMOTH / "grouping.csv") if r["warmup"] == "0"]
        short = [r for r in measured if r["group"] == "short"]
        self.assertEqual((len(measured), len(short)), (12, 8))
        self.assertTrue(all(r["same_of_4"] == "4" for r in measured))
        self.assertAlmostEqual(midpoint(short, "split_ms"), 684.4, places=1)
        self.assertAlmostEqual(midpoint(short, "grouped_ms"), 181.6, places=1)

    def test_guarded_choices(self):
        measured = [r for r in rows(MAMMOTH / "choices.csv") if r["warmup"] == "0"]
        self.assertEqual(len(measured), 78)
        self.assertEqual(sum(int(r["decisions"]) for r in measured), 90)
        self.assertTrue(all(r["same"] == r["decisions"] and r["control_same"] == "1"
                            for r in measured))
        self.assertEqual([r["correct"] for r in measured if r["correct"]], ["1"] * 52)
        short = [r for r in measured if r["group"] == "short"]
        rechecks = [r for r in measured if r["route"] == "recheck"]
        self.assertEqual((len(short), len(rechecks)), (32, 18))
        self.assertAlmostEqual(midpoint(short, "before_ms"), 177.5, places=1)
        self.assertAlmostEqual(midpoint(short, "after_ms"), 94.3, places=1)
        self.assertTrue(all(float(r["control_shift_pp"]) == 0 for r in rechecks))
        single = [r for r in measured if r["decisions"] == "1"]
        self.assertEqual(len(single), 74)
        for field, seconds in (("before_ms", 14.35), ("after_ms", 11.20)):
            self.assertAlmostEqual(sum(float(r[field]) for r in single) / 1000, seconds, places=2)
