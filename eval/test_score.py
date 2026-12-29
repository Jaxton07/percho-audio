import unittest
from score import distance, units, summarize, READERS


class TestScores(unittest.TestCase):
    def test_units(self):
        self.assertEqual(
            units("请打开 Audio settings。", "mix"),
            ["请", "打", "开", "audio", "settings"],
        )
        self.assertEqual(units("We're READY!", "en"), ["we're", "ready"])
        self.assertEqual(distance(units("一次", "zh"), units("一侧", "zh")), 1)
        self.assertEqual(distance(["a"], ["a", "a", "b"]), 2)
        self.assertEqual(distance(["a", "b"], []), 2)

    def test_paired_counts(self):
        rows = [
            {
                "group": "zh.ci",
                "lang": "zh",
                "units": 2,
                "asr": {
                    reader: {"fp": {"edits": x}, "mix": {"edits": y}}
                    for reader in READERS
                },
            }
            for x, y in ((1, 0), (0, 1), (0, 0))
        ]
        s = summarize(rows, ["fp", "mix"])["zh"]["X-ASR"]["mix"]
        self.assertEqual(
            (s["better"], s["worse"], s["perfect"], s["delta_pp"]), (1, 1, 2, 0)
        )
