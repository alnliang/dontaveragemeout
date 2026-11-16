"""Checks the cost estimate and spending caps for model calls in the notes data expansion.

This file belongs to the notes data expansion (silver notes from transcripts), which pays for Claude
API calls. It builds invented requests and checks that the cost estimate shares cached text and halves
for batch use, that missing prices stop the run, and that per-run and daily caps refuse a run and write
the ledger only for accepted runs. The ledger goes to a temporary file. No call is made.

Names:
    PRICES: invented dollars per million tokens for input, output, cache write and cache read.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from averagemeout import llm

PRICES = {"input": 4.0, "output": 20.0, "cache_write": 5.0, "cache_read": 0.2}


def req(i, max_tokens=1000, tr="t" * 3500, prices=PRICES):
    """Takes:
        i: request number, used as the request id.
        max_tokens: output token limit of the request.
        tr: transcript text sent with the request.
        prices: price table, or None to leave prices out.
    Returns:
        A dict describing one model request.
    Purpose:
        Builds an invented request for the budget tests.
    Variables:
        m: the model settings of the request.
    """
    m = {"id": "x", "max_tokens": max_tokens}
    if prices:
        m["usd_per_mtok"] = prices
    return dict(id=str(i), model=m, system="s" * 350, task="k" * 350, schema={}, transcript=tr)


class BudgetTests(unittest.TestCase):
    def test_estimate_shares_transcript_cache_and_halves_batch(self):
        """Checks that the estimate shares the cached transcript between requests and halves the cost in batch mode."""
        one, two = llm.estimate_usd([req(1)], False), llm.estimate_usd([req(1), req(2)], False)
        self.assertLess(two, 2 * one)
        self.assertAlmostEqual(llm.estimate_usd([req(1)], True), one / 2)

    def test_missing_prices_refuse(self):
        """Checks that a request without prices stops the estimate with SystemExit."""
        with self.assertRaises(SystemExit):
            llm.estimate_usd([req(1, prices=None)], True)

    def test_caps_and_ledger(self):
        """Checks that the per-run and daily caps stop a run with SystemExit and that only accepted runs are written to the ledger."""
        with tempfile.TemporaryDirectory() as d, mock.patch.object(llm, "LEDGER", Path(d) / "l.jsonl"):
            llm.check_budget([req(1)], "a", True)
            self.assertEqual(len((Path(d) / "l.jsonl").read_text().splitlines()), 1)
            with self.assertRaises(SystemExit):  # one run over the per-run cap
                llm.check_budget([req(i, max_tokens=64000, tr="") for i in range(100)], "a", False)
            with mock.patch.object(llm, "PER_DAY_USD", 0.0):  # daily cap
                with self.assertRaises(SystemExit):
                    llm.check_budget([req(2)], "a", True)
            self.assertEqual(len((Path(d) / "l.jsonl").read_text().splitlines()), 1)  # refusals not logged


if __name__ == "__main__":
    unittest.main()
