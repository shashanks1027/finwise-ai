"""Statement extraction and rejection cases shared with the browser tests."""

from pathlib import Path
import unittest

import pandas as pd

from ai.categorizer import categorize_missing, train_categorizer
from ai.statement import read_statement
from ai.transactions import validate_transactions


class StatementTests(unittest.TestCase):
    def test_signed_attached_and_ambiguous(self):
        fixture = Path(__file__).parent / "fixtures" / "amounts.pdf"
        raw, issues = read_statement(fixture.read_bytes())
        valid, rejected = validate_transactions(raw)
        self.assertEqual(valid.amount.tolist(), [560.75, 1350, 51.25, 500])
        self.assertEqual(valid.type.tolist(), ["expense", "income", "expense", "income"])
        self.assertEqual(len(issues), 2)
        self.assertIn("direction", issues[0])
        self.assertIn("Page 2", issues[1])
        self.assertEqual(len(rejected), 1)
        self.assertIn("Invalid date", rejected.iloc[0].reason)

    def test_minus_signed_debits_and_unsigned_credits(self):
        fixture = Path(__file__).parent / "fixtures" / "signed-statement.pdf"
        raw, issues = read_statement(fixture.read_bytes())
        valid, rejected = validate_transactions(raw)
        self.assertEqual(issues, [])
        self.assertTrue(rejected.empty)
        self.assertEqual(valid.date.dt.strftime("%Y-%m-%d").tolist(),
                         ["2026-12-01", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05"])
        self.assertEqual(valid.amount.tolist(), [0.25, 1500, 420.5, 1000, 215, 99])
        self.assertEqual(valid.type.tolist(), ["income", "income", "expense", "expense", "expense", "income"])
        # Fixed-width wrapping joins without a space.
        self.assertEqual(valid.description.iloc[2], "UPI-Debit-444455556666-Swiggy-YESB0YESBANK-swiggy@ybl-Food order")

    def test_rules_before_model(self):
        df = pd.DataFrame({"description": ["UPI-Debit-1-ME-x@slc-self transfer", "Interest Cr. for 01-Dec-2026",
                                           "UPI-Credit-2-Rishaan Nair-KKBK0", "Salary Credit - Acme"],
                           "type": ["expense", "income", "income", "income"], "category": [None] * 4})
        result = categorize_missing(train_categorizer()["model"], df)
        self.assertEqual(result.category.tolist(), ["Transfers", "Other Income", "Other Income", "Salary"])

    def test_invalid_pdf(self):
        for raw in (b"not a statement", b"%PDF-1.4\ntruncated", b"x" * 5_000_001):
            with self.assertRaises(ValueError):
                read_statement(raw)
