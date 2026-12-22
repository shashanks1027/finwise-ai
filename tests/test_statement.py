"""Statement extraction and rejection cases shared with the browser tests."""

from pathlib import Path
import unittest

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

    def test_invalid_pdf(self):
        for raw in (b"not a statement", b"%PDF-1.4\ntruncated", b"x" * 5_000_001):
            with self.assertRaises(ValueError):
                read_statement(raw)
