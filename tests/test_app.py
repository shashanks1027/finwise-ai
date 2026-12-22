"""Exercise reruns, callbacks and previews on the installed Streamlit runtime."""

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(APP), default_timeout=60).run()
        self.check_page()
        self.original = self.ledger.copy()

    @property
    def ledger(self):
        return self.app.session_state["transactions"]

    def check_page(self):
        self.assertEqual([e.message for e in self.app.exception], [])

    def visit(self, page):
        self.app.sidebar.radio[0].set_value(page).run()
        self.check_page()

    def click(self, label):
        next(b for b in self.app.button if b.label == label).click().run()
        self.check_page()

    def test_all_pages(self):
        for rows in (self.original, self.original.query("type == 'income'"),
                     self.original.query("type == 'expense'").head(3)):
            self.app.session_state["transactions"] = rows.reset_index(drop=True)
            for page in self.app.sidebar.radio[0].options:
                with self.subTest(page=page, size=len(rows)):
                    self.visit(page)
                    if page == "Forecast" and len(rows) == len(self.original):
                        metrics = {m.label: m.value for m in self.app.metric}
                        self.assertEqual(metrics["Actual, Oct 2026"], "₹77,525")
                    if page == "Anomalies" and len(rows) < 20:
                        self.assertFalse(self.app.success)
                        self.assertTrue(any("20" in i.value for i in self.app.info))

    def test_manual_override_and_undo(self):
        self.visit("Add Transaction")
        self.app.text_input[0].set_value("Salary credit").run()
        self.assertEqual(self.app.selectbox[0].value, "income")
        self.assertNotIn("Groceries", self.app.selectbox[1].options)
        self.app.selectbox[0].select("expense").run()
        self.assertNotIn("Salary", self.app.selectbox[1].options)
        self.app.selectbox[1].select("Groceries").run()
        self.app.text_input[0].set_value("Salary credit correction").run()
        self.app.number_input[0].set_value(500.0)
        self.click("Add transaction")
        self.assertEqual(len(self.ledger), len(self.original) + 1)
        row = self.ledger.iloc[-1]
        self.assertEqual((row["type"], row["category"]), ("expense", "Groceries"))
        self.click("Undo last change")
        self.assertTrue(self.ledger.equals(self.original))

    def test_preview_replace_and_undo(self):
        self.visit("Import CSV or PDF")
        csv = (b"date,description,amount,type,category\n"
               b"2026-10-01,Payroll,5000,income,Salary\n"
               b"2026-10-01,Payroll,5000,income,Salary\n"
               b"invalid,Coffee,90,expense,\n")
        self.app.file_uploader[0].upload("ledger.csv", csv, "text/csv").run()
        self.check_page()
        self.assertTrue(self.ledger.equals(self.original))
        self.assertTrue(next(b for b in self.app.button if b.label == "Use this data").disabled)
        self.app.checkbox[0].check().run()
        self.click("Use this data")
        self.assertEqual(len(self.ledger), 1)
        self.assertEqual(self.ledger.iloc[0]["amount"], 5000)
        self.assertTrue(any("already" in i.value for i in self.app.info))
        self.click("Undo last change")
        self.assertTrue(self.ledger.equals(self.original))
        self.assertFalse(self.app.session_state["used_uploads"])

    def test_pdf_review_before_commit(self):
        self.visit("Import CSV or PDF")
        statement = (APP.parent / "web" / "assets" / "example-statement.pdf").read_bytes()
        self.app.file_uploader[0].upload("statement.pdf", statement, "application/pdf").run()
        self.check_page()
        self.assertTrue(self.ledger.equals(self.original))
        self.assertTrue(next(b for b in self.app.button if b.label == "Use this data").disabled)
        self.app.checkbox[0].check().run()
        self.click("Use this data")
        self.assertEqual(len(self.ledger), 5)
        self.assertEqual(self.ledger.query("type == 'expense'").amount.sum(), 1579.75)
        self.assertEqual(self.ledger.query("type == 'income'").amount.sum(), 122000)
        self.click("Undo last change")
        self.assertTrue(self.ledger.equals(self.original))

    def test_start_fresh_and_reset(self):
        self.visit("Add Transaction")
        self.app.checkbox[0].check().run()
        self.app.text_input[0].set_value("Uber ride").run()
        self.app.number_input[0].set_value(180.0)
        self.click("Add transaction")
        self.assertEqual(len(self.ledger), 1)
        self.click("Reset to sample data")
        self.assertTrue(self.ledger.equals(self.original))
        self.click("Undo last change")
        self.assertEqual(len(self.ledger), 1)
        self.visit("Forecast")
        self.app.sidebar.checkbox[0].uncheck().run()
        self.check_page()
        self.visit("AI Model")

    def test_partial_month(self):
        self.visit("Forecast")
        self.app.sidebar.checkbox[0].uncheck().run()
        self.check_page()
        self.assertIn("Actual, Sep 2026", [m.label for m in self.app.metric])
        self.assertTrue(self.ledger.equals(self.original))
