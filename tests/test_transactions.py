import unittest

import pandas as pd

from ai.transactions import (duplicate_mask, export_csv, prepare_transactions, read_upload,
                             validate_transactions)


class TransactionTests(unittest.TestCase):
    def test_bad_rows_are_visible(self):
        raw = read_upload(b"""date,description,amount,type,category
2026-01-01,Pay,3000,incom,Salary
invalid,Ride,180,expense,Transport
2026-01-03,"   ",50,expense,Food & Dining
2026-01-01,Test,inf,expense,Rent
2026-01-01,Test,0,expense,Rent
2026-01-01,Test,200,income,Groceries
2026-01-01,Test,200,expense,Salary
2026-01-01,Test,200,expense,Unknown
2026-01-02,Food,150,dr,
""")
        valid, invalid = validate_transactions(raw)
        self.assertEqual(invalid["row"].tolist(), list(range(2, 10)))
        self.assertTrue(invalid["reason"].str.len().gt(0).all())
        self.assertEqual(valid["description"].tolist(), ["Food"])
        self.assertTrue(valid["category"].isna().all())
        with self.assertRaisesRegex(ValueError, "Unknown type"):
            prepare_transactions(raw)

    def test_aliases_and_dates(self):
        raw = read_upload(b"""date,description,amount,type
02/10/2026,NA,-20.15,debit
2026-10-01,"Salary, Oct",400,CR
""")
        valid = prepare_transactions(raw)
        self.assertEqual(valid["date"].dt.day.tolist(), [1, 2])
        self.assertEqual(valid["amount"].tolist(), [400, 20.15])
        self.assertEqual(valid["description"].tolist(), ["Salary, Oct", "NA"])
        self.assertEqual(valid["type"].tolist(), ["income", "expense"])

    def test_malformed_files(self):
        for data in [b"", b"date,date,amount,type", b"a,b\n1,2,3", b'a,b\n1,"broken']:
            with self.subTest(data=data), self.assertRaises(ValueError):
                read_upload(data)

    def test_round_trip_and_overlaps(self):
        ledger = prepare_transactions(read_upload(
            b"date,description,amount,type,category\n2026-11-01,Metro,22.15,expense,Transport\n"))
        restored = prepare_transactions(read_upload(export_csv(ledger)))
        pd.testing.assert_frame_equal(ledger, restored)
        incoming = pd.concat([restored, restored], ignore_index=True)
        self.assertEqual(duplicate_mask(ledger, incoming).tolist(), [True, True])
        self.assertEqual(duplicate_mask(ledger.iloc[:0], incoming).tolist(), [False, True])
        incoming.loc[0, "description"] = "=1+2"
        self.assertEqual(read_upload(export_csv(incoming)).iloc[0]["description"], "'=1+2")
