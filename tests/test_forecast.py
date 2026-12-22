"""Tests for ai/forecast.py. Run from the project root: python -m unittest discover tests"""

import math
import unittest
from unittest import mock

import pandas as pd

from ai.forecast import FORECAST_COLUMNS, backtest, forecast_next_month, monthly_totals

BACKTEST_COLUMNS = {"month", "actual", "linear_regression", "average_baseline",
                    "lr_error_pct", "baseline_error_pct", "lr_error_inr", "baseline_error_inr"}


def make_ledger(rows):
    """Build a ledger from (date, type, category, amount) tuples."""
    df = pd.DataFrame(rows, columns=["date", "type", "category", "amount"])
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = df["amount"].astype(float)
    df["description"] = df["category"] + " payment"
    return df


def sample_ledger(months=6):
    """Salary, rent and eight food orders per month: enough expenses for the real detector."""
    rows = []
    for m in range(1, months + 1):
        rows.append((f"2025-{m:02d}-01", "income", "Salary", 50000))
        rows.append((f"2025-{m:02d}-02", "expense", "Rent", 15000))
        for d in range(8):
            rows.append((f"2025-{m:02d}-{d + 3:02d}", "expense", "Food", 200 + 10 * d + 5 * m))
    return make_ledger(rows)


def no_anomalies(df):
    """Stand-in detector that flags nothing."""
    return df[df["type"] == "expense"].assign(is_anomaly=False)


def flag_big(df):
    """Stand-in detector that flags every expense of Rs 50,000 or more."""
    expenses = df[df["type"] == "expense"]
    return expenses.assign(is_anomaly=expenses["amount"] >= 50000)


def detector(fn):
    """Replace the anomaly detector that backtest() imports."""
    return mock.patch("ai.anomaly.detect_anomalies", side_effect=fn)


class MonthlyTotalsTests(unittest.TestCase):
    def test_full_ledger_range_with_zero_months(self):
        df = make_ledger([("2025-01-05", "income", "Salary", 50000),
                          ("2025-02-10", "expense", "Food", 300),
                          ("2025-04-10", "expense", "Food", 500),
                          ("2025-05-01", "income", "Salary", 50000)])
        table = monthly_totals(df)
        self.assertEqual(list(table.index), list(pd.period_range("2025-01", "2025-05", freq="M")))
        self.assertEqual(table["Food"].tolist(), [0.0, 300.0, 0.0, 500.0, 0.0])

    def test_excluded_last_month_stays_as_zero(self):
        df = make_ledger([("2025-01-10", "expense", "Food", 300),
                          ("2025-02-10", "expense", "Food", 400),
                          ("2025-03-10", "expense", "Food", 9000)])
        table = monthly_totals(df, exclude_index=[2])
        self.assertEqual(str(table.index[-1]), "2025-03")
        self.assertEqual(table["Food"].tolist(), [300.0, 400.0, 0.0])

    def test_no_expenses_gives_empty_monthly_table(self):
        income_only = make_ledger([("2025-01-01", "income", "Salary", 50000)])
        all_excluded = make_ledger([("2025-01-10", "expense", "Food", 300)])
        tables = [monthly_totals(income_only), monthly_totals(all_excluded, exclude_index=[0]),
                  monthly_totals(make_ledger([]))]
        for table in tables:
            self.assertTrue(table.empty)
            self.assertEqual(table.index.dtype, pd.PeriodDtype("M"))


class ForecastNextMonthTests(unittest.TestCase):
    def setUp(self):
        self.df = make_ledger([("2025-01-10", "expense", "Food", 100),
                               ("2025-02-10", "expense", "Food", 200),
                               ("2025-03-10", "expense", "Food", 300)])

    def test_straight_line_forecast(self):
        forecast, table, next_month = forecast_next_month(self.df)
        self.assertEqual(list(forecast.columns), FORECAST_COLUMNS)
        row = forecast.iloc[0]
        self.assertEqual(row["category"], "Food")
        self.assertAlmostEqual(row["forecast"], 400.0, places=6)
        self.assertAlmostEqual(row["trend_per_month"], 100.0, places=6)
        self.assertEqual(row["last_month"], 300.0)
        self.assertEqual(row["average"], 200.0)
        self.assertEqual(next_month, "Apr 2025")

    def test_metrics_use_filtered_data(self):
        spike = make_ledger([("2025-03-20", "expense", "Food", 10000)])
        df = pd.concat([self.df, spike], ignore_index=True)
        forecast, table, _ = forecast_next_month(df, exclude_index=[3])
        row = forecast.iloc[0]
        self.assertEqual(row["last_month"], 300.0)
        self.assertAlmostEqual(row["forecast"], 400.0, places=6)
        self.assertEqual(table["Food"].tolist(), [100.0, 200.0, 300.0])

    def test_forecast_month_follows_ledger_end(self):
        df = make_ledger([("2025-01-10", "expense", "Food", 100),
                          ("2025-02-10", "expense", "Food", 100),
                          ("2025-03-10", "expense", "Food", 5000),
                          ("2025-04-01", "income", "Salary", 50000)])
        forecast, table, next_month = forecast_next_month(df, exclude_index=[2])
        self.assertEqual(next_month, "May 2025")
        self.assertEqual(table["Food"].tolist(), [100.0, 100.0, 0.0, 0.0])
        self.assertEqual(forecast.iloc[0]["last_month"], 0.0)

    def test_no_expenses(self):
        income_only = make_ledger([("2025-01-01", "income", "Salary", 50000),
                                   ("2025-02-01", "income", "Salary", 50000)])
        cases = [(income_only, None), (self.df, [0, 1, 2]), (make_ledger([]), None)]
        for df, exclude in cases:
            forecast, table, next_month = forecast_next_month(df, exclude_index=exclude)
            self.assertTrue(forecast.empty)
            self.assertEqual(list(forecast.columns), FORECAST_COLUMNS)
            self.assertTrue(table.empty)
            self.assertEqual(table.index.dtype, pd.PeriodDtype("M"))
            self.assertIsNone(next_month)


class BacktestTests(unittest.TestCase):
    def test_output_columns_and_errors(self):
        with detector(no_anomalies):
            result = backtest(sample_ledger(6))
        self.assertEqual(set(result.columns), BACKTEST_COLUMNS)
        self.assertEqual(result["month"].tolist(), ["Apr 2025", "May 2025", "Jun 2025"])
        for _, row in result.iterrows():
            self.assertAlmostEqual(row["lr_error_inr"], abs(row["linear_regression"] - row["actual"]))
            self.assertAlmostEqual(row["baseline_error_inr"], abs(row["average_baseline"] - row["actual"]))
            self.assertAlmostEqual(row["lr_error_pct"], row["lr_error_inr"] / row["actual"] * 100)
            self.assertAlmostEqual(row["baseline_error_pct"], row["baseline_error_inr"] / row["actual"] * 100)

    def test_insufficient_history_returns_none(self):
        self.assertIsNone(backtest(sample_ledger(2)))
        self.assertIsNone(backtest(make_ledger([])))
        self.assertIsNone(backtest(sample_ledger(6), test_months=0))

    def test_detector_sees_only_earlier_rows(self):
        seen = []

        def recording(df):
            seen.append(str(df["date"].max().to_period("M")))
            return no_anomalies(df)

        with detector(recording):
            backtest(sample_ledger(6))
        self.assertEqual(seen, ["2025-03", "2025-04", "2025-05"])

    def test_future_spike_does_not_change_earlier_results(self):
        base = sample_ledger(6)
        spike = make_ledger([("2025-06-20", "expense", "Shopping", 500000)])
        spiked = pd.concat([base, spike], ignore_index=True)
        before, after = backtest(base), backtest(spiked)
        pd.testing.assert_frame_equal(before.iloc[:2], after.iloc[:2])
        self.assertAlmostEqual(after.iloc[2]["actual"] - before.iloc[2]["actual"], 500000.0)
        self.assertAlmostEqual(after.iloc[2]["linear_regression"], before.iloc[2]["linear_regression"])
        self.assertAlmostEqual(after.iloc[2]["average_baseline"], before.iloc[2]["average_baseline"])

    def test_history_anomalies_left_out_but_test_month_unfiltered(self):
        rows = [(f"2025-{m:02d}-10", "expense", "Food", 1000) for m in range(1, 6)]
        rows.append(("2025-02-20", "expense", "Food", 100000))
        rows.append(("2025-05-20", "expense", "Food", 100000))
        with detector(flag_big):
            row = backtest(make_ledger(rows), test_months=1).iloc[0]
        self.assertEqual(row["month"], "May 2025")
        self.assertAlmostEqual(row["linear_regression"], 1000.0, places=6)
        self.assertAlmostEqual(row["average_baseline"], 1000.0, places=6)
        self.assertEqual(row["actual"], 101000.0)
        self.assertAlmostEqual(row["lr_error_inr"], 100000.0, places=6)

    def test_gap_inside_history_counts_as_zero(self):
        df = make_ledger([("2025-01-10", "expense", "Food", 1000),
                          ("2025-03-10", "expense", "Food", 1000),
                          ("2025-04-10", "expense", "Food", 1000)])
        with detector(no_anomalies):
            row = backtest(df, test_months=1).iloc[0]
        self.assertEqual(row["month"], "Apr 2025")
        self.assertAlmostEqual(row["average_baseline"], 2000 / 3, places=6)
        self.assertAlmostEqual(row["linear_regression"], 2000 / 3, places=6)

    def test_gap_just_before_test_month_counts_as_zero(self):
        df = make_ledger([("2025-01-10", "expense", "Food", 1000),
                          ("2025-02-10", "expense", "Food", 1000),
                          ("2025-04-10", "expense", "Food", 1000)])
        with detector(no_anomalies):
            row = backtest(df, test_months=1).iloc[0]
        self.assertEqual(row["month"], "Apr 2025")
        self.assertAlmostEqual(row["average_baseline"], 2000 / 3, places=6)
        self.assertAlmostEqual(row["linear_regression"], 0.0, places=6)

    def test_no_expenses(self):
        df = make_ledger([(f"2025-{m:02d}-01", "income", "Salary", 50000) for m in range(1, 5)])
        self.assertIsNone(backtest(df))

    def test_zero_actual_gives_nan_percentage(self):
        df = make_ledger([("2025-01-10", "expense", "Food", 1000),
                          ("2025-02-10", "expense", "Food", 1000),
                          ("2025-03-10", "expense", "Food", 1000),
                          ("2025-04-01", "income", "Salary", 50000)])
        with detector(no_anomalies):
            row = backtest(df, test_months=1).iloc[0]
        self.assertEqual(row["actual"], 0.0)
        self.assertTrue(math.isnan(row["lr_error_pct"]))
        self.assertTrue(math.isnan(row["baseline_error_pct"]))
        self.assertAlmostEqual(row["lr_error_inr"], 1000.0, places=6)
        self.assertAlmostEqual(row["baseline_error_inr"], 1000.0, places=6)


if __name__ == "__main__":
    unittest.main()
