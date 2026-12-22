"""
Forecast: predicts next month's spending in every category.

Algorithm: Linear Regression (scikit-learn), one small model per category.
  Input  X = month number (0 for the first month, 1 for the next, ...)
  Output y = total spent in that category in that month
The model finds the straight line that best follows the monthly totals and
extends it one month ahead. The slope of the line is the trend in rupees per month.

The month range always comes from the whole ledger (income rows included), so
months with no spending count as 0 and the forecast month is always the month
after the ledger ends, even if that month's spending was left out.

One-off spikes found by the anomaly detector can be left out first
(`exclude_index`), so a single big purchase does not bend the line.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

FORECAST_COLUMNS = ["category", "last_month", "average", "forecast", "trend_per_month"]


def ledger_months(df):
    """Every month from the first to the last row of the ledger (any type)."""
    months = df["date"].dt.to_period("M")
    return pd.period_range(months.min(), months.max(), freq="M", name="month")


def monthly_totals(df, exclude_index=None):
    """Total expense per month (rows) and category (columns), leaving out `exclude_index`.

    Rows cover the full ledger month range, taken before filtering and including
    income rows; months with nothing left count as 0. With no expenses left the
    table is empty (no rows, no columns) but still has a monthly PeriodIndex.
    """
    expenses = df[df["type"] == "expense"]
    if exclude_index is not None:
        expenses = expenses.drop(index=exclude_index, errors="ignore")
    if expenses.empty:
        return pd.DataFrame(index=pd.PeriodIndex([], freq="M", name="month"),
                            columns=pd.Index([], name="category"), dtype=float)
    months = expenses["date"].dt.to_period("M").rename("month")
    table = expenses.pivot_table(index=months, columns="category", values="amount",
                                 aggfunc="sum", fill_value=0)
    return table.reindex(ledger_months(df), fill_value=0).astype(float)


def fit_line(values):
    """Fit y = a + b*x to the monthly values. Returns (next month's prediction, slope b)."""
    if len(values) < 2:
        return float(values[-1]), 0.0
    X = np.arange(len(values)).reshape(-1, 1)
    model = LinearRegression().fit(X, values)
    prediction = model.predict(np.array([[len(values)]]))[0]
    return max(0.0, float(prediction)), float(model.coef_[0])


def forecast_next_month(df, exclude_index=None):
    """Forecast every category for the month after the ledger ends.

    All numbers are computed on the filtered monthly totals.
    Returns (forecast table, monthly totals table, name of the forecast month).
    With no expenses left: (empty forecast with the same columns, empty table, None).
    """
    table = monthly_totals(df, exclude_index)
    if table.empty:
        empty = pd.DataFrame(columns=FORECAST_COLUMNS).astype({c: float for c in FORECAST_COLUMNS[1:]})
        return empty, table, None
    rows = []
    for category in table.columns:
        values = table[category].to_numpy()
        prediction, slope = fit_line(values)
        rows.append({"category": category, "last_month": float(values[-1]),
                     "average": float(values.mean()), "forecast": prediction,
                     "trend_per_month": slope})
    forecast = (pd.DataFrame(rows, columns=FORECAST_COLUMNS)
                .sort_values("forecast", ascending=False).reset_index(drop=True))
    next_month = (table.index[-1] + 1).strftime("%b %Y")
    return forecast, table, next_month


def error_pct(predicted, actual):
    """Absolute error as a % of the actual; NaN when the actual is 0 (undefined)."""
    if actual == 0:
        return float("nan")
    return abs(predicted - actual) / actual * 100


def backtest(df, test_months=3):
    """Check the forecaster honestly on months it has not seen.

    For each of the last `test_months` ledger months (a "rolling-origin" test):
      1. keep only the rows dated before that month,
      2. find anomalies in those rows and leave them out,
      3. fit the linear regression and a simple baseline (the average of the
         earlier months) on the filtered monthly totals, empty months kept as 0,
      4. compare with everything actually spent that month (nothing filtered).

    Returns one row per test month, or None if there is too little data
    (each test needs at least 2 earlier months). Percentage errors are NaN
    when nothing was spent in the test month.
    """
    # Local import: ai.anomaly depends on modules that import this one.
    from ai.anomaly import detect_anomalies

    months = df["date"].dt.to_period("M")
    if months.isna().all():
        return None
    all_months = ledger_months(df)
    first_test = max(2, len(all_months) - test_months)
    if first_test >= len(all_months):
        return None

    rows = []
    for k in range(first_test, len(all_months)):
        month = all_months[k]
        prior = df[months < month]
        scored = detect_anomalies(prior)
        anomalies = scored.index[scored["is_anomaly"].to_numpy(dtype=bool)]
        history = monthly_totals(prior, anomalies)
        if history.empty:
            continue
        history = history.reindex(all_months[:k], fill_value=0.0)
        actual = float(df.loc[(months == month) & (df["type"] == "expense"), "amount"].sum())
        predicted = float(sum(fit_line(history[c].to_numpy())[0] for c in history.columns))
        baseline = float(history.mean().sum())
        rows.append({"month": month.strftime("%b %Y"), "actual": actual,
                     "linear_regression": predicted, "average_baseline": baseline,
                     "lr_error_pct": error_pct(predicted, actual),
                     "baseline_error_pct": error_pct(baseline, actual),
                     "lr_error_inr": abs(predicted - actual),
                     "baseline_error_inr": abs(baseline - actual)})
    return pd.DataFrame(rows) if rows else None
