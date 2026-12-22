"""Shared validation and ledger operations for manual entry and CSV imports."""

import csv
from io import StringIO

import numpy as np
import pandas as pd

from ai.categorizer import INCOME_CATEGORIES

NEEDS = ["Rent", "Groceries", "Bills & Utilities", "Transport", "Health", "Education"]
WANTS = ["Food & Dining", "Shopping", "Entertainment", "Transfers"]
CATEGORIES = {"income": INCOME_CATEGORIES, "expense": sorted(NEEDS + WANTS)}
REQUIRED_COLUMNS = ["date", "description", "amount", "type"]
LEDGER_COLUMNS = REQUIRED_COLUMNS + ["category"]
ALIASES = {"credit": "income", "cr": "income", "debit": "expense", "dr": "expense"}


def read_upload(content):
    """Keep literal text like 'NA' and reject files with ambiguous column counts."""
    reader = csv.reader(StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    try:
        header = [name.strip().lower() for name in next(reader, [])]
        if not header or len(set(header)) != len(header):
            raise ValueError("A header with unique column names is required.")
        rows = []
        for number, row in enumerate(reader, 2):
            if row and len(row) != len(header):
                raise ValueError(f"Row {number} has {len(row)} fields. Expected {len(header)}.")
            rows.append(row or [""] * len(header))
        return pd.DataFrame(rows, columns=header)
    except csv.Error as error:
        raise ValueError(f"Malformed CSV near line {reader.line_num}. {error}") from error


def parse_dates(values):
    """Parse documented date formats without guessing ambiguous month/day ordering."""
    text = values.astype("string").str.strip()
    iso = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    indian = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(indian)


def validate_transactions(raw):
    """Return normalized rows and the rejected records with their original CSV row numbers."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"The CSV is missing column(s): {', '.join(missing)}")
    original = raw.reindex(columns=LEDGER_COLUMNS).reset_index(drop=True)
    df = original.copy()
    df["date"] = parse_dates(df["date"])
    df["description"] = df["description"].astype("string").fillna("").astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").astype(float).abs()
    kind = df["type"].astype("string").fillna("").astype(str).str.strip().str.lower().replace(ALIASES)
    df["type"] = kind
    names = {name.casefold(): name for options in CATEGORIES.values() for name in options}
    category = df["category"].astype("string").fillna("").astype(str).str.strip()
    df["category"] = category.str.casefold().map(names)
    issues = pd.Series("", index=df.index, dtype="object")
    checks = [
        (df["date"].isna(), "Invalid date"),
        (df["description"].eq(""), "Missing description"),
        (~np.isfinite(df["amount"]) | df["amount"].eq(0), "Amount must be finite and nonzero"),
        (~kind.isin(CATEGORIES), "Unknown type"),
        (category.ne("") & df["category"].isna(), "Unknown category, map it or leave blank"),
    ]
    for key, options in CATEGORIES.items():
        mismatch = kind.eq(key) & df["category"].notna() & ~df["category"].isin(options)
        checks.append((mismatch, f"Category incompatible with {key}"))
    for mask, reason in checks:
        issues.loc[mask] += reason + ". "
    invalid = issues.ne("")
    rejected = original.loc[invalid].copy()
    rejected.insert(0, "reason", issues[invalid].str.strip())
    rejected.insert(0, "row", rejected.index + 2)
    valid = df.loc[~invalid].sort_values("date", kind="stable").reset_index(drop=True)
    return valid, rejected.reset_index(drop=True)


def prepare_transactions(df):
    """Strict path for callers that cannot present a partial-import preview."""
    valid, rejected = validate_transactions(df)
    if not rejected.empty:
        first = rejected.iloc[0]
        raise ValueError(f"Row {first['row']} — {first['reason']}")
    return valid


def duplicate_mask(current, incoming):
    """Flag possible overlaps for review without removing legitimate repeated payments."""
    keys = pd.concat([current[REQUIRED_COLUMNS], incoming[REQUIRED_COLUMNS]], ignore_index=True)
    keys["description"] = keys["description"].str.strip().str.casefold()
    return keys.duplicated().iloc[len(current):].set_axis(incoming.index)


def export_csv(df):
    """Export portable input columns. Neutralize spreadsheet formulas in descriptions."""
    out = df[LEDGER_COLUMNS].copy()
    unsafe = out["description"].str.match(r"\s*[=+@-]", na=False)
    out.loc[unsafe, "description"] = "'" + out.loc[unsafe, "description"]
    return out.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8-sig")
