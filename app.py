"""
FinWise AI - an AI-powered personal finance manager (Streamlit app).

Run from the finwise-ai folder:
    streamlit run app.py

The sample data (data/transactions.csv) loads automatically, so every page
works straight away. Use the sidebar to move between pages.

Where the AI lives (all in the ai/ folder):
  * categorizer.py - TF-IDF + Logistic Regression: category from the description
  * anomaly.py     - Isolation Forest: flags unusual expenses
  * forecast.py    - Linear Regression: next month's spend per category
  * recommender.py - spending analysis + rule-based savings tips built on the models above
"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ai.statement import PasswordRequired, read_statement
from ai.transactions import CATEGORIES, duplicate_mask, export_csv, read_upload, validate_transactions
from ai.anomaly import CONTAMINATION, MIN_EXPENSES, detect_anomalies
from ai.categorizer import accuracy_on, categorize_missing, top_predictions, train_categorizer, unseen_merchant_scores
from ai.forecast import backtest, forecast_next_month, monthly_totals
from ai.recommender import (INCOME_CATEGORIES, NEEDS, WANTS, category_totals, detect_subscriptions,
                            format_inr, generate_recommendations, month_over_month, monthly_summary,
                            needs_wants_savings, overall_totals, prepare_transactions, top_merchants,
                            weekday_weekend_split)

SAMPLE_CSV = Path(__file__).resolve().parent / "data" / "transactions.csv"
COLUMNS = ["date", "description", "amount", "type", "category", "source", "confidence"]
COLORS = {"income": "#2E9E5B", "expense": "#D9534F", "savings": "#3B7DD8", "forecast": "#F0A202"}
PAGES = ["Dashboard", "Add Transaction", "Import CSV or PDF", "Spending Patterns",
         "Anomalies", "Forecast", "Recommendations", "AI Model"]

# How tables show each column.
TABLE_COLUMNS = {
    "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
    "description": st.column_config.TextColumn("Description", width="large"),
    "amount": st.column_config.NumberColumn("Amount", format="₹%.2f"),
    "type": "Type",
    "category": "Category",
    "source": "Source",
    "confidence": st.column_config.ProgressColumn("AI confidence", min_value=0, max_value=1, format="percent"),
}

# A small file in the upload format (category left blank) so the upload can be tried in a demo.
EXAMPLE_UPLOAD = """date,description,amount,type,category
2026-10-26,Chai Point - Masala chai and samosa,140,expense,
2026-10-26,UPI/Rapido/rapido@ybl,86,expense,
2026-10-27,Zepto - Daily essentials,386,expense,
2026-10-27,Airtel Postpaid - Bill payment,599,expense,
2026-10-28,PVR Cinemas - 2 tickets,720,expense,
2026-10-28,Tata 1mg - Vitamin tablets,410,expense,
2026-10-29,Myntra - Order #77120,1499,expense,
2026-10-29,Fiverr - Logo design payout,4200,income,
2026-10-30,Sent to Kavya Menon,500,expense,
2026-10-30,IRCTC - Train ticket to Mysuru,345,expense,
2026-10-31,Coursera - Machine learning course,2499,expense,
2026-10-31,Domino's Pizza - Takeaway,549,expense,
"""

st.set_page_config(page_title="FinWise AI", page_icon="💰", layout="wide")


# ---------------------------------------------------------------------------
# Data and models (cached so the app stays fast)
# ---------------------------------------------------------------------------
@st.cache_data
def load_sample_data():
    """The demo transactions, cleaned and ready to use."""
    df = prepare_transactions(pd.read_csv(SAMPLE_CSV))
    return df.assign(source="Sample data", confidence=np.nan)[COLUMNS]


@st.cache_resource(show_spinner="Training the AI categorizer...")
def get_categorizer():
    """Train the categorizer once; every page and every rerun reuses it."""
    result = train_categorizer()
    result["demo_accuracy"] = accuracy_on(result["model"], load_sample_data())
    return result


@st.cache_data(scope="session", max_entries=2)
def find_anomalies(df):
    """Isolation Forest results for the current data (re-run only when the data changes)."""
    return detect_anomalies(df)


def get_transactions():
    """The transactions for this browser session (starts as the sample data)."""
    if "transactions" not in st.session_state:
        st.session_state.transactions = load_sample_data()
    return st.session_state.transactions


def commit_transactions(rows, *, replace=False, file_key=None):
    """Keep one reversible change and its corresponding import history per session."""
    state = st.session_state
    current = get_transactions()
    used = state.get("used_uploads", set())
    combined = rows[COLUMNS] if replace else pd.concat([current, rows[COLUMNS]], ignore_index=True)
    updated = combined.sort_values("date", kind="stable").reset_index(drop=True)
    state.undo_ledger = (current, used)
    state.transactions = updated
    state.used_uploads = (set() if replace else used) | ({file_key} if file_key else set())


def undo_change():
    state = st.session_state
    state.transactions, state.used_uploads = state.pop("undo_ledger")


def has_expenses(df):
    if df["type"].eq("expense").any():
        return True
    st.info("Add an expense in the selected period to see spending analysis.")
    return False


def anomaly_index(df):
    """Row labels of the expenses the Isolation Forest flagged."""
    scored = find_anomalies(df)
    return scored.index[scored["is_anomaly"]]


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_dashboard(df):
    """Feature 1: totals, monthly income vs expenses, category breakdown."""
    st.title("💰 Dashboard")
    st.caption(f"{len(df)} transactions from {df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
    totals = overall_totals(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total income", format_inr(totals["income"]), border=True)
    c2.metric("Total expenses", format_inr(totals["expense"]), border=True)
    c3.metric("Savings", format_inr(totals["savings"]), border=True)
    if totals["income"] > 0:
        c4.metric("Savings rate", f"{totals['savings_rate']:.1f}%", border=True,
                  delta=f"{totals['savings_rate'] - 20:+.1f} pts vs 20% target")
    else:
        c4.metric("Savings rate", "N/A", border=True, help="No income recorded.")

    left, right = st.columns([3, 2])
    monthly = monthly_summary(df)
    fig = go.Figure()
    fig.add_bar(x=monthly["month"], y=monthly["income"], name="Income", marker_color=COLORS["income"])
    fig.add_bar(x=monthly["month"], y=monthly["expense"], name="Expenses", marker_color=COLORS["expense"])
    fig.add_scatter(x=monthly["month"], y=monthly["savings"], name="Savings", mode="lines+markers",
                    line_color=COLORS["savings"])
    fig.update_layout(barmode="group", yaxis_title="₹", legend=dict(orientation="h"), margin=dict(t=10))
    left.subheader("Monthly income vs expenses")
    left.plotly_chart(fig)

    pie = px.pie(category_totals(df), names="category", values="amount", hole=0.45)
    pie.update_traces(textposition="inside", textinfo="percent+label")
    pie.update_layout(showlegend=False, margin=dict(t=10))
    right.subheader("Where the money goes")
    if totals["expense"]:
        right.plotly_chart(pie)
    else:
        right.info("No expenses recorded yet.")

    st.subheader("All transactions")
    st.dataframe(df.sort_values("date", ascending=False), hide_index=True, column_config=TABLE_COLUMNS)


def choose_type():
    st.session_state.type_overridden = True
    st.session_state.category_overridden = False


def choose_category():
    st.session_state.type_overridden = True
    st.session_state.category_overridden = True


def save_new_transaction(suggested, confidence):
    state = st.session_state
    description = state.new_description.strip()
    category = state.new_category
    if state.new_amount <= 0 or not category:
        state.add_message = ("error", "Choose a category and an amount above ₹0.")
        return
    try:
        row = prepare_transactions(pd.DataFrame([{
            "date": state.new_date, "description": description, "amount": state.new_amount,
            "type": state.new_type, "category": category,
        }]))
    except ValueError as error:
        state.add_message = ("error", str(error))
        return
    used_ai = category == suggested
    row["source"] = "Added - AI category" if used_ai else "Added - category changed by you"
    row["confidence"] = confidence if used_ai else np.nan
    replace_demo = state.get("start_fresh", False) and get_transactions()["source"].eq("Sample data").all()
    commit_transactions(row, replace=replace_demo)
    state.add_message = ("success", f"Added {format_inr(state.new_amount)} as {category}.")
    state.new_description = ""
    state.new_amount = 0.0
    state.type_overridden = state.category_overridden = False


def page_add_transaction(df, categorizer):
    st.title("➕ Add a transaction")
    state = st.session_state
    if "add_message" in state:
        kind, text = state.pop("add_message")
        (st.success if kind == "success" else st.error)(text)

    if df["source"].eq("Sample data").all():
        st.checkbox("Start a personal ledger with this entry and remove sample rows", key="start_fresh")
    model = categorizer["model"]
    description = st.text_input("Description", key="new_description", live=True,
                                placeholder="e.g. Swiggy order, Uber to office, Netflix subscription").strip()
    if "new_type" not in state:
        state.type_overridden = state.category_overridden = False
    if not state.get("type_overridden"):
        best = top_predictions(model, description, k=1)[0][0] if description else None
        state.new_type = "income" if best in INCOME_CATEGORIES else "expense"

    col1, col2, col3 = st.columns(3)
    col1.date_input("Date", value="today" if state.get("start_fresh") else df["date"].max().date(), key="new_date")
    col2.number_input("Amount (₹)", min_value=0.0, step=10.0, key="new_amount")
    kind = col3.selectbox("Type", ["expense", "income"], key="new_type", on_change=choose_type)
    suggested, confidence = None, np.nan
    if description:
        top = top_predictions(model, description, kind=kind)
        suggested, confidence = top[0]
        st.info(f"AI suggestion · **{suggested}** · {confidence:.0%} confidence")
        chart = pd.DataFrame(top, columns=["category", "probability"])
        fig = px.bar(chart, x="probability", y="category", orientation="h", text_auto=".0%", range_x=[0, 1])
        fig.update_layout(height=180, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed", title=""),
                          xaxis=dict(title="Category probabilities", tickformat=".0%"))
        st.plotly_chart(fig)
        if confidence < 0.5:
            st.warning("Low confidence. Check the type and category before saving.")

    options = CATEGORIES[kind]
    if not state.get("category_overridden") or state.get("new_category") not in options:
        state.new_category = suggested or options[0]
    st.selectbox("Category", options, key="new_category", on_change=choose_category)
    st.button("Add transaction", type="primary", on_click=save_new_transaction,
              args=(suggested, confidence), disabled=not description)

    added = df[df["source"].str.startswith("Added")]
    if not added.empty:
        st.subheader("Added in this session")
        st.dataframe(added, hide_index=True, column_config=TABLE_COLUMNS)


def page_upload(categorizer):
    st.title("Import CSV or PDF")
    st.caption("PDF statements need selectable text, a date and one payment per line. Use debit and credit "
               "columns, explicit DR/CR labels or signed amounts. Scans need OCR.")
    st.markdown("For CSV, use **date, description, amount, type** and optionally **category**. "
                "Dates may be `2026-10-31` or `31/10/2026`. Use income or expense, credit or debit. "
                "The type sets the direction, so negative amounts become positive. Leave categories blank for AI.")
    st.download_button("Download an example CSV", EXAMPLE_UPLOAD, file_name="example_upload.csv", mime="text/csv")
    example = SAMPLE_CSV.parents[1] / "web" / "assets" / "example-statement.pdf"
    st.download_button("Download an example PDF", example.read_bytes(),
                       file_name=example.name, mime="application/pdf")
    file = st.file_uploader("Choose a CSV or PDF statement", type=["csv", "pdf"])
    if file is None:
        return
    content = file.getvalue()
    file_key = sha256(content).hexdigest()
    if file_key in st.session_state.get("used_uploads", set()):
        st.info("This file is already in the ledger. Open Dashboard to see the results.")
        return
    pdf = file.name.lower().endswith(".pdf") or file.type == "application/pdf"
    issues = []
    try:
        if pdf:
            try:
                raw, issues = read_statement(content)
            except PasswordRequired:
                password = st.text_input("PDF password", type="password", key=f"password_{file_key}")
                if not password:
                    st.info("This statement requires a PDF password.")
                    return
                raw, issues = read_statement(content, password)
        else:
            raw = read_upload(content)
        cleaned, rejected = validate_transactions(raw)
    except ValueError as error:
        st.error(f"Could not read this file. {error}")
        return
    st.subheader(f"{len(cleaned)} valid · {len(rejected) + len(issues)} rejected")
    approved = True
    if issues or not rejected.empty:
        for issue in issues[:10]:
            st.warning(issue)
        if not rejected.empty:
            st.error("Check these rejected entries before importing.")
            st.dataframe(rejected.drop(columns="row") if pdf else rejected, hide_index=True)
        if cleaned.empty:
            return
        approved = st.checkbox("Skip rejected entries and unreadable pages", key=f"skip_{file_key}")
    if cleaned.empty:
        st.info("The file has no transactions.")
        return

    result = categorize_missing(categorizer["model"], cleaned)
    uncertain = result["confidence"].lt(0.5)
    if uncertain.any():
        st.warning(f"Review {uncertain.sum()} suggestions below 50% confidence. Click a category to correct it.")
    else:
        st.caption("Click a category to correct it before importing.")
    categories = sorted(categorizer["labels"])
    preview = st.data_editor(
        result, hide_index=True, key=f"preview_{file_key}", disabled=[c for c in result if c != "category"],
        column_config={**TABLE_COLUMNS, "categorized_by": "Original source",
                       "category": st.column_config.SelectboxColumn("Category", options=categories, required=True)})
    changed = preview["category"].ne(result["category"])
    if changed.any():
        preview.loc[changed, "confidence"] = np.nan
        preview.loc[changed, "categorized_by"] = "Edited"
        _, conflicts = validate_transactions(preview)
        if not conflicts.empty:
            st.error("Choose income categories for income and expense categories for expenses.")
            st.dataframe(conflicts.drop(columns="row"), hide_index=True)
            return

    current = get_transactions()
    demo = current["source"].eq("Sample data").all()
    mode = st.radio("How should we import these rows?", ["Replace current data", "Append to current data"],
                    index=0 if demo else 1, horizontal=True, key=f"mode_{file_key}")
    replace = mode.startswith("Replace")
    if replace:
        st.caption(f"This will replace all {len(current)} current rows. You can undo the import in the sidebar.")
    elif current["source"].eq("Sample data").any():
        st.warning("This combines your entries with sample data.")
    duplicates = duplicate_mask(current.iloc[:0] if replace else current, preview)
    if duplicates.any():
        st.warning("Possible duplicates match the date, description, amount and type of an earlier row.")
        st.dataframe(preview.loc[duplicates], hide_index=True)
        action = st.radio("Possible duplicates", ["Skip matches", "Keep all"], horizontal=True,
                          key=f"duplicates_{file_key}_{replace}")
        if action == "Skip matches":
            preview = preview.loc[~duplicates].copy()
    if preview.empty:
        st.info("No rows to import.")
        return
    totals = overall_totals(preview)
    st.write(f"Importing {len(preview)} rows · {format_inr(totals['income'])} income · "
             f"{format_inr(totals['expense'])} expenses")
    if pdf:
        st.caption("Some layouts may omit entries. Compare the dates, amounts and direction with your statement.")
        reviewed = st.checkbox("I checked these entries against my statement", key=f"reviewed_{file_key}")
        approved = approved and reviewed
    if st.button("Use this data", type="primary", disabled=not approved):
        preview["source"] = preview["categorized_by"].map(
            {"AI": "Uploaded - AI category", "Given": "Uploaded", "Edited": "Uploaded - corrected"})
        commit_transactions(preview, replace=replace, file_key=file_key)
        st.rerun()


def page_patterns(df):
    """Feature 5: month-over-month change, top merchants, weekday vs weekend."""
    st.title("📊 Spending patterns")

    if not has_expenses(df):
        return
    st.subheader("Month-over-month change by category")
    mom = month_over_month(df)
    if mom.empty:
        st.info("At least two months of data are needed.")
    else:
        previous, latest = mom.attrs["months"]
        st.caption(f"{previous} → {latest}")
        colors = np.where(mom["change"] > 0, COLORS["expense"], COLORS["income"])
        fig = go.Figure(go.Bar(x=mom["change"], y=mom["category"], orientation="h", marker_color=colors))
        fig.update_layout(xaxis_title=f"Change in ₹ ({latest} minus {previous})", height=380,
                          yaxis=dict(autorange="reversed"), margin=dict(t=10))
        left, right = st.columns([3, 2])
        left.plotly_chart(fig)
        right.dataframe(mom, hide_index=True, column_config={
            "category": "Category", "previous": st.column_config.NumberColumn(previous, format="₹%.0f"),
            "latest": st.column_config.NumberColumn(latest, format="₹%.0f"),
            "change": st.column_config.NumberColumn("Change", format="₹%+.0f"),
            "change_pct": st.column_config.NumberColumn("Change %", format="%+.1f%%")})

    table = monthly_totals(df)
    heat = px.imshow(table.T, x=[m.strftime("%b %Y") for m in table.index], text_auto=".3s", aspect="auto",
                     color_continuous_scale="Reds", labels=dict(color="₹"))
    heat.update_layout(margin=dict(t=10), xaxis_title="", yaxis_title="")
    st.subheader("Monthly spend by category")
    st.plotly_chart(heat)

    st.subheader("Top merchants")
    merchants = top_merchants(df, n=10)
    left, right = st.columns([3, 2])
    fig = px.bar(merchants, x="total", y="merchant", color="category", orientation="h")
    fig.update_layout(yaxis=dict(autorange="reversed", title=""), xaxis_title="Total spent (₹)", margin=dict(t=10))
    left.plotly_chart(fig)
    right.dataframe(merchants, hide_index=True, column_config={
        "merchant": "Merchant", "category": "Category", "payments": "Payments",
        "total": st.column_config.NumberColumn("Total", format="₹%.0f"),
        "average": st.column_config.NumberColumn("Average", format="₹%.0f")})

    st.subheader("Weekday vs weekend")
    split = weekday_weekend_split(df)
    weekday, weekend = split["per_weekday"].sum(), split["per_weekend_day"].sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("Average spend per weekday", format_inr(weekday), border=True)
    c2.metric("Average spend per weekend day", format_inr(weekend), border=True)
    c3.metric("Weekend vs weekday", f"{weekend / weekday:.1f}×" if weekday else "-", border=True)
    long = split.melt(id_vars="category", value_vars=["per_weekday", "per_weekend_day"],
                      var_name="day", value_name="per_day")
    long["day"] = long["day"].map({"per_weekday": "Per weekday", "per_weekend_day": "Per weekend day"})
    fig = px.bar(long, x="category", y="per_day", color="day", barmode="group",
                 labels={"per_day": "Average ₹ per day", "category": "", "day": ""})
    fig.update_layout(legend=dict(orientation="h"), margin=dict(t=10))
    st.plotly_chart(fig)


def page_anomalies(df):
    """Feature 6: unusual expenses, each with a plain-English reason."""
    st.title("🚨 Unusual expenses")
    st.caption("Found by an Isolation Forest that compares each expense with what is normal for you "
               "in that category and at that merchant.")
    scored = find_anomalies(df)
    flagged = scored[scored["is_anomaly"]].sort_values("anomaly_score", ascending=False)
    c1, c2, c3 = st.columns(3)
    c1.metric("Eligible expenses", len(scored), border=True)
    c2.metric("Flagged as unusual", len(flagged), border=True)
    c3.metric("Value of flagged expenses", format_inr(flagged["amount"].sum()), border=True)
    if len(scored) < MIN_EXPENSES:
        st.info(f"At least {MIN_EXPENSES} positive expenses are needed to check for unusual spending.")
        return
    if flagged.empty:
        st.success("Nothing unusual found.")
    for row in flagged.itertuples():
        with st.container(border=True):
            st.markdown(f"**{row.description}** · {format_inr(row.amount)} · {row.date:%d %b %Y} · {row.category}")
            st.markdown(f"⚠️ {row.reason}")

    if not scored.empty:
        st.subheader("Every expense (log scale)")
        plot = scored.assign(status=np.where(scored["is_anomaly"], "Unusual", "Normal"))
        fig = px.scatter(plot, x="date", y="amount", color="status", log_y=True,
                         hover_data=["description", "category"],
                         color_discrete_map={"Normal": "#9AA5B1", "Unusual": COLORS["expense"]})
        fig.update_layout(yaxis_title="Amount (₹, log scale)", xaxis_title="", margin=dict(t=10))
        st.plotly_chart(fig)


@st.cache_data(scope="session", max_entries=2)
def evaluate_forecast(df):
    return backtest(df)


def error_summary(test):
    if test is None:
        return "At least three months with sufficient expense history are needed for evaluation."
    message = (f"Mean absolute error over {len(test)} months was "
               f"{format_inr(test['lr_error_inr'].mean())} for linear regression and "
               f"{format_inr(test['baseline_error_inr'].mean())} for the historical average.")
    pct = test.loc[test["actual"] > 0]
    if not pct.empty:
        message += (f" Over {len(pct)} months with spending, mean percentage errors were "
                    f"{pct['lr_error_pct'].mean():.1f}% and {pct['baseline_error_pct'].mean():.1f}% respectively.")
    return message


def page_forecast(df):
    if not has_expenses(df):
        return
    forecast, table, next_month = forecast_next_month(df, exclude_index=anomaly_index(df))
    if table.empty:
        st.info("No expenses remain for the model.")
        return
    actual = monthly_totals(df)
    # Keep categories whose only payment was excluded visible in recorded spending.
    display = forecast.set_index("category").reindex(
        forecast["category"].tolist() + actual.columns.difference(forecast["category"]).tolist())
    display["last_month"] = actual.iloc[-1]
    display["average"] = actual.mean()
    display = display.rename_axis("category").reset_index()
    st.title(f"🔮 Forecast for {next_month}")
    st.caption("Actuals and monthly averages include all recorded expenses. The regression excludes "
               "unusual payments. Months without entries count as zero.")
    if len(table) == 1:
        st.info("With one month, the estimate repeats that month's adjusted spending.")
    last_label = table.index[-1].strftime("%b %Y")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forecast total, {next_month}", format_inr(forecast["forecast"].sum()), border=True)
    c2.metric(f"Actual, {last_label}", format_inr(display["last_month"].sum()), border=True)
    c3.metric(f"Monthly average ({len(table)} months)", format_inr(display["average"].sum()), border=True)

    fig = go.Figure()
    fig.add_bar(x=display["category"], y=display["last_month"], name=f"Actual {last_label}",
                marker_color=COLORS["savings"])
    fig.add_bar(x=display["category"], y=display["average"], name="Actual monthly average", marker_color="#9AA5B1")
    fig.add_bar(x=display["category"], y=display["forecast"], name=f"Forecast {next_month}",
                marker_color=COLORS["forecast"])
    fig.update_layout(barmode="group", yaxis_title="₹", legend=dict(orientation="h"), margin=dict(t=10))
    st.plotly_chart(fig)
    st.dataframe(display, hide_index=True, column_config={
        "category": "Category",
        "last_month": st.column_config.NumberColumn(f"Actual {last_label}", format="₹%.0f"),
        "average": st.column_config.NumberColumn("Monthly average", format="₹%.0f"),
        "forecast": st.column_config.NumberColumn(f"Forecast {next_month}", format="₹%.0f"),
        "trend_per_month": st.column_config.NumberColumn("Trend per month", format="₹%+.0f")})

    st.subheader("One category in detail")
    category = st.selectbox("Category", forecast["category"])
    row = forecast.set_index("category").loc[category]
    months = [m.strftime("%b %Y") for m in table.index]
    x = np.arange(len(months))
    trend_line = row["average"] + row["trend_per_month"] * (x - x.mean())  # the fitted regression line
    fig = go.Figure()
    fig.add_scatter(x=months, y=actual[category], name="Actual", mode="lines+markers", line_color=COLORS["savings"])
    fig.add_scatter(x=months, y=trend_line, name="Regression line", mode="lines", line=dict(dash="dot", color="#9AA5B1"))
    fig.add_scatter(x=[months[-1], next_month], y=[actual[category].iloc[-1], row["forecast"]], name="Forecast",
                    mode="lines+markers", line=dict(dash="dash", color=COLORS["forecast"]))
    fig.update_layout(yaxis_title="₹", legend=dict(orientation="h"), margin=dict(t=10))
    st.plotly_chart(fig)

    st.subheader("How accurate is the forecast?")
    test = evaluate_forecast(df)
    st.write(error_summary(test))
    if test is None:
        return
    st.caption("Only earlier months are used to identify unusual expenses and fit each model. "
               "Both predictions are scored against the full recorded total.")
    st.dataframe(test, hide_index=True, column_config={
        "month": "Month hidden from the model",
        "actual": st.column_config.NumberColumn("Actual", format="₹%.0f"),
        "linear_regression": st.column_config.NumberColumn("Linear Regression", format="₹%.0f"),
        "average_baseline": st.column_config.NumberColumn("Average baseline", format="₹%.0f"),
        "lr_error_inr": st.column_config.NumberColumn("LR error", format="₹%.0f"),
        "baseline_error_inr": st.column_config.NumberColumn("Average error", format="₹%.0f"),
        "lr_error_pct": st.column_config.NumberColumn("LR error", format="%.1f%%"),
        "baseline_error_pct": st.column_config.NumberColumn("Baseline error", format="%.1f%%")})
    if test["baseline_error_inr"].mean() < test["lr_error_inr"].mean():
        st.caption("The historical average had a smaller mean rupee error over these months.")


def page_recommendations(df):
    """Feature 8: 5-8 personalised tips with rupee amounts."""
    st.title("💡 Personalised recommendations")
    if not has_expenses(df):
        return
    st.caption("Estimates can overlap. Review each idea separately before comparing potential savings.")
    tips = generate_recommendations(df, find_anomalies(df))
    for i, tip in enumerate(tips, 1):
        with st.container(border=True):
            left, right = st.columns([5, 1])
            left.markdown(f"**{i}. {tip['title']}**")
            left.write(tip["detail"])
            if tip["monthly_saving"] > 0:
                right.metric("Could save", f"{format_inr(tip['monthly_saving'])}/mo")

    if df["type"].eq("income").any():
        show_income_split(df)
    else:
        st.info("Record income to compare spending as a percentage of income.")

    show_subscriptions(df)


def show_income_split(df):
    st.subheader("50/30/20 rule")
    nws = needs_wants_savings(df)
    rule = pd.DataFrame({"bucket": ["Needs", "Wants", "Savings"] * 2,
                         "who": ["You"] * 3 + ["Target"] * 3,
                         "percent": [nws["needs_pct"], nws["wants_pct"], nws["savings_pct"], 50, 30, 20]})
    fig = px.bar(rule, x="bucket", y="percent", color="who", barmode="group", text_auto=".0f",
                 color_discrete_map={"You": COLORS["savings"], "Target": "#9AA5B1"},
                 labels={"percent": "% of income", "bucket": "", "who": ""})
    fig.update_layout(legend=dict(orientation="h"), margin=dict(t=10))
    left, right = st.columns([3, 2])
    left.plotly_chart(fig)
    right.markdown(f"**Needs:** {', '.join(NEEDS)}  \n**Wants:** {', '.join(WANTS)}  \n"
                   f"Average monthly income: **{format_inr(nws['income'])}**")



def show_subscriptions(df):
    st.subheader("Recurring payments detected")
    st.dataframe(detect_subscriptions(df), hide_index=True, column_config={
        "name": "Name", "category": "Category", "amount": st.column_config.NumberColumn("Amount", format="₹%.0f"),
        "monthly_cost": st.column_config.NumberColumn("Cost per month", format="₹%.0f"),
        "payments": "Payments", "last_paid": st.column_config.DateColumn("Last paid", format="DD MMM YYYY")})


@st.cache_data(show_spinner="Testing on unseen merchants...")
def merchant_scores():
    return unseen_merchant_scores()


def page_model(df, categorizer):
    """Feature 2: how good the categorizer is - test accuracy and confusion matrix."""
    st.title("🧠 AI model: transaction categorizer")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test accuracy (held-out 20%)", f"{categorizer['accuracy']:.1%}", border=True)
    c2.metric("Accuracy on the demo transactions", f"{categorizer['demo_accuracy']:.1%}", border=True)
    c3.metric("Training / test examples", f"{categorizer['n_train']} / {categorizer['n_test']}", border=True)
    c4.metric("Categories", len(categorizer["labels"]), border=True)
    st.markdown(
        "**How it works.** Each description is cleaned (lower-case, numbers removed) and split into "
        "overlapping 2-4 letter pieces (*character n-grams*). **TF-IDF** turns these pieces into numbers, giving "
        "less weight to pieces that appear everywhere (like `upi`). **Logistic Regression** then learns how "
        "strongly each piece points to each category; its probability for the winning category is the "
        "confidence shown in the app. The test set is 20% of `training_data.csv` that the model never saw.")

    scores = merchant_scores()
    if scores is not None:
        st.subheader("How well does it handle new merchants?")
        st.metric("Unseen merchant accuracy", f"{scores.mean():.1%}")
        st.caption("The random split can include familiar merchants. In this five-fold test, each merchant "
                   "appears in one test fold and is excluded from that fold's training data. "
                   "Both tests use synthetic descriptions. Real bank statements may behave differently.")

    st.subheader("Confusion matrix (test set)")
    labels = categorizer["labels"]
    fig = px.imshow(categorizer["confusion"], x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted category", y="Actual category", color="Count"))
    fig.update_layout(height=560, margin=dict(t=10))
    st.plotly_chart(fig)
    st.caption("Numbers on the diagonal are correct predictions; anything off the diagonal is a mistake.")

    left, right = st.columns(2)
    left.subheader("Per-category scores")
    left.dataframe(categorizer["report"], column_config={
        "precision": st.column_config.NumberColumn("Precision", format="%.2f"),
        "recall": st.column_config.NumberColumn("Recall", format="%.2f"),
        "f1-score": st.column_config.NumberColumn("F1", format="%.2f"),
        "support": st.column_config.NumberColumn("Test examples", format="%d")})
    right.subheader("Test mistakes")
    right.dataframe(categorizer["mistakes"], hide_index=True)

    st.subheader("The other two models")
    scored = find_anomalies(df)
    forecast_note = error_summary(evaluate_forecast(df))
    st.markdown(
        f"- **Isolation Forest** (Anomalies page) - features: amount ÷ your usual amount in the category, and "
        f"amount ÷ your usual amount at the merchant. Contamination {CONTAMINATION:.0%}. On the current data it "
        f"requires {MIN_EXPENSES} expenses to run. Eligible expenses {len(scored)}, flags {int(scored['is_anomaly'].sum())}.\n"
        f"- **Linear Regression** (Forecast page) - one line per category through the monthly totals, extended "
        f"one month ahead. {forecast_note}")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def sidebar():
    """Page menu, a summary of the loaded data and a reset button."""
    st.sidebar.title("💰 FinWise AI")
    st.sidebar.caption("AI-powered personal finance manager")
    page = st.sidebar.radio("Go to", PAGES)
    df = get_transactions()
    st.sidebar.divider()
    st.sidebar.markdown(f"**{len(df)} transactions**  \n{df['date'].min():%d %b %Y} – {df['date'].max():%d %b %Y}")
    if df["source"].eq("Sample data").any():
        st.sidebar.info("Sample transactions are included.")
    st.sidebar.caption("Session only. Export your ledger before leaving.")
    st.sidebar.download_button("Export ledger CSV", export_csv(df), "finwise.csv", "text/csv")
    if "undo_ledger" in st.session_state:
        st.sidebar.button("Undo last change", on_click=undo_change)
    if st.sidebar.button("Reset to sample data"):
        commit_transactions(load_sample_data(), replace=True)
        st.rerun()
    return page


def analysis_period(df):
    """Let users identify a partial last month without inferring coverage from the last payment."""
    end = df["date"].max()
    month = end.to_period("M")
    key = f"complete_{month}"
    include = st.sidebar.checkbox(f"Include {month.strftime('%b %Y')} in monthly analysis",
                                  value=True, key=key,
                                  help="Turn off if your final statement month is incomplete.")
    if not include:
        st.caption(f"Monthly analysis excludes {month.strftime('%b %Y')}. The ledger is unchanged.")
        return df.loc[df["date"].dt.to_period("M") < month]
    if not end.is_month_end:
        st.sidebar.caption("If this month is incomplete, uncheck it to avoid skewing trends.")
    return df


def main():
    page = sidebar()
    df = get_transactions()
    if page in ("Forecast", "Spending Patterns", "AI Model", "Recommendations"):
        df = analysis_period(df)
    if page == "Dashboard":
        page_dashboard(df)
    elif page == "Add Transaction":
        page_add_transaction(df, get_categorizer())
    elif page == "Import CSV or PDF":
        page_upload(get_categorizer())
    elif page == "Spending Patterns":
        page_patterns(df)
    elif page == "Anomalies":
        page_anomalies(df)
    elif page == "Forecast":
        page_forecast(df)
    elif page == "Recommendations":
        page_recommendations(df)
    elif page == "AI Model":
        page_model(df, get_categorizer())


main()
