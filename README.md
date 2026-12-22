# FinWise AI – AI-powered Personal Finance Manager

A Streamlit app that tracks income and expenses, auto-categorises transactions with machine learning,
flags unusual spending, forecasts next month's spending and gives personalised savings tips.
Sample data (6 months of an Indian user's transactions, in ₹) loads automatically, so the app works
straight away. It runs fully offline and needs no API keys.

## Web app

[Open FinWise](https://shashanks1027.github.io/finwise-ai/) or run the web build locally. The web UI has four views for the overview, transactions, insights and forecasts. Select a transaction to edit or delete it. The ledger menu lets you start fresh, undo the previous change, export or restore the demo.

Personal entries stay in browser session storage. The app sends no financial entries to a server. A CSV export includes the entire ledger. Save one before closing the tab or clearing site data.

Both versions use the same synthetic sample data and fitted TF-IDF classifier. The complete demo uses Python-generated Isolation Forest flags and backtest results. The web app uses a three-times-median rule for edited ledgers and custom date ranges, with at least five category payments. For the full Isolation Forest and recommendation engine on your data, use the Streamlit app below.

After installing the dependencies, run the following from the repository root with Python 3.12 and Node 22.13 or newer.

```bash
npm ci --prefix web --ignore-scripts
python web/build.py
NODE_PATH="$PWD/web/node_modules" node --test tests/web.test.mjs tests/pdf.test.mjs
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

In PowerShell set `$env:NODE_PATH = (Resolve-Path web/node_modules).Path` before running `node --test tests/web.test.mjs tests/pdf.test.mjs`.

Open [localhost:8000](http://localhost:8000). Pushes to `main` run the Python and JavaScript tests and build the GitHub Pages artifact. Only generated `dist/` files are deployed. The builder checks both CSVs against the seeded demo generator. Never commit personal ledgers to this repository.

The web build includes Onest and JetBrains Mono via Fontsource, Lucide icons, Papa Parse and Mozilla PDF.js. The build copies the PDF.js worker, library and license into the deployed assets.

## Streamlit requirements

- Python 3.10 or newer
- The packages in `requirements.txt`, including pdfplumber for local statement extraction

## Setup

Open a terminal in the folder containing `app.py`. The verified environment uses Python 3.12 on Windows.

```bash
python -m venv .venv
```

Activate the virtual environment:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (cmd): `.venv\Scripts\activate.bat`
- macOS / Linux: `source .venv/bin/activate`

Install the packages:

```bash
pip install -r requirements.txt
```

For the versions tested on Windows with Python 3.12, use `python -m pip install -r requirements.txt -c requirements-windows-py312.txt` in the virtual environment. This selects scikit-learn 1.7.2 and Streamlit 1.69.0.

## Run

```bash
python data/generate_data.py   # (optional) rebuild the sample CSVs - same files every time
python smoke_test.py           # trains every model and checks the outputs (prints the accuracy)
python -m unittest discover -s tests   # forecasting, CSV and Streamlit page tests
streamlit run app.py           # opens the app at http://localhost:8501
```

On Windows without activating the environment you can call it directly, e.g.
`.venv\Scripts\python.exe smoke_test.py` and `.venv\Scripts\streamlit.exe run app.py`.

## Pages

| Page | What it shows |
|---|---|
| Dashboard | Total income, expenses, savings and savings rate; monthly income vs expenses; category breakdown |
| Add Transaction | Type a description and the AI predicts its category live, with confidence; you can override it |
| Import CSV or PDF | Review transactions from CSV files and text-based PDF statements |
| Spending Patterns | Month-over-month change per category, top merchants, weekday vs weekend spending |
| Anomalies | Unusual expenses, each with a plain-English reason ("12.8× what you usually pay at Uber") |
| Forecast | Next month's predicted spend per category next to the actuals, plus an accuracy test |
| Recommendations | 5–8 tips with rupee amounts, the 50/30/20 check and detected subscriptions |
| AI Model | Test accuracy, confusion matrix and mistakes of the categoriser |

## Working with your own data

- In **Add Transaction**, select **Start a personal ledger** to begin without the demo rows. The type limits which categories are offered.
- In **Import CSV or PDF**, review rejected rows, edit predicted categories and decide whether to keep possible duplicates. Rejected rows require an explicit skip. Replacement is the default while only demo data is loaded.
- **Undo last change** reverses one addition, import or reset. The ledger only lasts for the current session. Use **Export ledger CSV** before leaving and upload the file to restore it. Export prefixes descriptions starting with spreadsheet formula characters with an apostrophe.
- If a statement ends mid-month, uncheck the final month in the analysis sidebar. Gaps between months count as zero spending. The Dashboard still shows the entire ledger.
- The forecast excludes unusual payments when fitting each model. Actuals and test targets include every expense. Percentage errors omit zero-spend months.
- The AI Model page compares random holdout accuracy with a five-fold evaluation on merchants absent from training. Both use synthetic data.

## PDF statements

Choose **Import CSV or PDF** and select a PDF up to 5 MB and 100 pages. Try the [synthetic two-page example](web/assets/example-statement.pdf). It contains five transactions, ₹1,22,000 in income and ₹1,579.75 in expenses.

- Use selectable text with a date at the start of each transaction line. The importer recognizes ISO dates and day-first dates such as `31/10/2026`, `31-Oct-2026` and `31 Oct '26`. Descriptions that wrap onto the next lines are joined.
- Use separate debit and credit columns with headers, an amount with a DR/CR or type label, or explicit signs such as `-₹420.50` and `+2,000`. When a statement marks only debits with a minus sign and never uses a plus sign, unsigned amounts are read as credits. Otherwise an unsigned amount is ambiguous and is listed for review.
- Compare the number of entries, directions and amounts with the statement. PDF layouts vary. Wrapped descriptions, unfamiliar columns or unrecognized dates can cause omitted or incorrect entries. Switch to the bank's CSV if the preview disagrees. Image scans need OCR first.
- For a locked PDF, enter its password when prompted. The hosted app reads it inside the tab. Streamlit processes the upload in the running Python app. No external statement parsing service is used.
- Review suggested categories, duplicates and rejected entries, then confirm before importing. Use the ledger menu to undo the last import.

## CSV format for uploads

```
date,description,amount,type,category
2026-10-26,Chai Point - Masala chai and samosa,140,expense,
31/10/2026,Fiverr - Logo design payout,4200,income,Other Income
```

- `date`: `2026-10-31` or `31/10/2026`
- `amount`: a finite, nonzero number (negative values are turned positive)
- `type`: `income` or `expense` (`credit` / `debit` also work)
- `category`: optional. Leave it empty for AI or use a category listed in Add Transaction for that type

The Upload page has a button that downloads an example file in this format.

## Project structure

```
finwise-ai/
├── app.py                  Streamlit app (all pages)
├── ai/
│   ├── categorizer.py      TF-IDF + Logistic Regression on descriptions
│   ├── anomaly.py          Isolation Forest for unusual expenses
│   ├── forecast.py         Linear Regression next-month forecast per category
│   ├── transactions.py     import validation, duplicate checks and CSV export
│   └── recommender.py      spending analysis + personalised savings tips
├── data/
│   ├── generate_data.py    deterministic sample-data generator (seed 42)
│   ├── transactions.csv    435 demo transactions, May–Oct 2026
│   └── training_data.csv   720 labelled descriptions for the categoriser
├── tests/                  regression tests and Streamlit AppTest flows
├── smoke_test.py           end-to-end checks of every AI module
├── requirements.txt
├── README.md
└── REPORT.md               project report
```

Random seeds are fixed. Model scores can vary with package versions.
