"""Read selectable statement text. Preserve column positions to distinguish debits from credits."""

from datetime import datetime
from io import BytesIO
import re

import pandas as pd
import pdfplumber
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfplumber.utils.exceptions import PdfminerException

DATE = re.compile(r"^(?:\d{4}-\d\d-\d\d|\d{1,2}[-/. ](?:\d{1,2}|[a-z]{3})[-/. ]['’]?\d{2,4})(?=\s|$)", re.I)
# The sign may come before or after the currency: -₹360 and ₹-360.
NUMBER = re.compile(r"([+-]?)(?:₹|INR|Rs\.?)?([+-]?(?:\d+|\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+)(?:\.\d{1,2})?)", re.I)
KIND = re.compile(r"(dr|cr|debit|credit|income|expense)\.?", re.I)
SKIP = re.compile(r"(?:₹|INR|Rs\.?|[-–—]+)", re.I)
RANGE = re.compile(r"^(?:[-–—]|to)\s+", re.I)
REFERENCE = re.compile(r"\d{10,}")
BALANCE = re.compile(r"^(?:(?:opening|closing|starting|ending)\s+(?:balance|bal)|brought forward|carried forward)\b", re.I)


class PasswordRequired(ValueError):
    """Request the user's PDF password without retaining the PDF in a cache."""


def _date(value):
    if re.match(r"^\d{4}-", value):
        return value
    day, month, year = re.split(r"[-/. ]", re.sub(r"['’]", "", value))
    if month.isalpha():
        month = str(datetime.strptime(month, "%b").month)
    if len(year) == 2:
        year = "20" + year
    return f"{year}-{month.zfill(2)}-{day.zfill(2)}"


def _lines(page):
    lines = []
    for w in sorted(page.extract_words(x_tolerance=2), key=lambda item: item["top"]):
        if not lines or w["top"] - lines[-1][0]["top"] > 3:
            lines.append([])
        lines[-1].append(w)
    for line in lines:
        yield [(w["text"], (w["x0"] + w["x1"]) / 2, w["top"], w["x1"])
               for w in sorted(line, key=lambda w: w["x0"])]


def _columns(line):
    if not any(text.lower() == "date" for text, *_ in line):
        return None
    patterns = {
        "debit": r"(?:debits?|withdrawals?|paid-out|dr)\b",
        "credit": r"(?:credits?|deposits?|paid-in|cr)\b",
        "balance": r"(?:balance|bal)\b",
        "amount": r"(?:amount|amt)\b",
        "type": r"(?:type|dr/cr|cr/dr)$",
        "category": r"category$",
    }
    return {key: x for key, pattern in patterns.items()
            for text, x, *_ in line if re.match(pattern, text, re.I)}


def _amount(text):
    match = NUMBER.fullmatch(text)
    return (match[1] + match[2]).replace(",", "") if match else None


def _payment(tokens, header):
    if "debit" in header and "credit" in header and "type" not in header:
        d, c = header["debit"], header["credit"]
        names = [key for key in ("debit", "credit", "balance") if key in header]
        payments, stop = [], None
        for word in tokens:
            text, x, *_ = word
            if x < min(d, c) - abs(d-c)*0.43:
                continue
            key = min(names, key=lambda name: abs(x-header[name]))
            if key == "balance":
                continue
            value = _amount(text)
            if value is None:
                raise ValueError("Unreadable debit or credit")
            stop = stop or word
            if float(value) != 0:
                payments.append((value, key))
        if len(payments) != 1:
            raise ValueError("Expected one debit or credit")
        return stop, payments[0][0], payments[0][1], ""

    if "balance" in header and "amount" in header:
        edge = (header["balance"] + max(header["amount"], header.get("type", 0))) / 2
        tokens = [w for w in tokens if w[1] <= edge]
    for i in range(len(tokens)-1, 0, -1):
        text = tokens[i][0]
        attached = re.fullmatch(r"(.+?)(dr|cr)\.?", text, re.I)
        if attached and _amount(attached[1]):
            return tokens[i], _amount(attached[1]), attached[2], ""
        kind = KIND.fullmatch(text)
        if not kind:
            continue
        before = _amount(tokens[i-1][0])
        after = _amount(tokens[i+1][0]) if i+1 < len(tokens) else None
        if not before and not after:
            continue
        type_first = "type" in header and header["type"] < header.get("amount", 0)
        use_after = after and (not before or type_first)
        tail = " ".join(t for t, *_ in tokens[i+(2 if use_after else 1):])
        category = tail if header.get("category") else ""
        return tokens[i if use_after else i-1], after if use_after else before, kind[1], category

    # Signed amounts carry their direction. An unsigned one is decided
    # later from the rest of the statement (see _resolve).
    value = _amount(tokens[-1][0]) if tokens else None
    if not value:
        raise ValueError("Missing debit or credit direction")
    return tokens[-1], value, {"-": "expense", "+": "income"}.get(value[0], "unsigned"), ""


def _read_pages(doc):
    if len(doc.pages) > 100:
        raise ValueError("Choose a statement with at most 100 pages.")
    entries, header = [], {}
    for page in doc.pages:
        count = len(entries)
        lines = list(_lines(page))
        last = None  # the transaction whose description may wrap onto the next lines
        for i, line in enumerate(lines, 1):
            text = " ".join(t for t, *_ in line)
            match = DATE.match(text)
            if not match:
                columns = _columns(line)
                wrapped = (columns is None and last and line[0][2] - last["top"] <= 14
                           and last["lines"] < 3 and all(x < last["limit"] for _, x, *_ in line))
                if wrapped:
                    words = [w for w in line if not REFERENCE.fullmatch(w[0])]
                    last["pieces"].append(dict(text=" ".join(w[0] for w in words), after=last["right"]))
                    last["right"] = max(w[3] for w in words)
                    last["top"], last["lines"] = line[0][2], last["lines"] + 1
                else:
                    last = None
                if columns is not None:
                    header = columns
                continue
            last = None
            rest = text[match.end():].strip()
            # A period such as "01 Dec '26 - 22 Dec '26" is not a transaction.
            if BALANCE.match(rest) or (RANGE.match(rest) and DATE.match(RANGE.sub("", rest))):
                continue
            cells = line[len(match[0].split()):]
            tokens = [w for w in cells if not SKIP.fullmatch(w[0])]
            where = f"Page {page.page_number}, line {i}"
            try:
                stop, amount, kind, category = _payment(tokens, header)
            except ValueError as error:
                entries.append(dict(page=page.page_number, error=f"{where} · {error}"))
                continue
            desc = cells[:cells.index(stop)]
            while desc and SKIP.fullmatch(desc[-1][0]):
                desc.pop()
            desc = [w for w in desc if not REFERENCE.fullmatch(w[0])]
            row = dict(date=_date(match[0]), description=" ".join(w[0] for w in desc),
                       amount=amount, type=kind, category=category)
            entry = dict(page=page.page_number, row=row, where=where, pieces=[],
                         sign=amount[0] if kind != "unsigned" and amount[0] in "+-" else None)
            entries.append(entry)
            last = dict(row=row, top=line[0][2], lines=0, limit=stop[1], pieces=entry["pieces"],
                        right=max((w[3] for w in desc), default=0))
        if len(entries) == count:
            entries.append(dict(page=page.page_number, blank="text" if lines else "none"))
        page.close()
    rows, issues = _resolve(entries)
    if not rows:
        raise ValueError("No readable transactions found. Use a text PDF with dates and debit/credit "
                         "amounts, or import CSV. Scans need OCR. " + " ".join(issues[:2]))
    return pd.DataFrame(rows), issues


def _resolve(entries):
    """Many statements mark only debits with a minus sign. If this one has minus signs and never
    a plus, an unsigned amount is a credit; otherwise it is reported instead of guessed. A page
    without transactions is reported when it has no text (a scan) or sits between pages with
    transactions. Cover and summary pages are not.

    Wrapped descriptions: when every wrapped line ends at the same width, the statement cuts
    text mid-word ("Pho" / "nePe"), so the pieces join without a space. Ragged line ends mean
    wrapping between words."""
    edges = [piece["after"] for e in entries for piece in e.get("pieces", [])]
    widest = max(edges, default=0)
    glue = "" if len(edges) >= 3 and sum(widest - e <= 6 for e in edges) >= 0.8 * len(edges) else " "
    signs = {e.get("sign") for e in entries}
    unsigned_is_credit = "-" in signs and "+" not in signs
    pages = [e["page"] for e in entries if "row" in e]
    first, last = (min(pages), max(pages)) if pages else (0, 0)
    rows, issues = [], []
    for e in entries:
        if e.get("blank") == "text":
            if first < e["page"] < last:
                issues.append(f"Page {e['page']} · No readable transactions")
        elif e.get("blank") == "none":
            issues.append(f"Page {e['page']} · No text found. Scanned pages need OCR")
        elif "error" in e:
            issues.append(e["error"])
        elif e["row"]["type"] == "unsigned" and not unsigned_is_credit:
            issues.append(f"{e['where']} · Missing debit or credit direction")
        else:
            e["row"]["description"] += "".join(glue + piece["text"] for piece in e["pieces"])
            if e["row"]["type"] == "unsigned":
                e["row"]["type"] = "income"
            rows.append(e["row"])
    return rows, issues


def read_statement(content, password=""):
    if len(content) > 5_000_000:
        raise ValueError("Choose a PDF under 5 MB.")
    if b"%PDF-" not in content[:1024]:
        raise ValueError("Not a PDF document.")
    try:
        with pdfplumber.open(BytesIO(content), password=password, unicode_norm="NFKC") as doc:
            return _read_pages(doc)
    except PdfminerException as error:
        if isinstance(error.__context__, PDFPasswordIncorrect) or any(
                isinstance(arg, PDFPasswordIncorrect) for arg in error.args):
            raise PasswordRequired("Enter the correct PDF password to continue.") from None
        raise ValueError("Could not open this document. Try a fresh copy or a CSV.") from None
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("Could not extract transactions from this PDF.") from error
