"""Build the public app with the project's synthetic ledger and fitted text classifier."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
sys.path.insert(0, str(ROOT))

from ai.anomaly import detect_anomalies
from ai.categorizer import train_categorizer, unseen_merchant_scores
from ai.forecast import backtest
from ai.transactions import CATEGORIES, NEEDS, prepare_transactions
from data.generate_data import build_transactions, build_training_data


def model_data():
    # Fail closed if either CSV was replaced with a personal ledger.
    for name, generate in (("transactions", build_transactions), ("training_data", build_training_data)):
        if (ROOT / "data" / f"{name}.csv").read_text("utf-8") != generate().to_csv(index=False, lineterminator="\n"):
            raise ValueError(f"Only the bundled synthetic {name} may be published.")
    data = prepare_transactions(build_transactions())
    fit = train_categorizer()
    vector, model = fit["model"].steps
    vector, model = vector[1], model[1]
    scored = detect_anomalies(data)
    tests = backtest(data)
    data["date"] = data["date"].dt.strftime("%Y-%m-%d")
    def numbers(a):
        return np.round(a, 7).tolist()
    return {
        "sample": data.to_dict("records"), "categories": CATEGORIES, "needs": NEEDS,
        "flags": scored.index[scored["is_anomaly"]].tolist(),
        "test": tests.round(2).to_dict("records"),
        "classifier": {
            "vocab": {key: int(value) for key, value in vector.vocabulary_.items()},
            "idf": numbers(vector.idf_), "coeff": numbers(model.coef_),
            "intercept": numbers(model.intercept_), "labels": model.classes_.tolist(),
            "accuracy": fit["accuracy"], "grouped": float(unseen_merchant_scores().mean()),
            "confusion": fit["confusion"].tolist(), "testCount": fit["n_test"]
        },
    }


if __name__ == "__main__":
    out = ROOT / "dist"
    out.mkdir(exist_ok=True)
    payload = model_data()
    for name in ("index.html", "main.css", "app.mjs", "ledger.mjs", "pdf.mjs", "mark.svg"):
        shutil.copyfile(WEB / name, out / name)
    shutil.copytree(WEB / "assets", out / "assets", dirs_exist_ok=True)
    library = WEB / "node_modules" / "pdfjs-dist"
    if not library.is_dir():
        raise SystemExit("Run npm ci --prefix web --ignore-scripts before building.")
    destination = out / "assets" / "pdfjs"
    destination.mkdir(exist_ok=True)
    for name in ("pdf.min.mjs", "pdf.worker.min.mjs"):
        shutil.copyfile(library / "legacy" / "build" / name, destination / name)
    shutil.copyfile(library / "LICENSE", destination / "LICENSE.txt")
    (out / "model.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), "utf-8")
    print("Built FinWise with", len(payload["sample"]), "sample transactions.")
