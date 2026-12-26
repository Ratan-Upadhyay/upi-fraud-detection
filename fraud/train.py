"""Train the model, choose the two limits, test on June. Run: python -m fraud.train"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from xgboost import XGBClassifier

from fraud.features import FEATURES, add_features

DATA = "data/upi_payments.csv"
VALID_FROM, TEST_FROM = "2026-05-16", "2026-06-01"
ALERTS_PER_DAY = 20  # what the fraud team can review
HOLDS_PER_DAY = 4  # the riskiest of these wait for a person


def load() -> pd.DataFrame:
    return pd.read_csv(DATA, parse_dates=["time"])


def split(f: pd.DataFrame):
    return (
        f[f["time"] < VALID_FROM],
        f[(f["time"] >= VALID_FROM) & (f["time"] < TEST_FROM)],
        f[f["time"] >= TEST_FROM],
    )


def n_days(part: pd.DataFrame) -> int:
    return part["time"].dt.date.nunique()


def rule_score(d: pd.DataFrame) -> pd.Series:
    """The baseline: one point for every warning sign."""
    return (
        (d["payee_age_days"] < 45).astype(int)
        + d["first_time_payee"]
        + (d["amount_vs_usual"] > 3).astype(int)
        + d["new_device"]
        + d["collect"]
    )


def report(part: pd.DataFrame, score: pd.Series) -> dict:
    """Quality of the riskiest payments that fit into the daily alert budget."""
    top = part.loc[
        score.sort_values(ascending=False, kind="stable").index[: ALERTS_PER_DAY * n_days(part)]
    ]
    fraud = part["is_fraud"]
    return {
        "pr_auc": round(average_precision_score(fraud, score), 3),
        "fraud_found_%": round(100 * top["is_fraud"].sum() / fraud.sum(), 1),
        "fraud_amount_found_%": round(
            100 * (top["amount"] * top["is_fraud"]).sum() / (part["amount"] * fraud).sum(), 1
        ),
        "fraud_per_100_alerts": round(100 * top["is_fraud"].mean(), 1),
    }


def draw(test: pd.DataFrame, scores: dict[str, pd.Series]) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for (name, s), color in zip(scores.items(), ["#c3c8d4", "#f2a600", "#257de0"]):
        p, r, _ = precision_recall_curve(test["is_fraud"], s)
        ax.plot(r * 100, p * 100, label=name, color=color, linewidth=2.4)
    ax.set_title("The model finds more fraud with fewer false alarms", loc="left", weight="bold")
    ax.set(xlabel="Fraud found (%)", ylabel="Alerts that are fraud (%)", ylim=(0, 102))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("images/precision_recall.png", dpi=150)


def main():
    train, valid, test = split(add_features(load()))
    model = XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        min_child_weight=3,
        random_state=42,
    )
    model.fit(train[FEATURES], train["is_fraud"])

    def risk(part):
        return pd.Series(model.predict_proba(part[FEATURES])[:, 1], index=part.index)

    # The limits come from the validation weeks, so June stays untouched
    ranked = risk(valid).sort_values(ascending=False)
    limits = {
        "ask": float(ranked.iloc[ALERTS_PER_DAY * n_days(valid) - 1]),
        "hold": float(ranked.iloc[HOLDS_PER_DAY * n_days(valid) - 1]),
    }

    s = risk(test)
    scores = {"Largest amounts": test["amount"], "Simple rules": rule_score(test), "XGBoost": s}
    table = pd.DataFrame({k: report(test, v) for k, v in scores.items()}).T
    print(f"train {len(train):,}  validation {len(valid):,}  test {len(test):,} payments\n")
    print(table.to_string(), "\n")

    level = pd.cut(s, [-1, limits["ask"], limits["hold"], 2], right=False)
    level = level.cat.rename_categories(["allow", "ask", "hold"])
    decisions = test.groupby(level, observed=False)["is_fraud"].agg(payments="size", fraud="sum")
    decisions["per_day"] = (decisions["payments"] / n_days(test)).round(1)
    print(decisions.to_string())

    Path("model").mkdir(exist_ok=True)
    Path("images").mkdir(exist_ok=True)
    model.save_model("model/fraud.json")
    Path("model/limits.json").write_text(json.dumps(limits))
    draw(test, scores)


if __name__ == "__main__":
    main()
