"""Score a payment before the money leaves. Run: uvicorn fraud.api:app"""

import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, NaiveDatetime

from fraud.features import FEATURES, History
from fraud.train import load

# Text of a reason, and when it is true for a payment
REASONS = {
    "amount": ("high amount", lambda v: v >= 2_000),
    "amount_vs_usual": ("much more than this user usually pays", lambda v: v > 1.5),
    "first_time_payee": ("first payment to this account", lambda v: v == 1),
    "payee_age_days": ("the receiving account is new", lambda v: v < 90),
    "min_since_last": ("very soon after the last payment", lambda v: v < 30),
    "n_last_30min": ("several payments within 30 minutes", lambda v: v > 1),
    "night": ("late at night", lambda v: v == 1),
    "collect": ("collect request", lambda v: v == 1),
    "new_device": ("new device", lambda v: v == 1),
}
state = {}


class Payment(BaseModel):
    user: str = Field(min_length=1, max_length=40)
    payee: str = Field(min_length=1, max_length=40)
    amount: float = Field(gt=0, le=1_000_000)
    type: Literal["Person", "Merchant", "Collect request"]
    payee_age_days: int = Field(ge=0)
    new_device: bool = False
    time: NaiveDatetime = Field(default_factory=datetime.now, description="Local time, no zone")


class Result(BaseModel):
    risk: float
    decision: Literal["allow", "ask", "hold"]
    reasons: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = xgb.Booster()
    model.load_model("model/fraud.json")
    state.update(
        model=model,
        limits=json.loads(Path("model/limits.json").read_text()),
        history=History.from_table(load()),
    )
    yield
    state.clear()


app = FastAPI(title="UPI fraud check", lifespan=lifespan)


def check_order(p: Payment) -> None:
    last = state["history"].last_time(p.user)
    if last and p.time < last:
        raise HTTPException(409, f"This user already has a later payment, at {last}")


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).with_name("demo.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(p: Payment) -> Result:
    check_order(p)
    values = state["history"].features(p.model_dump())
    row = xgb.DMatrix(pd.DataFrame([values])[FEATURES])
    risk = float(state["model"].predict(row)[0])
    limits = state["limits"]
    decision = "hold" if risk >= limits["hold"] else "ask" if risk >= limits["ask"] else "allow"
    # Contribution of every feature to this one score (the last value is the average)
    parts = pd.Series(state["model"].predict(row, pred_contribs=True)[0][:-1], index=FEATURES)
    reasons = []
    if decision != "allow":
        ranked = parts[parts > 0].sort_values(ascending=False).index
        reasons = [REASONS[f][0] for f in ranked if REASONS[f][1](values[f])][:3]
    return Result(risk=round(risk, 4), decision=decision, reasons=reasons)


@app.post("/payments", status_code=201)
def record(p: Payment):
    """Call this when a payment went through, so that it becomes part of the history."""
    check_order(p)
    state["history"].record(p.model_dump())
    return {"recorded": True}
