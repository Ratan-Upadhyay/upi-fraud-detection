import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud.api import app
from fraud.features import FEATURES, History, add_features
from fraud.train import load

RISKY = {
    "user": "U381",
    "payee": "NEW-1",
    "amount": 9500,
    "type": "Collect request",
    "payee_age_days": 6,
    "new_device": True,
    "time": "2026-07-02T23:30:00",
}


@pytest.fixture(scope="module")
def payments():
    return load()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_features_do_not_see_the_future(payments):
    full = add_features(payments)
    cut = add_features(payments.iloc[:15_000])
    pd.testing.assert_frame_equal(cut[FEATURES], full.iloc[:15_000][FEATURES])


def test_live_features_match_training_features(payments):
    table = add_features(payments)
    history = History()
    for p, (_, row) in zip(table.to_dict("records"), table.iterrows()):
        live = history.features(p)
        for name in FEATURES:
            same_nan = math.isnan(live[name]) and pd.isna(row[name])
            assert same_nan or live[name] == pytest.approx(row[name]), (p["txn_id"], name)
        history.record(p)


def test_risky_payment_is_stopped_and_explained(client):
    r = client.post("/score", json=RISKY).json()
    assert r["decision"] in ("ask", "hold")
    assert r["reasons"]


def test_normal_payment_passes(client):
    normal = RISKY | {"type": "Merchant", "amount": 120, "payee_age_days": 900, "new_device": False}
    r = client.post(
        "/score", json=normal | {"payee": "M1015", "time": "2026-07-02T13:00:00"}
    ).json()
    assert r == {"risk": r["risk"], "decision": "allow", "reasons": []}


def test_recorded_payment_changes_the_history(client):
    p = RISKY | {"user": "BRAND-NEW", "payee": "X"}
    assert client.post("/payments", json=p).status_code == 201
    earlier = p | {"time": "2026-07-01T10:00:00"}
    assert client.post("/score", json=earlier).status_code == 409


@pytest.mark.parametrize("bad", [{"amount": -5}, {"type": "Cash"}, {"payee_age_days": -1}])
def test_bad_input_is_refused(client, bad):
    assert client.post("/score", json=RISKY | bad).status_code == 422
