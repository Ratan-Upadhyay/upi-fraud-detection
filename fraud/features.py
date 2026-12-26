"""Features of one payment, built only from what happened before it.

`add_features` works on a whole table (training). `History` keeps the past of every user in
memory and gives the same numbers for one live payment (API). A test checks that both agree.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd

FEATURES = [
    "amount",
    "amount_vs_usual",
    "first_time_payee",
    "payee_age_days",
    "min_since_last",
    "n_last_30min",
    "night",
    "collect",
    "new_device",
]
NIGHT_HOURS = {22, 23, 0, 1, 2, 3, 4}
WINDOW = timedelta(minutes=30)
MAX_GAP = 1440.0  # minutes; longer gaps, and first payments, count as one day
MIN_HISTORY = 3  # payments needed before "usual amount" means something


def add_features(payments: pd.DataFrame) -> pd.DataFrame:
    d = payments.sort_values(["time", "txn_id"]).copy()
    by_user = d.groupby("user")

    past_sum = by_user["amount"].cumsum() - d["amount"]
    past_n = by_user.cumcount()
    d["amount_vs_usual"] = d["amount"] / (past_sum / past_n).where(past_n >= MIN_HISTORY)
    d["first_time_payee"] = (d.groupby(["user", "payee"]).cumcount() == 0).astype(int)
    gap = by_user["time"].diff().dt.total_seconds() / 60
    d["min_since_last"] = gap.clip(upper=MAX_GAP).fillna(MAX_GAP)
    d["night"] = d["time"].dt.hour.isin(NIGHT_HOURS).astype(int)
    d["collect"] = (d["type"] == "Collect request").astype(int)

    s = d.sort_values(["user", "time", "txn_id"])
    s["n_last_30min"] = s.groupby("user").rolling("30min", on="time")["amount"].count().to_numpy()
    d["n_last_30min"] = s["n_last_30min"]  # the index puts each value back on its row
    return d


@dataclass
class _User:
    total: float = 0.0
    count: int = 0
    payees: set = field(default_factory=set)
    last: datetime | None = None
    recent: deque = field(default_factory=deque)


class History:
    """The past of every user. In production this would live in a store such as Redis."""

    def __init__(self):
        self._users = defaultdict(_User)

    def last_time(self, user: str) -> datetime | None:
        return self._users[user].last if user in self._users else None

    def features(self, p: dict) -> dict:
        u = self._users[p["user"]] if p["user"] in self._users else _User()
        gap = (p["time"] - u.last).total_seconds() / 60 if u.last else MAX_GAP
        usual = u.total / u.count if u.count >= MIN_HISTORY else None
        return {
            "amount": p["amount"],
            "amount_vs_usual": p["amount"] / usual if usual else float("nan"),
            "first_time_payee": int(p["payee"] not in u.payees),
            "payee_age_days": p["payee_age_days"],
            "min_since_last": min(gap, MAX_GAP),
            "n_last_30min": 1 + sum(t > p["time"] - WINDOW for t in u.recent),
            "night": int(p["time"].hour in NIGHT_HOURS),
            "collect": int(p["type"] == "Collect request"),
            "new_device": int(p["new_device"]),
        }

    def record(self, p: dict) -> None:
        u = self._users[p["user"]]
        u.total += p["amount"]
        u.count += 1
        u.payees.add(p["payee"])
        u.last = p["time"]
        u.recent.append(p["time"])
        while u.recent[0] <= p["time"] - WINDOW:
            u.recent.popleft()

    @classmethod
    def from_table(cls, payments: pd.DataFrame) -> "History":
        h = cls()
        for p in payments.sort_values(["time", "txn_id"]).to_dict("records"):
            h.record(p)
        return h
