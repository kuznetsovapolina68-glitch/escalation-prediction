"""Целевая переменная «необходимая эскалация»: строится по исходу диалога."""
import numpy as np
import pandas as pd


def dialog_table(turns: pd.DataFrame) -> pd.DataFrame:
    """Одна строка на диалог. Передача = в диалоге появился оператор."""
    g = turns.groupby("dialog_id", sort=False)
    d = g.agg(client_id=("client_id", "first"), started_at=("started_at", "first"))
    d["handoff"] = g["role"].agg(lambda r: (r == "operator").any())
    for col in ("intent", "operator_action"):
        if col in turns:
            d[col] = g[col].first()
    return d.sort_values("started_at")


def label_dialogs(d: pd.DataFrame, window_days: int = 7) -> pd.DataFrame:
    """operator_action: 'beyond_bot' (действие, недоступное боту) или 'template'.

    y = NaN, если исход ещё не наблюдаем (конец периода) или действие неизвестно.
    """
    for col in ("intent", "operator_action"):
        if col not in d:
            raise ValueError(f"Для построения метки нужен столбец {col}")
    d = d.copy()
    window = pd.Timedelta(days=window_days)
    nxt = d.groupby(["client_id", "intent"])["started_at"].shift(-1)
    returned = (nxt - d["started_at"]) <= window
    observed = d["started_at"] + window <= d["started_at"].max()
    y = np.where(returned, 1.0, np.where(observed, 0.0, np.nan))
    action = d["operator_action"].map({"beyond_bot": 1.0, "template": 0.0})
    d["y"] = np.where(d["handoff"], action, y)
    return d
