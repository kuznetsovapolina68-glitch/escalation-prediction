"""Разделение по времени: Q1–Q2 обучение, Q3 валидация, Q4 тест."""
import pandas as pd


def temporal_split(steps: pd.DataFrame) -> dict:
    """test — клиенты, которых не было в обучении и валидации (основной тест).
    test_full — весь Q4: нужен для H4, потому что у новых клиентов почти нет истории."""
    t = steps["started_at"]
    start, span = t.min(), t.max() - t.min()
    q = ((t - start) / span * 4).clip(upper=3.999).astype(int)
    train, full = steps[q <= 1], steps[q == 3]
    valid = steps[(q == 2) & ~steps["client_id"].isin(train["client_id"])]
    seen = set(train["client_id"]) | set(steps.loc[q == 2, "client_id"])
    parts = {"train": train, "valid": valid, "test": full[~full["client_id"].isin(seen)], "test_full": full}
    for name, part in parts.items():
        if part["y"].nunique() < 2:
            raise ValueError(f"В части {name} меньше двух классов: данных недостаточно")
    return parts
