"""Загрузка реплик, проверка формата и маскировка персональных данных."""
import re

import pandas as pd

REQUIRED = ["dialog_id", "client_id", "started_at", "turn", "role", "text"]
ROLES = {"client", "bot", "operator"}

# Порядок важен: длинные числовые шаблоны раньше коротких.
PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<EMAIL>"),
    (re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)"), "<CARD>"),
    (re.compile(r"(?<!\d)(?:\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)"), "<PHONE>"),
    (re.compile(r"(?<!\d)\d{6,}(?!\d)"), "<NUMBER>"),
]


def mask_pii(text: str) -> str:
    """Маскирует почту, карты, телефоны и длинные номера. Имена и адреса НЕ распознаёт."""
    for pattern, tag in PII:
        text = pattern.sub(tag, text)
    return text


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Нет обязательных столбцов: {missing}")
    df = df.copy()
    df["started_at"] = pd.to_datetime(df["started_at"])
    unknown = set(df["role"].unique()) - ROLES
    if unknown:
        raise ValueError(f"Неизвестные роли: {unknown}; допустимы {sorted(ROLES)}")
    if df.duplicated(["dialog_id", "turn"]).any():
        raise ValueError("Повторяются пары dialog_id + turn")
    df["text"] = df["text"].fillna("").astype(str).map(mask_pii)
    return df.sort_values(["started_at", "dialog_id", "turn"]).reset_index(drop=True)


def load(path: str) -> pd.DataFrame:
    return prepare(pd.read_csv(path))
