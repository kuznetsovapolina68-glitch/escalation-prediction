"""Подготовка выгрузки компании-партнёра к эксперименту.

Вход — dialogs_v2_clean.csv (выгрузка компании после чистки clean_dialogs.py:
добавлены флаги dup_of и quick_restart). Выход — CSV в формате docs/data_format.md.

Запуск из корня:
    python scripts/prepare_export.py ~/Downloads/dialogs_v2_clean.csv data/dialogs.csv

Что исключается и почему:
  - dup_of — диалог полностью повторяет более ранний диалог того же клиента;
  - quick_restart — диалог начат < 60 с после предыдущего диалога клиента.
  Оба случая — двойное открытие чата, а не новое обращение. Если их оставить,
  предыдущий диалог получит метку «повторное обращение за 7 дней» (y = 1) ложно.
"""
import sys

import pandas as pd

COLUMNS = ["dialog_id", "client_id", "started_at", "turn", "role", "text", "intent", "operator_action"]


def main(src: str, dst: str) -> None:
    df = pd.read_csv(src, dtype=str, keep_default_na=False)
    dup = df["dup_of"] != ""
    restart = df["quick_restart"].str.lower() == "true"
    keep = ~(dup | restart)
    n = df.groupby("dialog_id").first()
    print(f"диалогов {len(n)}: дубли {(n.dup_of != '').sum()}, "
          f"быстрые перезапуски {(n.quick_restart.str.lower() == 'true').sum()}, "
          f"остаётся {df.loc[keep, 'dialog_id'].nunique()}")
    df.loc[keep, COLUMNS].to_csv(dst, index=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/prepare_export.py dialogs_v2_clean.csv data/dialogs.csv")
    main(sys.argv[1], sys.argv[2])
