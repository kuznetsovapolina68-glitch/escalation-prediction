"""Прикладная часть: какую долю ответов операторов бот мог бы взять на себя.

Ответы операторов группируются в семейства шаблонов (по началу текста), семейства —
в три категории:
  - «общий ответ» — одинаковый текст для всех (срок вывода, просьба прислать чек или ID):
    сценарный бот может отправить его сам;
  - «ответ по данным клиента» — текст тоже шаблонный, но зависит от состояния платежа или
    аккаунта (статус вывода, лишняя выплата, ограничения): бот сможет, если у него будет
    доступ к платёжной системе;
  - «свободный ответ» — нешаблонный ответ оператора (operator_reply_kind = free).
Отнесение семейств к категориям — экспертное, его стоит проверить по смыслу шаблонов.

Вход — выгрузка после scripts/clean_export.py (нужны message_at и operator_reply_kind);
исключаются те же дубли и перезапуски, что в scripts/prepare_export.py.
Запуск из корня:
    PYTHONPATH=. python scripts/automation_potential.py dialogs_clean.csv --out reports/automation \
        --pool-chats N_ПУЛА --sample-chats N_ВЫБОРКИ
  --pool-chats и --sample-chats (чатов в пуле компании и у клиентов выборки, включая пустые;
  берутся из описания выгрузки) нужны только для оценки на весь пул; без них она пропускается.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GENERIC, STATUS, FREE, OTHER = ("Общий ответ: бот может сам", "Ответ по данным клиента: бот + доступ к платежам",
                                "Свободный ответ оператора", "Прочие шаблоны")
FAMILIES = [  # (название, шаблон начала текста, категория)
    ("Вывод в обработке, регламент 7 дней", r"ваш вывод в процессе обработки", STATUS),
    ("Вывод обычно за 72 часа, ожидайте", r"как правило, вывод средств", GENERIC),
    ("Лишняя выплата будет удержана", r"выплачена лишняя сумма", STATUS),
    ("С нашей стороны ограничений нет", r"никаких ограничений не накладывалось", STATUS),
    ("Укажите ID пользователя и транзакции", r"уточните информацию для проверки", GENERIC),
    ("Ошибочное зачисление будет удержано", r"ошибочно зачислены средства", STATUS),
    ("Отправьте подтверждение перевода", r"отправьте подтверждение перевода", GENERIC),
    ("Нет реквизитов — попробуйте позже", r"подходящие для вас реквизиты не найдены", GENERIC),
    ("Чек не прислан вовремя / платёж отменён", r"не предоставили чек|сами отменили пополнение", STATUS),
]
COLORS = {GENERIC: "#257de0", STATUS: "#f47230", FREE: "#00b894", OTHER: "#9c9c9c"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def family(text, kind):
    t = text.lower()
    for name, pattern, cat in FAMILIES:
        if re.search(pattern, t):
            return name, cat
    return ("Свободный ответ", FREE) if kind == "free" else ("Прочие шаблоны", OTHER)


def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw_replies = int((df["role"] == "operator").sum())
    keep = (df["dup_of"] == "") & (df["quick_restart"].str.lower() != "true")
    df = df[keep].copy()
    df["t"] = pd.to_datetime(df["message_at"], format="ISO8601", utc=True)
    df["turn"] = df["turn"].astype(int)
    df = df.sort_values(["dialog_id", "turn"])
    # ожидание = время от последней реплики клиента до ответа оператора
    last_client = df["t"].where(df["role"] == "client").groupby(df["dialog_id"]).ffill()
    df["wait_min"] = (df["t"] - last_client).dt.total_seconds() / 60
    return df, raw_replies


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--out", default="reports/automation")
    ap.add_argument("--pool-chats", type=int, help="чатов поддержки в пуле компании за период")
    ap.add_argument("--sample-chats", type=int, help="чатов у клиентов выборки, включая пустые")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, raw_replies = load(a.data)
    op = df[df["role"] == "operator"].copy()
    op[["family", "category"]] = [family(t, k) for t, k in zip(op["text"], op["operator_reply_kind"])]
    fam = (op.groupby(["family", "category"])
             .agg(replies=("text", "size"), dialogs=("dialog_id", "nunique"), wait_median_min=("wait_min", "median"))
             .reset_index().sort_values("replies", ascending=False))
    fam["share"] = fam["replies"] / len(op)
    cat = op.groupby("category").agg(replies=("text", "size"), wait_median_min=("wait_min", "median"))
    cat["share"] = cat["replies"] / len(op)

    # диалоги, где все ответы оператора — общие шаблоны: их целиком мог закрыть бот
    per_dialog = op.groupby("dialog_id")["category"].agg(lambda c: set(c))
    only_generic = per_dialog.map(lambda c: c == {GENERIC})
    generic_or_status = per_dialog.map(lambda c: c <= {GENERIC, STATUS})
    months = df["t"].dt.tz_localize(None).dt.to_period("M").nunique()
    result = {
        "operator_replies": len(op), "dialogs_with_operator": int(per_dialog.size),
        "share_by_category": cat["share"].round(3).to_dict(),
        "wait_median_min_by_category": cat["wait_median_min"].round(1).to_dict(),
        "dialogs_only_generic": float(only_generic.mean()),
        "dialogs_generic_or_status": float(generic_or_status.mean()),
        "replies_per_month_sample": round(len(op) / months, 1),
    }
    if a.pool_chats and a.sample_chats:
        scale = a.pool_chats / a.sample_chats
        share = cat["share"]
        result["pool_estimate_per_year"] = {
            "operator_replies": round(raw_replies * scale),
            "generic": round(raw_replies * scale * share.get(GENERIC, 0)),
            "generic_or_status": round(raw_replies * scale * (share.get(GENERIC, 0) + share.get(STATUS, 0))),
            "assumption": "доля ответов операторов на чат в пуле такая же, как в выборке; масштаб = чаты пула / чаты выборки",
        }
    fam.round(3).to_csv(out / "families.csv", index=False)
    (out / "automation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    # график: доля ответов операторов по семействам, цвет — категория
    top = fam.head(11).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(top))
    ax.barh(y, top["share"] * 100, 0.66, color=[COLORS[c] for c in top["category"]])
    for yi, s, w in zip(y, top["share"] * 100, top["wait_median_min"]):
        ax.text(s + 0.6, yi, f"{s:.1f} %  · ждали {w:.0f} мин", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, top["family"], fontsize=9)
    ax.set_xlim(0, top["share"].max() * 100 * 1.35)
    ax.set_xlabel("% всех ответов операторов")
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c]) for c in (GENERIC, STATUS, FREE, OTHER)]
    ax.legend(handles, [GENERIC, STATUS, FREE, OTHER], loc="lower right", fontsize=8, frameon=False)
    ax.set_title(f"Что отвечают операторы (n = {len(op)}; медиана ожидания клиента)", loc="left", fontsize=12)
    fig.savefig(out / "automation_potential.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(fam.round(3).to_string(index=False))
    print(json.dumps(result, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
