"""Описательная статистика выгрузки диалогов поддержки: таблицы и графики.

Вход — dialogs_clean.csv (после scripts/clean_export.py). В результаты попадают
только агрегаты, без текстов реплик.

Запуск из корня:
    python scripts/describe_export.py dialogs_clean.csv reports/descriptive

Что считается «рабочей выборкой» (задаётся в main):
  - без диалогов-дублей (dup_of пусто);
  - диалоги «только кнопки» остаются в счёте обращений,
    но время ответа считается только по репликам без флага role_suspect.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INTENT_RU = {"withdrawal": "Вывод", "autoreserve": "Авторезерв", "deposit": "Пополнение"}
INTENT_ORDER = ["withdrawal", "autoreserve", "deposit"]
# первые три слота проверенной категориальной палитры
COLORS = {"withdrawal": "#257de0", "autoreserve": "#f47230", "deposit": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOMES = [
    "Передано, оператор ответил",
    "Оператор ответил без передачи",
    "Передано, ответа нет",
    "Отмена платежа через бота",
    "Только кнопки, ответа нет",
    "Писал текст, ответа нет",
]
TZ = "Europe/Moscow"
WEEKDAYS_RU = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
MONTHS_RU = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"]

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
    "legend.frameon": False,
})


def load(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["turn"] = df.turn.astype(int)
    df["sec"] = pd.to_numeric(df.seconds_since_prev)
    df["started"] = pd.to_datetime(df.started_at)
    # время реплики от начала диалога
    df["t"] = df.groupby("dialog_id").sec.cumsum()
    return df


def dialog_table(df):
    """Одна строка на диалог с нужными признаками."""
    g = df.groupby("dialog_id", sort=False)
    d = g.agg(client_id=("client_id", "first"), started=("started", "first"),
              intent=("intent", "first"), handoff=("handoff", "first"),
              announced=("handoff_announced", "first"),
              operator_action=("operator_action", "first"),
              buttons_only=("buttons_only", "first"), dup_of=("dup_of", "first"),
              quick_restart=("quick_restart", "first"), turns=("turn", "max"))
    for c in ["handoff", "announced", "buttons_only", "quick_restart"]:
        d[c] = d[c] == "true"

    ok = ~df.row_flags.str.contains("role_suspect")
    # точка отсчёта ожидания: «Передаю специалисту», иначе первая реплика клиента
    ann = df[(df.role == "bot") & df.text.str.contains("Передаю специалисту")].groupby("dialog_id").t.min()
    first_client = df[df.role == "client"].groupby("dialog_id").t.min()
    first_op = df[(df.role == "operator") & ok].groupby("dialog_id").t.min()
    start = ann.reindex(d.index).fillna(first_client.reindex(d.index))
    d["wait_min"] = (first_op.reindex(d.index) - start) / 60
    d.loc[d.wait_min < 0, "wait_min"] = np.nan
    # момент начала ожидания и конец диалога в абсолютном времени
    d["wait_from"] = d.started + pd.to_timedelta(start, unit="s")
    d["ended"] = d.started + pd.to_timedelta(g.t.max(), unit="s")
    cancel = df[(df.role == "bot") & df.text.str.startswith("Вы уверены что хотите отменить")].dialog_id.unique()
    d["cancel"] = d.index.isin(cancel)
    d["outcome"] = np.select(
        [d.announced & d.handoff, ~d.announced & d.handoff, d.announced & ~d.handoff, d.cancel, d.buttons_only],
        OUTCOMES[:5], OUTCOMES[5])
    return d


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", facecolor="white")
    plt.close(fig)


def fig_monthly(d, out):
    m = d.assign(month=d.started.dt.to_period("M")).pivot_table(
        index="month", columns="intent", values="client_id", aggfunc="count", fill_value=0
    )[INTENT_ORDER]
    m.to_csv(out / "dialogs_by_month.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(m))
    bottom = np.zeros(len(m))
    for it in INTENT_ORDER:
        ax.bar(x, m[it], 0.7, bottom=bottom, color=COLORS[it], label=INTENT_RU[it],
               edgecolor="white", linewidth=1.5)
        bottom += m[it].values
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + bottom.max() * 0.01, f"{int(tot)}", ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [f"{MONTHS_RU[p.month - 1]}\n{p.year}" if p.month in (1, 12) or i == 0 else MONTHS_RU[p.month - 1]
                      for i, p in enumerate(m.index)])
    ax.set_ylabel("диалогов")
    ax.set_title("Обращения в поддержку по месяцам и темам", loc="left", fontsize=12)
    ax.legend(loc="upper right", ncols=3)
    save(fig, out, "1_dialogs_by_month")


def fig_handoff(d, out):
    rows = []
    for it in INTENT_ORDER + ["all"]:
        s = d if it == "all" else d[d.intent == it]
        rows.append({"intent": it, "dialogs": len(s),
                     "announced_%": 100 * s.announced.mean(),
                     "operator_replied_%": 100 * s.handoff.mean(),
                     "beyond_template_%_of_replied":
                         100 * (s.operator_action == "beyond_bot").sum() / max(s.handoff.sum(), 1)})
    t = pd.DataFrame(rows).round(1)
    t.to_csv(out / "handoff_by_intent.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = [INTENT_RU.get(i, "Все") for i in t.intent]
    y = np.arange(len(t))[::-1]
    h = 0.36
    ax.barh(y + h / 2, t["announced_%"], h * 0.92, color="#257de0", label="Бот передал специалисту")
    ax.barh(y - h / 2, t["operator_replied_%"], h * 0.92, color="#f47230", label="Оператор ответил")
    for yi, a, o in zip(y, t["announced_%"], t["operator_replied_%"]):
        ax.text(a + 1, yi + h / 2, f"{a:.0f}%", va="center", fontsize=8, color=TEXT2)
        ax.text(o + 1, yi - h / 2, f"{o:.0f}%", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 60)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("% диалогов")
    ax.set_title("Передача оператору по темам", loc="left", fontsize=12)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, out, "2_handoff_by_intent")


def fig_wait(d, out):
    w = d.dropna(subset=["wait_min"])
    q = w.groupby("intent").wait_min.describe(percentiles=[.1, .5, .9])[["count", "10%", "50%", "90%"]]
    q.loc["all"] = w.wait_min.describe(percentiles=[.1, .5, .9])[["count", "10%", "50%", "90%"]]
    q.round(1).to_csv(out / "operator_wait_minutes.csv")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.logspace(np.log10(max(w.wait_min.min(), 0.1)), np.log10(w.wait_min.max()), 40)
    ax.hist(w.wait_min, bins=bins, color="#257de0", edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    ticks = [1, 5, 15, 60, 180, 600]
    ax.set_xticks(ticks, ["1 мин", "5 мин", "15 мин", "1 ч", "3 ч", "10 ч"])
    med = w.wait_min.median()
    ax.axvline(med, color=TEXT, linewidth=1, linestyle="--")
    ax.set_ylabel("диалогов")
    ax.minorticks_off()
    ax.set_title(f"Время до первого ответа оператора (n = {len(w)}, пунктир — медиана {med:.0f} мин)",
                 loc="left", fontsize=11)
    save(fig, out, "3_operator_wait")


def fig_repeat(d, out):
    per = d.groupby("client_id").size()
    cat = pd.cut(per, [0, 1, 2, 3, 5, 10, np.inf], labels=["1", "2", "3", "4–5", "6–10", "11+"])
    t = pd.DataFrame({"clients": cat.value_counts().sort_index()})
    t["dialogs"] = per.groupby(cat, observed=False).sum()
    t["dialogs_%"] = (100 * t.dialogs / t.dialogs.sum()).round(1)
    t.to_csv(out / "dialogs_per_client.csv")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(t))
    ax.bar(x, t.clients, 0.65, color="#257de0")
    for xi, c, p in zip(x, t.clients, t["dialogs_%"]):
        ax.text(xi, c, f"{c}\n{p:.0f}%", ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_xticks(x, t.index)
    ax.set_ylim(0, t.clients.max() * 1.25)
    ax.set_xlabel("диалогов у клиента за год")
    ax.set_ylabel("клиентов")
    ax.set_title("Повторные обращения (над столбцом: клиентов и их доля всех диалогов)", loc="left", fontsize=11)
    save(fig, out, "4_dialogs_per_client")


def hbar(ax, labels, values, fmt):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, 0.6, color="#257de0")
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt(v), va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)


def fig_outcomes(d, out):
    t = d.outcome.value_counts().reindex(OUTCOMES).to_frame("dialogs")
    t["%"] = (100 * t.dialogs / t.dialogs.sum()).round(1)
    by_int = pd.crosstab(d.outcome, d.intent, normalize="columns").reindex(OUTCOMES)[INTENT_ORDER]
    t = t.join((100 * by_int).round(1).rename(columns=lambda c: f"% в {INTENT_RU[c]}"))
    t.to_csv(out / "outcomes.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3))
    hbar(ax, t.index, t["%"], lambda v: f"{v:.0f}%")
    ax.set_xlim(0, t["%"].max() * 1.15)
    ax.set_xlabel("% диалогов")
    ax.set_title(f"Чем заканчиваются диалоги (n = {len(d)})", loc="left", fontsize=12)
    save(fig, out, "5_outcomes")


def fig_return(d, out, days=7):
    d = d.sort_values(["client_id", "started"]).copy()
    d["next_start"] = d.groupby("client_id").started.shift(-1)
    horizon = d.started.max() - pd.Timedelta(days=days)
    s = d[d.ended <= horizon]  # у диалога есть полные `days` дней наблюдения
    back = (s.next_start - s.ended) <= pd.Timedelta(days=days)
    t = back.groupby(s.outcome).agg(["size", "mean"]).reindex(OUTCOMES)
    t.columns = ["dialogs", f"returned_{days}d_%"]
    t[f"returned_{days}d_%"] = (100 * t[f"returned_{days}d_%"]).round(1)
    t.to_csv(out / "return_after_outcome.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3))
    hbar(ax, t.index, t[f"returned_{days}d_%"], lambda v: f"{v:.0f}%")
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% диалогов, после которых клиент написал снова в течение {days} дней")
    ax.set_title("Повторное обращение в зависимости от исхода", loc="left", fontsize=12)
    save(fig, out, "6_return_after_outcome")


def fig_wait_hour(d, out):
    w = d.dropna(subset=["wait_min"]).copy()
    local = w.wait_from.dt.tz_localize("UTC").dt.tz_convert(TZ)
    w["hour"], w["wd"] = local.dt.hour, local.dt.weekday
    h = w.groupby("hour").wait_min.agg(["size", "median"]).reindex(range(24))
    h.round(1).to_csv(out / "wait_by_hour_msk.csv")
    wd = w.groupby("wd").wait_min.agg(["size", "median"]).reindex(range(7))
    wd.index = WEEKDAYS_RU
    wd.round(1).to_csv(out / "wait_by_weekday_msk.csv")
    # на график — интервалы по 3 часа: ночью ответов мало, по часам слишком шумно
    w["slot"] = w.hour // 3
    b = w.groupby("slot").wait_min.agg(["size", "median"]).reindex(range(8))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(b.index, b["median"], 0.7, color="#257de0")
    for xi, (n, m) in b.iterrows():
        ax.text(xi, m, f"{m:.0f} мин\nn={int(n)}", ha="center", va="bottom", fontsize=8, color=TEXT2)
    ax.set_xticks(range(8), [f"{3*i}–{3*i+3}" for i in range(8)])
    ax.set_ylim(0, b["median"].max() * 1.3)
    ax.set_xlabel("час, когда клиент начал ждать (МСК)")
    ax.set_ylabel("медиана ожидания, мин")
    ax.set_title("Ожидание ответа оператора по времени суток (только диалоги с ответом)", loc="left", fontsize=11)
    save(fig, out, "7_wait_by_hour")


def main(src, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load(src)
    d_all = dialog_table(df)
    d = d_all[d_all.dup_of == ""]  # рабочая выборка

    summary = {
        "диалогов всего": len(d_all),
        "диалогов без дублей (рабочая выборка)": len(d),
        "из них только кнопки": int(d.buttons_only.sum()),
        "клиентов": d.client_id.nunique(),
        "доля с передачей специалисту, %": round(100 * d.announced.mean(), 1),
        "доля с ответом оператора, %": round(100 * d.handoff.mean(), 1),
        "передано, но оператор не ответил, %":
            round(100 * (d.announced & ~d.handoff).sum() / max(d.announced.sum(), 1), 1),
        "ответы только шаблонами, % от диалогов с ответом":
            round(100 * (d.operator_action == "template").sum() / max(d.handoff.sum(), 1), 1),
        "медиана ожидания оператора, мин": round(d.wait_min.median(), 1),
        "медиана реплик в диалоге": int(d.turns.median()),
    }
    pd.Series(summary, dtype=object).to_csv(out / "summary.csv", header=["value"])
    fig_monthly(d, out)
    fig_handoff(d, out)
    fig_wait(d, out)
    fig_repeat(d, out)
    fig_outcomes(d, out)
    fig_return(d, out)
    fig_wait_hour(d, out)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"готово: {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/describe_export.py dialogs_clean.csv reports/descriptive")
    main(sys.argv[1], sys.argv[2])
