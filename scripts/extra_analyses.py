"""Дополнительные анализы к основному эксперименту: та же метка, то же разделение,
та же модель (исходные словари). Новых гипотез здесь нет.

1. Политика передачи на тесте: какую долю диалогов надо передать оператору, чтобы поймать
   50/70/90 % необходимых эскалаций (кривая выигрыша); решения при пороге τ* по группам
   «передан / не передан × метка»; на каком шаге модель впервые сигналит.
2. Качество по сегментам (шаг 10 дизайна) и проверка смешения метки с практикой:
   не учится ли модель просто предсказывать, что оператор не придёт.
3. Разведочный анализ: есть ли в тексте клиента сигнал, который не ловят 4 фактора
   (TF-IDF по символьным n-граммам + LogReg; C выбирается на валидации).
4. Объём теста, при котором вывод по основной гипотезе станет однозначным.
5. Выборка 50 ложных срабатываний и 50 пропусков для ручного разбора
   (data/annotation/errors.csv, в git не попадает).
6. Графики: вклад факторов (β и падение PR-AUC без блока), кривая выигрыша.

Запуск из корня:
    PYTHONPATH=. python scripts/extra_analyses.py --data data/dialogs.csv --out reports/extra
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from escalation import data, features, labels, models, split, stats

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ROLE_RU = {"client": "КЛИЕНТ", "bot": "БОТ", "operator": "ОПЕРАТОР"}
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def setup(path):
    turns = data.load(path)
    dialogs = labels.label_dialogs(labels.dialog_table(turns))
    steps = features.step_table(turns, dialogs)
    parts = split.temporal_split(steps)
    train, valid = parts["train"], parts["valid"]
    base = models.fit_baselines(train, valid)
    best = max(base, key=lambda k: stats.ap(valid["y"], base[k].predict(valid), valid["weight"]))
    mods = {"multi": models.fit_logreg(train, valid), "baseline": base[best]}
    return turns, dialogs, parts, mods, best


def tau_of(model, valid):
    return models.best_threshold(valid["y"].to_numpy(), model.predict(valid), valid["weight"].to_numpy())


def dialog_level(df, p):
    """Диалог передаётся, если хотя бы на одном шаге p > τ*, то есть max p > τ*."""
    return df.assign(p=p).groupby("dialog_id").agg(
        p=("p", "max"), y=("y", "first"), steps=("step", "max"), client_id=("client_id", "first"))


def gain(y, p, seed=0):
    """Доля пойманных y=1 против доли переданных диалогов; ничьи разбиваются случайно."""
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(p)), -np.asarray(p, float)))
    hit = np.asarray(y)[order]
    return np.arange(1, len(hit) + 1) / len(hit), np.cumsum(hit) / hit.sum()


def policy(parts, mods, dialogs):
    valid, test = parts["valid"], parts["test"]
    out, curves = {}, {}
    for name, m in mods.items():
        tau, p = tau_of(m, valid), m.predict(test)
        d = dialog_level(test, p).join(dialogs["handoff"])
        d["flag"] = d["p"] > tau
        s = test.assign(p=p)
        first = s[s["p"] > tau].groupby("dialog_id")["step"].min()
        share, caught = gain(d["y"], d["p"])
        curves[name] = (share, caught)
        groups = {}
        for (h, yy), g in d.groupby(["handoff", "y"]):
            groups[("передан" if h else "не передан") + f", y={int(yy)}"] = {
                "dialogs": len(g), "model_escalates": float(g["flag"].mean())}
        out[name] = {
            "tau": tau, "escalated_share": float(d["flag"].mean()),
            "precision": float(d.loc[d["flag"], "y"].mean()), "recall": float(d.loc[d["y"] == 1, "flag"].mean()),
            "workload_at_recall": {f"{int(r * 100)}%": float(share[np.argmax(caught >= r)]) for r in (.5, .7, .9)},
            "groups": groups,
            "first_flag_step": {("3+" if k == 3 else str(k)): float(v) for k, v in
                                first.clip(upper=3).value_counts(normalize=True).sort_index().items()},
        }
    d = dialog_level(test, mods["multi"].predict(test)).join(dialogs["handoff"])
    out["practice"] = {"escalated_share": float(d["handoff"].mean()),
                       "precision": float(d.loc[d["handoff"], "y"].mean()),
                       "recall": float(d.loc[d["y"] == 1, "handoff"].mean())}
    out["dialogs"], out["positive_share"] = len(d), float(d["y"].mean())
    return out, curves


def segments(parts, mods, dialogs):
    test = parts["test"]
    d = dialog_level(test, mods["multi"].predict(test)).join(dialogs[["handoff", "intent"]])
    d["p_base"] = dialog_level(test, mods["baseline"].predict(test))["p"]
    hist = test.groupby("dialog_id")["ctx_dialogs_30d"].first().reindex(d.index)
    d["история"] = np.where(hist > 0, "были обращения за 30 дн.", "первое за 30 дн.")
    d["длина"] = np.where(d["steps"] > 1, "2+ реплик клиента", "1 реплика клиента")
    d["передача"] = np.where(d["handoff"], "передан", "не передан")
    d["тема"] = d["intent"]

    def auc(y, s):
        return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")
    rows = [{"сегмент": "все", "значение": "", "диалогов": len(d), "доля y=1": d["y"].mean(),
             "ROC-AUC модель": auc(d["y"], d["p"]), "ROC-AUC baseline": auc(d["y"], d["p_base"])}]
    for col in ("передача", "тема", "история", "длина"):
        for val, g in d.groupby(col):
            rows.append({"сегмент": col, "значение": val, "диалогов": len(g), "доля y=1": g["y"].mean(),
                         "ROC-AUC модель": auc(g["y"], g["p"]), "ROC-AUC baseline": auc(g["y"], g["p_base"])})
    # Если модель в основном узнаёт, что оператор не придёт, низкий p будет означать передачу.
    confound = auc(d["handoff"].astype(int), -d["p"])
    return pd.DataFrame(rows).round(3), confound


def client_texts(turns):
    """Текст клиента до шага t включительно — те же шаги, что в features.dialog_steps."""
    out = {}
    for dialog_id, g in turns.groupby("dialog_id", sort=False):
        acc = []
        for role, text in zip(g["role"], g["text"]):
            if role == "operator":
                break
            if role == "client":
                acc.append(text)
                out[(dialog_id, len(acc))] = " ".join(acc)
    s = pd.Series(out, name="client_text")
    s.index.names = ["dialog_id", "step"]
    return s.reset_index()


def text_signal(parts, mods, turns, n_boot, seed=0):
    texts = client_texts(turns)
    tr, va, te = (parts[k].merge(texts, on=["dialog_id", "step"], how="left") for k in ("train", "valid", "test"))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True, max_features=50000)
    T = [vec.fit_transform(tr["client_text"].fillna(""))]
    T += [vec.transform(x["client_text"].fillna("")) for x in (va, te)]
    sc = StandardScaler().fit(tr[features.FEATURES])
    F = [sp.csr_matrix(sc.transform(x[features.FEATURES])) for x in (tr, va, te)]
    variants = {"text": T, "text+4f": [sp.hstack([t, f]).tocsr() for t, f in zip(T, F)]}
    res, pred = {}, {}
    for name, (a, b, c) in variants.items():
        fits = [LogisticRegression(C=C, max_iter=3000).fit(a, tr["y"], sample_weight=tr["weight"])
                for C in (0.01, 0.1, 1.0, 10.0)]
        m = max(fits, key=lambda f: stats.ap(va["y"], f.predict_proba(b)[:, 1], va["weight"]))
        pred[name] = (m.predict_proba(b)[:, 1], m.predict_proba(c)[:, 1])
        res[name] = {"C": m.C, "valid_pr_auc": stats.ap(va["y"], pred[name][0], va["weight"]),
                     "test_pr_auc": stats.ap(te["y"], pred[name][1], te["weight"])}
    ref = (mods["multi"].predict(va), mods["multi"].predict(te))
    res["4f"] = {"valid_pr_auc": stats.ap(va["y"], ref[0], va["weight"]),
                 "test_pr_auc": stats.ap(te["y"], ref[1], te["weight"])}
    res["naive"] = {"valid_pr_auc": float(np.average(va["y"], weights=va["weight"])),
                    "test_pr_auc": float(np.average(te["y"], weights=te["weight"]))}
    for split_name, df, i in (("valid", va, 0), ("test", te, 1)):
        res[f"text+4f_vs_4f_{split_name}"] = stats.compare_ap(
            df["y"], pred["text+4f"][i], ref[i], df["client_id"], df["weight"], n_boot, seed)
    return res


def power(report_path, margin=0.05):
    r = json.loads(Path(report_path).read_text(encoding="utf-8"))
    t, n = r["tests"]["main"], r["sizes"]["test"]["dialogs"]
    se, d = (t["high"] - t["low"]) / 3.92, t["diff"]
    share_test = n / r["describe"]["dialogs"]

    def need(target_se):
        n_test = n * (se / target_se) ** 2
        return {"test_dialogs": int(np.ceil(n_test)), "sample_dialogs": int(np.ceil(n_test / share_test))}
    return {"observed_diff": d, "se": se, "test_dialogs": n,
            "lower_bound_above_0": need(d / 1.96), f"upper_bound_below_{margin}": need((margin - d) / 1.96)}


def error_sample(parts, mods, turns, dialogs, out_dir, n=50, seed=0):
    m, test = mods["multi"], parts["test"]
    tau = tau_of(m, parts["valid"])
    d = dialog_level(test, m.predict(test)).join(dialogs[["handoff", "intent"]])
    fp, fn = d[(d["y"] == 0) & (d["p"] > tau)], d[(d["y"] == 1) & (d["p"] <= tau)]
    pick = pd.concat([fp.sample(min(n, len(fp)), random_state=seed).assign(type="FP: модель передала бы, метка 0"),
                      fn.sample(min(n, len(fn)), random_state=seed).assign(type="FN: модель пропустила, метка 1")])
    text = turns[turns["dialog_id"].isin(pick.index)].sort_values(["dialog_id", "turn"])
    transcript = text.groupby("dialog_id").apply(
        lambda g: "\n".join(f"{ROLE_RU[r]}: {t}" for r, t in zip(g["role"], g["text"])))
    sheet = pick.assign(transcript=transcript.reindex(pick.index), category="", comment="")
    sheet = sheet.reset_index()[["dialog_id", "type", "p", "handoff", "intent", "transcript", "category", "comment"]]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sheet.round({"p": 3}).to_csv(out / "errors.csv", index=False, encoding="utf-8-sig")
    return {"tau": tau, "fp_total": len(fp), "fn_total": len(fn), "file": str(out / "errors.csv")}


def plot_contributions(reports, out):
    """β (стандартизованные признаки) и падение PR-AUC без блока, с 95 % ДИ, для двух прогонов."""
    runs = {name: json.loads(Path(p).read_text(encoding="utf-8")) for name, p in reports.items()}
    coef_names = {"cc": "Сложность", "ct": "Шаги без прогресса", "sentiment_neg": "Негативная тональность",
                  "ctx_dialogs_30d": "Обращений за 30 дн.", "ctx_handoffs_30d": "Передач за 30 дн."}
    block_names = {"H1": "H1 сложность", "H2": "H2 без прогресса", "H3": "H3 тональность", "H4": "H4 контекст"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    colors = [BLUE, ORANGE]
    for k, (name, r) in enumerate(runs.items()):
        off = 0.15 - 0.3 * k
        for i, f in enumerate(coef_names):
            c = r["coefficients"][f]
            y = len(coef_names) - 1 - i + off
            a1.plot([c["low"], c["high"]], [y, y], color=colors[k], linewidth=2)
            a1.plot(c["beta"], y, "o", color=colors[k], markersize=6, label=name if i == 0 else None)
        for i, h in enumerate(block_names):
            t = r["tests"][h]
            y = len(block_names) - 1 - i + off
            a2.plot([t["low"], t["high"]], [y, y], color=colors[k], linewidth=2)
            a2.plot(t["diff"], y, "o", color=colors[k], markersize=6)
    a1.axvline(0, color=TEXT2, linewidth=1)
    a1.set_yticks(range(len(coef_names)), list(coef_names.values())[::-1])
    a1.set_xlabel("β на стандартизованных признаках, 95 % ДИ")
    a1.set_title("Направление и сила связи", loc="left", fontsize=11)
    a1.grid(axis="y", visible=False)
    a2.axvline(0, color=TEXT2, linewidth=1)
    a2.axvline(0.02, color=TEXT2, linewidth=1, linestyle="--")
    a2.text(0.021, -0.45, "порог 0,02", fontsize=8, color=TEXT2)
    a2.set_yticks(range(len(block_names)), list(block_names.values())[::-1])
    a2.set_xlabel("падение PR-AUC без блока, 95 % ДИ")
    a2.set_title("Вклад в качество прогноза", loc="left", fontsize=11)
    a2.grid(axis="y", visible=False)
    a1.legend(loc="lower right", fontsize=8)
    fig.suptitle("Вклад четырёх факторов (тест Q4, бутстрэп по клиентам)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "factor_contributions.png", facecolor="white")
    plt.close(fig)


def plot_gain(curves, best, out):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot([0, 1], [0, 1], color=GRAY, linewidth=1.5, linestyle="--")
    ax.text(0.62, 0.55, "случайный выбор", color=TEXT2, fontsize=8, rotation=33)
    for (x, y), color, label in zip(curves.values(), (BLUE, ORANGE), ("Модель, 4 фактора", f"Baseline ({best})")):
        ax.plot(x, y, color=color, linewidth=2, label=label)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("доля диалогов, переданных оператору (по убыванию p)")
    ax.set_ylabel("доля пойманных необходимых эскалаций")
    ax.set_title("Кривая выигрыша на тесте Q4", loc="left", fontsize=12)
    fig.savefig(out / "gain_curve.png", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/dialogs.csv")
    ap.add_argument("--main-report", default="reports/main_base.json")
    ap.add_argument("--domain-report", default="reports/main_domain.json")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", default="reports/extra")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    features.set_lexicon("base")  # основная, заранее заданная модель

    turns, dialogs, parts, mods, best = setup(a.data)
    pol, curves = policy(parts, mods, dialogs)
    seg, confound = segments(parts, mods, dialogs)
    seg.to_csv(out / "segments.csv", index=False)
    result = {"best_baseline": best, "policy": pol, "handoff_auc_from_low_p": confound,
              "text_signal": text_signal(parts, mods, turns, a.n_boot),
              "power": power(a.main_report),
              "errors": error_sample(parts, mods, turns, dialogs, "data/annotation")}
    (out / "extra.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    plot_contributions({"исходные словари": a.main_report, "доменные словари": a.domain_report}, out)
    plot_gain(curves, best, out)
    print(seg.to_string(index=False))
    print(json.dumps(result, ensure_ascii=False, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
