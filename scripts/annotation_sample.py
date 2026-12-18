"""Ручная разметка 200 диалогов (docs/annotation_guide.md): выборка, согласие, проверка метки.

Шаг 1 — файлы для двух разметчиков:
    PYTHONPATH=. python scripts/annotation_sample.py sample
  data/annotation/annotator_A.xlsx и annotator_B.xlsx — 200 диалогов, авто-метка скрыта,
  порядок у разметчиков разный, на листе «Инструкция» — правила разметки; key.csv — ключ
  (номер → dialog_id, группа, авто-метка), разметчикам его не показывать.
  Выборка стратифицирована: 4 группы по 50 (передан / не передан × авто-метка 0 / 1),
  иначе редкая группа «передан, y = 1» (около 1 % диалогов) почти не попала бы в выборку.
  Поэтому все оценки по генеральной совокупности считаются с весами N_группы / n_группы.

Шаг 2 — когда оба файла заполнены (столбец label: 1, 0 или ?):
    PYTHONPATH=. python scripts/annotation_sample.py score
  Печатает каппу Коэна и долю «?», пишет consensus.csv: совпавшие метки уже проставлены,
  в расхождениях столбец final пуст — его заполняют после обсуждения и запускают score снова.
  Затем считает: насколько авто-метка совпадает с ручной (по группам и с весами),
  и насколько модель (прогноз вне выборки, перекрёстно по клиентам) ранжирует ручную метку.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from escalation import data, features, labels, models, split, stats

PER_STRATUM = 50
ROLE_RU = {"client": "КЛИЕНТ", "bot": "БОТ", "operator": "ОПЕРАТОР"}
GUIDE = Path(__file__).resolve().parents[1] / "docs" / "annotation_guide.md"


def strata(path):
    turns = data.prepare(pd.read_csv(path))
    d = labels.label_dialogs(labels.dialog_table(turns)).dropna(subset=["y"])
    d["stratum"] = np.where(d["handoff"], "передан", "не передан") + ", авто y=" + d["y"].astype(int).astype(str)
    return turns, d


def write_xlsx(sheet, path):
    guide = re.sub(r"[*`]", "", GUIDE.read_text(encoding="utf-8")).splitlines()
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"Инструкция": guide}).to_excel(xw, sheet_name="Инструкция", index=False)
        sheet.to_excel(xw, sheet_name="Диалоги", index=False)
        xw.sheets["Инструкция"].column_dimensions["A"].width = 110
        ws = xw.sheets["Диалоги"]
        for col, width in zip("ABCDE", (7, 12, 95, 8, 45)):
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = "A2"
        dv = DataValidation(type="list", formula1='"1,0,?"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"D2:D{len(sheet) + 1}")


def sample(path, out, seed=0):
    turns, d = strata(path)
    pick = pd.concat([g.sample(min(PER_STRATUM, len(g)), random_state=seed) for _, g in d.groupby("stratum")])
    pick = pick.sample(frac=1, random_state=seed)  # перемешать группы
    pick["no"] = [f"D{i:03d}" for i in range(1, len(pick) + 1)]

    text = turns[turns["dialog_id"].isin(pick.index)].sort_values(["dialog_id", "turn"])
    transcript = text.groupby("dialog_id").apply(
        lambda g: "\n".join(f"{ROLE_RU[r]}: {t}" for r, t in zip(g["role"], g["text"])))
    sheet = pd.DataFrame({"no": pick["no"], "intent": pick["intent"],
                          "transcript": transcript.reindex(pick.index).to_numpy(),
                          "label": "", "comment": ""})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_xlsx(sheet, out / "annotator_A.xlsx")
    write_xlsx(sheet.sample(frac=1, random_state=seed + 1), out / "annotator_B.xlsx")
    pick.reset_index()[["no", "dialog_id", "stratum", "handoff", "y"]].to_csv(out / "key.csv", index=False)
    print(pick["stratum"].value_counts().to_string(), f"\nфайлы: {out}")


def read_labels(out, who):
    xlsx, csv = out / f"annotator_{who}.xlsx", out / f"annotator_{who}.csv"
    df = pd.read_excel(xlsx, sheet_name="Диалоги", dtype=str) if xlsx.exists() else pd.read_csv(csv, dtype=str)
    return df.set_index("no")["label"].fillna("").str.strip().str.replace(".0", "", regex=False)


def weighted_rates(g, w):
    """Оценки по генеральной совокупности.

    g — таблица с авто-меткой (auto) и ручной меткой (gold), w — веса строк N_группы / n_группы."""
    a, g, w = g["auto"].to_numpy(), g["gold"].to_numpy(), w

    def share(num, den):
        return float((w * num).sum() / (w * den).sum()) if (w * den).sum() > 0 else float("nan")
    return {"gold_prevalence": share(g == 1, np.ones_like(g)),
            "auto_accuracy": share(a == g, np.ones_like(g)),
            "ppv_auto1": share((g == 1) & (a == 1), a == 1),   # P(ручная 1 | авто 1)
            "npv_auto0": share((g == 0) & (a == 0), a == 0),   # P(ручная 0 | авто 0)
            "sensitivity": share((a == 1) & (g == 1), g == 1),  # P(авто 1 | ручная 1)
            "specificity": share((a == 0) & (g == 0), g == 0)}  # P(авто 0 | ручная 0)


def stratified_bootstrap(df, fn, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("stratum")]
    out = []
    for _ in range(n_boot):
        out.append(fn(pd.concat([g.iloc[rng.integers(len(g), size=len(g))] for g in groups])))
    return out


def crossfit_predictions(path, lexicon, folds=5):
    """Прогноз модели для каждого диалога моделью, не видевшей его клиента (GroupKFold по клиентам).
    Признаки и C — как в основной модели; вероятность диалога = max по шагам."""
    features.set_lexicon(lexicon)
    turns = data.prepare(pd.read_csv(path))
    dialogs = labels.label_dialogs(labels.dialog_table(turns))
    steps = features.step_table(turns, dialogs)
    parts = split.temporal_split(steps)
    C = models.fit_logreg(parts["train"], parts["valid"]).estimator[-1].C
    p = np.zeros(len(steps))
    for tr, te in GroupKFold(folds).split(steps, groups=steps["client_id"]):
        est = models._logreg(C).fit(steps.iloc[tr][features.FEATURES], steps.iloc[tr]["y"],
                                    logisticregression__sample_weight=steps.iloc[tr]["weight"])
        p[te] = est.predict_proba(steps.iloc[te][features.FEATURES])[:, 1]
    return steps.assign(p=p).groupby("dialog_id")["p"].max()


def score(path, out, lexicon="base", n_boot=2000):
    out = Path(out)
    a, b = read_labels(out, "A"), read_labels(out, "B")
    key = pd.read_csv(out / "key.csv").set_index("no")
    both = pd.concat({"a": a, "b": b}, axis=1).reindex(key.index)
    filled = both["a"].isin(["0", "1", "?"]) & both["b"].isin(["0", "1", "?"])
    if not filled.all():
        print(f"Заполнено обоими: {filled.sum()} из {len(both)}. Остальные пропускаются.")
    both = both[filled]
    unsure = (both[["a", "b"]] == "?").any(axis=1)
    clear = both[~unsure]
    print(f"«?» хотя бы у одного разметчика: {unsure.sum()} ({unsure.mean():.0%})")
    kappa = stats.cohen_kappa(clear["a"], clear["b"])
    print(f"Каппа Коэна: {kappa:.3f} по {len(clear)} диалогам (порог 0,7); "
          f"совпадение {np.mean(clear['a'] == clear['b']):.0%}")

    cons_path = out / "consensus.csv"
    if cons_path.exists():
        cons = pd.read_csv(cons_path, dtype=str).set_index("no")
    else:
        cons = both.assign(final=np.where(both["a"] == both["b"], both["a"], ""))
        cons.reset_index().to_csv(cons_path, index=False)
        n_open = int((cons["final"] == "").sum())
        print(f"Создан {cons_path}: в {n_open} расхождениях заполните final после обсуждения.")
    final = cons["final"].fillna("").str.strip()
    gold = final[final.isin(["0", "1"])].astype(int)
    if (final == "").any():
        print(f"Без итоговой метки: {(final == '').sum()} — в оценках ниже не участвуют.")

    N = strata(path)[1]["stratum"].value_counts()
    g = key.loc[gold.index].assign(gold=gold, auto=key.loc[gold.index, "y"].astype(int))
    w_of = lambda df: (N[df["stratum"]].to_numpy() / df["stratum"].map(df["stratum"].value_counts()).to_numpy())
    print("\nДоля ручной метки 1 по группам (без весов):")
    print(g.groupby("stratum")["gold"].agg(["size", "mean"]).round(2).to_string())

    rates = weighted_rates(g, w_of(g))
    boot = pd.DataFrame(stratified_bootstrap(g, lambda s: weighted_rates(s, w_of(s)), n_boot))
    print("\nАвто-метка против ручной (оценка для всей выборки, веса групп, 95 % ДИ):")
    for k, v in rates.items():
        print(f"  {k:16s} {v:.3f} [{boot[k].quantile(.025):.3f}; {boot[k].quantile(.975):.3f}]")

    p = crossfit_predictions(path, lexicon)
    g = g.assign(p=p.reindex(g["dialog_id"]).to_numpy())

    def auc(s):
        s = s.dropna(subset=["p"])  # диалоги без шагов клиента до оператора
        return float(roc_auc_score(s["gold"], s["p"], sample_weight=w_of(s))) if s["gold"].nunique() == 2 else np.nan
    b = np.array(stratified_bootstrap(g, auc, n_boot))
    print(f"\nМодель против ручной метки (ROC-AUC, веса групп): {auc(g):.3f} "
          f"[{np.nanquantile(b, .025):.3f}; {np.nanquantile(b, .975):.3f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sample", "score"])
    ap.add_argument("--data", default="data/dialogs.csv")
    ap.add_argument("--out", default="data/annotation")
    ap.add_argument("--lexicon", choices=sorted(features.LEXICONS), default="base")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    if a.step == "sample":
        sample(a.data, a.out)
    else:
        score(a.data, a.out, a.lexicon, a.n_boot)


if __name__ == "__main__":
    main()
