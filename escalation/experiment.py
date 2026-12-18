"""Эксперимент целиком: от реплик до решения по каждой гипотезе."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, features, labels, models, split, stats

MAIN_MARGIN, ABLATION_MARGIN = 0.05, 0.02


def describe(turns, dialogs, steps):
    """Описательная статистика для отчёта."""
    last = steps.sort_values("step").groupby("dialog_id").last()
    necessary = dialogs.loc[dialogs["handoff"], "y"]
    missed = dialogs.loc[~dialogs["handoff"], "y"]
    length = turns.groupby("dialog_id").size()
    return {
        "dialogs": len(dialogs), "clients": int(dialogs["client_id"].nunique()),
        "handoff_share": float(dialogs["handoff"].mean()),
        "unnecessary_among_handoffs": float((necessary == 0).sum() / max(necessary.notna().sum(), 1)),
        "missed_among_not_handed": float((missed == 1).sum() / max(missed.notna().sum(), 1)),
        "turns_quartiles": [float(v) for v in length.quantile([.25, .5, .75])],
        "triggers_by_class": {t: {str(k): float(v) for k, v in last.groupby("y")[t].mean().items()}
                              for t in features.TRIGGERS},
        "vif": {k: float(v) for k, v in features.vif(steps[features.FEATURES]).items()},
    }


def coef_ci(train, valid, C, n_boot, seed=0):
    """95%-ДИ коэффициентов (на стандартизованных признаках): бутстрэп по клиентам."""
    rng = np.random.default_rng(seed)
    groups = {c: g for c, g in train.groupby("client_id")}
    ids, out = list(groups), []
    while len(out) < n_boot:
        sample = pd.concat([groups[ids[i]] for i in rng.integers(len(ids), size=len(ids))])
        if sample["y"].nunique() == 2:
            est = models._logreg(C).fit(sample[features.FEATURES], sample["y"],
                                        logisticregression__sample_weight=sample["weight"])
            out.append(est[-1].coef_[0])
    return np.array(out)


def run(turns, n_boot=1000, n_boot_coef=1000, seed=0):
    turns = data.prepare(turns)
    dialogs = labels.label_dialogs(labels.dialog_table(turns))
    steps = features.step_table(turns, dialogs)
    parts = split.temporal_split(steps)
    train, valid, test, full = (parts[k] for k in ("train", "valid", "test", "test_full"))

    base = models.fit_baselines(train, valid)
    multi = models.fit_logreg(train, valid)
    boost = models.fit_boosting(train, valid)
    # Лучшая простая модель выбирается на валидации: выбор на тесте завысил бы её качество.
    best = max(base, key=lambda k: stats.ap(valid["y"], base[k].predict(valid), valid["weight"]))

    y, w, cl = test["y"].to_numpy(), test["weight"].to_numpy(), test["client_id"].to_numpy()
    pred = {**{k: m.predict(test) for k, m in base.items()},
            "logreg_multi": multi.predict(test), "boosting": boost.predict(test)}
    metrics = {}
    for name, p in pred.items():
        b = stats.cluster_bootstrap(y, cl, w, lambda ww: stats.ap(y, p, ww), n_boot, seed)
        metrics[name] = {"pr_auc": stats.ap(y, p, w), "low": np.quantile(b, .025), "high": np.quantile(b, .975)}

    tests = {"main": stats.compare_ap(y, pred["logreg_multi"], pred[best], cl, w, n_boot, seed)}
    for h, block in features.BLOCKS.items():
        reduced = models.fit_logreg(train, valid, [f for f in features.FEATURES if f not in block])
        part = full if h == "H4" else test
        tests[h] = stats.compare_ap(part["y"], multi.predict(part), reduced.predict(part),
                                    part["client_id"], part["weight"], n_boot, seed)
    for t, adj in zip(tests.values(), stats.holm([t["p"] for t in tests.values()])):
        t["p_holm"] = adj

    C = multi.estimator[-1].C
    boot = coef_ci(train, valid, C, n_boot_coef, seed)
    coefs = {f: {"beta": multi.estimator[-1].coef_[0][i], "low": np.quantile(boot[:, i], .025),
                 "high": np.quantile(boot[:, i], .975),
                 "p": min(1.0, 2 * min(1 + (boot[:, i] <= 0).sum(), 1 + (boot[:, i] >= 0).sum()) / (n_boot_coef + 1))}
             for i, f in enumerate(features.FEATURES)}

    def significant(h, margin):
        t = tests[h]
        return bool(t["diff"] >= margin and t["low"] > 0 and t["p_holm"] < .05)

    ctx = features.BLOCKS["H4"]
    direction = {h: coefs[features.BLOCKS[h][0]]["low"] > 0 for h in ("H1", "H2", "H3")}
    direction["H4"] = min(stats.holm([coefs[f]["p"] for f in ctx])) < .05
    decisions = {"main": significant("main", MAIN_MARGIN)}
    decisions |= {h: bool(direction[h]) and significant(h, ABLATION_MARGIN) for h in features.BLOCKS}

    # Уровень диалога: передаём, если хотя бы на одном шаге p > τ*, то есть max p > τ*.
    def by_dialog(df, p):
        return df.assign(p=p).groupby("dialog_id").agg(p=("p", "max"), y=("y", "first"))
    dm, db = by_dialog(test, pred["logreg_multi"]), by_dialog(test, pred[best])
    tau_m, tau_b = (models.best_threshold(valid["y"].to_numpy(), m.predict(valid), valid["weight"].to_numpy())
                    for m in (multi, base[best]))
    return {
        "describe": describe(turns, dialogs, steps),
        "sizes": {k: {"dialogs": int(v["dialog_id"].nunique()), "steps": len(v),
                      "positive_share": float(np.average(v["y"], weights=v["weight"]))} for k, v in parts.items()},
        "best_baseline": best, "metrics": metrics, "tests": tests, "coefficients": coefs,
        "delong_dialog_level": stats.delong(dm["y"], dm["p"], db["p"]),
        "mcnemar_dialog_level": stats.mcnemar(dm["y"], dm["p"] > tau_m, db["p"] > tau_b),
        "thresholds": {"logreg_multi": tau_m, best: tau_b}, "decisions": decisions,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", help="CSV с репликами (формат: docs/data_format.md)")
    ap.add_argument("--synthetic", action="store_true", help="проверка кода на искусственных диалогах")
    ap.add_argument("--out", default="reports/result.json")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--lexicon", choices=sorted(features.LEXICONS), default="base",
                    help="словари недовольства и тональности; domain — дополнительный эксперимент")
    a = ap.parse_args()
    features.set_lexicon(a.lexicon)
    if bool(a.data) == a.synthetic:
        ap.error("укажите либо --data, либо --synthetic")
    if a.synthetic:
        from .synthetic import generate
        turns = generate()
    else:
        turns = data.load(a.data)
    result = {"data": "SYNTHETIC: только проверка кода, не результат исследования" if a.synthetic else a.data,
              "lexicon": a.lexicon, **run(turns, a.n_boot)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print("Данные:", result["data"])
    for k, m in result["metrics"].items():
        print(f"  {k:15s} PR-AUC {m['pr_auc']:.3f} [{m['low']:.3f}; {m['high']:.3f}]")
    print("Решения:", result["decisions"], "\nПолный результат:", out)


if __name__ == "__main__":
    main()
