"""Проверки устойчивости выводов (дополнение к основному эксперименту).

1. Окно повторного обращения в метке: 3, 7 (основное) и 14 дней.
2. Модель без контекста клиента (только содержание диалога: H1–H3) против лучшего baseline:
   показывает, что даёт сам диалог, без истории клиента.
3. Качество по шагу диалога: насколько рано модель различает классы.

Запуск из корня:
    python scripts/sensitivity.py --data data/dialogs.csv --lexicon domain --out reports/sensitivity.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from escalation import data, experiment, features, labels, models, split, stats


def run_window(turns, window, n_boot):
    """Основной эксперимент с другим окном повторного обращения."""
    original = labels.label_dialogs
    labels.label_dialogs = lambda d: original(d, window_days=window)
    try:
        r = experiment.run(turns, n_boot=n_boot, n_boot_coef=100)
    finally:
        labels.label_dialogs = original
    t = r["tests"]
    return {"positive_share_test": r["sizes"]["test"]["positive_share"],
            "logreg_pr_auc": r["metrics"]["logreg_multi"]["pr_auc"],
            "best_baseline": r["best_baseline"],
            "best_baseline_pr_auc": r["metrics"][r["best_baseline"]]["pr_auc"],
            **{f"{h}_diff": t[h]["diff"] for h in t}, **{f"{h}_low": t[h]["low"] for h in t},
            "decisions": r["decisions"]}


def content_only_and_steps(turns, n_boot, seed=0):
    turns = data.prepare(turns)
    dialogs = labels.label_dialogs(labels.dialog_table(turns))
    steps = features.step_table(turns, dialogs)
    parts = split.temporal_split(steps)
    train, valid, test = parts["train"], parts["valid"], parts["test"]
    y, w, cl = test["y"].to_numpy(), test["weight"].to_numpy(), test["client_id"].to_numpy()

    base = models.fit_baselines(train, valid)
    best = max(base, key=lambda k: stats.ap(valid["y"], base[k].predict(valid), valid["weight"]))
    content = [f for f in features.FEATURES if f not in features.BLOCKS["H4"]]
    m_content = models.fit_logreg(train, valid, content)
    m_full = models.fit_logreg(train, valid)
    p_best, p_content, p_full = base[best].predict(test), m_content.predict(test), m_full.predict(test)
    out = {"best_baseline": best,
           "content_only_vs_baseline": stats.compare_ap(y, p_content, p_best, cl, w, n_boot, seed),
           "content_only_pr_auc": stats.ap(y, p_content, w)}

    by_step = {}
    for name, cond in {"1": test["step"] == 1, "2": test["step"] == 2, "3+": test["step"] >= 3}.items():
        part = test[cond]
        if part["y"].nunique() < 2:
            continue
        idx = cond.to_numpy()
        by_step[name] = {"steps": int(cond.sum()), "positive_share": float(part["y"].mean()),
                         "logreg_pr_auc": stats.ap(part["y"], p_full[idx], np.ones(idx.sum())),
                         "baseline_pr_auc": stats.ap(part["y"], p_best[idx], np.ones(idx.sum()))}
    out["by_step"] = by_step
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--lexicon", choices=sorted(features.LEXICONS), default="base")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--out", default="reports/sensitivity.json")
    a = ap.parse_args()
    features.set_lexicon(a.lexicon)
    turns = pd.read_csv(a.data)
    result = {"lexicon": a.lexicon,
              "windows": {w: run_window(turns, w, a.n_boot) for w in (3, 7, 14)},
              **content_only_and_steps(turns, a.n_boot)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
