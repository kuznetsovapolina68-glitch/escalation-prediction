"""Какой точности оценок ждать при разном объёме выборки (симуляция на искусственных диалогах).

Для каждого объёма печатает число диалогов и средние по трём повторам: диалогов в тесте
и полуширину 95%-ДИ для основной гипотезы и H1–H3.

Запуск из корня: PYTHONPATH=. python scripts/precision_simulation.py
"""
import numpy as np

from escalation import experiment
from escalation.synthetic import generate

SIZES = ((2000, 600), (10000, 3000), (20000, 6000))  # (диалогов, клиентов)
HYPOTHESES = ("main", "H1", "H2", "H3")


def main() -> None:
    for n_dialogs, n_clients in SIZES:
        rows = []
        for seed in range(3):
            r = experiment.run(generate(n_clients, n_dialogs, seed=seed), n_boot=300, n_boot_coef=10, seed=seed)
            t = r["tests"]
            rows.append([r["sizes"]["test"]["dialogs"]] + [(t[k]["high"] - t[k]["low"]) / 2 for k in HYPOTHESES])
        print(n_dialogs, np.round(np.mean(rows, 0), 4), flush=True)


if __name__ == "__main__":
    main()
