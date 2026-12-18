"""Контроль ложных находок на искусственных диалогах.

10 наборов без связи признаков с исходом (signal = 0): сколько раз подтвердилась основная
гипотеза и сколько раз — хотя бы одна из H1–H4. Затем 10 наборов со связью (signal = 1):
сколько раз подтвердилась основная гипотеза.

Запуск из корня: PYTHONPATH=. python scripts/null_control.py
"""
from escalation import experiment
from escalation.synthetic import generate

N_SETS = 10


def main() -> None:
    main_found = sub_found = 0
    for s in range(N_SETS):
        decisions = experiment.run(generate(signal=0.0, seed=100 + s), n_boot=300, n_boot_coef=40)["decisions"]
        main_found += decisions["main"]
        sub_found += any(decisions[h] for h in ("H1", "H2", "H3", "H4"))
    print("null: main", main_found, f"/{N_SETS}, sub", sub_found, f"/{N_SETS}")

    signal_found = sum(
        experiment.run(generate(signal=1.0, seed=200 + s), n_boot=300, n_boot_coef=10)["decisions"]["main"]
        for s in range(N_SETS))
    print("signal main", signal_found, f"/{N_SETS}")


if __name__ == "__main__":
    main()
