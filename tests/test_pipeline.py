import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from escalation import data, experiment, features, labels, split, stats
from escalation.synthetic import generate


def dialog(did, client, when, roles, intent="a", action=None, texts=None):
    texts = texts or ["текст"] * len(roles)
    return [dict(dialog_id=did, client_id=client, started_at=when, turn=i, role=r, text=t,
                 intent=intent, operator_action=action) for i, (r, t) in enumerate(zip(roles, texts))]


def test_mask_pii():
    s = data.mask_pii("Пишите ivan@mail.ru, тел. +7 (912) 345-67-89, карта 4111 1111 1111 1111, договор 12345678")
    assert s == "Пишите <EMAIL>, тел. <PHONE>, карта <CARD>, договор <NUMBER>"
    assert data.mask_pii("заказ 12 на 500 рублей") == "заказ 12 на 500 рублей"


def test_label_rules():
    t = pd.DataFrame(
        dialog("need", "c1", "2025-01-01", ["client", "operator"], action="beyond_bot")
        + dialog("extra", "c2", "2025-01-01", ["client", "operator"], action="template")
        + dialog("missed", "c3", "2025-01-01", ["client", "bot"])
        + dialog("missed2", "c3", "2025-01-05", ["client", "bot"])
        + dialog("other_intent", "c4", "2025-01-01", ["client", "bot"])
        + dialog("other_intent2", "c4", "2025-01-03", ["client", "bot"], intent="b")
        + dialog("late", "c5", "2025-02-01", ["client", "bot"]))
    y = labels.label_dialogs(labels.dialog_table(data.prepare(t)))["y"]
    assert (y["need"], y["extra"], y["missed"], y["missed2"], y["other_intent"]) == (1, 0, 1, 0, 0)
    assert np.isnan(y["late"])  # семь дней ещё не прошли


def test_each_trigger():
    def last(roles, texts):
        return features.dialog_steps(roles, texts)[-1]
    c, b = "client", "bot"
    assert last([c, b, c, b, c], ["вопрос", "Откройте раздел", "ладно", "Откройте раздел", "хм"])["ct_bot_repeat"] == 1
    assert last([c, b, c], ["вопрос", "ответ", "это не помогло"])["ct_dissatisfaction"] == 1
    assert last([c, b, c], ["где мой заказ", "ответ", "Где мой заказ?"])["ct_intent_repeat"] == 1
    assert last([c, b, b, c], ["вопрос", "Номер заказа?", "Вы здесь", "да"])["ct_no_answer"] == 1
    short = last([c, b, c, b, c], ["вопрос", "раз", "да", "совсем другое", "да"])
    assert short["ct_intent_repeat"] == 0
    clean = last([c, b, c], ["где мой заказ", "В пути", "спасибо"])
    assert clean["ct"] == 0


def test_features_do_not_see_future():
    roles = ["client", "bot", "client", "bot", "client"]
    a = features.dialog_steps(roles, ["раз", "два", "три", "четыре", "пять"])
    b = features.dialog_steps(roles, ["раз", "два", "три", "ужас", "не помогло, кошмар"])
    assert a[:2] == b[:2] and a[2] != b[2]


def test_text_after_handoff_is_ignored():
    assert len(features.dialog_steps(["client", "operator", "client"], ["а", "б", "ужас"])) == 1


def test_split_is_disjoint_in_time_and_clients():
    t = data.prepare(generate())
    parts = split.temporal_split(features.step_table(t, labels.label_dialogs(labels.dialog_table(t))))
    ids = {k: set(parts[k]["client_id"]) for k in ("train", "valid", "test")}
    assert not ids["train"] & ids["valid"] and not (ids["train"] | ids["valid"]) & ids["test"]
    assert parts["train"]["started_at"].max() < parts["valid"]["started_at"].min()
    assert parts["valid"]["started_at"].max() < parts["test"]["started_at"].min()


def test_statistics_against_references():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    a, b = y + rng.normal(0, 1, 300), rng.normal(0, 1, 300)
    d = stats.delong(y, a, b)
    assert d["auc_a"] == pytest.approx(roc_auc_score(y, a)) and d["p"] < .001
    assert stats.delong(y, a, a)["p"] == 1.0
    assert stats.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    r1, r2 = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    assert stats.cohen_kappa(r1, r2) == pytest.approx(cohen_kappa_score(r1, r2))


def test_riley_matches_published_example():
    # Пример из Riley et al. (BMJ, 2020): 24 параметра, доля событий 0,174, R2_CS = 0,288 -> 662
    f = .174
    max_r2 = 1 - np.exp(2 * (f * np.log(f) + (1 - f) * np.log(1 - f)))
    assert stats.riley_sample_size(24, f, .288 / max_r2) == 662


def test_pipeline_finds_signal_and_rejects_null():
    """Главная проверка: есть связь — находим, связи нет — не выдумываем."""
    found = experiment.run(generate(signal=1.0), n_boot=300, n_boot_coef=50)
    null = experiment.run(generate(signal=0.0), n_boot=300, n_boot_coef=50)
    assert found["decisions"]["main"] and not any(null["decisions"].values())
