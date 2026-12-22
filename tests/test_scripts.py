"""Тесты скриптов подготовки данных и проверки метки на маленьких искусственных примерах."""
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


clean_export = load("clean_export")
prepare_export = load("prepare_export")
annotation_sample = load("annotation_sample")


def test_clean_text_masks_ids_and_merchants():
    def clean(text):
        return clean_export.clean_text(text, re.compile(r"примербет", re.I))
    assert clean("строка<br/>вторая <b>жирно</b> &quot;да&quot;") == 'строка\nвторая жирно "да"'
    assert clean("заявка №12345, ID 4821") == "заявка №[ID], ID [ID]"
    assert clean("токен a1b2c3d4 и [НОМЕР]-008d-42aa-9f1e") == "токен [ID] и [ID]"
    assert clean("Пополняю ПримерБет") == "Пополняю [МЕРЧАНТ]"
    assert clean("заявки 500р от 12-12-2025") == "заявки 500р от 12-12-2025"  # суммы и даты не трогаем


def test_load_merchants(tmp_path):
    path = tmp_path / "merchants.txt"
    path.write_text("# комментарий\n\nпримербет\nдругой\\s?магазин\n", encoding="utf-8")
    assert clean_export.load_merchants(path).sub("[М]", "ПримерБет и Другой магазин") == "[М] и [М]"
    with pytest.raises(SystemExit):
        clean_export.load_merchants(tmp_path / "нет такого файла.txt")
    path.write_text("# только комментарий\n", encoding="utf-8")
    with pytest.raises(SystemExit):  # пустой шаблон совпал бы с каждой позицией текста
        clean_export.load_merchants(path)


def test_prepare_export_drops_duplicates_and_quick_restarts(tmp_path):
    base = dict(client_id="c1", started_at="2026-01-01 10:00", turn=1, role="client", text="вопрос",
                intent="withdrawal", operator_action="")
    rows = [dict(base, dialog_id="ok", dup_of="", quick_restart="false"),
            dict(base, dialog_id="dup", dup_of="ok", quick_restart="false"),
            dict(base, dialog_id="restart", dup_of="", quick_restart="true")]
    src, dst = tmp_path / "clean.csv", tmp_path / "prepared.csv"
    pd.DataFrame(rows).to_csv(src, index=False)
    prepare_export.main(src, dst)
    out = pd.read_csv(dst)
    assert list(out["dialog_id"]) == ["ok"] and list(out.columns) == prepare_export.COLUMNS


def test_weighted_rates_match_hand_calculation():
    labels = pd.DataFrame({"auto": [1, 1, 0, 0], "gold": [1, 0, 0, 0]})
    rates = annotation_sample.weighted_rates(labels, np.array([3.0, 3.0, 1.0, 1.0]))
    assert rates == pytest.approx({"gold_prevalence": 3 / 8, "auto_accuracy": 5 / 8, "ppv_auto1": 1 / 2,
                                   "npv_auto0": 1.0, "sensitivity": 1.0, "specificity": 2 / 5})


run_stage2 = load("run_stage2")


def write_raw(path, rows):
    pd.DataFrame([{c: r.get(c, "") for c in run_stage2.RAW_COLUMNS} for r in rows]).to_csv(path, index=False)


def test_stage2_checks_before_analysis(tmp_path):
    path = tmp_path / "export2.csv"
    write_raw(path, [dict(dialog_id="d1", client_id="new", started_at="2025-12-01 00:00"),
                     dict(dialog_id="d2", client_id="new2", started_at="2026-11-30 23:59")])
    checks = run_stage2.check_raw(path, {"old"}, dry_run=False)
    assert (checks["dialogs_raw"], checks["overlap_clients_with_stage1"]) == (2, 0)
    with pytest.raises(SystemExit):  # клиент уже был в первой выгрузке
        run_stage2.check_raw(path, {"new"}, dry_run=False)
    assert run_stage2.check_raw(path, {"new"}, dry_run=True)["overlap_clients_with_stage1"] == 1
    write_raw(path, [dict(dialog_id="d1", client_id="new", started_at="2026-12-01 00:00")])
    with pytest.raises(SystemExit):  # вне периода плана
        run_stage2.check_raw(path, set(), dry_run=False)
    pd.DataFrame({"dialog_id": ["d1"], "client_id": ["new"]}).to_csv(path, index=False)
    with pytest.raises(SystemExit):  # не тот формат
        run_stage2.check_raw(path, set(), dry_run=False)


def test_stage2_first_export_must_match_stage1(tmp_path):
    cols = ["dialog_id", "client_id", "started_at", "turn", "role", "text", "intent", "operator_action"]

    def write(path, dialogs):  # dialogs: (id, клиент, старт, число реплик)
        rows = [[d, c, s, t, "client" if t % 2 else "bot", "текст", "пополнение", ""]
                for d, c, s, n in dialogs for t in range(1, n + 1)]
        pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
        return path

    stage1 = write(tmp_path / "stage1.csv", [("d1", "c1", "2026-01-01 10:00:00", 2),
                                             ("d2", "c1", "2026-01-02 10:00:00", 1),
                                             ("d3", "c2", "2026-01-03 10:00:00", 1)])
    same = [("D1", "x1", "2026-01-01 10:00:00", 2), ("D2", "x1", "2026-01-02 10:00:00", 1),
            ("D3", "x2", "2026-01-03 10:00:00", 1)]
    # новые id и дубль D4, который очистка убрала, — у того же клиента: годится
    first = write(tmp_path / "first.csv", same + [("D4", "x1", "2026-01-02 10:00:00", 1)])
    assert run_stage2.check_first(first, stage1) | {"sha256": ""} == {
        "file": "first.csv", "sha256": "", "dialogs_stage1": 3, "clients": 2}
    bad = {"клиенты слиты": [same[0], same[1], ("D3", "x1", "2026-01-03 10:00:00", 1)],
           "нет диалога этапа 1": same[:2],
           "дубль у другого клиента": same + [("D4", "x2", "2026-01-02 10:00:00", 1)]}
    for dialogs in bad.values():
        with pytest.raises(SystemExit):
            run_stage2.check_first(write(tmp_path / "bad.csv", dialogs), stage1)


def test_stage2_runs_once(tmp_path):
    run_stage2.guard(tmp_path)  # результатов ещё нет
    (tmp_path / "decisions.md").write_text("итог", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_stage2.guard(tmp_path)


def test_stage2_summary_table():
    def t(d, lo, hi):
        return {"diff": d, "low": lo, "high": hi, "p": 0.1, "p_holm": 0.3}
    result = {"sizes": {"test": {"dialogs": 1321, "steps": 2353, "positive_share": 0.243}},
              "metrics": {"naive": {"pr_auc": 0.243, "low": 0.213, "high": 0.272}}, "best_baseline": "rule_steps",
              "tests": {h: t(0.031, -0.004, 0.064) for h in run_stage2.ROWS}
              | {"H2": t(-0.0004, -0.0011, 0.0003), "H3": t(-0.00001, -0.0003, 0.0002)},
              "decisions": {h: h == "H4" for h in run_stage2.ROWS}}
    info = {"started": "2027-03-01 10:00", "input": "export2.csv", "input_sha256": "ab" * 32,
            "checks": {"dialogs_raw": 30000, "clients_raw": 9000, "period": ["2025-12-01", "2026-11-30"],
                       "overlap_clients_with_stage1": 0},
            "code": {"commit": "c" * 40, "frozen_tag": "c" * 40, "changed_since_tag": "", "uncommitted": ""},
            "dialogs_after_cleaning": 24000, "deviations": [], "stage1": {"domain": result}}
    text = run_stage2.summarize({"domain": result}, info, dry_run=False)
    # основная: ДИ включает порог 0,05 -> без вывода; H2: верхняя граница ниже 0,02 -> отвергнута
    assert "| 0,05 | +0,031 [−0,004; 0,064] | 0,300 | без вывода | +0,031 [−0,004; 0,064] |" in text
    assert "| H2: шаги без прогресса | 0,02 | −0,0004 [−0,0011; 0,0003] | 0,300 | отвергнута |" in text
    assert "| 0,02 | 0,0000 [−0,0003; 0,0002] |" in text  # без «−0,0000»
    assert "**подтверждена**" in text and "ниже целевых 25\u00a0000" in text and "совпадает с тегом" in text
    assert "Отступления" not in text
    info["deviations"] = ["после очистки 9\u00a0000 диалогов, меньше минимума (запуск с --accept-small)"]
    assert "Отступления от плана при запуске" in run_stage2.summarize({"domain": result}, info, dry_run=False)
    dry = run_stage2.summarize({"domain": result}, info, dry_run=True)
    assert "НЕ результат" in dry and "совпадают с этапом 1 (`reports/main_domain.json`): да." in dry
    assert "Клиенты сверены" not in text
    info["first_export"] = {"file": "dialogs_1.csv", "sha256": "cd" * 32, "dialogs_stage1": 7784, "clients": 2902}
    text = run_stage2.summarize({"domain": result}, info, dry_run=False)
    assert "Клиенты сверены с первой выгрузкой dialogs_1.csv (sha256 cdcdcdcdcdcdcdcd…)" in text
    assert "все 7\u00a0784 диалогов этапа 1, клиенты (2\u00a0902) соответствуют один к одному." in text


def test_stage2_code_must_match_frozen_tag():
    ok = {"commit": "c" * 40, "frozen_tag": "c" * 40, "changed_since_tag": "", "uncommitted": ""}
    assert run_stage2.code_problem(ok) == ""
    assert "нет тега" in run_stage2.code_problem(ok | {"frozen_tag": None, "changed_since_tag": None})
    assert "escalation/features.py" in run_stage2.code_problem(ok | {"changed_since_tag": "escalation/features.py"})


flag_check = load("flag_check")


def test_flag_check_mapping_and_metrics(tmp_path):
    cols = ["dialog_id", "client_id", "started_at", "turn", "role", "intent", "operator_action"]
    stage1 = pd.DataFrame([["d1", "c1", "2026-04-01 10:00:00", 1, "client", "тема 1", ""],
                           ["d1", "c1", "2026-04-01 10:00:00", 2, "bot", "тема 1", ""],
                           ["d2", "c2", "2026-04-02 10:00:00", 1, "client", "тема 2", ""]], columns=cols)
    first = stage1.replace({"d1": "D1", "d2": "D2", "c1": "x1", "c2": "x2"}).astype(str)
    first["manual_action_7d"] = ["yes", "yes", "no"]
    dup = first.iloc[[2]].replace({"D2": "D3"})  # дубль D2, убранный очисткой, с тем же флагом
    flags = flag_check.flags_for(stage1.astype(str), pd.concat([first, dup]))
    assert flags.to_dict() == {"d1": "yes", "d2": "no"}
    with pytest.raises(SystemExit):  # у дублей разные флаги — сопоставление неоднозначно
        flag_check.flags_for(stage1.astype(str), pd.concat([first, dup.assign(manual_action_7d="yes")]))
    m = flag_check.metrics(pd.DataFrame({"y": [1, 1, 0, 0], "flag": ["yes", "no", "no", "no"]}))
    # совпадение 3/4; κ = (0,75 − 0,5) / (1 − 0,5); флаг после y = 1 — 1/2, после y = 0 — 0
    assert (m["agreement"], m["flag_if_y1"], m["flag_if_y0"]) == (0.75, 0.5, 0.0)
    assert m["kappa"] == pytest.approx(0.5)
