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
