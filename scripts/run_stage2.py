"""Этап 2: однократная подтверждающая проверка на второй выгрузке компании-партнёра.

План, пороги и правила — docs/preregistration_stage2.md. Запуск из корня, один раз:
    python scripts/run_stage2.py путь/к/выгрузке_2.csv --first путь/к/выгрузке_1.csv

--first — первая выгрузка с теми же хешами id, что у второй (компания пересобрала обе выгрузки
одним запуском с новой солью). Без него клиенты сверяются с data/dialogs.csv: это верно, только
если хеши не менялись.

Что делает:
  1. Сверяет код с замороженной версией (тег stage2-frozen) и проверяет выгрузку до анализа:
     нужные колонки, период старта диалогов, нет клиентов первой выгрузки. Файл из --first
     сначала сверяется с data/dialogs.csv: в нём должны найтись все диалоги этапа 1, а клиенты —
     соответствовать один к одному.
  2. Чистит выгрузку теми же скриптами, что и на этапе 1: clean_export.py, затем prepare_export.py.
     Промежуточные файлы — в data/stage2/ (папка data/ в git не попадает).
  3. Проверяет объём после очистки: минимум 12 500 диалогов, целевой объём — 25 000.
  4. Запускает эксперимент: основная конфигурация — доменные словари, дополнительно — исходные.
  5. Пишет в reports/stage2/: stage2_domain.json, stage2_base.json, provenance.json
     (версия кода, хеш входного файла, итоги проверок) и последним — decisions.md.

Если проверка не пройдена, анализ не запускается. Обойти можно только флагами
--accept-small и --allow-code-changes; это отступление от плана, оно пишется в decisions.md.
Повторный запуск запрещён: если reports/stage2/decisions.md уже есть, скрипт останавливается.

Проверочный прогон на первой выгрузке (это не результат этапа 2):
    python scripts/run_stage2.py "dialogs (1).csv" --dry-run
пишет в reports/stage2_dry_run/ и data/stage2_dry_run/ и сверяет числа с этапом 1;
код, пересечение клиентов и объём не проверяет, запускается сколько угодно раз.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from escalation import data, experiment, features  # noqa: E402

RAW_COLUMNS = ["dialog_id", "client_id", "started_at", "turn", "role", "text", "intent",
               "operator_action", "is_button", "message_type", "seconds_since_prev"]
PERIOD = ("2025-12-01", "2026-11-30")  # дата старта диалога, обе границы включительно
# Расчёт объёма: power() из scripts/extra_analyses.py по reports/main_domain.json (этап 1).
MIN_DIALOGS, TARGET_DIALOGS = 12_500, 25_000
LEXICONS = ("domain", "base")  # первая — основная конфигурация
N_BOOT = 1000
FROZEN_TAG = "stage2-frozen"
# код, от которого зависит результат запуска
FROZEN_PATHS = ["escalation", "scripts/run_stage2.py", "scripts/clean_export.py", "scripts/prepare_export.py"]
MERCHANTS = ROOT / "data" / "merchants.txt"
ROWS = {"main": "Основная: LogReg лучше простой модели", "H1": "H1: сложность запроса",
        "H2": "H2: шаги без прогресса", "H3": "H3: негативная тональность",
        "H4": "H4: контекст клиента (весь Q4)"}
PARTS = {"train": "обучение (Q1–Q2)", "valid": "валидация (Q3)", "test": "тест (Q4, новые клиенты)",
         "test_full": "весь Q4 (для H4)"}
MODELS = {"naive": "доля класса", "rule_steps": "правило по числу шагов", "sentiment_only": "только тональность",
          "logreg_multi": "LogReg, все факторы", "boosting": "бустинг, все факторы"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def guard(out_dir: Path) -> None:
    if (out_dir / "decisions.md").exists():
        sys.exit(f"Этап 2 уже проведён: {out_dir / 'decisions.md'}. По плану анализ запускается один раз; "
                 "всё дальнейшее — разведочный анализ, его делают отдельными скриптами.")


def check_raw(path: Path, stage1_clients: set, dry_run: bool) -> dict:
    """Проверки до анализа. Любая ошибка останавливает запуск, пока ничего не посчитано."""
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in RAW_COLUMNS if c not in header]
    if missing:
        sys.exit(f"В выгрузке нет колонок {missing}: нужен тот же формат, что у первой выгрузки.")
    df = pd.read_csv(path, usecols=["dialog_id", "client_id", "started_at"], dtype=str, keep_default_na=False)
    started = pd.to_datetime(df["started_at"])
    lo, hi = started.min(), started.max()
    if lo < pd.Timestamp(PERIOD[0]) or hi >= pd.Timestamp(PERIOD[1]) + pd.Timedelta(days=1):
        sys.exit(f"Диалоги начинаются {lo:%Y-%m-%d} … {hi:%Y-%m-%d}, а по плану период {PERIOD[0]} … {PERIOD[1]}.")
    overlap = len(set(df["client_id"]) & stage1_clients)
    if overlap and not dry_run:
        sys.exit(f"Клиентов первой выгрузки во второй: {overlap}. Этап 2 проверяет перенос на новых клиентов — "
                 "нужна выгрузка без них.")
    return {"dialogs_raw": int(df["dialog_id"].nunique()), "clients_raw": int(df["client_id"].nunique()),
            "period": [f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}"], "overlap_clients_with_stage1": overlap}


KEY_COLUMNS = ["turn", "role", "intent", "operator_action"]


def dialog_keys(df: pd.DataFrame) -> pd.Series:
    """Отпечаток диалога без id и текста (текст меняет очистка): время старта и по каждой реплике —
    номер, роль, интент, тип ответа оператора. Индекс — dialog_id."""
    df = df.assign(_turn=df["turn"].astype(int)).sort_values(["dialog_id", "_turn"])
    turns = df[KEY_COLUMNS].astype(str).agg(":".join, axis=1).groupby(df["dialog_id"]).agg(";".join)
    return df.groupby("dialog_id")["started_at"].first().astype(str) + "|" + turns


def check_first(first: Path, stage1: Path) -> dict:
    """Первая выгрузка с новыми id годится для проверки новизны клиентов, только если это те же данные,
    что на этапе 1: каждый диалог этапа 1 находится в ней (дубли, убранные очисткой, — у того же клиента),
    а клиенты соответствуют один к одному."""
    cols = ["dialog_id", "client_id", "started_at", *KEY_COLUMNS]
    new, old = (pd.read_csv(p, usecols=cols, dtype=str, keep_default_na=False) for p in (first, stage1))
    kn, ko = dialog_keys(new), dialog_keys(old)
    client_new = new.groupby("dialog_id")["client_id"].first()
    client_old = old.groupby("dialog_id")["client_id"].first()
    hit = client_new.groupby(kn).agg(["nunique", "first"]).reindex(ko.values)
    if hit["nunique"].ne(1).any():  # не найден (NaN) или найден у разных клиентов
        sys.exit(f"{first.name}: {int(hit['nunique'].ne(1).sum())} диалогов этапа 1 в ней не найдены однозначно. "
                 "Это не та же первая выгрузка — клиентов второй выгрузки по ней сверять нельзя.")
    pairs = pd.DataFrame({"old": client_old[ko.index].values, "new": hit["first"].values})
    one_to_one = (pairs.groupby("old")["new"].nunique().eq(1).all() and pairs.groupby("new")["old"].nunique().eq(1).all()
                  and new["client_id"].nunique() == old["client_id"].nunique())
    if not one_to_one:
        sys.exit(f"{first.name}: клиенты не соответствуют клиентам этапа 1 один к одному — "
                 "клиентов второй выгрузки по ней сверять нельзя.")
    return {"file": first.name, "sha256": sha256(first), "dialogs_stage1": int(len(ko)),
            "clients": int(old["client_id"].nunique())}


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_version() -> dict:
    tag = git("rev-parse", "-q", "--verify", f"refs/tags/{FROZEN_TAG}^{{commit}}")
    return {"commit": git("rev-parse", "HEAD"), "frozen_tag": tag or None,
            "changed_since_tag": git("diff", "--name-only", tag, "--", *FROZEN_PATHS) if tag else None,
            "uncommitted": git("status", "--porcelain", "--", *FROZEN_PATHS)}


def code_problem(code: dict) -> str:
    """Почему код нельзя считать замороженным; пустая строка — всё в порядке."""
    if not code["frozen_tag"]:
        return f"нет тега {FROZEN_TAG}: непонятно, тот ли это код, что зафиксирован в плане"
    if code["changed_since_tag"]:
        return f"код изменён после тега {FROZEN_TAG}: {', '.join(code['changed_since_tag'].split())}"
    return ""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def num(x: float, digits: int = 3, sign: bool = False) -> str:
    x = 0.0 if round(x, digits) == 0 else x  # без «−0,000»
    return f"{x:{'+' if sign and x else ''}.{digits}f}".replace("-", "−").replace(".", ",")


def count(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def pvalue(p: float) -> str:
    return "< 0,001" if p < 0.001 else num(p)


def interval(t: dict, sign: bool = True) -> str:
    d = 4 if max(abs(t["diff"]), abs(t["low"]), abs(t["high"])) < 0.01 else 3
    return f"{num(t['diff'], d, sign)} [{num(t['low'], d)}; {num(t['high'], d)}]"


def verdict(h: str, t: dict, confirmed: bool) -> str:
    """Три исхода из плана: правило выполнено / выигрыш точно меньше порога / данных не хватило."""
    margin = experiment.MAIN_MARGIN if h == "main" else experiment.ABLATION_MARGIN
    if confirmed:
        return "**подтверждена**"
    return "отвергнута" if t["high"] < margin else "без вывода"


def same_numbers(a: dict, b: dict) -> bool:
    """Совпадают ли PR-AUC и все сравнения (для проверочного прогона на данных этапа 1)."""
    pairs = [(a["metrics"][k][f], b["metrics"][k][f]) for k in a["metrics"] for f in ("pr_auc", "low", "high")]
    pairs += [(a["tests"][h][f], b["tests"][h][f]) for h in a["tests"] for f in ("diff", "low", "high", "p_holm")]
    return bool(np.allclose(*zip(*pairs), rtol=0, atol=1e-9)) and a["decisions"] == b["decisions"]


def section(r: dict, stage1: dict | None) -> list[str]:
    lines = ["| Часть | Диалогов | Шагов | Доля y = 1 |", "|---|---|---|---|"]
    lines += [f"| {PARTS.get(k, k)} | {count(v['dialogs'])} | {count(v['steps'])} | {num(v['positive_share'])} |"
              for k, v in r["sizes"].items()]
    lines += ["", "| Модель | PR-AUC | 95%-ДИ |", "|---|---|---|"]
    lines += [f"| {MODELS.get(k, k)} | {num(m['pr_auc'])} | [{num(m['low'])}; {num(m['high'])}] |"
              for k, m in r["metrics"].items()]
    lines += ["", f"Лучшая простая модель (выбрана на валидации): {MODELS.get(r['best_baseline'], r['best_baseline'])}.",
              "", "| Гипотеза | Порог | ΔPR-AUC [95%-ДИ] | p (Хольм) | Итог | Этап 1 |", "|---|---|---|---|---|---|"]
    for h, label in ROWS.items():
        t = r["tests"][h]
        margin = experiment.MAIN_MARGIN if h == "main" else experiment.ABLATION_MARGIN
        before = interval(stage1["tests"][h]) if stage1 else "—"
        lines.append(f"| {label} | {num(margin, 2)} | {interval(t)} | {pvalue(t['p_holm'])} | "
                     f"{verdict(h, t, r['decisions'][h])} | {before} |")
    return lines


def summarize(results: dict, info: dict, dry_run: bool) -> str:
    title = ("# Проверочный прогон на первой выгрузке — НЕ результат этапа 2" if dry_run
             else "# Этап 2: подтверждающая проверка на новых клиентах")
    c, code, n = info["checks"], info["code"], info["dialogs_after_cleaning"]
    size = (f"меньше минимума {count(MIN_DIALOGS)}" if n < MIN_DIALOGS
            else f"ниже целевых {count(TARGET_DIALOGS)}" if n < TARGET_DIALOGS
            else f"не меньше целевых {count(TARGET_DIALOGS)}")
    lines = [title, "",
             f"Запуск {info['started']}. Код: коммит {code['commit'][:12] or '—'}, "
             + (code_problem(code) or f"совпадает с тегом {FROZEN_TAG}") + ".",
             f"Входной файл: {info['input']} (sha256 {info['input_sha256'][:16]}…).",
             f"Выгрузка: диалогов {count(c['dialogs_raw'])}, клиентов {count(c['clients_raw'])}, "
             f"старт {c['period'][0]} … {c['period'][1]}; из них клиентов первой выгрузки "
             f"{count(c['overlap_clients_with_stage1'])}.",
             f"После очистки диалогов {count(n)} ({size}).", ""]
    first = info.get("first_export")
    if first:
        lines[-1:-1] = [f"Клиенты сверены с первой выгрузкой {first['file']} (sha256 {first['sha256'][:16]}…), "
                        "у которой те же хеши id, что у второй. В ней найдены все "
                        f"{count(first['dialogs_stage1'])} диалогов этапа 1, клиенты ({count(first['clients'])}) "
                        "соответствуют один к одному."]
    if dry_run:
        stage1 = info["stage1"].get(LEXICONS[0])
        same = stage1 is not None and same_numbers(results[LEXICONS[0]], stage1)
        lines += ["Числа совпадают с этапом 1 (`reports/main_domain.json`): " + ("да." if same else "**НЕТ**."), ""]
    elif info["deviations"]:
        lines += ["**Отступления от плана при запуске** (записать в docs/preregistration_stage2.md):", ""]
        lines += [f"- {d}" for d in info["deviations"]] + [""]
    for lex, r in results.items():
        main = lex == LEXICONS[0]
        lines += [f"## {'Основная конфигурация' if main else 'Дополнительно'}: "
                  f"{'доменные' if lex == 'domain' else 'исходные'} словари", ""]
        lines += section(r, info["stage1"].get(lex)) + [""]
    lines += ["Итог: **подтверждена** — правило плана выполнено; отвергнута — верхняя граница 95%-ДИ ниже порога, "
              "выигрыш меньше практически значимого; без вывода — ДИ включает порог, данных не хватило.",
              "Решения — по основной конфигурации. Всё, что считается сверх этого скрипта, — разведочный анализ.", ""]
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, help="вторая выгрузка компании (CSV в формате первой)")
    ap.add_argument("--first", type=Path,
                    help="первая выгрузка с теми же хешами id, что у второй (если компания пересобрала обе); "
                         "без него клиенты сверяются с data/dialogs.csv")
    ap.add_argument("--dry-run", action="store_true", help="проверочный прогон на первой выгрузке")
    ap.add_argument("--accept-small", action="store_true",
                    help=f"продолжить, если после очистки меньше {MIN_DIALOGS} диалогов (отступление от плана)")
    ap.add_argument("--allow-code-changes", action="store_true",
                    help=f"продолжить с кодом, отличным от тега {FROZEN_TAG} (отступление от плана)")
    a = ap.parse_args(argv)
    suffix = "stage2_dry_run" if a.dry_run else "stage2"
    out, work = ROOT / "reports" / suffix, ROOT / "data" / suffix
    if not a.dry_run:
        guard(out)
    deviations = []
    code = code_version()
    if code_problem(code) and not a.dry_run:
        if not a.allow_code_changes:
            sys.exit(f"Анализ не запущен: {code_problem(code)}. См. docs/preregistration_stage2.md.")
        deviations.append(f"{code_problem(code)} (запуск с --allow-code-changes)")
    stage1_path = ROOT / "data" / "dialogs.csv"
    if not stage1_path.exists() and not a.dry_run:
        sys.exit("Нет data/dialogs.csv первой выгрузки: без него нельзя проверить, что клиенты новые.")
    first = check_first(a.first, stage1_path) if a.first else None
    clients_from = a.first if a.first else stage1_path
    stage1_clients = (set(pd.read_csv(clients_from, usecols=["client_id"], dtype=str)["client_id"])
                      if clients_from.exists() else set())
    info = {"started": datetime.now().strftime("%Y-%m-%d %H:%M"), "dry_run": a.dry_run, "input": a.raw.name,
            "input_sha256": sha256(a.raw), "first_export": first,
            "checks": check_raw(a.raw, stage1_clients, a.dry_run), "code": code,
            "merchants_sha256": sha256(MERCHANTS) if MERCHANTS.exists() else None,
            "n_boot": N_BOOT, "lexicons": list(LEXICONS),
            "margins": {"main": experiment.MAIN_MARGIN, "ablation": experiment.ABLATION_MARGIN}}

    work.mkdir(parents=True, exist_ok=True)
    clean, prepared = work / "clean.csv", work / "prepared.csv"
    load_script("clean_export").main(str(a.raw), str(clean))
    load_script("prepare_export").main(str(clean), str(prepared))
    n = int(pd.read_csv(prepared, usecols=["dialog_id"], dtype=str)["dialog_id"].nunique())
    info["dialogs_after_cleaning"] = n
    if n < MIN_DIALOGS and not a.dry_run:
        if not a.accept_small:
            sys.exit(f"После очистки диалогов {n} — меньше минимума {MIN_DIALOGS}. Анализ не запускался. "
                     "Лучше дождаться полной выгрузки; запуск на меньшей — только флагом --accept-small, "
                     "как отступление от плана.")
        deviations.append(f"после очистки диалогов {count(n)} — меньше минимума {count(MIN_DIALOGS)} "
                          "(запуск с --accept-small)")
    info["deviations"] = deviations

    turns = data.load(prepared)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for lex in LEXICONS:
        features.set_lexicon(lex)
        print(f"Эксперимент, словари {lex}…", flush=True)
        results[lex] = {"data": str(prepared.relative_to(ROOT)), "lexicon": lex, **experiment.run(turns, N_BOOT)}
        (out / f"stage2_{lex}.json").write_text(
            json.dumps(results[lex], ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    stage1_files = {lex: ROOT / "reports" / f"main_{lex}.json" for lex in LEXICONS}
    info["stage1"] = {lex: json.loads(p.read_text(encoding="utf-8")) for lex, p in stage1_files.items() if p.exists()}
    (out / "provenance.json").write_text(json.dumps({k: v for k, v in info.items() if k != "stage1"},
                                                    ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "decisions.md").write_text(summarize(results, info, a.dry_run), encoding="utf-8")  # последним: признак завершения
    print(f"Решения (доменные словари): {results[LEXICONS[0]]['decisions']}\nИтог: {out / 'decisions.md'}")


if __name__ == "__main__":
    main()
