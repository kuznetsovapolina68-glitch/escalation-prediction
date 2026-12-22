"""Проверка метки по флагу ручного действия (данные этапа 1).

Компания добавила в пересобранную первую выгрузку флаг manual_action_7d: было ли за 7 дней
после старта диалога ручное решение сотрудника по платежу клиента (yes / no / unknown).
По плану (docs/preregistration_stage2.md, «Данные» и «Проверка метки») флаг используется только
для проверки метки, как ручная разметка: доля совпадений с авто-меткой. Сама метка не меняется.

Флаг надёжен (yes / no) для диалогов, начатых с 23.03.2026; до этой даты в нём только unknown
или yes, поэтому считаются диалоги с этой даты. Метка — как в эксперименте: escalation/labels.py
по data/dialogs.csv. Диалоги этапа 1 сопоставляются с пересобранной выгрузкой без id — по тому же
отпечатку, что в scripts/run_stage2.py (время старта, номера и роли реплик, интент, тип ответа).

Запуск из корня:
    python scripts/flag_check.py путь/к/первой_выгрузке_пересобранной.csv --out reports/flag_check
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from escalation import data, labels, stats  # noqa: E402

RELIABLE_FROM = pd.Timestamp("2026-03-23")
SUMMER = pd.Timestamp("2026-06-01")  # с июня доля «yes» ниже, а граница 7 дней приблизительна
N_BOOT = 2000


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flags_for(stage1_raw: pd.DataFrame, first: pd.DataFrame) -> pd.Series:
    """Флаг для каждого диалога этапа 1 (индекс — его dialog_id)."""
    keys = load_script("run_stage2").dialog_keys
    kn, ko = keys(first), keys(stage1_raw)
    flag = first.groupby("dialog_id")["manual_action_7d"].first()
    hit = flag.groupby(kn).agg(["nunique", "first"]).reindex(ko.values)
    if hit["nunique"].ne(1).any():  # не найден или у дублей разные флаги
        sys.exit(f"Флаг не определяется однозначно для {int(hit['nunique'].ne(1).sum())} диалогов этапа 1.")
    return pd.Series(hit["first"].values, index=ko.index, name="flag")


def metrics(t: pd.DataFrame) -> dict:
    """t: y (0/1 — авто-метка), flag (yes/no)."""
    a, g = t["y"].to_numpy().astype(int), (t["flag"] == "yes").to_numpy().astype(int)
    if len(set(a)) < 2 or len(set(g)) < 2:
        return {}
    flag_y1, flag_y0 = g[a == 1].mean(), g[a == 0].mean()
    return {"agreement": float((a == g).mean()), "kappa": float(stats.cohen_kappa(a, g)),
            "flag_if_y1": float(flag_y1), "flag_if_y0": float(flag_y0),
            "ratio": float(flag_y1 / flag_y0) if flag_y0 > 0 else float("nan"),
            "y1_if_flag": float(a[g == 1].mean()), "y1_if_no_flag": float(a[g == 0].mean())}


def client_bootstrap(t: pd.DataFrame, n_boot=N_BOOT, seed=0) -> pd.DataFrame:
    """Перевыборка клиентов: диалоги одного клиента зависимы."""
    rng = np.random.default_rng(seed)
    groups = list(t.groupby("client_id").indices.values())
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        out.append(metrics(t.iloc[idx]))
    return pd.DataFrame(out)


def summarize(t: pd.DataFrame) -> dict:
    m = metrics(t)
    b = client_bootstrap(t)
    ci = {k: [float(b[k].quantile(.025)), float(b[k].quantile(.975))] for k in ("agreement", "kappa", "ratio")}
    return {"dialogs": int(len(t)), "clients": int(t["client_id"].nunique()), "share_y1": float(t["y"].mean()),
            "share_flag": float((t["flag"] == "yes").mean()), **m, "ci": ci}


def table(stage1_path: Path, first_path: Path) -> pd.DataFrame:
    """Диалоги этапа 1 с меткой y и флагом, только надёжный период и известные y и флаг."""
    load_script("run_stage2").check_first(first_path, stage1_path)  # та же первая выгрузка, иначе выход
    read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    d = labels.label_dialogs(labels.dialog_table(data.load(stage1_path)))
    d["flag"] = flags_for(read(stage1_path), read(first_path)).reindex(d.index)
    keep = (d["started_at"] >= RELIABLE_FROM) & d["y"].notna() & d["flag"].isin(["yes", "no"])
    return d.loc[keep].reset_index()


def num(x, digits=2):
    return "—" if x is None or pd.isna(x) else f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def report(res: dict, first_path: Path) -> str:
    rows = {"all": "Все диалоги", "handoff": "С передачей оператору (метка по ответу)",
            "no_handoff": "Без передачи (метка по повторному обращению)",
            "spring": "23.03–31.05.2026", "summer": "01.06–30.11.2026"}
    a = res["all"]
    lines = ["# Проверка метки по флагу ручного действия (данные этапа 1)", "",
             f"Флаг — из пересобранной первой выгрузки `{first_path.name}`; метка — как в эксперименте. "
             f"Диалоги, начатые с 23.03.2026 (флаг надёжен), с известными меткой и флагом: "
             f"{a['dialogs']} диалогов, {a['clients']} клиентов. 95%-ДИ — бутстрэп по клиентам, {N_BOOT} выборок.", "",
             "| Срез | Диалогов | Доля y = 1 | Доля флага | Совпадение | κ | Флаг при y = 1 | Флаг при y = 0 "
             "| Отношение |", "|---|---|---|---|---|---|---|---|---|"]
    for key, name in rows.items():
        r = res[key]
        if "kappa" not in r:
            continue
        lines.append(f"| {name} | {r['dialogs']} | {num(r['share_y1'])} | {num(r['share_flag'])} "
                     f"| {num(r['agreement'])} [{num(r['ci']['agreement'][0])}; {num(r['ci']['agreement'][1])}] "
                     f"| {num(r['kappa'])} [{num(r['ci']['kappa'][0])}; {num(r['ci']['kappa'][1])}] "
                     f"| {num(r['flag_if_y1'])} | {num(r['flag_if_y0'])} "
                     f"| {num(r['ratio'])} [{num(r['ci']['ratio'][0])}; {num(r['ci']['ratio'][1])}] |")
    lines += ["", "Совпадение — доля диалогов, где метка и флаг говорят одно и то же; κ — то же за вычетом "
              "случайного совпадения; отношение — во сколько раз ручное действие чаще после диалогов с y = 1, "
              "чем с y = 0 (1 — связи нет).",
              "", "Флаг и метка измеряют разное: флаг — ручное решение сотрудника по платежу за 7 дней, метка — "
              "понадобился ли нешаблонный ответ оператора или клиент вернулся с тем же вопросом за 7 дней. "
              "Полного совпадения не ожидается; проверяется, есть ли между ними связь. Срезы — разведочные.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("first", type=Path, help="пересобранная первая выгрузка с колонкой manual_action_7d")
    ap.add_argument("--stage1", type=Path, default=ROOT / "data" / "dialogs.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "flag_check")
    a = ap.parse_args(argv)
    t = table(a.stage1, a.first)
    parts = {"all": t, "handoff": t[t["handoff"]], "no_handoff": t[~t["handoff"]],
             "spring": t[t["started_at"] < SUMMER], "summer": t[t["started_at"] >= SUMMER]}
    res = {k: summarize(v) if len(v) else {} for k, v in parts.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "flag_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    text = report(res, a.first)
    (a.out / "flag_check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
