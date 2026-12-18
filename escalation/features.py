"""Признаки на шаге t. Используются только реплики до шага t включительно
и прошлые диалоги клиента, поэтому будущее в признаки не попадает."""
import re
import zlib

import numpy as np
import pandas as pd

TRIGGERS = ["ct_bot_repeat", "ct_dissatisfaction", "ct_intent_repeat", "ct_no_answer"]
BLOCKS = {
    "H1": ["cc"],
    "H2": ["ct"],
    "H3": ["sentiment_neg"],
    "H4": ["ctx_dialogs_30d", "ctx_handoffs_30d"],
}
FEATURES = [f for block in BLOCKS.values() for f in block]

# Списки намеренно не пересекаются, иначе CT и тональность измеряли бы одно и то же.
DISSATISFACTION = re.compile(
    r"не помог|не работает|опять|сколько можно|уже (?:писал|говорил|спрашивал)|не то\b|бесполезн", re.I)
NEGATIVE = re.compile(r"ужас|кошмар|плох|отврат|безобраз|возмут|зл(?:юсь|ит)|разочаров", re.I)
REFUSAL = re.compile(r"^\W*(?:не знаю|не понял|не понимаю|какая разница)", re.I)

# Доменные словари (дополнительный эксперимент, --lexicon domain). Составлены по смыслу
# для поддержки платёжного сервиса, без подбора по метке. Тоже не пересекаются:
# недовольство = жалоба на ход решения (ожидание, повтор, «ау»), тональность = оценка и агрессия.
DOMAIN_DISSATISFACTION = re.compile(
    r"сколько (?:можно|ждать|ещ[её])|долго|до сих пор|вс[её] ещ[её]|уже \d+\s*(?:час|дн|сут|мин)"
    r"|который (?:день|час)|опять|снова|не помог|не работает|бесполезн|уже (?:писал|говорил|спрашивал)"
    r"|ответьте|^\W*(?:ау|алло|эй)\W*$|есть кто|^\W*\?+\W*$", re.I)
DOMAIN_NEGATIVE = re.compile(
    r"мошен|обман|развод|кидал|\bвор[ыа]?\b|украл|кинули|лохотрон|позор|ужас|кошмар|плох|отврат|безобраз"
    r"|возмут|беси[тш]|достал|задолбал|охренел|офигел|полици|\bсуд\b|в суд|прокурат|жалоб|роспотреб"
    r"|\bх[уy][йяеёи]|\bп[иі]зд|\bбля|\b(?:на|за|вы|от|по|у)?[её]б[аеуил]|сук[аи]\b|!{2,}", re.I)
LEXICONS = {
    "base": (DISSATISFACTION, NEGATIVE),
    "domain": (DOMAIN_DISSATISFACTION, DOMAIN_NEGATIVE),
}


def set_lexicon(name: str) -> None:
    """Переключает словари недовольства (H2) и тональности (H3): base или domain."""
    global DISSATISFACTION, NEGATIVE
    DISSATISFACTION, NEGATIVE = LEXICONS[name]


BOT_REPEAT, CLIENT_SIM = 0.6, 0.6
MIN_WORDS = 3  # «да», «спасибо» повторяются в любом диалоге и не означают повтор вопроса


def _grams(text: str) -> set:
    t = re.sub(r"\W+", " ", text.lower()).strip()
    return {t[i:i + 3] for i in range(max(len(t) - 2, 1))} if t else set()


def repeated_share(new: str, old: str) -> float:
    """Доля символьных триграмм нового текста, которые уже были в старом."""
    x, y = _grams(new), _grams(old)
    return len(x & y) / len(x) if x else 0.0


def similarity(a: str, b: str) -> float:
    """Коэффициент Жаккара по символьным триграммам."""
    x, y = _grams(a), _grams(b)
    return len(x & y) / len(x | y) if x and y else 0.0


def complexity(text: str) -> float:
    """Верхняя оценка колмогоровской сложности: длина сжатого текста (zlib), log(1 + байты)."""
    return float(np.log1p(len(zlib.compress(text.encode("utf-8"), 9)))) if text else 0.0


def dialog_steps(roles: list, texts: list) -> list:
    """Шаг = реплика клиента до подключения оператора.

    ct — число шагов без прогресса: шагов, на которых сработал хотя бы один триггер.
    Столбцы триггеров показывают, срабатывал ли триггер к этому шагу хотя бы раз.
    """
    rows, client, bot = [], [], []
    ever, now = dict.fromkeys(TRIGGERS, 0), set()
    negative = ct = 0
    prev_role = None
    for role, text in zip(roles, texts):
        if role == "operator":
            break
        asked = prev_role == "bot" and bot[-1].rstrip().endswith("?")
        if role == "bot":
            if bot and repeated_share(text, bot[-1]) >= BOT_REPEAT:
                now.add("ct_bot_repeat")
            if asked:  # бот задал вопрос и пишет снова, не получив ответа
                now.add("ct_no_answer")
            bot.append(text)
        else:
            if DISSATISFACTION.search(text):
                now.add("ct_dissatisfaction")
            if len(text.split()) >= MIN_WORDS and any(similarity(text, c) >= CLIENT_SIM for c in client):
                now.add("ct_intent_repeat")
            if asked and REFUSAL.search(text):
                now.add("ct_no_answer")
            negative += bool(NEGATIVE.search(text))
            client.append(text)
            ct += bool(now)
            ever.update(dict.fromkeys(now, 1))
            now = set()
            rows.append({"step": len(client), "cc": complexity(" ".join(client)),
                         **ever, "ct": ct, "sentiment_neg": negative / len(client)})
        prev_role = role
    return rows


def add_context(d: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """История клиента строго до начала текущего диалога."""
    d = d.sort_values("started_at").copy()
    n, h = pd.Series(0, index=d.index), pd.Series(0, index=d.index)
    window = np.timedelta64(days, "D")
    for _, g in d.groupby("client_id"):
        t, handoff = g["started_at"].to_numpy(), g["handoff"].to_numpy()
        for i in range(1, len(g)):
            past = (t < t[i]) & (t >= t[i] - window)
            n[g.index[i]], h[g.index[i]] = past.sum(), handoff[past].sum()
    d["ctx_dialogs_30d"], d["ctx_handoffs_30d"] = n, h
    return d


def step_table(turns: pd.DataFrame, dialogs: pd.DataFrame) -> pd.DataFrame:
    """Строка на шаг. Вес 1/T: каждый диалог весит одинаково независимо от длины."""
    ctx = add_context(dialogs)
    rows = []
    for dialog_id, g in turns.groupby("dialog_id", sort=False):
        steps = dialog_steps(g["role"].tolist(), g["text"].tolist())
        rows += [{"dialog_id": dialog_id, "weight": 1 / len(steps), **s} for s in steps]
    cols = ["client_id", "started_at", "handoff", "y", "ctx_dialogs_30d", "ctx_handoffs_30d"]
    out = pd.DataFrame(rows).merge(ctx[cols], left_on="dialog_id", right_index=True)
    return out.dropna(subset=["y"]).astype({"y": int}).reset_index(drop=True)


def vif(X: pd.DataFrame) -> pd.Series:
    """Фактор инфляции дисперсии: диагональ обратной корреляционной матрицы."""
    return pd.Series(np.diag(np.linalg.pinv(np.corrcoef(X.to_numpy(float), rowvar=False))), index=X.columns)
