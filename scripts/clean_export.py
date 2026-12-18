"""Чистка готовой выгрузки dialogs.csv для ВКР.

Исходный файл не меняется, результат пишется в новый.
Запуск из корня:
    python scripts/clean_export.py dialogs.csv dialogs_clean.csv

Что делает:
  1. Тексты: убирает HTML-теги (<br/> -> перевод строки), пробелы по краям.
  2. Добивает обезличивание: хвосты ID (hex-токены и «ID ...1234») -> [ID],
     названия мерчантов -> [МЕРЧАНТ]. Список названий взят из данных компании, поэтому
     хранится локально в data/merchants.txt (в git его нет): по одному регулярному
     выражению в строке, строки с # — комментарии. Без этого файла скрипт не запускается.
  3. Ничего не удаляет, а добавляет колонки-флаги, по которым удобно фильтровать:
       row_flags (на реплику, через ;):
         empty            — пустая реплика
         name_mask_start  — [ИМЯ] первым словом: скорее всего лишняя маска
         address_mask     — [АДРЕС]: в этой выгрузке почти всегда ложная
         button_like      — нажатие кнопки («Отменить платеж», «Вернуться»), не помеченное is_button
         role_suspect     — роль под сомнением (бот с нешаблонным текстом,
                            «оператор» быстрее 10 с, диалог начат оператором)
         dup_close        — повторное «Диалог закрыт» подряд
       buttons_only  (на диалог) — клиент только нажимал кнопки, своего текста нет
       dup_of        (на диалог) — id более раннего диалога того же клиента
                                   с точно таким же содержимым
       quick_restart (на диалог) — начат < 60 с после предыдущего диалога клиента
  Колонка message_type удаляется: в выгрузке она всегда равна text.
"""
import html
import re
import sys
from pathlib import Path

import pandas as pd

# --- тексты -----------------------------------------------------------------
TAG = re.compile(r"<[a-zA-Z/][^>]*>")
BR = re.compile(r"<br\s*/?>", re.I)

# куски UUID, которые сборка замаскировала лишь частично: «[НОМЕР]-008d-42aa-…»
UUID_FRAG = re.compile(
    r"(?:\[(?:НОМЕР|ID)\]|[0-9a-fA-F]{2,})(?:-(?:\[(?:НОМЕР|ID)\]|[0-9a-fA-F]{2,})){2,}"
)
# hex-токен из >=6 символов, где есть и цифра, и буква a-f (обрезки UUID/ID);
# границы только латиница/цифры: UUID бывает приклеен к русскому слову
HEX_ID = re.compile(
    r"(?<![0-9A-Za-z\[])(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{6,}(?![0-9A-Za-z\]])"
)
# «ID ...1234», «№ 12345», «аккаунт 1234» — короткие номера после слова-идентификатора
# (но не суммы: «заявки 500р»)
ID_NUM = re.compile(
    r"(?i)(\b(?:id|айди|ид|заявк\w*|аккаунт\w*|логин)\b|№)(\s*[:#№]?\s*(?:\.{2,}|…)?\s*)(\d{3,5})"
    r"(?!\d)(?!\s*(?:₽|р\b|руб|rub|тг|тенге|\$))"
)
MERCHANTS_FILE = Path(__file__).resolve().parents[1] / "data" / "merchants.txt"
# тексты кнопок, которые сборка не пометила is_button (нажатия записаны как текст)
HIDDEN_BUTTONS = {"отменить платеж", "отменить платёж", "вернуться"}
BOT_TEMPLATES_MIN = 30  # бот-текст считается шаблоном, если встретился >= стольких раз


def load_merchants(path: Path = MERCHANTS_FILE) -> re.Pattern:
    if not path.exists():
        sys.exit(f"нет файла {path}: в нём названия мерчантов для маски [МЕРЧАНТ], "
                 "по одному регулярному выражению в строке (файл локальный, в git его нет)")
    parts = [s.strip() for s in path.read_text(encoding="utf-8").splitlines()]
    parts = [s for s in parts if s and not s.startswith("#")]
    if not parts:  # пустой шаблон совпал бы с каждой позицией в тексте
        sys.exit(f"в {path} нет ни одного названия")
    return re.compile("|".join(parts), re.I)


def clean_text(t: str, merchant: re.Pattern) -> str:
    t = BR.sub("\n", t)
    t = TAG.sub("", t)
    t = html.unescape(t)
    # даты вида 12-12-2025 не трогаем: нужен хоть один hex-символ или маска
    t = UUID_FRAG.sub(lambda m: "[ID]" if re.search(r"[a-fA-F\[]", m.group()) else m.group(), t)
    t = HEX_ID.sub("[ID]", t)
    t = ID_NUM.sub(lambda m: m.group(1) + m.group(2) + "[ID]", t)
    t = merchant.sub("[МЕРЧАНТ]", t)
    return t.strip()


def main(src: str, dst: str) -> None:
    merchant = load_merchants()
    df = pd.read_csv(src, dtype=str, keep_default_na=False)
    n_rows, n_dialogs = len(df), df.dialog_id.nunique()
    df["turn"] = df.turn.astype(int)
    sec = pd.to_numeric(df.seconds_since_prev)
    before = df.text.copy()
    df["text"] = df.text.map(lambda t: clean_text(t, merchant))

    flags = [[] for _ in range(len(df))]

    def flag(mask, name):
        for i in mask[mask].index:
            flags[i].append(name)

    flag(df.text == "", "empty")
    flag(df.text.str.match(r"\[ИМЯ\]"), "name_mask_start")
    flag(df.text.str.contains(r"\[АДРЕС\]"), "address_mask")

    bot_counts = df[df.role == "bot"].text.value_counts()
    bot_templates = set(bot_counts[bot_counts >= BOT_TEMPLATES_MIN].index)
    suspect = (
        ((df.role == "bot") & ~df.text.isin(bot_templates))
        | ((df.role == "operator") & (sec <= 10))
        | ((df.role == "operator") & (df.turn == 1))
    )
    flag(suspect, "role_suspect")

    prev_text = df.groupby("dialog_id").text.shift()
    flag((df.text == "Диалог закрыт") & (prev_text == "Диалог закрыт"), "dup_close")
    hidden_btn = df.text.str.lower().str.strip(" .!").isin(HIDDEN_BUTTONS) & (df.role == "client")
    flag(hidden_btn & (df.is_button == "false"), "button_like")
    df["row_flags"] = [";".join(f) for f in flags]

    # --- признаки диалога ---------------------------------------------------
    g = df.groupby("dialog_id", sort=False)
    free_client = (df.role == "client") & (df.is_button == "false") & ~hidden_btn & (df.text != "")
    buttons_only = ~free_client.groupby(df.dialog_id).any()

    content = g.apply(lambda x: "\n".join(x.role + ":" + x.text), include_groups=False)
    dlg = pd.DataFrame({
        "client_id": g.client_id.first(),
        "started": pd.to_datetime(g.started_at.first()),
        "content": content,
    }).sort_values(["client_id", "started"])
    first_id = dlg.reset_index().groupby(["client_id", "content"]).dialog_id.transform("first")
    first_id.index = dlg.index
    dlg["dup_of"] = first_id.where(first_id != dlg.index, "")
    gap = dlg.groupby("client_id").started.diff().dt.total_seconds()
    dlg["quick_restart"] = gap < 60

    df["buttons_only"] = df.dialog_id.map(buttons_only).map({True: "true", False: "false"})
    df["dup_of"] = df.dialog_id.map(dlg.dup_of)
    df["quick_restart"] = df.dialog_id.map(dlg.quick_restart).map({True: "true", False: "false"})
    df = df.drop(columns=["message_type"])
    df.to_csv(dst, index=False)

    # --- отчёт --------------------------------------------------------------
    changed = (before.str.strip() != df.text)
    d = df.groupby("dialog_id").first()
    print(f"строк {n_rows}, диалогов {n_dialogs} -> записано {len(df)} строк в {dst}")
    print(f"тексты изменены: {changed.sum()}")
    for tok in ["[ID]", "[МЕРЧАНТ]"]:
        print(f"  {tok}: {df.text.str.count(re.escape(tok)).sum()} вхождений")
    for f in ["empty", "button_like", "name_mask_start", "address_mask", "role_suspect", "dup_close"]:
        print(f"флаг {f}: {df.row_flags.str.contains(f).sum()} реплик")
    print(f"диалогов buttons_only: {(d.buttons_only == 'true').sum()}")
    print(f"диалогов-дублей (dup_of): {(d.dup_of != '').sum()}")
    print(f"диалогов quick_restart: {(d.quick_restart == 'true').sum()}")
    left = df.text.str.contains(HEX_ID).sum()
    print(f"проверка: hex-токенов осталось {left}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/clean_export.py dialogs.csv dialogs_clean.csv")
    main(sys.argv[1], sys.argv[2])
