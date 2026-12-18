"""ИСКУССТВЕННЫЕ диалоги для проверки кода. Это не данные исследования:
зависимость между признаками и исходом задана здесь вручную."""
import numpy as np
import pandas as pd

TOPICS = {
    "delivery": "Где мой заказ, он должен был приехать вчера",
    "refund": "Хочу вернуть деньги за товар, который не подошёл",
    "login": "Не могу войти в личный кабинет, пароль не принимается",
    "tariff": "Подскажите условия тарифа и стоимость обслуживания",
}
DETAILS = ["заказ оформлял через приложение", "оплата прошла двумя частями", "нужен документ для бухгалтерии",
           "адрес доставки менялся", "договор оформлен на другого человека", "часть товара уже возвращена"]
NEUTRAL = ["Хорошо", "Да, верно", "Понял, а что дальше", "Спасибо, посмотрю раздел", "Номер из четырёх цифр",
           "Сейчас открою приложение", "Вижу, тут две кнопки", "А это надолго", "Подождите минуту, ищу"]
ANSWERS = ["Откройте раздел «Помощь» и выберите нужный пункт.", "Проверьте, пожалуйста, данные в профиле.",
           "Информация обновляется в течение суток.", "Уточните, пожалуйста, номер обращения?",
           "Передал ваш вопрос в систему, ответ появится в чате.", "Такая услуга подключается бесплатно.",
           "Для этого нужен паспорт и подтверждение по СМС.", "Срок обработки заявки составляет три дня."]


def generate(n_clients=900, n_dialogs=3000, signal=1.0, seed=0) -> pd.DataFrame:
    """signal=0 — исход не зависит от признаков (контроль на ложные открытия)."""
    rng = np.random.default_rng(seed)
    start, rows = pd.Timestamp("2025-01-01"), []
    for i in range(n_dialogs):
        when = start + pd.Timedelta(days=float(rng.uniform(0, 364)))
        # клиенты приходят волнами, чтобы в Q4 были и новые клиенты
        client = int(rng.normal((when - start).days / 364 * n_clients, 90))
        hard, stuck, upset = rng.random(3) < (.4, .35, .3)
        logit = -2.2 + 1.3 * (1 - signal) + signal * (1.2 * hard + 1.8 * stuck + 1.2 * upset)
        need = rng.random() < 1 / (1 + np.exp(-logit))
        intent = str(rng.choice(list(TOPICS)))
        first = TOPICS[intent] + (". " + ", ".join(rng.permutation(DETAILS)[:4]) if hard else "")
        turns = [("client", first)]
        for s in range(int(rng.integers(2, 6))):
            bot = ANSWERS[0] if stuck and s else str(rng.choice(ANSWERS))
            text = str(rng.choice(NEUTRAL))
            if stuck and rng.random() < .5:
                text = first if rng.random() < .5 else "Это не помогло"
            elif upset and rng.random() < .6:
                text = "Это просто ужас, очень плохо"
            if stuck and rng.random() < .2:
                turns.append(("bot", ANSWERS[3]))  # вопрос остался без ответа
            turns += [("bot", bot), ("client", text)]
        handoff = rng.random() < (.75 if need else .2)
        if handoff:
            turns.append(("operator", "Здравствуйте, подключился оператор"))
        base = dict(dialog_id=f"d{i}", client_id=f"c{client}", started_at=when, intent=intent,
                    operator_action=("beyond_bot" if need else "template") if handoff else None)
        rows += [{**base, "turn": t, "role": r, "text": x} for t, (r, x) in enumerate(turns)]
        if need and not handoff:  # пропущенная эскалация: клиент вернулся с тем же вопросом
            again = {**base, "dialog_id": f"d{i}r", "started_at": when + pd.Timedelta(days=float(rng.uniform(.5, 6))),
                     "operator_action": "beyond_bot" if rng.random() < .3 else "template"}
            for t, (r, x) in enumerate([("client", TOPICS[intent]), ("bot", ANSWERS[1]), ("operator", "Помогу вам")]):
                rows.append({**again, "turn": t, "role": r, "text": x})
    return pd.DataFrame(rows)
