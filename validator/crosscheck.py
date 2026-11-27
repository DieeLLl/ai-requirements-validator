"""Детерминированные перекрёстные проверки (без LLM).

Ловят межпунктовые дефекты, которые модель пропускает нестабильно:
  * разные единицы для денежных сумм (тенге и тиыны в одном наборе данных);
  * разный тип одного и того же поля в запросе и ответе;
  * метод GET для операции, меняющей данные;
  * Content-Type указан, а тело запроса не используется;
  * успешный код ответа (2xx) с телом ошибки;
  * раздел про один код ответа описывает другой код;
  * код ответа упомянут, но нигде не описан;
  * нефункциональное требование со сроком/скоростью без условий измерения;
  * критерий приёмки относит операцию не к тому месяцу, который задаёт правило «месяц по дате …»;
  * поле API сохраняется в БД (столбец «DB field»), но не перечислено в «Требованиях к данным»;
  * назначение метода одновременно «сохранение» и «чтение»; требуемое чтение без метода чтения в API;
  * лимит «не более N за период» и правило «независимо от истории» для того же события;
  * уведомление отправляется, но его текст/шаблон не определён;
  * признак включения (0/1) без описания поведения при выключенном признаке;
  * сценарии из функциональных требований (возврат, отмена, изменение…), не покрытые критериями приёмки;
  * пропуски жизненного цикла: есть вход — нет восстановления пароля и выхода; есть локальные данные/синхронизация —
    нет поведения без сети; есть оплата — нет неуспешной оплаты и возврата;
  * цели без измеримого критерия успеха; не указана версия документа.
Каждая находка ссылается на конкретные строки документа.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .loader import Document


@dataclass
class Finding:
    rule: str
    criterion: str          # ключ из SET_CRITERIA / REQ_CRITERIA
    severity: str
    lines: list[int]        # номера строк документа (первая — основная)
    quotes: list[str]
    problem: str
    fix: str
    keywords: list[str] = field(default_factory=list)   # для дедупликации с находками LLM
    dedupe_lines: list[int] = field(default_factory=list)  # строки для поиска дублей (по умолчанию — lines)


MAJOR_UNITS = r"тенге|₸|\bKZT\b|рубл|\bUSD\b|доллар|\bEUR\b|евро"
MINOR_UNITS = r"тиын|копе[йек]|цент"
MODIFY_WORDS = r"сохран|изменени|удален|удалить|создан|создать|обновл|запис[аь]|\bsave|\bupdate|\bdelete|\bcreate|\bset[A-Z]"
HEAD = re.compile(r"^\s*#{1,6}\s+(.*)$")


def _cells(line: str) -> list[str]:
    return [c.strip().strip("`*").strip() for c in line.strip().strip("|").split("|")]


def _clean(s: str) -> str:
    return re.sub(r"[*`|]+", " ", s).strip()


def _short(s: str, n: int = 140) -> str:
    s = _clean(s)
    s = re.sub(r"\s+", " ", s)
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0]


def run_crosschecks(doc: Document) -> list[Finding]:
    L = doc.lines
    out: list[Finding] = []

    # 1. Разные единицы для денежных сумм
    major = [l for l in L if re.search(MAJOR_UNITS, l.text, re.I)]
    minor = [l for l in L if re.search(MINOR_UNITS, l.text, re.I)]
    if major and minor:
        same = [l for l in minor if re.search(MAJOR_UNITS, l.text, re.I)]
        first = same[0] if same else minor[0]
        other = next((l for l in major if l.no != first.no), major[0])
        lines = [first.no] if same else [first.no, other.no]
        out.append(Finding(
            "units_mix", "consistent", "major", lines,
            [_short(first.text)] + ([] if same else [_short(other.text)]),
            "Денежные суммы описаны в разных единицах (основная единица и дробная, например тенге и тиыны). "
            "Не определено правило пересчёта и округления при сравнении суммы расходов с порогом.",
            "Хранить и сравнивать все суммы в одной единице (например, в тиынах как целое) и явно описать "
            "пересчёт порога из тенге при сохранении.",
            ["тиын", "копе", "разных единиц", "единицах измерения"]))  # «цент» совпадал с «процент»

    # 2. Разный тип одного поля в разных таблицах (запрос / ответ)
    fields: dict[str, list[tuple[str, int, str]]] = {}
    header = None
    for l in L:
        t = l.text.strip()
        if not t.startswith("|"):
            header = None
            continue
        cells = _cells(t)
        low = [c.lower() for c in cells]
        if header is None:
            if any(c in ("parameter", "параметр", "поле", "field", "name") for c in low) and \
               any(c in ("format", "формат", "тип", "type") for c in low):
                header = (low.index(next(c for c in low if c in ("parameter", "параметр", "поле", "field", "name"))),
                          low.index(next(c for c in low if c in ("format", "формат", "тип", "type"))))
            continue
        if set(t) <= set("|:- "):
            continue
        pi, fi = header
        if len(cells) > max(pi, fi) and cells[pi] and cells[fi]:
            name = re.sub(r"[^\w.]", "", cells[pi]).lower()
            fmt = cells[fi].lower()
            if name:
                fields.setdefault(name, []).append((fmt, l.no, t))
    for name, occ in fields.items():
        fmts = {f for f, _, _ in occ}
        if len(fmts) > 1:
            a = occ[0]
            b = next(o for o in occ if o[0] != a[0])
            out.append(Finding(
                "type_mismatch", "consistent", "major", [a[1], b[1]], [_short(a[2]), _short(b[2])],
                f"Поле «{name}» имеет разный тип в разных местах спецификации: «{a[0]}» (строка {a[1]}) и "
                f"«{b[0]}» (строка {b[1]}). Клиент и сервер по-разному сериализуют значение.",
                f"Задать единый тип поля «{name}» в запросе и ответе (например, integer) и пример ответа "
                f"привести в соответствие.",
                [name, "тип", "string", "integer"]))

    # 3. GET для операции, меняющей данные
    for l in L:
        m = re.search(r"(REST type|Method|Метод|HTTP[- ]метод)\W*\|?\s*\**\s*(GET)\b", l.text, re.I)
        if not m:
            continue
        window = [x for x in L if abs(x.no - l.no) <= 8]
        mod = next((x for x in window if re.search(MODIFY_WORDS, x.text, re.I) and x.no != l.no), None)
        if mod:
            out.append(Finding(
                "get_modifies", "correct", "critical", [l.no, mod.no], [_short(l.text), _short(mod.text)],
                "Для операции, изменяющей данные, указан метод GET. GET должен быть безопасным и идемпотентным "
                "(RFC 9110 §9.2.1): запрос может кэшироваться, повторяться и попадать в логи вместе с параметрами.",
                "Использовать PUT (замена настройки) или POST, параметры передавать в теле запроса.",
                ["GET", "метод"]))

    # 4. Content-Type указан, а тело не используется
    for l in L:
        if re.search(r"content-type", l.text, re.I):
            nxt = next((x for x in L if l.no < x.no <= l.no + 3 and
                        re.search(r"тело не используется|без тела|body is not used|no body", x.text, re.I)), None)
            if nxt:
                out.append(Finding(
                    "content_type_no_body", "consistent", "minor", [l.no, nxt.no],
                    [_short(l.text), _short(nxt.text)],
                    "Указан Content-Type тела запроса, но тело запроса не используется: требование противоречиво.",
                    "Удалить Content-Type для запроса без тела или описать тело запроса в JSON.",
                    ["content-type", "тело"]))

    # 5–6. Разделы по кодам ответа: 2xx с ошибкой; раздел кода X описывает код Y
    cur_code, cur_line = None, None
    reported_codes = set()
    for l in L:
        h = HEAD.match(l.text)
        if h:
            m = re.match(r"\s*\**(\d{3})\b", h.group(1))
            cur_code, cur_line = (m.group(1), l.no) if m else (None, None)
            continue
        if not cur_code:
            continue
        if cur_code.startswith("2") and re.search(r'"(result|status)"\s*:\s*"(ERROR|FAIL)', l.text, re.I) \
                and (cur_code, "err") not in reported_codes:
            reported_codes.add((cur_code, "err"))
            out.append(Finding(
                "success_with_error", "correct", "critical", [l.no, cur_line],
                [_short(l.text), _short(L[cur_line - 1].text)],
                f"Под успешным кодом {cur_code} описан ответ с ошибкой. Клиент по коду не отличит успех от "
                f"отказа, а мониторинг не увидит ошибки валидации.",
                "Ошибки валидации возвращать с кодом 400 (или 422) и телом ошибки; под 2xx — только успешный результат.",
                ["200", "ERROR", "успеш"]))
        m = re.search(r"возвраща\w*\s+(\d{3})|returns?\s+(\d{3})", l.text, re.I)
        if m:
            other = m.group(1) or m.group(2)
            if other != cur_code and (cur_code, other) not in reported_codes:
                reported_codes.add((cur_code, other))
                out.append(Finding(
                    "status_section_mismatch", "consistent", "major", [l.no, cur_line],
                    [_short(l.text), _short(L[cur_line - 1].text)],
                    f"Раздел про код {cur_code} описывает возврат кода {other}: неясно, возвращается ли {cur_code} "
                    f"вообще и в каком случае.",
                    f"Описать коды {cur_code} и {other} в отдельных разделах с условиями возврата и примерами.",
                    [cur_code, other]))

    # 7. Код ответа упомянут, но нигде не описан
    described = set()
    for l in L:
        h = HEAD.match(l.text)
        t = h.group(1) if h else l.text
        m = re.match(r"\s*\**\s*(\d{3})\b", t)
        if m:
            described.add(m.group(1))
    seen_codes: set[str] = set()
    for l in L:
        if HEAD.match(l.text) or not re.search(r"результат|код|status|ответ", l.text, re.I):
            continue
        if re.search(r"bit|бит|знак|₸|тенге|varchar|char\s*\(|decimal|numeric|timestamp|\bint\b|integer\s*\(", l.text, re.I):
            continue   # размеры полей БД (varchar(500)) — не коды ответа
        for m in re.finditer(r"(?<![\d.,])(?<!\d )([1-5]\d\d)(?![\d.,]|\s\d)", l.text):
            code = m.group(1)
            if code in described or code in seen_codes:
                continue
            seen_codes.add(code)
            out.append(Finding(
                "undescribed_code", "complete", "minor", [l.no], [_short(l.text)],
                f"Код ответа {code} упомянут, но нигде не описан: нет условия возврата и примера тела.",
                f"Добавить раздел для кода {code} или убрать его из перечня.",
                [code]))
    # 8. Нефункциональное требование со сроком или скоростью, но без условий измерения
    timing = re.compile(r"в течение\s+\w+|не более\s+\d+|не позднее|за\s+\d+\s*(мс|с\b|сек|секунд|минут|час)|"
                        r"\d+\s*(мс|сек|секунд|минут)\b|быстр|мгновенн|своевременн|оперативн|в реальном времени", re.I)
    measured = re.compile(r"процентил|перцентил|\bp\d{2}\b|\d+\s*%|доля|из\s+\d+\s+(событий|запросов)|"
                          r"при нагрузке|нагрузк|\brps\b|\btps\b|запрос\w* в секунду|событий в секунду|"
                          r"измеря|точк\w* отсч[её]та|\bsla\b|\bslo\b", re.I)
    for l in L:
        if HEAD.match(l.text) or "нефункцион" not in (l.section or "").lower() or not l.text.strip():
            continue
        if timing.search(l.text) and not measured.search(l.text):
            out.append(Finding(
                "nfr_unmeasurable", "verifiable", "critical", [l.no], [_short(l.text)],
                "Нефункциональное требование задаёт срок или скорость, но не условия измерения: не указаны доля "
                "событий (процентиль, например p95/p99), нагрузка, при которой норма действует, и точки отсчёта "
                "времени. Требование нельзя однозначно проверить нагрузочным тестом.",
                "Переписать измеримо, например: «95% событий (p95) передаются в push-сервис не позднее 60 с с момента "
                "получения события сервисом расходов, 99% — не позднее <уточнить> с, при нагрузке до <уточнить> "
                "событий/с».",
                ["процентил", "метрик", "нагрузк", "измер", "p95", "sla"]))

    # 9. Критерий приёмки относит операцию не к тому месяцу, который задаёт правило «месяц по дате …»
    MONTHS = ["январ", "феврал", "март", "апрел", "ма[йяе]", "июн", "июл", "август", "сентябр", "октябр",
              "ноябр", "декабр"]
    def month_of(text: str):
        for k, stem in enumerate(MONTHS):
            if re.search(r"(?<![а-яё])" + stem + r"[а-яё]*", text.lower()):
                return k
        return None
    basis_line = next((l for l in L if re.search(r"(месяц|период)\w*\s+(определя\w*|счита\w*)\s+по\s+дат\w*\s+"
                                                   r"(совершени|проведени|операци|покупк|списани)", l.text, re.I)), None)
    if basis_line:
        by_purchase = re.search(r"по\s+дат\w*\s+(совершени|операци|покупк)", basis_line.text, re.I) is not None
        in_acc, header_seen = False, False
        for l in L:
            h = HEAD.match(l.text)
            if h:
                in_acc = bool(re.search(r"критери\w*\s+при[её]м", h.group(1), re.I))
                header_seen = False
                continue
            t = l.text.strip()
            if not in_acc or not t.startswith("|") or set(t) <= set("|:- "):
                continue
            if not header_seen:
                header_seen = True
                continue
            cells = _cells(t)
            if len(cells) < 3:
                continue
            m_cond, m_act, m_res = month_of(cells[0]), month_of(cells[1]), month_of(cells[-1])
            if None in (m_cond, m_act, m_res) or m_cond == m_act:
                continue
            expected = m_cond if by_purchase else m_act
            if m_res != expected:
                basis = "дате совершения покупки" if by_purchase else "дате проведения операции"
                out.append(Finding(
                    "acceptance_month_mismatch", "consistent", "critical", [l.no, basis_line.no],
                    [_short(t), _short(basis_line.text)],
                    f"Критерий приёмки противоречит функциональному требованию: по правилу месяц определяется по "
                    f"{basis}, поэтому операция должна попасть в расходы другого месяца, чем указано в ожидаемом "
                    f"результате. Разработчик и тестировщик получат взаимоисключающие требования.",
                    "Согласовать правило и критерий приёмки: либо исправить ожидаемый результат (учесть сумму в "
                    "месяце по выбранной дате), либо изменить правило определения месяца; добавить критерий на "
                    "границу месяца.",
                    ["противореч", "не соответств", "расходится", "феврал", "январ"], dedupe_lines=[l.no]))
    # 10. Поле API пишется в БД, но не перечислено в «Требованиях к данным»
    data_lines = [l for l in L if re.search(r"требовани\w*\s+к\s+данным", l.section or "", re.I)
                  and not HEAD.match(l.text) and l.text.strip()]
    data_text = " ".join(l.text.lower() for l in data_lines)
    if data_text:
        header, seen_fields = None, set()
        for l in L:
            t = l.text.strip()
            if not t.startswith("|"):
                header = None
                continue
            low = [c.lower() for c in _cells(t)]
            if header is None:
                db = next((i for i, c in enumerate(low) if re.fullmatch(r"db ?field|поле (бд|базы)|столбец бд", c)), None)
                desc = next((i for i, c in enumerate(low) if c in ("description", "описание")), None)
                name = next((i for i, c in enumerate(low) if c in ("parameter", "параметр", "поле", "field", "name")), None)
                header = (db, desc, name) if db is not None and desc is not None and name is not None else False
                continue
            if not header or set(t) <= set("|:- "):
                continue
            db, desc, name = header
            cells = _cells(t)
            if len(cells) <= max(db, desc, name) or not cells[db] or cells[db] in ("—", "-"):
                continue
            words = [w for w in re.findall(r"[а-яё]{4,}", cells[desc].lower())]
            missing = [w for w in words if w[:5] not in data_text]
            if words and missing and cells[db] not in seen_fields:
                seen_fields.add(cells[db])
                out.append(Finding(
                    "db_field_not_in_data", "complete", "major", [l.no, data_lines[0].no],
                    [_short(t), _short(data_lines[0].text)],
                    f"Поле «{cells[name]}» ({cells[desc]}) сохраняется в БД (DB field «{cells[db]}»), но в "
                    f"«Требованиях к данным» не перечислено: состав хранимых данных неполон, неясно, где и как "
                    f"хранится это значение.",
                    f"Добавить «{cells[desc].lower()}» в «Требования к данным» (тип, допустимые значения, значение "
                    f"по умолчанию) или убрать DB field из спецификации API.",
                    [cells[name].lower(), cells[desc].lower()[:12]], dedupe_lines=[data_lines[0].no]))
    def fid(l) -> str:
        m = re.search(r"\b([ФF]-?\d+|FR-?\d+|R-?\d+)\b", l.text)
        return m.group(1) if m else f"строка {l.no}"
    func = [l for l in L if not HEAD.match(l.text) and l.text.strip() and
            re.search(r"(?<!не)функциональн", (l.section or "").lower())]

    # 11. Назначение метода одновременно «запись» и «чтение»
    WRITE = r"сохранени|запис[ьи]|изменени|обновлени|удалени|создани"
    READ = r"чтени|получени|просмотр"
    for l in L:
        c = _cells(l.text) if l.text.strip().startswith("|") else []
        if len(c) >= 2 and re.fullmatch(r"description|описание|назначение", c[0].lower()) and \
                re.search(WRITE, c[1], re.I) and re.search(READ, c[1], re.I):
            out.append(Finding(
                "method_purpose_conflict", "consistent", "major", [l.no], [_short(l.text)],
                f"Назначение метода противоречиво: в одном описании указаны и запись, и чтение («{_short(c[1], 90)}»). "
                f"Неясно, какую операцию выполняет метод и какой ответ он возвращает.",
                "Оставить у метода одно назначение; для второй операции описать отдельный метод.",
                ["чтени", "назначени", "описани", "description"]))
            break

    # 12. Требуется чтение данных, а в API только метод записи
    urls = [m.group(1) for l in L for m in re.finditer(r"/[\w/{}.-]*?/(\w+)\b`?", l.text)
            if re.search(r"request url|url|endpoint|curl", l.text, re.I)]
    names = {u.lower() for u in urls}
    write_only = names and all(re.match(r"(save|set|update|create|delete|put|post|add|remove)", n) for n in names)
    need_read = next((l for l in L if not l.text.strip().startswith("|") and
                      re.search(r"(чита\w*|получа\w*|отобража\w*)\s+(и\s+\w+\s+)?(настро|данн|порог|параметр)", l.text, re.I)), None)
    if write_only and need_read:
        out.append(Finding(
            "missing_read_method", "complete", "critical", [need_read.no],
            [_short(need_read.text)],
            "Требование предусматривает чтение данных, но в спецификации API описан только метод записи "
            f"({', '.join(sorted(set(urls)))}). Клиент не сможет получить текущие настройки для отображения.",
            "Добавить метод чтения (например, GET /…/getLimit) с параметрами, ответом и кодами ошибок.",
            ["чтени", "читает", "получени", "метод чтения"]))

    # 13. Лимит «не более N за период» и правило «независимо от истории» для того же события
    lim = next((l for l in func if re.search(r"(максимум|не более|не чаще)\s+(\w+\s+){0,3}?(за|в)\s+(календарн\w+\s+)?"
                                            r"(месяц|день|сутки|недел)", l.text, re.I)), None)
    if lim:
        nouns = {w for w in re.findall(r"[a-zа-яё]{4,}", lim.text.lower())}
        ind = next((l for l in func if l.no != lim.no and re.search(r"независимо от", l.text, re.I) and
                    nouns & set(re.findall(r"[a-zа-яё]{4,}", l.text.lower())) - {"порог", "сумма", "карты", "клиент"}),
                   None)
        if ind:
            out.append(Finding(
                "limit_vs_independent", "consistent", "critical", [lim.no, ind.no], [_short(lim.text), _short(ind.text)],
                f"{fid(lim)} ограничивает событие (не более N за период), а {fid(ind)} требует того же события "
                f"«независимо от истории». Неясно, действует ли лимит после изменения настройки: если уведомление "
                f"в этом периоде уже было, будет ли повторное.",
                f"Согласовать {fid(lim)} и {fid(ind)}: явно указать, сбрасывается ли лимит при изменении настройки, "
                f"и добавить критерий приёмки на этот случай.",
                [fid(lim).lower(), fid(ind).lower(), "один push", "максимум", "повторн", "независимо"]))

    # 14. Уведомление отправляется, но текст/шаблон не определён
    notif = next((l for l in func if re.search(r"\bpush\b|пуш|\bsms\b|смс|e-?mail|письм|уведомлени", l.text, re.I) and
                  re.search(r"получа|отправ|приход|направ", l.text, re.I)), None)
    has_tpl = any(re.search(r"(текст|шаблон|содержани\w*|формат)\s+(\w+\s+)?(push|пуш|sms|смс|уведомлени|сообщени|письм)",
                            l.text, re.I) for l in L)
    if notif and not has_tpl:
        out.append(Finding(
            "notification_no_template", "complete", "major", [notif.no], [_short(notif.text)],
            "Уведомление отправляется, но его текст не определён: нет шаблона, набора полей и правил маскирования "
            "данных карты. Тестировщик не сможет проверить содержимое уведомления.",
            "Добавить шаблон текста уведомления с примером, перечнем подставляемых полей, форматом суммы и правилом "
            "маскирования номера карты.",
            ["текст", "шаблон", "маск"]))

    # 15. Признак включения (0/1) без описания поведения при выключенном признаке
    flag_row, mand_rows = None, []
    for l in L:
        t = l.text.strip()
        if not t.startswith("|") or set(t) <= set("|:- "):
            continue
        c = [x.lower() for x in _cells(t)]
        is_flag = any(re.fullmatch(r"0 или 1|0/1|true/false|boolean|bool", x) for x in c) or \
            bool(c and re.fullmatch(r"`?(enabled|active|is_?\w+|включено)`?", c[0]))
        mand = any(x in ("да", "yes", "y", "обязательно") for x in c)
        if is_flag and mand and not flag_row:
            flag_row = l
        elif mand and not is_flag:
            mand_rows.append(l)
    other_req = min((l for l in mand_rows if flag_row and abs(l.no - flag_row.no) <= 6),
                    key=lambda l: abs(l.no - flag_row.no), default=None) if flag_row else None
    described = any(re.search(r"при\s+(выключенн|отключенн)|если\s+(\w+\s+)?(выключ|отключ)|=\s*0\b|значени\w+\s+0\b",
                              l.text, re.I) for l in L if not l.text.strip().startswith("|"))
    if flag_row and other_req and not described:
        fname = _cells(flag_row.text)[0]
        oname = _cells(other_req.text)[0]
        out.append(Finding(
            "flag_behavior_undefined", "complete", "major", [flag_row.no, other_req.no],
            [_short(flag_row.text), _short(other_req.text)],
            f"Для признака «{fname}» не описано поведение при выключенном значении (0): обязателен ли тогда "
            f"«{oname}», сохраняется ли прежнее значение, отправляются ли уведомления.",
            f"Описать сценарий выключения: допустимые значения «{oname}» при «{fname}»=0, что хранится и что "
            f"возвращает метод; добавить критерий приёмки.",
            ["выключ", "отключ", "=0", "= 0"]))

    # 16. Сценарии из функциональных требований, не покрытые критериями приёмки
    acc_text, in_acc = "", False
    for l in L:
        h = HEAD.match(l.text)
        if h:
            in_acc = bool(re.search(r"критери\w*\s+при[её]м", h.group(1), re.I))
            continue
        if in_acc:
            acc_text += " " + l.text.lower()
    if acc_text.strip():
        SCEN = {"возврат": r"возврат", "отмена": r"отмен", "повторная доставка": r"повторн",
                "изменение настройки": r"изменени", "удаление": r"удалени", "снятие наличных": r"сняти",
                "перевод": r"перевод"}
        for l in func:
            miss = [name for name, rx in SCEN.items() if re.search(rx, l.text, re.I) and
                    not re.search(rx[:5], acc_text)]
            if miss:
                out.append(Finding(
                    "scenario_not_in_acceptance", "verifiable", "major", [l.no], [_short(l.text)],
                    f"Сценарии из {fid(l)} не покрыты критериями приёмки: {', '.join(miss)}. Граничные случаи "
                    f"(например, после уже отправленного уведомления или в закрытом периоде) не описаны и не проверяются.",
                    f"Добавить критерии приёмки для сценариев «{', '.join(miss)}» из {fid(l)}, включая граничные случаи.",
                    ["покры"] + miss, dedupe_lines=[l.no]))
    # 17. Пропуски жизненного цикла функций (чего нет в документе)
    full = "\n".join(l.text for l in L)
    def first(rx):   # упоминание функции в тексте требований (не заголовки API/статусы/таблицы параметров)
        return next((l for l in L if not HEAD.match(l.text) and not l.text.strip().startswith("|")
                     and not re.search(r"\b401\b|bearer|authorization|токен", l.text, re.I)
                     and re.search(rx, l.text, re.I)), None)
    GAPS = [
        (r"регистрац|авторизац|аутентификац|логин", r"восстановлен\w*\s+(пароля|доступа)|сброс\w*\s+пароля|забыл\w*\s+пароль",
         "восстановление пароля (доступа)", "Не описано восстановление пароля или доступа к аккаунту: что делает "
         "пользователь, забывший пароль, как подтверждается личность, срок действия ссылки или кода."),
        (r"регистрац|авторизац|аутентификац|логин", r"выход\w*\s+из|выйти\b|logout|log out|разлогин|завершени\w*\s+сеанс",
         "выход из аккаунта", "Не описан выход из аккаунта и завершение сеанса: что происходит с локальными данными и "
         "токеном, на какой экран попадает пользователь."),
        (r"синхрониз|локальн\w*\s+(памят|хранилищ|баз)|кэш|офлайн",
         r"офлайн|без\s+(подключения|интернета|сети)|нет\s+(соединения|сети|интернета)|отсутстви\w*\s+(сети|интернета|"
         r"соединения|подключения)|потер\w*\s+соединени",
         "работа без сети", "Не описано поведение без сети: доступны ли данные офлайн, как разрешаются конфликты при "
         "последующей синхронизации, что видит пользователь при ошибке соединения."),
        (r"оплат|платеж|платёж", r"(возврат|отмен)\w*\s+(средств|платеж|платёж|оплат|денег)|(неуспешн|неудачн|ошибк)\w*\s+"
         r"(оплат|платеж|платёж)|(платеж|платёж|оплата)\w*\s+не\s+прош",
         "неуспешная оплата и возврат", "Не описаны неуспешная оплата, отмена платежа и возврат средств: статусы, "
         "уведомления пользователя, повторная попытка."),
    ]
    for trig, present, name, text in GAPS:
        t = first(trig)
        if t and not re.search(present, full, re.I):
            out.append(Finding(
                "lifecycle_gap", "complete", "major", [t.no], [_short(t.text)],
                text + f" Функция упоминается ({fid(t)}), но сценарий «{name}» в документе отсутствует.",
                f"Добавить требования и критерии приёмки для сценария «{name}».",
                [name.split()[0][:6], "не описан"], dedupe_lines=[t.no]))

    # 18. Цели без измеримого критерия успеха
    goal_rx = re.compile(r"повы(шени|сить)|улучш|решить|привить|обеспечить\s+комфорт|сократить|увеличить|снизить", re.I)
    goals = [l for l in L if not HEAD.match(l.text) and (re.search(r"\bцел[ьи]|задач[иа]\s+систем", (l.section or ""), re.I)
                                                         or re.search(r"\bцел[ьи]\b", l.text, re.I))
             and goal_rx.search(l.text) and not re.search(r"\d", l.text)]
    if goals:
        out.append(Finding(
            "goals_unmeasurable", "verifiable", "major", [g.no for g in goals[:3]], [_short(g.text) for g in goals[:2]],
            "Цели системы сформулированы без измеримого критерия успеха (нет метрики, базового и целевого значения, "
            "срока): по ним нельзя проверить, достигнута ли цель.",
            "Для каждой цели указать метрику, текущее и целевое значение и способ измерения (например, «доля задач, "
            "выполненных в срок, с 40% до 60% за семестр»).",
            ["цел", "измерим", "метрик"]))

    # 19. Не указана версия документа
    if not re.search(r"верси\w*[^\n]{0,20}\d|\bv\d+\.\d|редакци\w*\s*№?\s*\d", full, re.I):
        head = next((l for l in L if re.search(r"верси", l.text, re.I)), None) or \
            next((l for l in L if l.text.strip()), L[0] if L else None)
        if head:
            out.append(Finding(
                "no_version", "modifiable", "minor", [head.no], [_short(head.text)],
                "Не указаны версия и дата документа: изменения требований нельзя отследить и сослаться на конкретную "
                "редакцию.",
                "Добавить номер версии, дату и историю изменений (лист регистрации изменений).",
                ["верси"], dedupe_lines=list(range(1, len(L) + 1))))
    return out
