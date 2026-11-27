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
  * поле API сохраняется в БД (столбец «DB field»), но не перечислено в «Требованиях к данным».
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
        if re.search(r"bit|бит|знак|₸|тенге", l.text, re.I):
            continue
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
    return out
