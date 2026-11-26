"""Детерминированные (без LLM) проверки документа.

Они работают как «страховка» модели: находят то, что ищется словарём
или шаблоном — расплывчатые слова, незаполненные поля, заглушки, пустые
разделы. Найденное передаётся модели как подсказка и попадает в отчёт
с пометкой «правило».
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

# Слабые/неизмеримые формулировки (ISO 29148 п. 5.2.7 «Requirements language criteria»)
VAGUE = {
    r"\bбыстр\w*": "неизмеримая характеристика скорости",
    r"\bудобн\w*": "субъективная оценка",
    r"\bинтуитивн\w*": "субъективная оценка",
    r"\bоптимальн\w*": "нет критерия оптимальности",
    r"\bэффективн\w*": "нет метрики эффективности",
    r"\bдостаточн\w*": "не задан порог достаточности",
    r"\bсвоевременн\w*": "не задан срок",
    r"\bнадё?жн\w*": "нет метрики надёжности",
    r"\bгибк\w*": "субъективная оценка",
    r"\bпри необходимости\b": "не определено, кто и когда решает о необходимости",
    r"\bпо возможности\b": "необязательность — требование нельзя проверить",
    r"\bкак правило\b": "допускает исключения без описания",
    r"\bи т\.\s?д\.|\bи т\.\s?п\.|\bи тому подобное\b|\bи далее\b": "открытый перечень",
    r"\bнекотор\w+\b": "неопределённое множество",
    r"\bобычно\b": "допускает исключения без описания",
    r"\bмаксимально\b|\bминимально\b": "нет количественного значения",
    r"\bпримерно\b|\bоколо\b": "нет допуска",
}

PLACEHOLDER = {
    r"^\s*заполня\w+ тестировщик\w*": "раздел не заполнен (заглушка вместо содержания)",
    r"Да\s*/\s*Нет": "в чек-листе не проставлены отметки (шаблонное значение «Да / Нет»)",
    r"\bTBD\b|\bTODO\b|\bуточнить\b|\bуточняется\b": "незакрытый вопрос",
    r"не заполнен": "в документе явно указано, что поле не заполнено",
}


@dataclass
class RuleHit:
    rule: str          # vague | placeholder | empty_value | empty_row
    line_no: int
    section: str
    fragment: str
    message: str


def run_rules(doc: Document) -> list[RuleHit]:
    hits: list[RuleHit] = []
    checklist_reported = False
    for ln in doc.lines:
        text = ln.text
        if not text.strip():
            continue
        for pat, msg in VAGUE.items():
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                hits.append(RuleHit("vague", ln.no, ln.section, m.group(0), msg))
        for pat, msg in PLACEHOLDER.items():
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                if "Да / Нет" in msg or "Да\\s*/" in pat:
                    # чек-лист: одно замечание на блок, а не на каждую строку
                    if checklist_reported:
                        continue
                    checklist_reported = True
                hits.append(RuleHit("placeholder", ln.no, ln.section, m.group(0), msg))
        # пустые строки таблиц: | | | |
        if text.strip().startswith("|") and re.fullmatch(r"[|\s]+", text.strip()):
            hits.append(RuleHit("empty_row", ln.no, ln.section, text.strip(),
                                "пустая строка таблицы (не заполнены ответственные/данные)"))
        # значение «—» в паре «поле: значение» или в ячейке таблицы
        for m in re.finditer(r"(\*\*[^*|]+\*\*\s*\|\s*)—\s*\|", text):
            field = m.group(1).strip(" |*")
            hits.append(RuleHit("empty_value", ln.no, ln.section, f"{field} | —",
                                f"значение поля «{field}» не указано"))
        for m in re.finditer(r"\b(Prod|Dev)\s*:\s*—", text):
            hits.append(RuleHit("empty_value", ln.no, ln.section, m.group(0),
                                f"не указан адрес для контура {m.group(1)}"))
    # пустые разделы: заголовок, за которым сразу следующий заголовок того же/высшего уровня
    lines = doc.lines
    for i, ln in enumerate(lines):
        m = re.match(r"^(#{2,6})\s+(.*)", ln.text.strip())
        if not m:
            continue
        level = len(m.group(1))
        j = i + 1
        body = []
        while j < len(lines):
            mm = re.match(r"^(#{1,6})\s+", lines[j].text.strip())
            if mm and len(mm.group(1)) <= level:
                break
            if mm:  # подзаголовок — раздел не пустой
                body.append("x")
                break
            if lines[j].text.strip() and lines[j].text.strip() != "---":
                body.append(lines[j].text)
            j += 1
        if not body:
            hits.append(RuleHit("empty_section", ln.no, ln.section, m.group(2), "раздел пустой"))
    return hits


def hits_in_range(hits: list[RuleHit], start: int | None, end: int | None) -> list[RuleHit]:
    if start is None:
        return []
    end = end or start
    return [h for h in hits if start <= h.line_no <= end]
