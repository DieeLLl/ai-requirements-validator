"""Детерминированная нарезка документа на требования (без LLM).

Зачем: при нарезке моделью число требований плавает от прогона к прогону (31 / 39 / 35 на одном
документе). Структурированные ТЗ (пункты «Ф-1», нумерованные списки, таблицы, статусы, абзацы под
заголовками) режутся кодом одинаково при каждом запуске. Модель используется только как запасной
вариант, если структуры нет (сплошной текст, скан PDF).

Что считается требованием:
  * пункт списка (с идентификатором «Ф-1»/«НФ-2» или без) и пункт нумерованного списка;
  * строка таблицы с данными (параметр, критерий приёмки, поле «ключ — значение»);
  * строка статуса ответа «**200.** …»;
  * абзац под заголовком.
Пропускаются служебные разделы шаблона (общие сведения, чек-лист ревью, блок согласующих),
служебные поля (автор, разработчик, фреймворк…), заголовки, примеры JSON и короткие обрывки.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

SKIP_SECTIONS = ("общие сведения", "ревью требований", "блок согласующих", "тестирование требований",
                 "лист согласования", "история изменений")
SERVICE_KEYS = {"author", "developer", "gitlab project", "framework", "controller", "url type", "автор",
                "разработчик", "задача в jira", "business owner / product owner / аналитик"}
MIN_UNITS = 5          # меньше — структура не распознана, нарезает модель

ID_RE = re.compile(r"\*\*\s*([A-Za-zА-ЯЁ]{1,4}-\d+(?:\.\d+)*)\.?\s*\*\*")
STATUS_RE = re.compile(r"^\s*\*\*\s*([1-5]\d\d)\.?\s*\*\*")
NUM_RE = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")
BULLET_RE = re.compile(r"^\s*[*\-•]\s+(.*)$")


@dataclass
class Unit:
    doc_id: str | None
    section: str
    type: str
    quote: str
    summary: str
    line: int


def _clean(s: str) -> str:
    s = re.sub(r"[*`]+", "", s)
    s = s.replace("|", " ")
    return re.sub(r"\s+", " ", s).strip(" .")


def _short(s: str, n: int = 90) -> str:
    s = _clean(s)
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def _type(section: str) -> str:
    s = section.lower()
    if "нефункц" in s:
        return "nonfunctional"
    if "функциональн" in s:
        return "functional"
    if "приемк" in s or "приёмк" in s:
        return "acceptance"
    if "данн" in s:
        return "data"
    if "интеграц" in s:
        return "integration"
    if re.search(r"\bui\b|дизайн|интерфейс", s):
        return "ui"
    if re.search(r"bpmn|sequence|архитектур|схема", s):
        return "process"
    if re.search(r"часть b|api|rest|параметр|ответ|статус|логика|правил|request|запрос", s):
        return "api"
    return "other"


def _last(section: str) -> str:
    return section.split(" › ")[-1] if section else ""


def segment(doc: Document) -> list[Unit]:
    units: list[Unit] = []
    in_fence = False
    table_header: list[str] | None = None
    table_kind = ""
    row_no = 0
    counters: dict[str, int] = {}
    for ln in doc.lines:
        raw = ln.text
        t = raw.strip()
        sec = ln.section or ""
        if t.startswith("```"):
            in_fence = not in_fence
            continue
        if not t.startswith("|"):
            table_header = None
        if not t or t == "---" or re.match(r"^#{1,6}\s", t):
            continue
        if not sec or sec == doc.title or any(k in sec.lower() for k in SKIP_SECTIONS):
            continue      # вводный текст под названием документа и служебные разделы
        typ = _type(sec)
        if in_fence:
            # Схемы в текстовых блоках — требование; JSON-примеры ответов — нет.
            if t.startswith(("{", "[", "}", "]")) or re.match(r"\d{3}", _last(sec)):
                continue
            units.append(Unit(_last(sec), sec, typ, _clean(t), _short(t), ln.no))
            continue
        if t.startswith("|"):
            cells = [c.strip() for c in t.strip("|").split("|")]
            if table_header is None:
                table_header = [_clean(c).lower() for c in cells]
                hdr = " ".join(table_header)
                table_kind = ("acceptance" if re.search(r"ожидаем|expected", hdr) else
                              "param" if re.search(r"parameter|параметр", hdr) else
                              "kv" if len(cells) == 2 else "table")
                row_no = 0
                continue
            if set(t) <= set("|:- "):
                continue
            row_no += 1
            key = _clean(cells[0])
            if table_kind == "kv" and (key.lower() in SERVICE_KEYS or not _clean(" ".join(cells[1:]))):
                continue
            quote = _clean(t)
            if len(quote.split()) < 2:
                continue
            doc_id = (f"КП-{row_no}" if table_kind == "acceptance" else
                      f"{_last(sec)}: {key}" if table_kind == "param" else key)
            units.append(Unit(doc_id, sec, "acceptance" if table_kind == "acceptance" else typ,
                              quote, _short(quote), ln.no))
            continue
        m = STATUS_RE.match(t)
        if m:
            units.append(Unit(f"Статус {m.group(1)}", sec, "api", _clean(t), _short(t), ln.no))
            continue
        m = NUM_RE.match(t)
        if m:
            units.append(Unit(f"{_last(sec)}, п. {m.group(1)}", sec, typ, _clean(t), _short(m.group(2)), ln.no))
            continue
        m = BULLET_RE.match(t)
        body = m.group(1) if m else t
        idm = ID_RE.search(body)
        words = len(_clean(body).split())
        if (words < 2 or (words < 3 and ":" not in body)) and not idm:
            continue      # обрывки вроде «**404**» или «Не используются.»
        if idm:
            doc_id = idm.group(1)
        elif m:
            counters[sec] = counters.get(sec, 0) + 1
            doc_id = f"{_last(sec)} •{counters[sec]}"
        else:
            doc_id = None
        units.append(Unit(doc_id, sec, typ, _clean(t), _short(ID_RE.sub("", body)), ln.no))
    return units
