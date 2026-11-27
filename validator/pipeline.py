"""Конвейер проверки: разбиение → проверка каждого требования → проверка набора → итог."""
from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import prompts
from .llm import BaseLLM, LLMError, log
from .loader import Document, Location
from .crosscheck import run_crosschecks
from .rules import RuleHit, hits_in_range, run_rules

SEV_ORDER = {"critical": 0, "major": 1, "minor": 2}
VALID_TYPES = {"functional", "nonfunctional", "data", "integration", "ui", "process", "api", "acceptance", "other"}


@dataclass
class Issue:
    criterion: str
    severity: str
    quote: str
    problem: str
    fix: str
    location: str = ""
    verified: bool = False         # цитата найдена в документе
    source: str = "llm"            # llm | rule
    requirement_ids: list[str] = field(default_factory=list)
    extra_quotes: list[dict] = field(default_factory=list)
    votes: str = ""                # «2/2» — в скольких независимых прогонах найдено
    severity_llm: str = ""         # исходная оценка модели, если код её откалибровал


@dataclass
class Requirement:
    id: str
    doc_id: str | None
    section: str
    type: str
    quote: str
    summary: str
    location: str
    line_start: int | None
    line_end: int | None
    verified: bool
    status: str = "unchecked"
    issues: list[Issue] = field(default_factory=list)


@dataclass
class RunResult:
    requirements: list[Requirement]
    set_issues: list[Issue]
    coverage: list[dict]
    rule_hits: list[RuleHit]
    verdict: dict
    started: float
    finished: float
    segmentation: str = "llm"
    extras: dict = field(default_factory=dict)


def _loc(doc: Document, quote: str) -> Location:
    if quote and quote.count("|") >= 2 and not re.sub(r"[\s|]+", "", quote):
        # модель процитировала пустую строку таблицы («| | |»): указываем первую такую строку документа
        for ln in doc.lines:
            t = ln.text.strip()
            if t.count("|") >= 2 and not re.sub(r"[\s|]+", "", t):
                return Location(True, ln.no, ln.no, ln.page, ln.section, exact=True)
    return doc.locate(quote) if quote else Location(found=False)


def _sev(s: str) -> str:
    s = (s or "").lower().strip()
    return s if s in SEV_ORDER else "major"


def _hints_text(hits: list[RuleHit]) -> str:
    return "\n".join(f"- L{h.line_no} [{h.rule}] «{h.fragment}»: {h.message}" for h in hits)


def _reqs_block(reqs: list[Requirement]) -> str:
    return "\n".join(
        f"{r.id} | doc_id={r.doc_id or '—'} | {r.type} | {r.section} | L{r.line_start or '?'}"
        f"{('-' + str(r.line_end)) if r.line_end and r.line_end != r.line_start else ''} | «{r.quote}»"
        for r in reqs)


def segment_deterministic(doc: Document) -> list[Requirement]:
    from .segment import segment
    reqs = []
    for u in segment(doc):
        loc = _loc(doc, u.quote)
        reqs.append(Requirement(id="", doc_id=u.doc_id, section=u.section, type=u.type, quote=u.quote,
                                summary=u.summary, location=loc.label(), line_start=loc.line_start or u.line,
                                line_end=loc.line_end or u.line, verified=loc.found and loc.exact))
    for i, r in enumerate(reqs, start=1):
        r.id = f"R-{i:02d}"
    return reqs


def extract(doc: Document, llm: BaseLLM, mode: str = "auto") -> tuple[list[Requirement], str]:
    """Нарезка: детерминированно по структуре документа; модель — если структуры нет."""
    from .segment import MIN_UNITS
    if mode in ("auto", "code"):
        reqs = segment_deterministic(doc)
        if len(reqs) >= MIN_UNITS or mode == "code":
            log(f"[1/4] Нарезка по структуре документа (без LLM): требований {len(reqs)}, "
                f"цитаты подтверждены: {sum(r.verified for r in reqs)}")
            return reqs, "code"
        log("      структура не распознана — нарезку выполнит модель")
    return extract_llm(doc, llm), "llm"


def extract_llm(doc: Document, llm: BaseLLM) -> list[Requirement]:
    log("[1/4] Разбиение документа на требования (LLM)…")
    data = llm.complete_json("extract", prompts.SYSTEM, prompts.extract_prompt(doc.numbered_text()))
    raw = data.get("requirements") or data.get("items") or []
    reqs: list[Requirement] = []
    seen: set[str] = set()
    for item in raw:
        quote = (item.get("quote") or "").strip()
        if not quote or quote.lower() in seen:
            continue
        seen.add(quote.lower())
        loc = _loc(doc, quote)
        t = (item.get("type") or "other").lower()
        reqs.append(Requirement(
            id=f"R-{len(reqs) + 1:02d}",
            doc_id=(item.get("doc_id") or None),
            section=item.get("section") or loc.section,
            type=t if t in VALID_TYPES else "other",
            quote=quote,
            summary=item.get("summary") or "",
            location=loc.label(),
            line_start=loc.line_start, line_end=loc.line_end,
            verified=loc.found and loc.exact,
        ))
    # порядок — по месту в документе
    reqs.sort(key=lambda r: (r.line_start or 10 ** 9))
    for i, r in enumerate(reqs, start=1):
        r.id = f"R-{i:02d}"
    log(f"      выделено требований: {len(reqs)} (цитаты подтверждены: {sum(r.verified for r in reqs)})")
    return reqs


def check_each_voted(doc: Document, llm: BaseLLM, reqs: list[Requirement], hits: list[RuleHit],
                     batch: int = 10, runs: int = 2) -> None:
    """Проверка каждого требования runs раз независимо; находки объединяются с голосами («2/2»)."""
    check_each(doc, llm, reqs, hits, batch=batch)
    if runs < 2:
        return
    first = {r.id: (list(r.issues), r.status) for r in reqs}
    votes: dict[int, set[int]] = {id(i): {1} for r in reqs for i in r.issues}
    for k in range(2, runs + 1):
        log(f"[2/4] Повторная независимая проверка требований (прогон {k}/{runs})…")
        for r in reqs:
            r.status = "unchecked"
        try:
            check_each(doc, llm, reqs, hits, batch=batch, label=f"_r{k}")
        except LLMError as e:   # лимит модели исчерпан — оставляем результат первого прогона, а не роняем отчёт
            log(f"      повторная проверка прервана ({e}); используются результаты прогона 1")
            runs = k - 1
            break
        for r in reqs:
            merged, status0 = first[r.id]
            for it in r.issues:
                same = next((m for m in merged if difflib.SequenceMatcher(
                    None, it.problem.lower(), m.problem.lower()).ratio() >= 0.42
                    or (m.criterion == it.criterion and _lines_of(doc, m) & _lines_of(doc, it))), None)
                if same:
                    votes[id(same)].add(k)
                    if SEV_ORDER[it.severity] < SEV_ORDER[same.severity]:
                        same.severity = it.severity
                else:
                    votes[id(it)] = {k}
                    merged.append(it)
            first[r.id] = (merged, "defects" if merged else (r.status if r.status != "unchecked" else status0))
    for r in reqs:
        r.issues, r.status = first[r.id]
        for i in r.issues:
            i.votes = f"{len(votes.get(id(i), {1}))}/{runs}" if runs > 1 else ""
        r.issues.sort(key=lambda i: SEV_ORDER[i.severity])


def check_each(doc: Document, llm: BaseLLM, reqs: list[Requirement], hits: list[RuleHit],
               batch: int = 10, label: str = "") -> None:
    chunks = [reqs[i:i + batch] for i in range(0, len(reqs), batch)]
    for n, chunk in enumerate(chunks, start=1):
        log(f"[2/4] Проверка требований: пакет {n}/{len(chunks)} ({chunk[0].id}…{chunk[-1].id})")
        _check_chunk(doc, llm, chunk, hits, f"check_{n}{label}")
    missing = [r for r in reqs if r.status == "unchecked"]
    if missing:
        log(f"      повторный запрос для пропущенных: {', '.join(r.id for r in missing)}")
        _check_chunk(doc, llm, missing, hits, f"check_retry{label}")
    for r in reqs:
        if r.status == "unchecked":
            log(f"      ! модель не вернула результат для {r.id}")


def _check_chunk(doc: Document, llm: BaseLLM, chunk: list[Requirement], hits: list[RuleHit], stage: str) -> None:
    by_id = {r.id: r for r in chunk}
    rel_hits = [h for r in chunk for h in hits_in_range(hits, r.line_start, r.line_end)]
    data = llm.complete_json(stage, prompts.SYSTEM,
                             prompts.check_prompt(doc.numbered_text(), _reqs_block(chunk),
                                                  _hints_text(rel_hits)))
    for res in data.get("results") or []:
        r = by_id.get(str(res.get("id", "")).strip())
        if r is None:
            continue
        r.issues = []
        for it in res.get("issues") or []:
            crit = (it.get("criterion") or "").strip()
            if crit not in prompts.REQ_CRITERIA:
                crit = "unambiguous" if not crit else crit
            q = (it.get("quote") or r.quote).strip()
            loc = _loc(doc, q)
            r.issues.append(Issue(criterion=crit, severity=_sev(it.get("severity")), quote=q,
                                  problem=it.get("problem") or "", fix=it.get("fix") or "",
                                  location=loc.label(), verified=loc.found and loc.exact,
                                  requirement_ids=[r.id]))
        r.issues.sort(key=lambda i: SEV_ORDER[i.severity])
        r.status = "defects" if r.issues else "ok"


def check_set_consistent(doc: Document, llm: BaseLLM, reqs: list[Requirement], hits: list[RuleHit],
                         runs: int = 2):
    """Самосогласованность: набор проверяется runs раз независимо, находки объединяются,
    у каждой отмечается, в скольких прогонах она повторилась."""
    merged: list[Issue] = []
    seen_in: dict[int, set[int]] = {}   # id(находки) → в каких прогонах она встретилась
    cover: dict[str, dict] = {}
    for k in range(1, runs + 1):
        try:
            issues, coverage = check_set(doc, llm, reqs, hits, stage=f"set_{k}", label=f" (прогон {k}/{runs})")
        except LLMError as e:
            if k == 1:
                raise
            log(f"      повторная проверка набора прервана ({e}); используются результаты прогона 1")
            runs = k - 1
            break
        for it in issues:
            same = next((m for m in merged if _similar(doc, it, [m], threshold=0.42)), None)
            if same:
                seen_in[id(same)].add(k)   # повтор внутри одного прогона голосом не считается
                if SEV_ORDER[it.severity] < SEV_ORDER[same.severity]:
                    same.severity = it.severity
            else:
                seen_in[id(it)] = {k}
                merged.append(it)
        for c in coverage:
            rid = str(c.get("requirement_id", ""))
            if rid and (rid not in cover or (c.get("covered_by") and not cover[rid].get("covered_by"))):
                cover[rid] = c
    for m in merged:
        m.votes = f"{len(seen_in[id(m)])}/{runs}"
    return merged, list(cover.values())


def check_set(doc: Document, llm: BaseLLM, reqs: list[Requirement], hits: list[RuleHit],
              stage: str = "set", label: str = ""):
    log(f"[3/4] Проверка набора требований целиком{label}…")
    data = llm.complete_json(stage, prompts.SYSTEM,
                             prompts.set_prompt(doc.numbered_text(), _reqs_block(reqs), _hints_text(hits)))
    ids = {r.id for r in reqs}
    issues: list[Issue] = []
    for it in data.get("issues") or []:
        quotes = [q for q in (it.get("quotes") or []) if isinstance(q, str) and q.strip()]
        located = []
        for q in quotes:
            loc = _loc(doc, q)
            located.append({"quote": q, "location": loc.label(), "verified": loc.found and loc.exact})
        first = located[0] if located else {"quote": "", "location": "документ в целом", "verified": False}
        issues.append(Issue(
            criterion=(it.get("criterion") or "complete"), severity=_sev(it.get("severity")),
            quote=first["quote"], problem=it.get("problem") or "", fix=it.get("fix") or "",
            location=first["location"], verified=first["verified"],
            requirement_ids=[i for i in (it.get("requirement_ids") or []) if i in ids],
            extra_quotes=located[1:],
        ))
    issues.sort(key=lambda i: SEV_ORDER[i.severity])
    coverage = [c for c in (data.get("coverage") or []) if isinstance(c, dict)]
    return issues, coverage


def _all_issues(reqs: list[Requirement], set_issues: list[Issue]) -> list[Issue]:
    return [i for r in reqs for i in r.issues] + list(set_issues)


def _lines_of(doc: Document, i: Issue) -> set[int]:
    out = set()
    for q in [i.quote] + [x.get("quote", "") for x in i.extra_quotes]:
        loc = _loc(doc, q)
        if loc.found and loc.line_start:
            out.update(range(loc.line_start, (loc.line_end or loc.line_start) + 1))
    return out


def _duplicate(doc: Document, lines: set[int], keywords: list[str], existing: list[Issue]) -> bool:
    """Дубль правила: уже есть замечание о тех же строках, в описании которого есть ключевое слово правила.
    Цитату не учитываем: в ней слово может встречаться, хотя замечание о другом."""
    doc_level = len(lines) >= len(doc.lines)   # правило о документе в целом (версия, приоритеты)
    for e in existing:
        le = _lines_of(doc, e)
        if lines & le or (doc_level and not le):
            text = (e.problem + " " + e.fix).lower()
            if any(k.lower() in text for k in keywords):
                return True
    return False


def _similar(doc: Document, cand: Issue, existing: list[Issue], threshold: float = 0.55) -> bool:
    """Дубль находки 2-го прохода: те же строки и похожее по смыслу описание."""
    import difflib
    lines = _lines_of(doc, cand)
    a = cand.problem.lower()
    for e in existing:
        el = _lines_of(doc, e)
        if lines and el:
            same_place, thr = bool(lines & el), threshold
        else:   # место не найдено хотя бы у одной находки: сравниваем только текст, строже
            same_place, thr = not lines and not el, max(threshold, 0.75)
        if same_place and difflib.SequenceMatcher(None, a, e.problem.lower()).ratio() >= thr:
            return True
    return False


RULE_ISSUES = {  # какие срабатывания правил 4.3 становятся замечаниями к набору
    "placeholder": ("complete", "minor", "Раздел или поле шаблона не заполнено: «{f}» — заглушка вместо содержания.",
                    "Заполнить раздел содержанием или удалить его из документа."),
    "empty_value": ("complete", "minor", "Не указано значение: {m}.", "Указать значение или пометить как «не применимо»."),
    "empty_row": ("complete", "minor", "Пустая строка таблицы: не заполнены ответственные или данные.",
                  "Заполнить строку (ФИО ответственных, подразделение) или удалить её."),
    "empty_section": ("complete", "minor", "Раздел «{f}» пустой.", "Наполнить раздел или удалить его."),
}


def add_rule_issues(doc: Document, reqs: list[Requirement], set_issues: list[Issue], hits: list[RuleHit]) -> int:
    """Заглушки и пустые поля из правил 4.3 оформляются замечаниями (если модель их ещё не отметила)."""
    added = 0
    for h in hits:
        if h.rule not in RULE_ISSUES:
            continue
        crit, sev, problem, fix = RULE_ISSUES[h.rule]
        text = problem.format(f=h.fragment.strip(), m=h.message)
        ln = doc.lines[h.line_no - 1].text
        kw = [w for w in re.findall(r"[A-Za-zА-Яа-яЁё]{4,}", h.fragment.lower())][:3] or [h.fragment.lower()]
        existing = _all_issues(reqs, set_issues)
        # общие слова («не указан», «пуст») — только на той же строке, иначе соседние пустые поля
        # (Prod и Swagger) гасили друг друга; слова из самого фрагмента — в окне вокруг строки
        if _duplicate(doc, set(range(h.line_no - 4, h.line_no + 2)), kw, existing) or \
                _duplicate(doc, {h.line_no}, ["заполн", "пуст", "не указан", "шаблон"], existing):
            continue
        quote = re.sub(r"\s+", " ", re.sub(r"[*`|]+", " ", ln)).strip()[:140]
        k = h.line_no - 2
        while not re.sub(r"[\s|:\-]+", "", quote) and k >= 0:   # пустая строка таблицы → её заголовок
            quote = re.sub(r"\s+", " ", re.sub(r"[*`|]+", " ", doc.lines[k].text)).strip()[:140]
            k -= 1
        loc = _loc(doc, quote)
        set_issues.append(Issue(criterion=crit, severity=sev, quote=quote, problem=text, fix=fix,
                                location=loc.label(), verified=loc.found and loc.exact, source="rule"))
        added += 1
    return added


def add_coverage_issue(doc: Document, reqs: list[Requirement], set_issues: list[Issue], coverage: list[dict]) -> int:
    """Функциональные правила без критериев приёмки — один дефект набора (проверяемость набора)."""
    cov = {str(c.get("requirement_id")): c for c in coverage}
    unc = [r for r in reqs if r.type == "functional" and not (cov.get(r.id) or {}).get("covered_by")]
    if not unc or not coverage:
        return 0
    names = ", ".join(dict.fromkeys(r.doc_id or r.id for r in unc))   # без повторов одинаковых ID
    issue = Issue(criterion="verifiable", severity="major", quote=unc[0].quote,
                  problem=f"Критерии приёмки не покрывают функциональные требования: {names}. "
                          f"По документу нельзя проверить эти правила при приёмке.",
                  fix="Добавить критерии приёмки (исходные условия — действие — ожидаемый результат) для каждого "
                      "правила, включая граничные значения и сценарии ошибок; см. тест-кейсы в приложении Б.",
                  location=unc[0].location, verified=unc[0].verified, source="rule",
                  requirement_ids=[r.id for r in unc],
                  extra_quotes=[{"quote": r.quote, "location": r.location, "verified": r.verified} for r in unc[1:4]])
    set_issues.append(issue)
    return 1


def add_crosschecks(doc: Document, reqs: list[Requirement], set_issues: list[Issue]) -> int:
    """Детерминированные перекрёстные проверки; добавляет только то, чего ещё нет."""
    log("[3+] Перекрёстные проверки (без LLM)…")
    by_line = {}
    for r in reqs:
        for n in range((r.line_start or 0), (r.line_end or r.line_start or 0) + 1):
            by_line.setdefault(n, r.id)
    added = 0
    for f in run_crosschecks(doc):
        if _duplicate(doc, set(f.dedupe_lines or f.lines), f.keywords, _all_issues(reqs, set_issues)):
            continue
        locs = [_loc(doc, q) for q in f.quotes]
        set_issues.append(Issue(
            criterion=f.criterion, severity=f.severity, quote=f.quotes[0], problem=f.problem, fix=f.fix,
            location=locs[0].label(), verified=locs[0].found and locs[0].exact, source="rule",
            requirement_ids=sorted({by_line[n] for n in f.lines if n in by_line}),
            extra_quotes=[{"quote": q, "location": l.label(), "verified": l.found and l.exact}
                          for q, l in zip(f.quotes[1:], locs[1:])]))
        added += 1
    log(f"      добавлено находок: {added}")
    return added


def critic_pass(doc: Document, llm: BaseLLM, reqs: list[Requirement], set_issues: list[Issue]) -> int:
    """Второй, независимый проход модели по чек-листу типовых дефектов: ищет только пропущенное."""
    log("[3++] Критический второй проход (поиск пропущенного)…")
    existing = _all_issues(reqs, set_issues)
    found = "\n".join(f"- {', '.join(i.requirement_ids) or 'документ'} | {i.location} | {i.problem[:160]}"
                      for i in existing) or "—"
    data = llm.complete_json("critic", prompts.SYSTEM,
                             prompts.critic_prompt(doc.numbered_text(), _reqs_block(reqs), found))
    ids = {r.id for r in reqs}
    added = 0
    for it in (data.get("issues") or [])[:8]:
        quotes = [q for q in (it.get("quotes") or []) if isinstance(q, str) and q.strip()]
        if not quotes:
            continue
        located = [{"quote": q, "location": (l := _loc(doc, q)).label(), "verified": l.found and l.exact} for q in quotes]
        if not any(x["verified"] for x in located):
            continue  # без подтверждённой цитаты не принимаем
        cand = Issue(criterion=it.get("criterion") or "complete", severity=_sev(it.get("severity")),
                     quote=located[0]["quote"], problem=it.get("problem") or "", fix=it.get("fix") or "",
                     location=located[0]["location"], verified=located[0]["verified"], source="critic",
                     requirement_ids=[i for i in (it.get("requirement_ids") or []) if i in ids],
                     extra_quotes=located[1:])
        if _similar(doc, cand, _all_issues(reqs, set_issues)):
            continue
        set_issues.append(cand)
        added += 1
    log(f"      новых находок: {added}")
    return added


_CONTRA = re.compile(r"противореч|конфликт|несогласован|не совпада|расходится с", re.I)
_UNTEST = re.compile(r"непровер|нельзя провер|невозможно провер|не измерим|неизмерим|без метрик|нет метрик|"
                     r"отсутству\w* метрик|не задан\w* (порог|значени|метрик)", re.I)


_DOC_TOPICS = ["верси", "приоритет", "идентификатор", "глоссари", "согласовани", "истори\w* изменени"]


def _doc_topic(i: Issue) -> str | None:
    """Тема замечания к документу в целом (без места): одинаковые темы — одно замечание."""
    t = i.problem.lower()
    return next((k for k in _DOC_TOPICS if re.search(k, t)), None)


def dedupe_levels(doc: Document, reqs: list[Requirement], set_issues: list[Issue]) -> int:
    """Одно замечание не выдаётся дважды: внутри требования (одинаковая суть разной серьёзности) и как
    замечание к набору, повторяющее замечание к отдельному требованию (оставляем более серьёзное)."""
    removed = 0
    for r in reqs:
        kept: list[Issue] = []
        for i in sorted(r.issues, key=lambda x: SEV_ORDER[x.severity]):
            if any(difflib.SequenceMatcher(None, i.problem.lower(), k.problem.lower()).ratio() >= 0.5 for k in kept):
                removed += 1
                continue
            kept.append(i)
        r.issues = kept
    req_issues = _all_issues(reqs, [])
    out = []
    for s in set_issues:
        if s.source == "rule":
            out.append(s)
            continue
        twin = next((i for i in req_issues if _lines_of(doc, s) & _lines_of(doc, i) and
                     difflib.SequenceMatcher(None, s.problem.lower(), i.problem.lower()).ratio() >= 0.45), None)
        if twin:
            removed += 1
            if s.extra_quotes:   # замечание к набору связывает несколько мест — оно информативнее
                if SEV_ORDER[twin.severity] < SEV_ORDER[s.severity]:
                    s.severity = twin.severity
                for r in reqs:
                    r.issues = [i for i in r.issues if i is not twin]
                    if not r.issues and r.status == "defects":
                        r.status = "ok"
                req_issues = [i for i in req_issues if i is not twin]
            else:
                if SEV_ORDER[s.severity] < SEV_ORDER[twin.severity]:
                    twin.severity = s.severity
                continue
        topic = _doc_topic(s) if not _lines_of(doc, s) else None
        same = next((o for o in out if (o.source != "rule" and _similar(doc, s, [o], threshold=0.5)) or
                     (topic and not _lines_of(doc, o) and _doc_topic(o) == topic)), None)
        if same:
            removed += 1
            continue
        out.append(s)
    set_issues[:] = out
    return removed


def judge_pass(doc: Document, llm: BaseLLM, reqs: list[Requirement], set_issues: list[Issue]) -> tuple[int, int]:
    """Модель-«судья»: проверяет каждую находку LLM (правила не трогает), отбрасывает ложные и повторы,
    поправляет серьёзность. Сомнительное оставляет."""
    log("[3+++] Проверка находок «судьёй» (фильтр шума)…")
    items = [(f"F{n}", i) for n, i in enumerate((i for i in _all_issues(reqs, set_issues) if i.source != "rule"), 1)]
    if not items:
        return 0, 0
    dropped, changed = set(), 0
    for start in range(0, len(items), 40):
        part = items[start:start + 40]
        block = "\n".join(f"{fid} | {i.location} | {i.severity} | «{i.quote[:160]}» | {i.problem[:260]}"
                          for fid, i in part)
        data = llm.complete_json("judge", prompts.SYSTEM, prompts.judge_prompt(doc.numbered_text(), block))
        by = {fid: i for fid, i in part}
        for v in data.get("verdicts") or []:
            i = by.get(str(v.get("id", "")).strip())
            if i is None:
                continue
            protected = re.search(r"верси|приоритет|ранжир", i.problem, re.I)   # документные требования IEEE 830
            if not protected and (v.get("keep") is False and not (i.votes or "").startswith(("2/", "3/")) or
                                  (v.get("keep") is False and (str(v.get("duplicate_of", "")).strip()
                                                               or v.get("artifact") is True))):
                dropped.add(id(i))
                continue
            sev = str(v.get("severity", "")).lower().strip()
            if sev in SEV_ORDER and sev != i.severity:
                i.severity_llm = i.severity_llm or i.severity
                i.severity = sev
                changed += 1
    for r in reqs:
        r.issues = [i for i in r.issues if id(i) not in dropped]
        if not r.issues and r.status == "defects":
            r.status = "ok"
    set_issues[:] = [i for i in set_issues if id(i) not in dropped]
    log(f"      отброшено: {len(dropped)}, серьёзность исправлена: {changed}")
    return len(dropped), changed


_TYPO = re.compile(r"орфограф|грамматич|опечатк|падеж|согласовани\w* (числ|род)|пропущено (служебное )?слово|"
                   r"ошибк\w* в названии", re.I)


def calibrate(issues: list[Issue]) -> int:
    """Единые правила серьёзности поверх оценки модели (раздел 6 ТЗ: критичны непроверяемые,
    противоречивые и неполные формулировки). Детерминированные находки не трогаем."""
    changed = 0
    for i in issues:
        if i.source == "rule":
            continue
        text = f"{i.problem} {i.fix}"
        new = i.severity
        if _TYPO.search(text) and not _CONTRA.search(text):
            new = "minor"   # опечатки и грамматика не блокируют разработку
        elif _CONTRA.search(text) or (i.criterion == "verifiable" and _UNTEST.search(text)):
            new = "critical"
        elif i.criterion in ("conforming", "ranked", "modifiable", "singular") and not _CONTRA.search(text):
            new = "minor" if i.severity != "minor" else i.severity
        if new != i.severity:
            i.severity_llm, i.severity = i.severity, new
            changed += 1
    return changed


def make_deliverables(doc: Document, llm: BaseLLM, reqs: list[Requirement], set_issues: list[Issue],
                      coverage: list[dict]) -> dict:
    """Исправленные формулировки, тест-кейсы Given/When/Then и матрица трассировки."""
    log("[4+] Исправления, тест-кейсы и матрица трассировки…")
    by_id = {r.id: r for r in reqs}
    lines = []
    for r in reqs:
        for i in r.issues:
            if i.severity in ("critical", "major"):
                lines.append(f"- {r.id} ({r.doc_id or '—'}): [{i.severity}] {i.problem}")
    for i in set_issues:
        if i.severity in ("critical", "major"):
            for rid in i.requirement_ids:
                lines.append(f"- {rid}: [{i.severity}] {i.problem}")
    cov = {str(c.get("requirement_id")): c for c in coverage}
    uncovered = [r for r in reqs if r.type in ("functional", "api", "nonfunctional", "data")
                 and not (cov.get(r.id) or {}).get("covered_by")]
    unc_block = "\n".join(f"- {r.id} ({r.doc_id or '—'}): {r.summary}" for r in uncovered)
    data = llm.complete_json("deliverables", prompts.SYSTEM,
                             prompts.deliverables_prompt(doc.numbered_text(), _reqs_block(reqs),
                                                         "\n".join(lines[:80]) or "—", unc_block))
    rewrites = [{"requirement_id": w["requirement_id"], "new_text": str(w.get("new_text", "")).strip()}
                for w in (data.get("rewrites") or []) if isinstance(w, dict)
                and w.get("requirement_id") in by_id and str(w.get("new_text", "")).strip()][:25]
    tests = []
    complete = [t for t in (data.get("tests") or []) if isinstance(t, dict)
                and all(str(t.get(k, "")).strip() for k in ("given", "when", "then"))]  # неполный тест-кейс бесполезен
    for n, t in enumerate(complete[:15], start=1):
        tests.append({"id": f"TC-{n:02d}", "title": str(t.get("title", "")),
                      "requirement_ids": [x for x in (t.get("requirement_ids") or []) if x in by_id],
                      "given": str(t.get("given", "")), "when": str(t.get("when", "")), "then": str(t.get("then", ""))})
    trace = []
    for r in reqs:
        if r.type not in ("functional", "api", "nonfunctional", "data", "integration"):
            continue
        acc = [x for x in ((cov.get(r.id) or {}).get("covered_by") or []) if x in by_id]
        tcs = [t["id"] for t in tests if r.id in t["requirement_ids"]]
        defects = len(r.issues) + sum(1 for i in set_issues if r.id in i.requirement_ids)
        status = "covered" if acc else ("test_proposed" if tcs else "uncovered")
        trace.append({"requirement_id": r.id, "doc_id": r.doc_id, "acceptance": acc, "tests": tcs,
                      "defects": defects, "status": status})
    log(f"      исправлений: {len(rewrites)}, тест-кейсов: {len(tests)}, строк трассировки: {len(trace)}")
    return {"rewrites": rewrites, "tests": tests, "trace": trace}


def fixed_document(doc: Document, reqs: list[Requirement], rewrites: list[dict]) -> str:
    """Копия документа, в которой однострочные требования заменены исправленными формулировками."""
    by_id = {r.id: r for r in reqs}
    out = [l.text for l in doc.lines]
    try:   # берём исходные строки как есть: хвостовые «  » — это перенос строки в Markdown
        raw = Path(doc.path).read_text(encoding="utf-8").splitlines()
        if len(raw) == len(out) and all(x.rstrip() == y.rstrip() for x, y in zip(raw, out)):
            out = raw
    except (OSError, UnicodeDecodeError):
        pass
    for w in rewrites:
        r = by_id[w["requirement_id"]]
        if r.line_start is None or r.line_start != r.line_end:
            continue
        old = out[r.line_start - 1]
        if old.lstrip().startswith("|"):
            continue  # строки таблиц не переписываем: исправление есть в отчёте
        m = re.match(r"^(\s*(?:[*\-•]|\d+[.)])\s+(?:\*\*[^*]+\*\*\s*)?)", old)
        out[r.line_start - 1] = (m.group(1) if m else "") + w["new_text"] + f"  <!-- исправлено агентом: {r.id} -->"
    return "\n".join(out) + "\n"


def make_verdict(llm: BaseLLM, reqs: list[Requirement], set_issues: list[Issue]) -> dict:
    log("[4/4] Итог и приоритеты исправлений…")
    compact = {
        "requirements_total": len(reqs),
        "requirement_issues": [
            {"id": r.id, "doc_id": r.doc_id, "issues": [
                {"criterion": i.criterion, "severity": i.severity, "problem": i.problem} for i in r.issues]}
            for r in reqs if r.issues],
        "set_issues": [{"criterion": i.criterion, "severity": i.severity, "ids": i.requirement_ids,
                        "problem": i.problem} for i in set_issues],
    }
    v = llm.complete_json("verdict", prompts.SYSTEM,
                          prompts.verdict_prompt(json.dumps(compact, ensure_ascii=False, indent=1)))
    # Детерминированная страховка: при критичных дефектах разработку начинать нельзя.
    n_crit = sum(i.severity == "critical" for r in reqs for i in r.issues) + \
        sum(i.severity == "critical" for i in set_issues)
    v["critical_count"] = n_crit
    if n_crit and v.get("development_ready"):
        v["development_ready"] = False
        v["rationale"] = (v.get("rationale", "") +
                          f" (Агент скорректировал вывод: найдено критичных дефектов — {n_crit}.)").strip()
    return v


def run(doc: Document, llm: BaseLLM, batch: int = 10, critic: bool = True, runs: int = 2,
        extras: bool = True, segmentation: str = "auto") -> RunResult:
    t0 = time.time()
    hits = run_rules(doc)
    log(f"[0/4] Документ: {doc.name}, строк: {len(doc.lines)}, срабатываний правил: {len(hits)}")
    reqs, seg_mode = extract(doc, llm, segmentation)
    if not reqs:
        raise RuntimeError("Модель не выделила ни одного требования — проверьте документ/модель.")
    check_each_voted(doc, llm, reqs, hits, batch=batch, runs=min(runs, 2))
    if runs > 1:
        set_issues, coverage = check_set_consistent(doc, llm, reqs, hits, runs=runs)
    else:
        set_issues, coverage = check_set(doc, llm, reqs, hits)
    n_dup = dedupe_levels(doc, reqs, set_issues)
    if n_dup:
        log(f"      убрано повторов между уровнями: {n_dup}")
    add_crosschecks(doc, reqs, set_issues)
    n_rule = add_rule_issues(doc, reqs, set_issues, hits) + add_coverage_issue(doc, reqs, set_issues, coverage)
    if n_rule:
        log(f"      из правил шаблона и покрытия: {n_rule}")
    if critic:
        try:
            critic_pass(doc, llm, reqs, set_issues)
        except LLMError as e:  # второй проход — улучшение, а не обязательный шаг
            log(f"      критический проход пропущен: {e}")
    if critic:   # «судья» — улучшение качества; при сбое модели отчёт строится без него
        try:
            if judge_pass(doc, llm, reqs, set_issues)[0]:
                add_crosschecks(doc, reqs, set_issues)   # правило могло быть погашено отброшенной находкой
        except LLMError as e:
            log(f"      проверка «судьёй» пропущена: {e}")
    n_cal = calibrate(_all_issues(reqs, set_issues))
    if n_cal:
        log(f"      серьёзность откалибрована по единым правилам: {n_cal}")
    for r in reqs:
        r.issues.sort(key=lambda i: SEV_ORDER[i.severity])
    set_issues.sort(key=lambda i: SEV_ORDER[i.severity])
    extra = {}
    if extras:
        try:
            extra = make_deliverables(doc, llm, reqs, set_issues, coverage)
        except LLMError as e:
            log(f"      материалы (исправления/тест-кейсы) пропущены: {e}")
    verdict = make_verdict(llm, reqs, set_issues)
    return RunResult(reqs, set_issues, coverage, hits, verdict, t0, time.time(), seg_mode, extra)


def to_json(res: RunResult) -> dict:
    return {
        "requirements": [asdict(r) for r in res.requirements],
        "set_issues": [asdict(i) for i in res.set_issues],
        "coverage": res.coverage,
        "rule_hits": [asdict(h) for h in res.rule_hits],
        "verdict": res.verdict,
        "segmentation": res.segmentation,
        "extras": res.extras,
    }
