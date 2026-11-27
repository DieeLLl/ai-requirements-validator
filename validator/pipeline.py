"""Конвейер проверки: разбиение → проверка каждого требования → проверка набора → итог."""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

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


def _loc(doc: Document, quote: str) -> Location:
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


def extract(doc: Document, llm: BaseLLM) -> list[Requirement]:
    log("[1/4] Разбиение документа на требования…")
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


def check_each(doc: Document, llm: BaseLLM, reqs: list[Requirement], hits: list[RuleHit],
               batch: int = 10) -> None:
    chunks = [reqs[i:i + batch] for i in range(0, len(reqs), batch)]
    for n, chunk in enumerate(chunks, start=1):
        log(f"[2/4] Проверка требований: пакет {n}/{len(chunks)} ({chunk[0].id}…{chunk[-1].id})")
        _check_chunk(doc, llm, chunk, hits, f"check_{n}")
    missing = [r for r in reqs if r.status == "unchecked"]
    if missing:
        log(f"      повторный запрос для пропущенных: {', '.join(r.id for r in missing)}")
        _check_chunk(doc, llm, missing, hits, "check_retry")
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


def check_set(doc: Document, llm: BaseLLM, reqs: list[Requirement], hits: list[RuleHit]):
    log("[3/4] Проверка набора требований целиком…")
    data = llm.complete_json("set", prompts.SYSTEM,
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
    for e in existing:
        if lines & _lines_of(doc, e):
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
        if lines & _lines_of(doc, e) and difflib.SequenceMatcher(None, a, e.problem.lower()).ratio() >= threshold:
            return True
    return False


def add_crosschecks(doc: Document, reqs: list[Requirement], set_issues: list[Issue]) -> int:
    """Детерминированные перекрёстные проверки; добавляет только то, чего ещё нет."""
    log("[3+] Перекрёстные проверки (без LLM)…")
    by_line = {}
    for r in reqs:
        for n in range((r.line_start or 0), (r.line_end or r.line_start or 0) + 1):
            by_line.setdefault(n, r.id)
    added = 0
    for f in run_crosschecks(doc):
        if _duplicate(doc, set(f.lines), f.keywords, _all_issues(reqs, set_issues)):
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


def run(doc: Document, llm: BaseLLM, batch: int = 10, critic: bool = True) -> RunResult:
    t0 = time.time()
    hits = run_rules(doc)
    log(f"[0/4] Документ: {doc.name}, строк: {len(doc.lines)}, срабатываний правил: {len(hits)}")
    reqs = extract(doc, llm)
    if not reqs:
        raise RuntimeError("Модель не выделила ни одного требования — проверьте документ/модель.")
    check_each(doc, llm, reqs, hits, batch=batch)
    set_issues, coverage = check_set(doc, llm, reqs, hits)
    add_crosschecks(doc, reqs, set_issues)
    if critic:
        try:
            critic_pass(doc, llm, reqs, set_issues)
        except LLMError as e:  # второй проход — улучшение, а не обязательный шаг
            log(f"      критический проход пропущен: {e}")
    set_issues.sort(key=lambda i: SEV_ORDER[i.severity])
    verdict = make_verdict(llm, reqs, set_issues)
    return RunResult(reqs, set_issues, coverage, hits, verdict, t0, time.time())


def to_json(res: RunResult) -> dict:
    return {
        "requirements": [asdict(r) for r in res.requirements],
        "set_issues": [asdict(i) for i in res.set_issues],
        "coverage": res.coverage,
        "rule_hits": [asdict(h) for h in res.rule_hits],
        "verdict": res.verdict,
    }
