"""Формирование отчёта (Markdown, на русском) по структуре из раздела 6 ТЗ."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

from . import __version__
from .llm import BaseLLM
from .loader import Document
from .pipeline import Issue, RunResult
from .prompts import REQ_CRITERIA, SET_CRITERIA

SEV_RU = {"critical": "🔴 критичный", "major": "🟠 существенный", "minor": "🟡 незначительный"}
TYPE_RU = {"functional": "функц.", "nonfunctional": "нефункц.", "data": "данные", "integration": "интеграция",
           "ui": "UI", "process": "процесс", "api": "API", "acceptance": "приёмка", "other": "прочее"}
RULE_RU = {"vague": "расплывчатая формулировка", "placeholder": "заглушка/шаблон",
           "empty_value": "пустое значение", "empty_row": "пустая строка таблицы", "empty_section": "пустой раздел"}
ALMATY = timezone(timedelta(hours=5))


def esc(s: str | None) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def crit_name(key: str, table: dict) -> str:
    if key in table:
        return f"{table[key][0]} ({table[key][1]})"
    other = SET_CRITERIA if table is REQ_CRITERIA else REQ_CRITERIA
    return f"{other[key][0]} ({other[key][1]})" if key in other else key


SRC_RU = {"llm": "LLM", "rule": "правило", "critic": "2-й проход"}


def _sev(i: Issue) -> str:
    s = SEV_RU[i.severity]
    return s + (f" ¹" if i.severity_llm and i.severity_llm != i.severity else "")


def _src(i: Issue) -> str:
    s = SRC_RU.get(i.source, i.source)
    return s + (f" ({i.votes})" if i.votes else "")


def _loc(i: Issue) -> str:
    return esc(i.location) + ("" if i.verified else " ⚠︎")


def render(doc: Document, res: RunResult, llm: BaseLLM, agent_commit: str, cmdline: str) -> str:
    reqs = res.requirements
    all_req_issues = [i for r in reqs for i in r.issues]
    every = all_req_issues + res.set_issues
    sev = Counter(i.severity for i in every)
    out: list[str] = []
    w = out.append

    started = datetime.fromtimestamp(res.started, ALMATY)
    w(f"# Отчёт о проверке требований\n")
    w(f"**Документ:** {esc(doc.title)}  \n**Сформирован автоматически** агентом проверки требований "
      f"по критериям ISO/IEC/IEEE 29148:2018 (п. 5.2.5, 5.2.6) и IEEE Std 830-1998 (п. 4.3).\n")

    # 1. Паспорт
    w("## 1. Паспорт прогона\n")
    w("| Параметр | Значение |\n| :--- | :--- |")
    tokens_in = sum(s.input_tokens or 0 for s in llm.stats)
    tokens_out = sum(s.output_tokens or 0 for s in llm.stats)
    rows = [
        ("Название документа", esc(doc.title)),
        ("Файл", f"`{esc(doc.name)}` ({doc.fmt}, строк: {len(doc.lines)})"),
        ("SHA-256 файла", f"`{doc.sha256}`"),
        ("Дата и время прогона", started.strftime("%d.%m.%Y %H:%M:%S") + " (Asia/Almaty, UTC+5)"),
        ("Длительность", f"{res.finished - res.started:.0f} с"),
        ("Провайдер LLM", esc(llm.provider)),
        ("Модель", " → ".join(f"`{esc(m)}`" for m in (llm.models_used or [llm.model])) +
         f", temperature={llm.temperature}" +
         (" (не ответили: " + ", ".join(f"`{esc(m)}`" for m in llm.models_failed) +
          "; агент автоматически переключился на запасную модель)" if llm.models_failed else "")),
        ("Нарезка требований", "по структуре документа, без LLM (детерминированно)" if res.segmentation == "code"
         else "моделью (структура документа не распознана)"),
        ("Вызовов модели", f"{len(llm.stats)} (токены: вход {tokens_in or '—'}, выход {tokens_out or '—'})"),
        ("Версия агента", f"v{__version__}, коммит `{esc(agent_commit)}`"),
        ("Команда запуска", f"`{esc(cmdline)}`"),
    ]
    for k, v in rows:
        w(f"| {k} | {v} |")
    w("")

    # 2. Нарезка
    w("## 2. Как агент нарезал требования\n")
    w("Агент выделил требования с помощью модели и проверил каждую цитату поиском по тексту документа. "
      "Если в документе у требования нет номера, в столбце «ID в документе» стоит «—», а привязка "
      "обеспечивается цитатой и номером строки.\n")
    w("| ID в отчёте | ID в документе | Тип | Место в документе | Краткая формулировка | Цитата |")
    w("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in reqs:
        mark = "" if r.verified else " ⚠︎"
        w(f"| **{r.id}** | {esc(r.doc_id) or '—'} | {TYPE_RU.get(r.type, r.type)} | {esc(r.location)}{mark} | "
          f"{esc(r.summary)} | «{esc(r.quote)}» |")
    w("")
    n_unver = sum(not r.verified for r in reqs)
    if n_unver:
        w(f"> ⚠︎ — цитата найдена в документе приблизительно ({n_unver} шт.); место указано по ближайшему совпадению.\n")

    # 3. Проверка каждого требования
    w("## 3. Проверка каждого требования\n")
    w("Критерии ISO 29148 §5.2.5: " + "; ".join(f"{v[0]}" for v in REQ_CRITERIA.values()) + ".\n")
    w("### 3.1. Сводная таблица\n")
    w("| ID | ID в документе | Результат | 🔴 | 🟠 | 🟡 | Нарушенные критерии |")
    w("| :--- | :--- | :--- | :-: | :-: | :-: | :--- |")
    for r in reqs:
        c = Counter(i.severity for i in r.issues)
        crits = ", ".join(sorted({REQ_CRITERIA.get(i.criterion, (i.criterion,))[0] for i in r.issues})) or "—"
        status = {"ok": "✅ дефектов нет", "defects": "❌ есть дефекты"}.get(r.status, "— не проверено")
        w(f"| {r.id} | {esc(r.doc_id) or '—'} | {status} | {c['critical'] or ''} | {c['major'] or ''} | "
          f"{c['minor'] or ''} | {esc(crits)} |")
    w("")
    w("### 3.2. Замечания по требованиям\n")
    for r in reqs:
        if not r.issues:
            continue
        head = f"{r.id}" + (f" ({esc(r.doc_id)})" if r.doc_id else "")
        w(f"#### {head} — {esc(r.summary)}\n")
        w(f"*Место:* {esc(r.location)}  \n*Текст:* «{esc(r.quote)}»\n")
        w("| # | Критерий | Серьёзность | Место и цитата | Дефект | Как исправить |")
        w("| :-: | :--- | :--- | :--- | :--- | :--- |")
        for k, i in enumerate(r.issues, start=1):
            w(f"| {k} | {esc(crit_name(i.criterion, REQ_CRITERIA))} | {_sev(i)} | "
              f"{_loc(i)}: «{esc(i.quote)}» | {esc(i.problem)} | {esc(i.fix)} |")
        w("")
    ok = [r.id for r in reqs if r.status == "ok"]
    if ok:
        w(f"**Без замечаний:** {', '.join(ok)}.\n")

    # 4. Проверка набора
    w("## 4. Проверка всего набора требований\n")
    w("Критерии ISO 29148 §5.2.6 и IEEE 830 §4.3: " + "; ".join(v[0] for v in SET_CRITERIA.values()) + ".\n")
    w("### 4.1. Дефекты набора\n")
    if res.set_issues:
        w("| # | Критерий | Серьёзность | Источник | Связанные требования | Место и цитаты | Дефект | Как исправить |")
        w("| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for k, i in enumerate(res.set_issues, start=1):
            places = [f"{_loc(i)}: «{esc(i.quote)}»"] if i.quote else [esc(i.location)]
            places += [f"{esc(q['location'])}{'' if q['verified'] else ' ⚠︎'}: «{esc(q['quote'])}»"
                       for q in i.extra_quotes]
            w(f"| S-{k:02d} | {esc(crit_name(i.criterion, SET_CRITERIA))} | {_sev(i)} | "
              f"{_src(i)} | {', '.join(i.requirement_ids) or 'документ'} | {'<br>'.join(places)} | {esc(i.problem)} | "
              f"{esc(i.fix)} |")
    else:
        w("Дефектов уровня набора не выявлено.")
    w("")
    if res.coverage:
        w("### 4.2. Покрытие правил критериями приёмки\n")
        w("| Требование | Проверяется критериями | Комментарий |\n| :--- | :--- | :--- |")
        for c in res.coverage:
            cov = ", ".join(c.get("covered_by") or []) or "❌ не покрыто"
            w(f"| {esc(str(c.get('requirement_id', '')))} | {esc(cov)} | {esc(c.get('note', ''))} |")
        w("")
    w("### 4.3. Автоматические проверки (правила без LLM)\n")
    if res.rule_hits:
        w("| Строка | Раздел | Правило | Фрагмент | Пояснение |\n| :-: | :--- | :--- | :--- | :--- |")
        for h in res.rule_hits:
            w(f"| {h.line_no} | {esc(h.section)} | {RULE_RU.get(h.rule, h.rule)} | «{esc(h.fragment)}» | "
              f"{esc(h.message)} |")
    else:
        w("Срабатываний нет.")
    w("")

    # 5. Сводка
    w("## 5. Сводка\n")
    with_def = sum(1 for r in reqs if r.issues)
    w("| Показатель | Значение |\n| :--- | :-: |")
    w(f"| Требований выделено | {len(reqs)} |")
    w(f"| Требований с дефектами | {with_def} из {len(reqs)} |")
    w(f"| Замечаний к отдельным требованиям | {len(all_req_issues)} |")
    w(f"| Замечаний к набору в целом | {len(res.set_issues)} |")
    w(f"| Всего нарушений | **{len(every)}** |")
    w(f"| 🔴 критичных / 🟠 существенных / 🟡 незначительных | "
      f"{sev['critical']} / {sev['major']} / {sev['minor']} |")
    src = Counter(i.source for i in res.set_issues)
    w(f"| Источник замечаний к набору: LLM / перекрёстные правила / 2-й проход | "
      f"{src['llm']} / {src['rule']} / {src['critic']} |")
    w(f"| Срабатываний автоматических правил | {len(res.rule_hits)} |\n")
    by_crit = Counter(i.criterion for i in every)
    if by_crit:
        w("**Нарушения по критериям:** " + "; ".join(
            f"{(REQ_CRITERIA.get(k) or SET_CRITERIA.get(k) or (k,))[0]} — {v}"
            for k, v in by_crit.most_common()) + ".\n")
    w("### Критичные дефекты (непроверяемые, противоречивые, неполные формулировки)\n")
    crit = [(r.id, r.doc_id, i) for r in reqs for i in r.issues if i.severity == "critical"] + \
           [(f"S-{k:02d}", ", ".join(i.requirement_ids) or None, i)
            for k, i in enumerate(res.set_issues, start=1) if i.severity == "critical"]
    if crit:
        for rid, did, i in crit:
            name = (REQ_CRITERIA.get(i.criterion) or SET_CRITERIA.get(i.criterion) or (i.criterion,))[0]
            w(f"1. **{rid}**{f' ({esc(did)})' if did else ''} — *{name}*, {esc(i.location)}: «{esc(i.quote)}». "
              f"{esc(i.problem)}")
    else:
        w("Критичных дефектов не выявлено.")
    w("")

    # 6. Итог
    v = res.verdict
    w("## 6. Итог\n")
    dev = "✅ да" if v.get("development_ready") else "❌ нет"
    test = "✅ да" if v.get("testing_ready") else "❌ нет"
    w(f"| Вопрос | Ответ |\n| :--- | :-: |\n| Можно начинать разработку | {dev} |\n"
      f"| Можно начинать тестирование (проектирование тестов) | {test} |\n")
    w(esc(v.get("rationale", "")) + "\n")
    fixes = sorted(v.get("top_fixes") or [], key=lambda f: f.get("priority", 99))
    if fixes:
        w("### Что исправить в первую очередь\n")
        for f in fixes:
            ids = ", ".join(f.get("requirement_ids") or [])
            w(f"{f.get('priority', '•')}. {esc(f.get('action', ''))}" + (f" — *{ids}*" if ids else ""))
        w("")

    ex = res.extras or {}
    by_id = {r.id: r for r in reqs}
    if ex.get("rewrites"):
        w("## Приложение А. Предлагаемые исправления требований\n")
        w("Формулировки подготовлены агентом по найденным критичным и существенным дефектам. "
          "«<уточнить: …>» — значение, которого нет в документе: его должен задать владелец требования.\n")
        w("| ID | ID в документе | Место | Было | Стало |\n| :--- | :--- | :--- | :--- | :--- |")
        for x in ex["rewrites"]:
            r = by_id[x["requirement_id"]]
            w(f"| {r.id} | {esc(r.doc_id) or '—'} | {esc(r.location)} | «{esc(r.quote)}» | {esc(x['new_text'])} |")
        w("")
    if ex.get("tests"):
        w("## Приложение Б. Тест-кейсы (Given / When / Then)\n")
        w("| ID | Проверяет | Название | Given (дано) | When (действие) | Then (ожидаемый результат) |")
        w("| :--- | :--- | :--- | :--- | :--- | :--- |")
        for t in ex["tests"]:
            w(f"| {t['id']} | {', '.join(t['requirement_ids']) or '—'} | {esc(t['title'])} | {esc(t['given'])} | "
              f"{esc(t['when'])} | {esc(t['then'])} |")
        w("")
    if ex.get("trace"):
        st = {"covered": "✅ есть критерий приёмки", "test_proposed": "🧪 предложен тест-кейс",
              "uncovered": "❌ не покрыто"}
        w("## Приложение В. Матрица трассировки\n")
        w("| Требование | ID в документе | Критерии приёмки | Тест-кейсы | Дефектов | Статус |")
        w("| :--- | :--- | :--- | :--- | :-: | :--- |")
        for t in ex["trace"]:
            w(f"| {t['requirement_id']} | {esc(t['doc_id']) or '—'} | {', '.join(t['acceptance']) or '—'} | "
              f"{', '.join(t['tests']) or '—'} | {t['defects']} | {st[t['status']]} |")
        cnt = Counter(t["status"] for t in ex["trace"])
        w(f"\nПокрытие: критериями приёмки — {cnt['covered']} из {len(ex['trace'])}; "
          f"предложены тест-кейсы ещё для {cnt['test_proposed']}; не покрыто — {cnt['uncovered']}.\n")

    w("---\n")
    w("### Как читать отчёт\n")
    w("- Место указывается как номер строки исходного файла (для PDF — также страница) и раздел документа.\n"
      "- «⚠︎» — модель привела цитату, которая найдена в документе неточно; место определено по ближайшему совпадению.\n"
      "- Серьёзность: 🔴 критичный — блокирует разработку/тестирование; 🟠 существенный — двусмысленность, "
      "пропущенный сценарий, лишнее проектное решение; 🟡 незначительный — оформление.\n"
      "- Источник замечания к набору: «LLM» — проверка набора моделью; «правило» — детерминированная перекрёстная "
      "проверка без LLM (единицы, типы полей, HTTP-семантика, коды ответов); «2-й проход» — независимый "
      "повторный просмотр моделью по чек-листу типовых дефектов (принимается только с подтверждённой цитатой).\n"
      "- «(2/2)» после источника — в скольких независимых прогонах проверки набора повторилась находка "
      "(самосогласованность); находки «1/2» менее устойчивы.\n"
      "- «¹» — серьёзность приведена к единым правилам кодом (противоречие или непроверяемость — критично, "
      "оформление — незначительно); исходная оценка модели сохранена в JSON (severity_llm).\n"
      "- Полные данные прогона (JSON) сохранены рядом с отчётом.")
    return "\n".join(out) + "\n"
