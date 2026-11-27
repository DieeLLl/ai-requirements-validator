"""Офлайн-тест конвейера на подставной модели (без сети и ключа).

Запуск: python -m unittest discover -s tests
Отчёт этого теста НЕ является отчётом для сдачи — он проверяет только механику.
"""
import re
import tempfile
import unittest
from pathlib import Path

from validator.llm import BaseLLM, CallStat, parse_json
from validator.loader import load, normalize
from validator.pipeline import run
from validator.report import render
from validator.rules import run_rules

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "requirements.md"


class MockLLM(BaseLLM):
    provider = "mock"

    def complete_json(self, stage, system, user):
        self.stats.append(CallStat(stage, 0.0))
        if stage == "extract":
            return {"requirements": [
                {"doc_id": "Ф-1", "section": "Функциональные требования", "type": "functional",
                 "quote": "Держатель активной карты KZT задаёт целый порог от 1 000 до 1 000 000 ₸ включительно.",
                 "summary": "Порог 1 000–1 000 000 ₸"},
                {"doc_id": "Ф-2", "section": "Функциональные требования", "type": "functional",
                 "quote": "Месяц определяется по дате совершения покупки в Алматы.", "summary": "Месяц по дате покупки"},
                {"doc_id": None, "section": "Критерии приемки", "type": "acceptance",
                 "quote": "Провести 1 февраля в 00:03 по Алматы", "summary": "Покупка на стыке месяцев"},
                {"doc_id": None, "section": "Общие параметры", "type": "api",
                 "quote": "REST type | GET", "summary": "Метод GET"},
            ]}
        if stage.startswith("check"):
            return {"results": [
                {"id": "R-01", "status": "ok", "issues": []},
                {"id": "R-02", "status": "defects", "issues": [
                    {"criterion": "consistent", "severity": "critical",
                     "quote": "Месяц определяется по дате совершения покупки в Алматы",
                     "problem": "Противоречит критерию приёмки 2.", "fix": "Согласовать."}]},
                {"id": "R-04", "status": "defects", "issues": [
                    {"criterion": "correct", "severity": "critical", "quote": "GET",
                     "problem": "Сохранение через GET.", "fix": "PUT."}]},
            ]}
        if stage.startswith("set"):
            return {"issues": [{"criterion": "consistent", "severity": "critical", "requirement_ids": ["R-02", "R-03"],
                                "quotes": ["Месяц определяется по дате совершения покупки", "Февральский счётчик вырос на 4 000 ₸"],
                                "problem": "Ф-2 vs приёмка 2", "fix": "Исправить"}],
                    "coverage": [{"requirement_id": "R-01", "covered_by": [], "note": "нет границ"}]}
        if stage == "deliverables":
            return {"rewrites": [{"requirement_id": "R-02", "new_text": "Месяц определяется по дате проведения покупки (Asia/Almaty)."},
                                 {"requirement_id": "R-99", "new_text": "несуществующее требование"}],
                    "tests": [{"requirement_ids": ["R-01"], "title": "Граница 1 000", "given": "карта KZT",
                               "when": "порог 1 000", "then": "сохранено"}]}
        if stage == "critic":
            return {"issues": [
                {"criterion": "complete", "severity": "major", "requirement_ids": [],
                 "quotes": ["передать последние четыре цифры карты и сумму при достижении порога"],
                 "problem": "Не определён текст push и маскирование данных карты.", "fix": "Описать шаблон push."},
                {"criterion": "complete", "severity": "critical", "requirement_ids": [],
                 "quotes": ["Этой фразы в документе нет совсем"],
                 "problem": "Выдуманный дефект.", "fix": "—"}]}
        if stage == "judge":   # «судья»: отбрасывает одно замечание, остальные оставляет
            ids = re.findall(r"^(F\d+) \|", user, flags=re.M)
            return {"verdicts": [{"id": f, "keep": "Выдуманный" not in user.split(f + " |", 1)[1].split("\n", 1)[0]
                                  and "Сохранение через GET" not in user.split(f + " |", 1)[1].split("\n", 1)[0],
                                  "severity": ""} for f in ids]}
        if stage == "verdict":
            return {"development_ready": True, "testing_ready": False, "rationale": "Тест.",
                    "top_fixes": [{"priority": 1, "requirement_ids": ["R-02"], "action": "Исправить Ф-2"}]}
        raise AssertionError(stage)


@unittest.skipUnless(DOC.exists(), "нужен docs/requirements.md от организаторов")
class OfflineTest(unittest.TestCase):
    def test_locate(self):
        doc = load(DOC)
        loc = doc.locate("Переводы и снятие наличных исключаются.")
        self.assertTrue(loc.found and loc.exact)
        self.assertEqual(doc.lines[loc.line_start - 1].text.count("Ф-2"), 1)
        self.assertIn("Функциональные требования", loc.section)
        self.assertTrue(doc.locate("REST type | GET").found)

    def test_rules(self):
        hits = run_rules(load(DOC))
        kinds = {h.rule for h in hits}
        self.assertIn("placeholder", kinds)
        self.assertIn("empty_row", kinds)

    def test_pipeline(self):
        doc = load(DOC)
        llm = MockLLM(model="mock")
        res = run(doc, llm, segmentation="llm")
        self.assertEqual(len(res.requirements), 4)
        self.assertEqual([x["requirement_id"] for x in res.extras["rewrites"]], ["R-02"])   # чужой ID отброшен
        self.assertEqual(res.extras["tests"][0]["id"], "TC-01")
        self.assertTrue(any(i.votes == "2/2" for i in res.set_issues if i.source == "llm"))  # 2 прогона совпали
        rules = {i.problem.split(" ")[0] for i in res.set_issues if i.source == "rule"}
        self.assertTrue(any("единиц" in i.problem for i in res.set_issues if i.source == "rule"))
        self.assertTrue(any("amount" in i.problem for i in res.set_issues if i.source == "rule"))
        critic = [i for i in res.set_issues if i.source == "critic"]
        self.assertEqual(len(critic), 1)                      # выдуманная цитата отброшена
        self.assertTrue(critic[0].verified)
        # GET уже найден моделью (R-04) — правило не должно дублировать его
        self.assertFalse(any(i.source == "rule" and "GET" in i.problem for i in res.set_issues))
        self.assertFalse(res.verdict["development_ready"])  # страховка при критичных
        # «судья» хотел отбросить «Сохранение через GET», но находка подтверждена обоими прогонами (2/2) и сохранена
        self.assertTrue(all(i.votes for r in res.requirements for i in r.issues))  # у находок есть голоса
        md = render(doc, res, llm, "test", "python main.py x y")
        for h in ["Паспорт прогона", "Как агент нарезал", "Проверка каждого", "Проверка всего набора",
                  "Сводка", "Итог"]:
            self.assertIn(h, md)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "r.md").write_text(md, encoding="utf-8")

    def test_doc_level_duplicates_collapse(self):
        """Регрессия: два замечания «нет версии документа» без места в документе выдавались оба."""
        from validator.pipeline import Issue, dedupe_levels
        doc = load(DOC)
        a = Issue(criterion="modifiable", severity="minor", quote="", problem="Отсутствует явная версия документа и история.",
                  fix="", location="документ в целом", verified=False)
        b = Issue(criterion="modifiable", severity="minor", quote="", problem="В документе нет номера версии и истории изменений.",
                  fix="", location="документ в целом", verified=False)
        c = Issue(criterion="ranked", severity="minor", quote="", problem="Нет приоритетов требований.",
                  fix="", location="документ в целом", verified=False)
        issues = [a, b, c]
        dedupe_levels(doc, [], issues)
        self.assertEqual(len(issues), 2)

    def test_quota_exhausted_in_second_run(self):
        """Регрессия (чужое ТЗ 28.11): лимит Gemini кончился на повторной проверке — отчёт строится по прогону 1."""
        from validator.llm import LLMError

        class Tired(MockLLM):
            def complete_json(self, stage, system, user):
                if stage.endswith("_r2") or stage == "set_2":
                    raise LLMError(f"[{stage}] не удалось после повторов: HTTP 429")
                return super().complete_json(stage, system, user)

        res = run(load(DOC), Tired(model="mock"), segmentation="llm")
        self.assertTrue(any(r.issues for r in res.requirements))
        self.assertTrue(res.set_issues)

    def test_parse_json_strips_thinking(self):
        self.assertEqual(parse_json('<think>сначала {подумаю}</think>\n{"a": 1}'), {"a": 1})

    def test_parse_json(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(normalize("**Ф-1.** Тест — ёж"), "ф-1. тест - еж")


class CrossCheckTest(unittest.TestCase):
    def test_generic_rules_on_synthetic_spec(self):
        from validator.crosscheck import run_crosschecks
        spec = """# API
## Метод
| Поле | Значение |
| :--- | :--- |
| **Method** | GET |
| **Description** | Создание платежа |
### Запрос
| Parameter | Format |
| :--- | :--- |
| `sum` | integer |
* Content-Type: application/json
* Тело не используется.
### Ответ
Если результат 200 или 202 — успешный.
| Parameter | Format |
| :--- | :--- |
| `sum` | string |
Сумма хранится в копейках, лимит задаётся в рублях.
#### 200. OK
```json
{"status":"ERROR"}
```
#### 403. Forbidden
Для чужого счёта возвращается 404.
**404**
"""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "spec.md"); p.write_text(spec, encoding="utf-8")
            rules = sorted({f.rule for f in run_crosschecks(load(p))} - {"no_version", "lifecycle_gap"})
        self.assertEqual(rules, ["content_type_no_body", "get_modifies", "status_section_mismatch",
                                 "success_with_error", "type_mismatch", "undescribed_code", "units_mix"])

    def test_units_rule_not_deduped_by_unrelated_issue(self):
        """Регрессия: ключевое слово «цент» совпадало с «процент» в чужом замечании."""
        from validator.pipeline import Issue, add_crosschecks
        doc = load(DOC)
        other = Issue(criterion="verifiable", severity="major",
                      quote="Хранить идентификатор карты, месяц, идентификатор операции, сумму покупки в тиынах",
                      problem="Не указан 95-й процентиль времени обработки.", fix="Добавить метрику.")
        issues = [other]
        add_crosschecks(doc, [], issues)
        self.assertTrue(any(i.source == "rule" and "единицах" in i.problem for i in issues))

    def test_no_false_positives_on_clean_spec(self):
        from validator.crosscheck import run_crosschecks
        spec = "# API\n| Поле | Значение |\n| --- | --- |\n| **Method** | PUT |\n| **Description** | Сохранение |\n" \
               "| Parameter | Format |\n| --- | --- |\n| `sum` | integer |\nСумма 1 000 тенге.\n#### 200. OK\n" \
               "```json\n{\"status\":\"OK\"}\n```\n#### 400. Bad request\nОшибка валидации.\n"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "ok.md"); p.write_text(spec, encoding="utf-8")
            self.assertEqual([f for f in run_crosschecks(load(p)) if f.rule != "no_version"], [])

    def test_nfr_month_and_data_rules(self):
        """Правила 8–10: срок без условий измерения, критерий приёмки против правила месяца,
        поле БД вне «Требований к данным». Проверяем срабатывание и отсутствие ложных."""
        from validator.crosscheck import run_crosschecks
        bad = ("# Т\n## Функциональные требования\n* Месяц определяется по дате совершения покупки.\n"
               "## Нефункциональные требования\nОтвет приходит в течение секунды.\n"
               "## Требования к данным\nХранить идентификатор карты.\n"
               "## Критерии приемки\n| Условие | Действие | Результат |\n| --- | --- | --- |\n"
               "| Покупка 31 марта | Провести 1 апреля | Учтена в апрельских расходах |\n"
               "## API\n| Parameter | Format | Description | DB field |\n| --- | --- | --- | --- |\n"
               "| `card` | string | Идентификатор карты | `card_id` |\n| `on` | integer | Признак включения | `on` |\n")
        good = bad.replace("в течение секунды", "в течение секунды для 95% запросов (p95) при нагрузке 100 RPS") \
                  .replace("Учтена в апрельских", "Учтена в мартовских") \
                  .replace("Хранить идентификатор карты.", "Хранить идентификатор карты и признак включения.")
        with tempfile.TemporaryDirectory() as d:
            p, q = Path(d, "bad.md"), Path(d, "good.md")
            p.write_text(bad, encoding="utf-8"); q.write_text(good, encoding="utf-8")
            rules = {f.rule for f in run_crosschecks(load(p))}
            self.assertTrue({"nfr_unmeasurable", "acceptance_month_mismatch", "db_field_not_in_data"} <= rules)
            rules = {f.rule for f in run_crosschecks(load(q))}
            self.assertFalse({"nfr_unmeasurable", "acceptance_month_mismatch", "db_field_not_in_data"} & rules)
        if DOC.exists():   # на документе организаторов — ровно по одной находке каждого вида
            got = [f.rule for f in run_crosschecks(load(DOC))]
            for r in ("nfr_unmeasurable", "acceptance_month_mismatch", "db_field_not_in_data",
                      "method_purpose_conflict", "missing_read_method", "limit_vs_independent",
                      "notification_no_template", "flag_behavior_undefined"):
                self.assertEqual(got.count(r), 1, r)
            self.assertEqual(got.count("scenario_not_in_acceptance"), 2)   # Ф-2 (возврат, снятие) и Ф-4

    def test_db_sizes_are_not_status_codes(self):
        """Регрессия (чужое ТЗ 27.11): varchar(500) в схеме БД принимался за неописанный код ответа 500."""
        from validator.crosscheck import run_crosschecks
        spec = "# БД\nstatus_id  int  NOT NULL  Статус\nmessage  varchar(500)  NO  Текст ответа\n"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "db.md"); p.write_text(spec, encoding="utf-8")
            self.assertNotIn("undescribed_code", {f.rule for f in run_crosschecks(load(p))})

    def test_lifecycle_goals_version(self):
        """Правила 17–19: пропуски жизненного цикла, неизмеримые цели, нет версии — и молчат, если всё описано."""
        from validator.crosscheck import run_crosschecks
        bad = ("# ТЗ\n## Цели\nЦель — повышение продуктивности студентов.\n## Функции\n"
               "* Регистрация и авторизация пользователя по логину и паролю.\n"
               "* Задачи хранятся в локальной памяти и синхронизируются с сервером.\n* Оплата подписки картой.\n")
        good = ("# ТЗ, версия 1.2 от 01.11.2026\n## Цели\nЦель — повышение доли задач в срок с 40% до 60%.\n## Функции\n"
                "* Регистрация и авторизация пользователя по логину и паролю.\n* Восстановление пароля по e-mail.\n"
                "* Выход из аккаунта удаляет токен.\n* Задачи хранятся в локальной памяти и синхронизируются с сервером.\n"
                "* Без интернета задачи доступны офлайн.\n* Оплата подписки картой; при неуспешной оплате — повтор.\n")
        with tempfile.TemporaryDirectory() as d:
            p, q = Path(d, "bad.md"), Path(d, "good.md")
            p.write_text(bad, encoding="utf-8"); q.write_text(good, encoding="utf-8")
            got = [f.rule for f in run_crosschecks(load(p))]
            self.assertEqual(got.count("lifecycle_gap"), 4, got)
            self.assertIn("goals_unmeasurable", got)
            self.assertIn("no_version", got)
            self.assertFalse({"lifecycle_gap", "goals_unmeasurable", "no_version"} & {f.rule for f in run_crosschecks(load(q))})
        if DOC.exists():   # документ организаторов: логина нет — пропусков жизненного цикла не ищем
            self.assertNotIn("lifecycle_gap", {f.rule for f in run_crosschecks(load(DOC))})

    def test_rules_quiet_when_documented(self):
        """Правила 11–16 молчат, если документ закрывает соответствующий пробел."""
        from validator.crosscheck import run_crosschecks
        spec = ("# Т\n## Функциональные требования\n* **Ф-1.** Клиент получает push не более одного раза за месяц.\n"
                "* **Ф-2.** Возврат уменьшает расходы.\nТекст push-уведомления: «Расходы достигли порога».\n"
                "Если уведомление выключено, порог не проверяется.\n"
                "## Критерии приемки\n| Условие | Действие | Результат |\n| --- | --- | --- |\n"
                "| Покупка | Возврат покупки | Расходы уменьшены |\n"
                "## API\n| Поле | Значение |\n| --- | --- |\n| **Description** | Сохранение порога |\n"
                "| Parameter | Format | Mandatory | Logic |\n| --- | --- | --- | --- |\n"
                "| `amount` | integer | Да | 1–10 |\n| `enabled` | integer | Да | 0 или 1 |\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "ok.md"); p.write_text(spec, encoding="utf-8")
            got = {f.rule for f in run_crosschecks(load(p))}
        self.assertFalse(got & {"method_purpose_conflict", "missing_read_method", "limit_vs_independent",
                                "notification_no_template", "flag_behavior_undefined", "scenario_not_in_acceptance"}, got)


class StabilityTest(unittest.TestCase):
    def test_segmentation_is_deterministic_and_complete(self):
        from validator.segment import segment
        runs = {tuple((u.line, u.doc_id, u.quote) for u in segment(load(DOC))) for _ in range(3)}
        self.assertEqual(len(runs), 1)                       # одинаково при каждом запуске
        units = segment(load(DOC))
        ids = {u.doc_id for u in units}
        for must in ["Ф-1", "Ф-2", "Ф-3", "Ф-4", "КП-1", "КП-2", "КП-3", "REST type", "Статус 200",
                     "Query-параметры: amount", "Ответ: amount", "Особые правила, п. 1"]:
            self.assertIn(must, ids)
        self.assertFalse(any(u.doc_id in ("Author", "Developer", "Framework") for u in units))  # служебные поля
        doc = load(DOC)
        self.assertTrue(all(doc.locate(u.quote).exact for u in units))  # каждая цитата находится точно

    def test_calibration_rules(self):
        from validator.pipeline import Issue, calibrate
        a = Issue("correct", "major", "q", "Требование противоречит критерию приёмки КП-2.", "Согласовать.")
        b = Issue("verifiable", "major", "q", "Требование непроверяемо: нет метрик и процентиля.", "Добавить SLA.")
        c = Issue("conforming", "critical", "q", "Не заполнено поле Swagger.", "Заполнить.")
        d = Issue("consistent", "major", "q", "Разные единицы.", "Одна единица.", source="rule")
        self.assertEqual(calibrate([a, b, c, d]), 3)
        self.assertEqual((a.severity, b.severity, c.severity, d.severity), ("critical", "critical", "minor", "major"))
        self.assertEqual(a.severity_llm, "major")

    def test_fixed_document_keeps_markup(self):
        from validator.pipeline import fixed_document, segment_deterministic
        doc = load(DOC)
        reqs = segment_deterministic(doc)
        f2 = next(r for r in reqs if r.doc_id == "Ф-2")
        row = next(r for r in reqs if r.doc_id == "REST type")
        out = fixed_document(doc, reqs, [{"requirement_id": f2.id, "new_text": "Новый текст."},
                                         {"requirement_id": row.id, "new_text": "PUT"}]).splitlines()
        self.assertTrue(out[f2.line_start - 1].startswith("* **Ф-2.** Новый текст."))
        self.assertEqual(out[row.line_start - 1], doc.lines[row.line_start - 1].text)  # таблицу не ломаем
        self.assertEqual(len(out), len(doc.lines))
        raw = DOC.read_text(encoding="utf-8").splitlines()   # остальные строки байт в байт, с «  » в конце
        self.assertEqual([x for i, x in enumerate(out) if i != f2.line_start - 1],
                         [x for i, x in enumerate(raw) if i != f2.line_start - 1])


class SelfConsistencyTest(unittest.TestCase):
    @unittest.skipUnless(DOC.exists(), "нужен docs/requirements.md")
    def test_votes_and_empty_row_quote(self):
        """Регрессия QA 27.11: цитата «| | | |» давала «место не найдено», а одинаковые находки
        без места не объединялись; повтор внутри одного прогона считался лишним голосом («4/2»)."""
        from validator.pipeline import _loc, check_set_consistent
        doc = load(DOC)
        loc = _loc(doc, "| | | |")
        self.assertTrue(loc.found)
        self.assertEqual(doc.lines[loc.line_start - 1].text.strip().replace(" ", ""), "||||")

        class Dup(BaseLLM):
            provider = "mock"

            def complete_json(self, stage, system, user):
                same = {"criterion": "complete", "severity": "minor", "requirement_ids": [],
                        "quotes": ["| | | |"], "problem": "В блоке согласующих пустая строка таблицы.", "fix": "Заполнить."}
                return {"issues": [same, dict(same)], "coverage": []}

        issues, _ = check_set_consistent(doc, Dup(model="m"), [], [], runs=2)
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].votes, "2/2")
        self.assertNotIn("не найдено", issues[0].location)


class RegressionTest(unittest.TestCase):
    """Регрессии по итогам QA (27.11.2026)."""

    def _cli(self, *args):
        import subprocess, sys
        env = {"PATH": "/usr/bin:/bin", "GEMINI_API_KEY": "test", "LLM_MIN_INTERVAL": "0"}
        return subprocess.run([sys.executable, str(ROOT / "main.py"), *args, "--env", "/nonexistent"],
                              capture_output=True, text=True, env=env, cwd=ROOT)

    def test_cli_guards(self):
        with tempfile.TemporaryDirectory() as d:
            doc = Path(d, "req.md"); doc.write_text("# Т\n\nФ-1. Требование.\n", encoding="utf-8")
            cases = [((str(doc), str(doc)), "совпадает"),            # не перезаписывать документ
                     ((str(doc), str(Path(d, "r.json"))), ".md"),    # не затирать отчёт JSON-ом
                     ((d, str(Path(d, "r.md"))), "папка"),           # папка вместо файла
                     ((str(doc), str(Path(d, "r.md")), "--batch", "0"), "--batch")]
            for args, msg in cases:
                r = self._cli(*args)
                self.assertEqual(r.returncode, 2, args)
                self.assertIn(msg, r.stderr, args)
                self.assertNotIn("Traceback", r.stderr, args)
            self.assertEqual(doc.read_text(encoding="utf-8"), "# Т\n\nФ-1. Требование.\n")

    def test_fallback_records_failed_model(self):
        import validator.llm as L

        class Flaky(L.BaseLLM):
            provider = "t"

            def _call(self, s, u):
                if self.model == "bad":
                    raise L._Retryable("HTTP 403")
                return '{"ok": 1}', (1, 1)

        orig = L.time.sleep
        L.time.sleep = lambda x: None
        try:
            llm = Flaky(model="bad", fallbacks=["good"])
            self.assertEqual(llm.complete_json("x", "s", "u"), {"ok": 1})
        finally:
            L.time.sleep = orig
        self.assertEqual((llm.models_used, llm.models_failed), (["good"], ["bad"]))

    def test_docx_input(self):
        import docx
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "r.docx")
            doc = docx.Document()
            doc.add_heading("Функциональные требования", level=2)
            doc.add_paragraph("Ф-1. Порог от 1 000 до 1 000 000 тенге.")
            t = doc.add_table(rows=1, cols=2)
            t.rows[0].cells[0].text, t.rows[0].cells[1].text = "REST type", "GET"
            doc.save(p)
            loaded = load(p)
            loc = loaded.locate("Порог от 1 000 до 1 000 000 тенге")
            self.assertTrue(loc.found and loc.exact)
            self.assertIn("Функциональные требования", loc.section)
            self.assertTrue(loaded.locate("REST type | GET").found)


if __name__ == "__main__":
    unittest.main()
