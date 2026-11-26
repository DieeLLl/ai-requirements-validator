"""Офлайн-тест конвейера на подставной модели (без сети и ключа).

Запуск: python -m unittest discover -s tests
Отчёт этого теста НЕ является отчётом для сдачи — он проверяет только механику.
"""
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
        if stage == "set":
            return {"issues": [{"criterion": "consistent", "severity": "critical", "requirement_ids": ["R-02", "R-03"],
                                "quotes": ["Месяц определяется по дате совершения покупки", "Февральский счётчик вырос на 4 000 ₸"],
                                "problem": "Ф-2 vs приёмка 2", "fix": "Исправить"}],
                    "coverage": [{"requirement_id": "R-01", "covered_by": [], "note": "нет границ"}]}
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
        res = run(doc, llm)
        self.assertEqual(len(res.requirements), 4)
        self.assertFalse(res.verdict["development_ready"])  # страховка при критичных
        md = render(doc, res, llm, "test", "python main.py x y")
        for h in ["Паспорт прогона", "Как агент нарезал", "Проверка каждого", "Проверка всего набора",
                  "Сводка", "Итог"]:
            self.assertIn(h, md)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "r.md").write_text(md, encoding="utf-8")

    def test_parse_json(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(normalize("**Ф-1.** Тест — ёж"), "ф-1. тест - еж")


if __name__ == "__main__":
    unittest.main()
