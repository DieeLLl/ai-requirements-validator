#!/usr/bin/env python3
"""Оценка качества и стабильности агента.

Качество (по эталону дефектов):
    python eval/score.py reports/report.json eval/golden/requirements.json
Стабильность (несколько прогонов одного документа):
    python eval/score.py --stability run1.json run2.json run3.json

Находка засчитывается эталонному дефекту, если её место (строка ±1) совпадает с одной из строк дефекта
и в её тексте встречается хотя бы одно ключевое слово дефекта.
  recall      — доля эталонных дефектов, которые агент нашёл;
  match rate  — доля находок агента, подтверждённых эталоном. Это нижняя граница точности: находка вне
                эталона не обязательно ложная (эталон не исчерпывающий), её стоит проверить вручную.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path


def _lines(loc: str) -> set[int]:
    m = re.search(r"строки (\d+)[–-](\d+)", loc or "")
    if m:
        return set(range(int(m.group(1)), int(m.group(2)) + 1))
    return {int(x) for x in re.findall(r"строка (\d+)", loc or "")}


def findings(report: dict) -> list[dict]:
    out = []
    for r in report["requirements"]:
        for i in r["issues"]:
            out.append({"lines": _lines(i["location"]) | ({r["line_start"]} if r.get("line_start") else set()),
                        "text": f"{i['problem']} {i['fix']} {i['quote']}".lower(), "severity": i["severity"],
                        "criterion": i["criterion"], "source": i.get("source", "llm"), "req": r["id"],
                        "problem": i["problem"]})
    for i in report["set_issues"]:
        ls = _lines(i["location"])
        for q in i.get("extra_quotes", []):
            ls |= _lines(q.get("location", ""))
        out.append({"lines": ls, "text": f"{i['problem']} {i['fix']} {i['quote']}".lower(), "severity": i["severity"],
                    "criterion": i["criterion"], "source": i.get("source", "llm"), "req": "S",
                    "problem": i["problem"]})
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower().replace("ё", "е"))


def _match(f: dict, g: dict) -> bool:
    """Место совпадает (строка ±1, либо якорь — фрагмент текста документа — есть в цитате находки,
    либо дефект о документе в целом) и в находке есть ключевое слово дефекта."""
    if not any(re.search(k, f["text"]) for k in g["keywords"]):
        return False
    if g.get("lines"):
        near = {n + d for n in g["lines"] for d in (-1, 0, 1)}
        if f["lines"] & near:
            return True
    if g.get("anchors"):
        return any(_norm(a) in _norm(f["text"]) for a in g["anchors"])
    return not g.get("lines")   # дефект о документе в целом: достаточно ключевого слова


def score(report: dict, golden: dict) -> dict:
    fs = findings(report)
    hit = {g["id"]: [f for f in fs if _match(f, g)] for g in golden["defects"]}
    found = [g for g in golden["defects"] if hit[g["id"]]]
    crit = [g for g in golden["defects"] if g.get("critical")]
    matched = [f for f in fs if any(_match(f, g) for g in golden["defects"])]
    return {
        "golden": len(golden["defects"]), "found": len(found),
        "recall": round(len(found) / len(golden["defects"]), 3),
        "critical_recall": round(sum(1 for g in crit if hit[g["id"]]) / len(crit), 3) if crit else None,
        "findings": len(fs), "matched_findings": len(matched),
        "match_rate": round(len(matched) / len(fs), 3) if fs else 0.0,
        "missed": [f"{g['id']}: {g['title']}" for g in golden["defects"] if not hit[g["id"]]],
        "unmatched_findings": [f"{f['req']}: {f['problem'][:120]}" for f in fs if f not in matched],
    }


def stability(reports: list[dict]) -> dict:
    keys = []
    for rep in reports:
        ks = set()
        for f in findings(rep):
            for n in f["lines"] or {0}:
                ks.add((n, f["criterion"]))
        keys.append(ks)
    pair = [len(a & b) / len(a | b) for i, a in enumerate(keys) for b in keys[i + 1:] if a | b]
    counts = [len(findings(r)) for r in reports]
    reqs = [len(r["requirements"]) for r in reports]
    return {"runs": len(reports), "requirements": reqs, "findings": counts,
            "findings_mean": round(statistics.mean(counts), 1),
            "findings_stdev": round(statistics.pstdev(counts), 1),
            "jaccard_mean": round(statistics.mean(pair), 3) if pair else 1.0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--stability", action="store_true")
    ap.add_argument("--json", action="store_true", help="вывести результат в JSON")
    a = ap.parse_args()
    if a.stability:
        res = stability([json.loads(Path(f).read_text(encoding="utf-8")) for f in a.files])
        print(json.dumps(res, ensure_ascii=False, indent=1) if a.json else
              f"Прогонов: {res['runs']}\nТребований по прогонам: {res['requirements']}\n"
              f"Находок по прогонам: {res['findings']} (среднее {res['findings_mean']}, σ={res['findings_stdev']})\n"
              f"Совпадение находок между прогонами (Jaccard, по строке и критерию): {res['jaccard_mean']:.0%}")
        return 0
    if len(a.files) != 2:
        ap.error("нужно: report.json golden.json")
    res = score(json.loads(Path(a.files[0]).read_text(encoding="utf-8")),
                json.loads(Path(a.files[1]).read_text(encoding="utf-8")))
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    else:
        print(f"Эталонных дефектов: {res['golden']}, найдено: {res['found']} → recall {res['recall']:.0%}"
              + (f" (критичные: {res['critical_recall']:.0%})" if res["critical_recall"] is not None else ""))
        print(f"Находок агента: {res['findings']}, подтверждены эталоном: {res['matched_findings']} "
              f"→ {res['match_rate']:.0%} (нижняя граница точности)")
        if res["missed"]:
            print("Пропущено:\n  " + "\n  ".join(res["missed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
