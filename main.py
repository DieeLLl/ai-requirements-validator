#!/usr/bin/env python3
"""Агент проверки требований — точка входа.

Запуск:
    python main.py <путь к документу требований> <путь к файлу отчёта>
Пример:
    python main.py docs/requirements.md reports/report.md
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from validator import __version__
from validator.llm import LLMError, from_env, load_dotenv, log
from validator.loader import load
from validator.pipeline import run, to_json
from validator.report import render


def git_commit() -> str:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                               capture_output=True, text=True).stdout.strip()
        tag = subprocess.run(["git", "describe", "--tags", "--exact-match"], cwd=here,
                             capture_output=True, text=True).stdout.strip()
        return sha + (f" ({tag})" if tag else "") + (" +локальные изменения" if dirty else "")
    except Exception:
        return "нет git"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ИИ-агент статической проверки требований (ISO 29148 / IEEE 830)")
    ap.add_argument("input", nargs="?", help="документ требований: .pdf, .md, .txt, .docx")
    ap.add_argument("output", nargs="?", help="файл отчёта (.md); рядом сохраняется .json")
    ap.add_argument("--batch", type=int, default=10, help="требований в одном запросе проверки (по умолч. 10)")
    ap.add_argument("--no-critic", action="store_true", help="без второго (критического) прохода модели")
    ap.add_argument("--runs", type=int, default=2,
                    help="сколько раз независимо проверять набор (самосогласованность), по умолч. 2")
    ap.add_argument("--no-extras", action="store_true",
                    help="без исправлений, тест-кейсов и матрицы трассировки")
    ap.add_argument("--segmentation", choices=["auto", "code", "llm"], default="auto",
                    help="нарезка требований: по структуре (code), моделью (llm) или auto (по умолч.)")
    ap.add_argument("--env", default=".env", help="путь к .env (по умолч. ./.env)")
    ap.add_argument("--list-models", action="store_true", help="показать доступные модели Gemini и выйти")
    ap.add_argument("--version", action="version", version=f"req-validator {__version__}")
    args = ap.parse_args(argv)

    load_dotenv(args.env)
    try:
        llm = from_env()
    except LLMError as e:
        log(f"Ошибка конфигурации: {e}")
        return 2

    if args.list_models:
        if not hasattr(llm, "list_models"):
            log("Список моделей поддерживается только для Gemini.")
            return 2
        print("\n".join(llm.list_models()))
        return 0
    if not args.input or not args.output:
        ap.error("нужно указать путь к документу и путь к отчёту")
    if args.batch < 1:
        ap.error("--batch должен быть не меньше 1")
    if not 1 <= args.runs <= 5:
        ap.error("--runs должен быть от 1 до 5")
    src, out = Path(args.input), Path(args.output)
    if src.exists() and not src.is_file():
        ap.error(f"{src} — это папка, а нужен файл документа")
    if out.suffix.lower() == ".json":
        ap.error("отчёт пишется в Markdown: укажите путь с расширением .md (JSON сохраняется рядом автоматически)")
    if src.exists() and out.exists() and src.resolve() == out.resolve():
        ap.error("путь отчёта совпадает с путём документа — документ был бы перезаписан")
    if out.exists() and out.is_dir():
        ap.error(f"{out} — это папка; укажите путь к файлу отчёта, например {out}/report.md")

    try:
        doc = load(args.input)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        log(f"Ошибка чтения документа: {e}")
        return 2

    log(f"Модель: {llm.provider} / {llm.model}")
    try:
        res = run(doc, llm, batch=args.batch, critic=not args.no_critic, runs=args.runs,
                  extras=not args.no_extras, segmentation=args.segmentation)
    except LLMError as e:
        log(f"Ошибка LLM: {e}")
        if "SERVICE_DISABLED" in str(e):
            log("Gemini API не включён в Google-проекте этого ключа. Откройте ссылку activationUrl из ошибки выше, "
                "нажмите Enable или создайте ключ заново на https://aistudio.google.com/apikey")
        if "404" in str(e) and hasattr(llm, "list_models"):
            log("Похоже, модель не найдена. Посмотрите доступные: python main.py --list-models "
                "и укажите GEMINI_MODEL в .env")
        return 1

    out.parent.mkdir(parents=True, exist_ok=True)
    cmdline = "python main.py " + " ".join(shlex.quote(a) for a in (argv if argv is not None else sys.argv[1:]))
    out.write_text(render(doc, res, llm, git_commit(), cmdline), encoding="utf-8")
    raw = to_json(res)
    raw["passport"] = {"document": doc.name, "sha256": doc.sha256, "model": llm.model,
                       "models_used": llm.models_used, "models_failed": llm.models_failed,
                       "provider": llm.provider, "agent_version": __version__, "commit": git_commit(),
                       "calls": [s.__dict__ for s in llm.stats]}
    out.with_suffix(".json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    fixed_path = None
    if res.extras.get("rewrites") and doc.fmt in ("Markdown", "Text"):
        from validator.pipeline import fixed_document
        fixed_path = out.with_name(out.stem + "_fixed_requirements.md")
        fixed_path.write_text(fixed_document(doc, res.requirements, res.extras["rewrites"]), encoding="utf-8")

    n = sum(len(r.issues) for r in res.requirements) + len(res.set_issues)
    log(f"Готово: {len(res.requirements)} требований, {n} нарушений "
        f"(критичных: {res.verdict.get('critical_count', 0)}).")
    log(f"Отчёт: {out.resolve()}")
    log(f"JSON:  {out.with_suffix('.json').resolve()}")
    if fixed_path:
        log(f"Исправленные требования: {fixed_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
