"""Чтение документа требований и привязка цитат к месту в документе.

Поддерживаемые форматы: .pdf, .md, .txt, .docx.
Документ хранится построчно: у каждой строки есть номер, страница (для PDF)
и ближайший раздел (заголовок). Это нужно, чтобы каждое замечание в отчёте
ссылалось на конкретное место, а не на «документ в целом».
"""
from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Line:
    no: int            # сквозной номер строки (с 1)
    page: int | None   # номер страницы для PDF
    text: str
    section: str       # путь заголовков, напр. «Часть A › Функциональные требования»


@dataclass
class Location:
    found: bool
    line_start: int | None = None
    line_end: int | None = None
    page: int | None = None
    section: str = ""
    exact: bool = False

    def label(self) -> str:
        if not self.found or self.line_start is None:
            return "место не найдено"
        parts = []
        if self.page:
            parts.append(f"стр. {self.page}")
        if self.line_end and self.line_end != self.line_start:
            parts.append(f"строки {self.line_start}–{self.line_end}")
        else:
            parts.append(f"строка {self.line_start}")
        if self.section:
            parts.append("«" + " › ".join(self.section.split(" › ")[-2:]) + "»")
        label = ", ".join(parts)
        return label if self.exact else label + " (≈)"


@dataclass
class Document:
    path: Path
    lines: list[Line]
    sha256: str
    fmt: str
    _norm: str = field(default="", repr=False)
    _map: list[int] = field(default_factory=list, repr=False)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def title(self) -> str:
        for ln in self.lines:
            t = ln.text.strip()
            if t:
                return re.sub(r"^#+\s*", "", t)
        return self.name

    def numbered_text(self) -> str:
        """Текст с номерами строк — так модель видит документ."""
        out = []
        for ln in self.lines:
            prefix = f"L{ln.no}"
            if ln.page:
                prefix += f"/p{ln.page}"
            out.append(f"{prefix}: {ln.text}")
        return "\n".join(out)

    # ---------- поиск цитат ----------
    def _build_index(self) -> None:
        chars: list[str] = []
        cmap: list[int] = []
        for idx, ln in enumerate(self.lines):
            n = normalize(ln.text)
            if not n:
                continue
            if chars:
                chars.append(" ")
                cmap.append(idx)
            for ch in n:
                chars.append(ch)
                cmap.append(idx)
        self._norm = "".join(chars)
        self._map = cmap

    def locate(self, quote: str) -> Location:
        if not self._norm:
            self._build_index()
        q = normalize(quote)
        if not q:
            return Location(found=False)
        pos = self._norm.find(q)
        exact = pos >= 0
        length = len(q)
        if pos < 0:
            # Модель могла слегка перефразировать: ищем по началу цитаты.
            for k in (60, 35, 20):
                if len(q) > k:
                    pos = self._norm.find(q[:k])
                    if pos >= 0:
                        length = k
                        break
        if pos < 0:
            # Нечёткий поиск по строкам.
            cands = [(i, normalize(l.text)) for i, l in enumerate(self.lines) if l.text.strip()]
            best, best_r = None, 0.0
            for i, t in cands:
                r = difflib.SequenceMatcher(None, q[:200], t).ratio()
                if r > best_r:
                    best, best_r = i, r
            if best is None or best_r < 0.55:
                return Location(found=False)
            ln = self.lines[best]
            return Location(True, ln.no, ln.no, ln.page, ln.section, exact=False)
        first = self.lines[self._map[pos]]
        last = self.lines[self._map[min(pos + length - 1, len(self._map) - 1)]]
        return Location(True, first.no, last.no, first.page, first.section, exact=exact)


_MD_JUNK = re.compile(r"[|*`#>_]+")
_SPACES = re.compile(r"\s+")


def normalize(s: str) -> str:
    s = s.replace("ё", "е").replace("Ё", "Е")
    s = s.replace("«", '"').replace("»", '"').replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace(" ", " ").replace(" ", " ")
    s = _MD_JUNK.sub(" ", s)
    s = _SPACES.sub(" ", s)
    return s.strip().lower()


_HEADING_MD = re.compile(r"^(#{1,6})\s+(.*)$")


def _with_sections(raw: list[tuple[int | None, str]]) -> list[Line]:
    stack: list[tuple[int, str]] = []
    lines: list[Line] = []
    for i, (page, text) in enumerate(raw, start=1):
        m = _HEADING_MD.match(text.strip())
        if m:
            level = len(m.group(1))
            title = m.group(2).strip().strip("*")
            stack = [s for s in stack if s[0] < level]
            stack.append((level, title))
        # первый заголовок (# Название документа) в путь не включаем
        path = " › ".join(t for lvl, t in stack if lvl > 1) or (stack[0][1] if stack else "")
        lines.append(Line(no=i, page=page, text=text.rstrip(), section=path))
    return lines


def load(path: str | Path) -> Document:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Файл не найден: {p}")
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    ext = p.suffix.lower()
    raw: list[tuple[int | None, str]]
    if ext == ".pdf":
        raw = _read_pdf(p)
        fmt = "PDF"
    elif ext == ".docx":
        raw = _read_docx(p)
        fmt = "DOCX"
    else:
        text = data.decode("utf-8-sig", errors="replace")
        raw = [(None, t) for t in text.splitlines()]
        fmt = "Markdown" if ext in (".md", ".markdown") else "Text"
    lines = _with_sections(raw)
    if not any(l.text.strip() for l in lines):
        raise ValueError("Документ пустой или текст не извлекается (скан без OCR?)")
    return Document(path=p, lines=lines, sha256=sha, fmt=fmt)


def _read_pdf(p: Path) -> list[tuple[int | None, str]]:
    """PDF → строки. Сначала pdftotext (poppler, лучше сохраняет пробелы), иначе pypdf."""
    import shutil
    import subprocess
    out: list[tuple[int | None, str]] = []
    if shutil.which("pdftotext"):
        try:
            text = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(p), "-"],
                                  capture_output=True, text=True, check=True, timeout=120).stdout
            for pno, page in enumerate(text.split("\f"), start=1):
                for t in page.splitlines():
                    out.append((pno, re.sub(r"\s{3,}", "  ", t)))
            if any(t.strip() for _, t in out):
                return out
        except (subprocess.SubprocessError, OSError):
            out = []
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Для PDF установите pypdf: pip install -r requirements.txt") from e
    reader = PdfReader(str(p))
    for pno, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for t in text.splitlines():
            out.append((pno, t))
    words = [w for _, t in out for w in t.split()]
    if words and sum(len(w) for w in words) / len(words) > 12:
        import sys
        print("ВНИМАНИЕ: текст PDF извлёкся без пробелов между словами (особенность вёрстки). "
              "Для точности установите poppler (pdftotext): macOS — brew install poppler; "
              "или передайте документ в .md/.docx.", file=sys.stderr)
    return out


def _read_docx(p: Path) -> list[tuple[int | None, str]]:
    try:
        import docx  # python-docx
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("Для DOCX установите python-docx: pip install python-docx") from e
    d = docx.Document(str(p))
    out: list[tuple[int | None, str]] = []
    body = d.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = docx.text.paragraph.Paragraph(child, d)
            style = (para.style.name or "").lower() if para.style is not None else ""
            text = para.text
            m = re.search(r"heading\s*(\d)", style) or re.search(r"заголовок\s*(\d)", style)
            if m and text.strip():
                text = "#" * int(m.group(1)) + " " + text
            out.append((None, text))
        elif tag == "tbl":
            table = docx.table.Table(child, d)
            for row in table.rows:
                out.append((None, "| " + " | ".join(c.text.strip() for c in row.cells) + " |"))
    return out
