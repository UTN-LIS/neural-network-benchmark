"""Build the final PDF from informe.html.

Steps:
1. Render the HTML to PDF with headless Chrome/Edge.
2. Read the rendered PDF, locate every heading listed in the table of contents
   and rewrite the page numbers in the HTML.
3. Re-render until the numbers are stable (normally two passes).
4. Run add_footer.py to overlay the footer, metadata and PDF bookmarks.

Usage:
    .venv\\Scripts\\python.exe informe\\build_report.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
HTML = ROOT / "informe.html"
BASE = ROOT / "informe-final-nofooter.pdf"
FINAL = ROOT / "Informe-Practicas-Profesionales-Supervisadas.pdf"


def find_browser() -> str:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    for name in ("google-chrome", "chromium", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("No se encontró Chrome ni Edge para renderizar el PDF.")


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.replace("\ufffd", "")
    return re.sub(r"[^a-z0-9]", "", value.lower())


def render(browser: str) -> None:
    with tempfile.TemporaryDirectory(prefix="report-pdf-") as profile:
        subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--user-data-dir={profile}",
                f"--print-to-pdf={BASE}",
                HTML.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def page_texts() -> list[list[str]]:
    document = pymupdf.open(BASE)
    pages: list[list[str]] = []
    for page in document:
        lines = [normalize(line) for line in page.get_text().splitlines()]
        pages.append([line for line in lines if line])
    document.close()
    return pages


def locate(pages: list[list[str]], labels: list[str]) -> dict[str, int]:
    label_set = {normalize(label) for label in labels}
    toc_pages = [
        index
        for index, lines in enumerate(pages)
        if sum(1 for line in lines if line in label_set) >= 5
    ]
    content_start = max(toc_pages) + 1 if toc_pages else 3

    result: dict[str, int] = {}
    for label in labels:
        key = normalize(label)
        for index in range(content_start, len(pages)):
            if any(line == key or line.startswith(key) for line in pages[index]):
                result[label] = index + 1
                break
        else:
            raise SystemExit(f"No se encontró el título en el PDF: {label!r}")
    return result


def main() -> None:
    browser = find_browser()
    for attempt in range(1, 4):
        render(browser)
        html = HTML.read_text(encoding="utf-8")
        labels = re.findall(r'data-find="([^"]+)">[0-9]+</span>', html)
        pages = locate(page_texts(), labels)

        changed = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal changed
            label = match.group(1)
            page = pages[label]
            if match.group(0) != f'data-find="{label}">{page}</span>':
                changed += 1
            return f'data-find="{label}">{page}</span>'

        updated = re.sub(r'data-find="([^"]+)">[0-9]+</span>', replace, html)
        print(f"paso {attempt}: {len(labels)} títulos, {changed} números actualizados")
        if not changed:
            break
        HTML.write_text(updated, encoding="utf-8")
    else:
        raise SystemExit("El índice no se estabilizó después de tres pasadas.")

    render(browser)
    subprocess.run(
        [sys.executable, str(ROOT / "add_footer.py")],
        check=True,
        cwd=ROOT,
    )
    print(f"PDF final: {FINAL}")


if __name__ == "__main__":
    main()
