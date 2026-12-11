"""Build the closing report PDF from informe-cierre.html.

Pipeline:
1. Render the HTML to PDF with headless Chrome/Edge.
2. Overlay the running header (UTN FRC + D-Sistemas) on every page except the
   cover, and draw the right-aligned "Pagina X | N" footer.
3. Write metadata and PDF bookmarks.

Usage:
    .venv\\Scripts\\python.exe "informe/Informe final (Cierre)/build_cierre.py"
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
HTML = ROOT / "informe-cierre.html"
BASE = ROOT / "cierre-base.pdf"
FINAL = ROOT / "Informe-Final-Cierre-Practicas-Profesionales-Supervisadas.pdf"
HEADER = ROOT / "assets" / "header_running.png"

# Se usa en los metadatos del PDF.
AUTHOR = "Agustin Depetris Mayne"

PAGE_W = 595.2
HEADER_RECT = pymupdf.Rect(388.85, 17.60, 555.93, 59.05)
FOOTER_RIGHT = 500.0
FOOTER_BASELINE = 776.2
FOOTER_SIZE = 11.5
BLUE = (0x2C / 255, 0x7F / 255, 0xCE / 255)
DARK = (0x0A / 255, 0x1D / 255, 0x30 / 255)

TITLES = [
    "1. Breve descripción del proyecto",
    "2. Rol del estudiante",
    "3. Análisis del plan realizado al comienzo de la práctica",
    "4. Materias de la carrera con relación directa a la actividad realizada",
    "5. Experiencia durante la realización de la práctica",
]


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


def render(browser: str) -> None:
    with tempfile.TemporaryDirectory(prefix="cierre-pdf-") as profile:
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


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]", "", value.lower())


def locate_titles(document: pymupdf.Document) -> list[tuple[int, str, int]]:
    toc: list[tuple[int, str, int]] = []
    for title in TITLES:
        key = normalize(title)
        for index, page in enumerate(document):
            text = normalize("\n".join(page.get_text().splitlines()))
            if key in text:
                toc.append((1, title, index + 1))
                break
        else:
            raise SystemExit(f"No se encontró el título en el PDF: {title!r}")
    return toc


def decorate(document: pymupdf.Document) -> None:
    total = document.page_count
    font_file = Path(r"C:\Windows\Fonts\segoeui.ttf")
    unicode_font = font_file.exists()
    if unicode_font:
        metrics = pymupdf.Font(fontfile=str(font_file))
    else:
        metrics = None

    for index in range(1, total):
        page = document[index]
        page.insert_image(HEADER_RECT, filename=str(HEADER), overlay=True)

        label = "Página "
        rest = f"{index + 1} | {total}"

        if unicode_font and metrics is not None:
            page.insert_font(fontname="segoe", fontfile=str(font_file))
            label_width = metrics.text_length(label, FOOTER_SIZE)
            total_width = label_width + metrics.text_length(rest, FOOTER_SIZE)
            x = FOOTER_RIGHT - total_width
            page.insert_text(
                (x, FOOTER_BASELINE),
                label,
                fontname="segoe",
                fontsize=FOOTER_SIZE,
                color=BLUE,
            )
            page.insert_text(
                (x + label_width, FOOTER_BASELINE),
                rest,
                fontname="segoe",
                fontsize=FOOTER_SIZE,
                color=DARK,
            )
        else:
            full = label + rest
            width = pymupdf.get_text_length(
                full, fontname="helv", fontsize=FOOTER_SIZE
            )
            x = FOOTER_RIGHT - width
            page.insert_text(
                (x, FOOTER_BASELINE),
                full,
                fontname="helv",
                fontsize=FOOTER_SIZE,
                color=DARK,
            )
            page.insert_text(
                (x, FOOTER_BASELINE),
                "Página",
                fontname="helv",
                fontsize=FOOTER_SIZE,
                color=BLUE,
            )


def main() -> None:
    if not HEADER.exists():
        raise SystemExit(f"Falta el encabezado: {HEADER}")

    browser = find_browser()
    render(browser)

    document = pymupdf.open(BASE)
    toc = locate_titles(document)
    decorate(document)

    document.set_metadata(
        {
            "title": (
                "Proyecto COSITCI569 — Informe final de Práctica Profesional "
                "Supervisada"
            ),
            "author": AUTHOR,
            "subject": (
                "Rol del estudiante, plan versus ejecución, materias aplicadas "
                "y experiencia durante la práctica"
            ),
            "keywords": (
                "práctica profesional supervisada, benchmark, redes neuronales, "
                "reproducibilidad, ingeniería de software"
            ),
            "creator": "HTML + Chrome headless",
            "producer": "Chrome headless + PyMuPDF",
        }
    )
    document.set_toc(toc)
    document.save(FINAL, garbage=4, deflate=True)
    document.close()
    BASE.unlink(missing_ok=True)

    print(f"PDF final: {FINAL} ({len(toc) + 1} secciones, páginas: {pymupdf.open(FINAL).page_count})")


if __name__ == "__main__":
    main()
