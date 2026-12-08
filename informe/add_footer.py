"""Add a discreet footer with page numbers to the generated report.

The HTML -> PDF step is done by headless Chrome; this script overlays a
consistent footer (project title + "Página X de Y") on every page except the
cover, and merges it with pypdf.
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "informe-final-nofooter.pdf"
HTML = ROOT / "informe.html"
TARGET = ROOT / "Informe-Practicas-Profesionales-Supervisadas.pdf"

NAVY = HexColor("#12304A")
MUTED = HexColor("#7A8794")
RULE = HexColor("#D8DEE6")


def build_overlay(page_count: int) -> PdfReader:
    buffer = io.BytesIO()
    width, height = A4
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for page in range(1, page_count + 1):
        if page > 1:
            pdf.setStrokeColor(RULE)
            pdf.setLineWidth(0.5)
            pdf.line(48, 42, width - 48, 42)

            pdf.setFillColor(MUTED)
            pdf.setFont("Helvetica", 7.2)
            pdf.drawString(
                48,
                29,
                "Sistema de experimentación y benchmark de redes neuronales",
            )
            pdf.drawRightString(
                width - 48,
                29,
                f"Página {page} de {page_count}",
            )
            pdf.setFillColor(NAVY)
            pdf.rect(48, 38, 16, 1.6, stroke=0, fill=1)
        pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return PdfReader(buffer)


def main() -> None:
    source = PdfReader(str(SOURCE))
    overlay = build_overlay(len(source.pages))
    writer = PdfWriter()
    for index, page in enumerate(source.pages):
        page.merge_page(overlay.pages[index])
        writer.add_page(page)

    writer.add_metadata(
        {
            "/Title": (
                "Sistema de experimentación y benchmark de redes neuronales — "
                "Informe de Prácticas Profesionales Supervisadas"
            ),
            "/Subject": (
                "Diseño, implementación y resultados de una infraestructura "
                "reproducible para comparar configuraciones de redes neuronales"
            ),
            "/Keywords": (
                "benchmark, redes neuronales, reproducibilidad, experimentación, "
                "FastAPI, Electron, análisis estadístico"
            ),
            "/Creator": "HTML + Chrome headless",
            "/Producer": "Chrome headless + pypdf",
        }
    )

    # Bookmarks for chapter-level entries, using the page numbers embedded in
    # the HTML table of contents.
    if HTML.exists():
        html = HTML.read_text(encoding="utf-8")
        entries = re.findall(r'data-find="([^"]+)">([0-9]+)</span>', html)
        for label, page in entries:
            is_chapter = re.match(r"^\d+\.\s", label) is not None
            is_backmatter = label.startswith("Fuentes") or label.startswith("Anexo")
            if is_chapter or is_backmatter:
                writer.add_outline_item(label, int(page) - 1)
        writer.page_mode = "/UseOutlines"

    with TARGET.open("wb") as handle:
        writer.write(handle)
    print(f"written {TARGET} ({len(source.pages)} pages)")


if __name__ == "__main__":
    main()
