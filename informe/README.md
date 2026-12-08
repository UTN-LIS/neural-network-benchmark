# Informe de Prácticas Profesionales Supervisadas

## Archivos

- `Informe-Practicas-Profesionales-Supervisadas.pdf`: versión final para entregar. 38 páginas, índice con números de página, pie de página y marcadores PDF.
- `informe.html`: fuente editable del informe. Conserva todo el texto, las tablas, las figuras y los estilos de impresión.
- `assets/`: figuras generadas a partir de las exportaciones reales de `results/exports/`.
- `build_report.py`: reconstruye el PDF completo desde el HTML.
- `add_footer.py`: agrega pie de página, metadatos y marcadores al PDF renderizado.

## Regenerar el PDF después de editar el HTML

Desde la raíz del repositorio, con el entorno virtual del proyecto:

```powershell
.\.venv\Scripts\python.exe .\informe\build_report.py
```

El script:

1. Renderiza `informe.html` a PDF con Chrome o Edge en modo headless.
2. Lee el PDF y recalcula los números de página del índice a partir de los títulos reales.
3. Vuelve a renderizar hasta que el índice queda estable.
4. Ejecuta `add_footer.py` para agregar el pie de página, los metadatos y los marcadores.

Si se agrega o quita contenido, no hace falta tocar a mano los números del índice: el script los actualiza.

## Requisitos

- Chrome o Edge instalado.
- Python del entorno virtual con `pymupdf`, `pypdf` y `reportlab`.
- Las imágenes de `assets/` deben estar presentes; el HTML las referencia con rutas relativas.

## Criterio de edición

- El cuerpo del informe está en español neutro.
- Los nombres de configuraciones, columnas y artefactos (`relu`, `adam`, `f1_macro`, `exp-sweep-01`) se mantienen en el idioma original porque son el contrato de datos del sistema.
- Las cifras de resultados provienen de `results/exports/exp-sweep-01`, `exp-sweep-02-satimage` y `exp-sweep-03-vehicle`. Si se regeneran las suites, conviene revisar las tablas de los capítulos 4 y 6 antes de recompilar.
