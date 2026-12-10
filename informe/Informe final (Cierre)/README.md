# Informe final de cierre — Práctica Profesional Supervisada

Documento de cierre de la PPS, complementario al informe técnico
`Informe-Practicas-Profesionales-Supervisadas.pdf` (que se conserva sin cambios).
Este informe se centra en la experiencia del estudiante: qué se hizo, qué rol se
asumió, qué se desvió del plan, qué materias se aplicaron y qué aprendizaje quedó.

## Contenido

| Sección | Páginas |
| --- | --- |
| Portada institucional | 1 |
| 1. Breve descripción del proyecto | 2 |
| 2. Rol del estudiante | 3 |
| 3. Análisis del plan realizado al comienzo de la práctica | 4–6 |
| 4. Materias de la carrera con relación directa a la actividad realizada | 7–8 |
| 5. Experiencia durante la realización de la práctica | 9 |

## Archivos

- `Informe-Final-Cierre-Practicas-Profesionales-Supervisadas.pdf`: versión final
  para entregar (9 páginas, encabezado institucional, pie con numeración y
  marcadores PDF).
- `informe-cierre.html`: fuente editable. Conserva el texto, la tabla y los
  estilos de impresión.
- `build_cierre.py`: renderiza el HTML, agrega el encabezado y el pie, y escribe
  los metadatos y los marcadores del PDF.
- `assets/header_cover.png`: encabezado de la portada (UTN FRC).
- `assets/header_running.png`: encabezado de las páginas interiores
  (D·Sistemas + UTN FRC).

## Datos de la portada

La portada ya está completa: estudiante, legajo, entidad, docentes, supervisor,
tutor, fechas y horas. Si algún dato cambia, se edita directamente en
`informe-cierre.html`; si cambia el nombre del estudiante, también hay que
actualizar la constante `AUTHOR` de `build_cierre.py` (se usa en los metadatos
del PDF). Después se regenera el PDF.

## Regenerar el PDF

Desde la raíz del repositorio, con el entorno virtual del proyecto:

```powershell
.\.venv\Scripts\python.exe ".\informe\Informe final (Cierre)\build_cierre.py"
```

El script:

1. Renderiza `informe-cierre.html` a PDF con Chrome o Edge en modo headless.
2. Inserta el logo institucional en el margen superior derecho de cada página
   interior (la portada usa su propio encabezado).
3. Dibuja el pie `Página X | N` alineado a la derecha.
4. Agrega metadatos y marcadores de las cinco secciones.
5. Elimina el PDF intermedio y deja solo el archivo final.

## Criterios de edición

- El cuerpo está en español neutro y en primera persona, porque el documento es
  una reflexión sobre la propia práctica.
- Las cifras provienen del informe técnico: 36 configuraciones, 5 semillas,
  3 datasets, 720 corridas y 280 pruebas automatizadas.
- El encabezado y el pie replican el molde institucional entregado: logo UTN FRC,
  Departamento de Ingeniería en Sistemas de Información y numeración
  `Página X | N` en azul y negro.
- Si se agrega o quita contenido, no hay que tocar la numeración a mano: el pie
  se calcula sobre la cantidad real de páginas.

## Requisitos

- Chrome o Edge instalado.
- Python del entorno virtual con `pymupdf`.
- La fuente `C:\Windows\Fonts\segoeui.ttf` para el pie (si no existe, el script
  usa Helvetica como respaldo).
