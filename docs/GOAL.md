# Prompt de objetivo (pegar en /goal o al iniciar una sesión larga)

## Objetivo 2 — fase 7: de pipeline a producto terminado (vigente)

```
Trabaja en este repo. Las fases 1–6 están cerradas; termina Nadir cerrando la fase 7 de
docs/ROADMAP.md: que una persona sin terminal y un agente con computer use procesen un vuelo
desde una app instalable, más rápido que hoy y con miles de fotos.

Contexto obligatorio: lee AGENTS.md y todo docs/ (sobre todo CLEAN_ROOM.md, DECISIONS.md,
BENCHMARKS.md y AGENT_INTERFACE.md §4). Cero ingeniería inversa de software propietario.

Forma de trabajo (igual que el objetivo 1):
- Tareas pequeñas: lo mínimo que funcione + test + `uv run pytest` + casilla en ROADMAP.md +
  commit en inglés. Decisiones no obvias a DECISIONS.md.
- Rendimiento: perfil primero; cada cambio con número antes/después medido en A/B intercalado
  (la Mac puede estar cargada por otros procesos; anota el load average).
- Toda funcionalidad en núcleo + CLI --json + MCP + (ahora también) GUI.
- Tras cada bloque grande: aukerman completo + scripts/compare_odm.py, sin regresiones de calidad.
- Más de 3 intentos atorado en lo mismo: para, documenta y pregúntame.
- Nunca push, release público ni subir datos sin que te lo pida.

Orden sugerido:
1. Velocidad: perfila `ortho` (66 s), `dense` y lo que quede caliente de `sfm`; mueve a GPU
   (WebGPU, como el matching) o Numba lo que lo justifique.
2. Escala: procesamiento por bloques (partir el vuelo en submodelos con traslape, alinearlos y
   fusionarlos; ver literatura de OpenSfM/ODM split-merge y COLMAP hierarchical), con RAM acotada.
3. GUI: app de escritorio propia (decide la tecnología y regístrala; prefiere lo más simple que
   cumpla AGENT_INTERFACE.md §4 y empaquete en los tres SO). Flujo completo: elegir carpeta,
   inspect/estimate, correr con progreso en texto, ver ortho/DSM/NDVI, abrir report. Incluye
   marcado de GCPs sobre las fotos.
4. Empaquetado de un clic: .app/.dmg en macOS, instalador en Windows (probar en una PC real),
   AppImage o similar en Linux.
5. Skill para Claude Code / Codex que envuelve el MCP, en el repo, con instrucciones de
   instalación.
6. Pendientes de fase 6: calibración radiométrica con panel de reflectancia.

Definición de terminado (todas deben cumplirse):
1. aukerman de punta a punta en ≤ 200 s en esta Mac (hoy ~400 s), reproyección media < 1 px y
   sin peor calidad que hoy frente a ODM en docs/BENCHMARKS.md.
2. Un dataset público de ≥ 500 fotos (búscalo, cita licencia y fuente en BENCHMARKS.md) procesa
   completo por bloques con RAM pico ≤ 16 GB; RAM y tiempo registrados.
3. La GUI cumple AGENT_INTERFACE.md §4 y muestra el comando CLI equivalente de cada acción.
   Prueba final: un agente con SOLO computer use (sin terminal ni MCP) instala la app, procesa
   aukerman y marca GCPs desde la GUI, y entrega el report.html correcto sin ayuda humana.
4. Instaladores construidos y probados en macOS y Windows; Linux al menos en Docker.
   README.md (inglés) con la descarga e instalación de un clic.
5. La skill funciona: un agente nuevo, con solo la skill instalada, procesa garfield
   (multiespectral) y entrega NDVI y reporte correctos.
6. Todos los tests pasan en macOS y Windows; cada pieza nueva tiene su test.
7. ROADMAP.md fase 7 marcada completa; versión 1.0.0 etiquetada en git local con CHANGELOG.md.
   Al terminar: resumen de qué se construyó, números finales y qué queda para después (p. ej.
   comparar contra Metashape cuando haya licencia de prueba).
```

## Objetivo 1 — fases 1–6 (cumplido el 2026-10-18)

```
Trabaja en este repo. Construye Nadir hasta tener software terminado: un procesador de fotogrametría para vuelos
de dron, open source con licencia MIT, que convierta una carpeta de fotos en ortomosaico,
DSM, DTM y nube de puntos georreferenciados.

Contexto obligatorio: lee primero AGENTS.md y todo docs/. Cumple docs/CLEAN_ROOM.md sin
excepciones: cero ingeniería inversa de Metashape u otro software propietario; implementa
desde literatura publicada y código con licencia compatible con MIT, citando la fuente.

Forma de trabajo:
- Sigue docs/ROADMAP.md fase por fase. No empieces una fase sin cerrar la anterior.
- Cada tarea: implementa lo mínimo que funcione, agrega un test (preferir datos sintéticos
  con respuesta conocida), corre `uv run pytest`, marca la casilla en ROADMAP.md y haz un
  commit pequeño con mensaje en inglés.
- Al cerrar cada fase: corre el pipeline sobre el dataset odm_data_aukerman (descárgalo en
  data/), guarda métricas en docs/BENCHMARKS.md y explícame en 2–4 líneas qué se construyó
  y por qué ese algoritmo.
- Toda funcionalidad nueva sale en las tres capas a la vez: núcleo + CLI --json +
  herramienta MCP (ver docs/AGENT_INTERFACE.md), con test del esquema JSON.
- Registra en docs/DECISIONS.md toda decisión de diseño no obvia.
- Si algo es lento, mide primero con profiler; optimiza solo con número antes/después.
- Si te atoras más de 3 intentos en lo mismo, para, documenta el problema y pregúntame.
- Nunca subas fotos ni resultados al repo. Nunca hagas push sin que te lo pida.

Definición de terminado (todas deben cumplirse):
1. `uv run nadir run <carpeta_fotos> -o <salida>` produce ortho.tif, dsm.tif, dtm.tif,
   dense.ply y report.html en un solo comando, sin pasos manuales.
2. Procesa odm_data_aukerman completo sin errores; el ortomosaico abre bien en QGIS en
   la posición geográfica correcta.
3. Soporta GCPs (archivo de texto) y reporta su RMSE.
4. Error de reproyección medio < 1 px y resultados comparables o mejores que
   OpenDroneMap en docs/BENCHMARKS.md (mismo dataset, mismo hardware).
5. Corre en macOS Apple Silicon, Linux y Windows; instalación con un solo comando
   documentada en README.md (en inglés).
6. Todos los tests pasan; cada etapa del pipeline tiene al menos un test.
7. Cumple docs/AGENT_INTERFACE.md §1–3 y §5: todo comando con --json y esquema
   estable, `nadir mcp` con las herramientas listadas, report.json y previews PNG.
   Prueba final: un agente con SOLO el MCP procesa aukerman y entrega un reporte
   correcto sin ayuda humana.
8. ROADMAP.md fases 1–5 marcadas completas.

Meta a largo plazo (fases 6–7, después de lo anterior): NDVI/multiespectral,
herramientas de riego (pendientes, curvas de nivel, escurrimiento), núcleo GPU y
GUI manejable con computer use (AGENT_INTERFACE.md §4),
hasta superar a Metashape en calidad y velocidad.
```
