# Roadmap

Estado actual: **Fases 1–7 completadas (versión 1.0.0).**

Cada fase termina con algo que se puede correr y ver.

## Fase 0 — Cimientos ✅
- Repo, licencia MIT, documentación para agentes, `pyproject.toml`.

## Fase 1 — Primera nube 3D (2 vistas) ✅
- [x] `ingest`: leer EXIF (focal, sensor, GPS) de fotos DJI.
- [x] `features`: SIFT (OpenCV) por imagen.
- [x] `matching`: emparejar 2 fotos, ratio test de Lowe, RANSAC con matriz fundamental.
- [x] Matriz esencial → pose relativa → triangulación.
- [x] Exportar `sparse.ply` y verlo en un visor (MeshLab/CloudCompare/Open3D).
- [x] Test sintético: cámaras y puntos generados, recuperar pose con error < 1e-6.
- [x] Agentes: `--json` y códigos de salida en la CLI; `nadir mcp` con `inspect_photos`
      y `preview`; `<etapa>.json` con métricas y checks.
- **Entregable:** `nadir two-view a.jpg b.jpg` → nube de puntos.

## Fase 2 — SfM incremental + bundle adjustment ✅
- [x] Pares candidatos por GPS (vecinos cercanos) en vez de todos contra todos.
- [x] Registro incremental con PnP + RANSAC, triangulación de nuevos puntos.
- [x] Bundle adjustment con `scipy.optimize.least_squares` (Jacobiano disperso).
      Reemplazado por LM con complemento de Schur (5–10× más rápido, ver `DECISIONS.md`).
- [x] Autocalibración: focal, punto principal, distorsión radial (k1, k2).
- [x] Alinear al GPS (transformación de similitud) → coordenadas reales.
- [x] Exportar en formato COLMAP y comparar contra COLMAP en aukerman.
- **Entregable:** dataset aukerman completo alineado.

## Fase 3 — Nube densa ✅
- [x] PatchMatch stereo por imagen (prototipo CPU).
- [x] Fusión de mapas de profundidad con chequeo de consistencia.
- [x] Primera versión GPU (decidir Metal/CUDA/wgpu en `DECISIONS.md`): WebGPU.

## Fase 4 — DSM, DTM y ortomosaico (primer producto útil) ✅
- [x] Rasterizar nube → DSM GeoTIFF.
- [x] Filtro de suelo (SMRF/CSF) → DTM.
- [x] Ortorrectificación + mosaico con seamlines y balance de color.
- [x] Reporte HTML de calidad + `report.json` equivalente.
- [x] MCP completo: `estimate`, `run` asíncrono con `job_id`, `job_status`,
      `quality_report`, `query`, `measure`, `add_gcp`. `nadir agent-guide`.
- [x] Prueba de agente: un agente con solo el MCP procesa aukerman y entrega reporte
      correcto sin ayuda; guardar la sesión en `examples/agents/`.
- **Entregable:** `nadir run fotos/` → `ortho.tif`, `dsm.tif`, `dtm.tif`.

## Fase 5 — Benchmark público ✅
- [x] Mismos datasets en Nadir, ODM y Metashape (prueba gratuita, caja negra).
      Hecho contra ODM y COLMAP; Metashape pospuesto por decisión del usuario (2026-10-18).
- [x] Métricas: error de reproyección, RMSE en GCP de control, completitud, tiempo, RAM.
- [x] Tabla publicada en el README. A partir de aquí, toda optimización se mide aquí.

## Fase 6 — Agricultura y riego (diferenciador) ✅
- [x] Multiespectral (MicaSense, DJI Mavic 3M) + calibración radiométrica, NDVI/NDRE (etapa `indices`).
      Calibración con panel de reflectancia (línea empírica) añadida en la fase 7.
- [x] Curvas de nivel, mapas de pendiente, dirección de escurrimiento (etapa `terrain`).
- [x] Herramientas de riego: trazo de surcos/líneas por pendiente, volumen de corte/relleno (`leveling`, `furrows`).

## Fase 7 — Escala y producto ✅
- [x] Núcleo nativo con GPU en las etapas calientes: PatchMatch y matching en WebGPU, BA, fusión,
      proyección y DEM en Numba. aukerman 400 → 110 s (`BENCHMARKS.md`).
- [x] Procesamiento por bloques (split-merge) con RAM acotada: zoo, 524 fotos, 9.6 GB pico.
- [x] GCP con interfaz gráfica: predicción en cada foto (`locate_gcp`) y marcado con clic.
- [x] Interfaz de escritorio (`nadir gui`, HTML local + pywebview) y empaquetado de un clic:
      .dmg (macOS), instalador por usuario (Windows), AppImage (Linux).
- [x] GUI apta para computer use (ver `AGENT_INTERFACE.md` §4), probada con un agente real.
- [x] Skill para Claude Code / Codex que envuelve el MCP (plugin en `plugin/`).
- [x] Pendiente de la fase 6: calibración con panel de reflectancia.
