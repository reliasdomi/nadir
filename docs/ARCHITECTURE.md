# Arquitectura

## Pipeline

```
fotos + EXIF/XMP (GPS, cámara)
   │
 1 ingest      → images.json          metadatos, calibración inicial, GPS → ENU local
 2 features    → features/*.npz       puntos clave + descriptores por imagen
 3 matching    → matches.npz          pares candidatos (por GPS) + matches verificados (RANSAC)
 4 sfm         → sparse/              poses de cámara + nube dispersa (SfM incremental)
 5 bundle      → sparse/ (refinado)   bundle adjustment global, GCPs, autocalibración
 6 dense       → depth/, dense.ply    mapas de profundidad (PatchMatch MVS) + fusión
 7 dem         → dsm.tif, dtm.tif     rasterizado, filtro de suelo
 8 ortho       → ortho.tif            ortorrectificación sobre DSM + mosaico/seamlines
 9 report      → report.html          precisión, cobertura, GCP residuales
```

Opcionales posteriores: `mesh`, `index` (NDVI y multiespectral), `contours`, `irrigation`.

## Capas de acceso

```
 MCP (nadir mcp) ─┐
 CLI --json ──────┼──► núcleo (etapas) ──► artefactos + <etapa>.json + previews PNG
 API Python ──────┤
 GUI (fase 7) ────┘
```

Contrato detallado en `AGENT_INTERFACE.md`. Cada etapa escribe, además de su artefacto,
`<etapa>.json` (métricas + checks) y una vista previa PNG.

## Principios

- **Etapas = funciones puras sobre disco.** `run(project_dir, config) -> None`.
  Se puede reanudar desde cualquier etapa o cambiar una por otra implementación.
- **Formatos abiertos entre etapas:** JSON, NPZ, PLY, GeoTIFF. La nube dispersa
  también se exporta en formato texto de COLMAP para validar contra COLMAP.
- **Sistema de coordenadas:** todo el cálculo interno en un marco ENU local
  (metros, origen en el centroide GPS). Se pasa a UTM/EPSG solo al exportar.
- **Python primero, núcleo nativo después.** El prototipo usa NumPy/OpenCV/SciPy.
  Cuando el profiler lo justifique, las rutas calientes (matching, BA, PatchMatch)
  pasan a Rust o C++ con GPU (Metal en Mac, CUDA en Windows/Linux). La interfaz
  de la etapa no cambia.

## Layout

```
src/nadir/
  cli.py          punto de entrada `nadir` (todo comando con --json)
  mcp.py          servidor MCP (se crea en fase 1, crece con cada fase)
  ingest.py       (se crea en fase 1)
  features.py
  matching.py
  sfm.py
  ...             un módulo por etapa; se divide en paquete solo cuando crezca
tests/            un test por algoritmo, con datos sintéticos
data/             datasets locales (ignorado por git)
```

No crear módulos, clases base ni plugins antes de que una segunda implementación
real los necesite.
