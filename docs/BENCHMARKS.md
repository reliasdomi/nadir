# Benchmarks

Hardware de referencia: Apple M5 Pro (18 núcleos), 24 GB RAM, macOS 27.0.1.
Software: Python 3.13.13, OpenCV 5.0.0, NumPy 2.5.4.
Dataset: `odm_data_aukerman` — 77 fotos Sony DSC-WX220 (eBee), 4896×3672, focal 4.45 mm,
GSD ≈ 2.5 cm, altura ≈ 89 m, traslape frontal medido 43 % y lateral 71 % (`nadir inspect`).

## Fase 1 — dos vistas (2026-10-18)

`nadir two-view a.jpg b.jpg --json`. SIFT a 2048 px (8000 puntos), RootSIFT + razón 0.8 + mutuo,
F con MAGSAC++ (4 px), E con GC-RANSAC (2 px), DLT.

| Par | Matches verificados | Puntos 3D | Reproy. media / mediana (px) | Ángulo triang. mediano | Base GPS | Tiempo total |
|---|---|---|---|---|---|---|
| DSC00238 / 00239 (misma línea) | 155 | 150 | 0.29 / 0.20 | 31.1° | 56.6 m | 0.84 s |
| DSC00252 / 00296 (re-pasada) | 3179 | 3138 | 0.26 / 0.20 | 2.4° | 4.3 m | 0.55 s |
| DSC00260 / 00261 (misma línea) | 1600 | 1577 | 0.30 / 0.23 | 22.4° | 44.0 m | 0.54 s |
| DSC00300 / 00301 (misma línea) | 29 | 26 | 0.32 / 0.30 | 23.9° | 44.3 m | 0.55 s |

El último par falla el check `points ≥ 100` (traslape frontal bajo): lo reporta `ok: false` con su
`fix`. Reproyección < 0.33 px en todos los pares (sin distorsión modelada todavía).

Matching todos contra todos (2926 pares, para dimensionar la Fase 2): 1129 pares verificados,
mediana 138 inliers, 331 s; una foto aislada (DSC00270). Pares verificados hasta 162 m de distancia GPS.

`sparse.ply` verificado con un lector independiente: PDAL (`pdal_wrench` de QGIS) lee los 3126 puntos
con X/Y/Z double y RGB; vista previa en `previews/sparse.png`.

## Fase 2 — SfM incremental + bundle adjustment (2026-10-18)

`nadir run data/aukerman/images -o … --until bundle`. SIFT a 2448 px, 10 000 puntos repartidos en
rejilla; 20 vecinos GPS por foto; SfM incremental (PnP + GC-RANSAC, BA local/global LM-Schur);
bundle final con autocalibración (f, cx, cy, k1, k2) y priors GPS (σ del XMP).

| | **Nadir** | ODM 3.6.2 (OpenSfM) | COLMAP (pycolmap 4.2.1) |
|---|---|---|---|
| Fotos registradas | **77/77** | 77/77 | 77/77 |
| Puntos 3D | **50 570** | 58 138 | 45 157 |
| Observaciones | 193 401 | 264 618 | 269 109 |
| Track medio | 3.82 | 4.55 | 5.96 |
| Reproyección media (px, por observación) | **0.961** | 1.118 | 1.366 |
| Reproyección mediana (px) | 0.750 | — | 1.228 |
| Residuo cámaras vs GPS | RMSE 0.76 m H / 0.91 m V | promedio 0.85 m | (sin GPS) |
| Focal (px) | 3631.5 | 3630.2 | 3629.8 |
| Tiempo SfM (features+matching+recons.) | **170 s** | 195 s (Docker, 12 CPU) | 686 s (SIFT en CPU) |
| RAM pico | 1.4 GB (sfm+bundle), 0.64 GB (matching) | — | — |

Tiempos por etapa de Nadir: features 9.5 s, matching 70 s (947 pares), SfM 78 s, bundle 12 s.
ODM y COLMAP corrieron con sus valores por defecto en la misma Mac (ODM dentro de Docker Desktop:
12 CPU y 3.8 GB de RAM asignados; su densificación murió por memoria, ver Fase 5). COLMAP corrió
en paralelo con otros procesos: su tiempo es una cota superior.

- El export COLMAP de Nadir (`sparse/colmap/*.txt`) carga en pycolmap: 77 imágenes, 50 570 puntos.
- Poses Nadir vs COLMAP, alineadas por similitud: RMSE 0.45 m (máx 1.47 m) en centros de cámara.
- Residuos del BA sin estructura tangencial: ajustar p1, p2, k3 a los residuos no mejora nada
  (0.9614 → 0.9621 px). El modelo RADIAL basta; el error restante es ruido de localización.
- Features a resolución completa: 0.932 px pero 25 % menos puntos y 22× más tiempo. Descartado.

Optimizaciones medidas en esta fase (antes → después):
- Matching: hilos → secuencial y chequeo mutuo solo sobre candidatos: 113 → 38 ms/par.
- BA: `least_squares` (LSMR) → LM con Schur: bundle 64 → 12 s; SfM 188 → 77 s (con BA local).
- Memoria del SfM: 9.0 → 1.4 GB (SVD sin U completa; `matches.npz` leído una sola vez en vez de 855).

## Fase 3 — nube densa (2026-10-18)

`nadir run data/aukerman/images -o … --until dense` desde cero: **278 s en total**, todos los checks
en verde. PatchMatch a 1224×918 (¼), 6 fuentes, 8 iteraciones, en GPU (WebGPU sobre Metal).

| Etapa | Tiempo |
|---|---|
| features | 11.4 s |
| matching | 78.1 s |
| sfm | 76.9 s |
| bundle | 11.8 s |
| dense (77 mapas + fusión) | 99.8 s |

- Nube densa: **19.86 M puntos**, GSD de los mapas 11.25 cm, georreferenciada (UTM 17N), RAM pico 6.8 GB.
- PatchMatch por foto: CPU (Numba, 18 núcleos) 3.3 s → GPU 0.70 s. Etapa densa: 361 s → 100 s
  (incluye quitar la compresión de los mapas: −27 s).
- Fusión: vóxel-merge 3D (7.7 GB, 40 s) → marcado de píxeles + promedio de vistas (5.0 GB, 29 s).
- Exactitud en vuelo sintético (12 fotos, GSD 7.7 cm, terreno analítico conocido): |Δz| mediana
  3.4 cm, p90 7.6 cm; sesgo vertical +2.5 cm compartido con la nube dispersa (viene del SfM).
- Fotos de dosel cerrado (DSC00270/271) no producen píxeles fotoconsistentes: sin puntos propios,
  su zona queda cubierta por las vecinas.
- ODM: su densificación murió por memoria en Docker (3.8 GB asignados); comparación en la Fase 5.

### ODM en esta Mac: bloqueado por memoria de Docker (2026-10-18)

Tres intentos con `opendronemap/odm:latest` (ODM 3.6.2, imagen arm64 nativa) en Docker Desktop
(VM de 12 CPU y **3.83 GB**, de los que ~2 GB ya usan otros contenedores del usuario):

1. Valores por defecto (`--dsm --dtm`): SfM completo (77/77 fotos, 195 s), muerto (exit 137, OOM)
   al desdistorsionar para OpenMVS.
2. Reanudado con `--max-concurrency 4`: muerto a los 6 s en el mismo paso (conserva `processes: 12`).
3. Corrida limpia con `--max-concurrency 2`: llega a `DensifyPointCloud` (OpenMVS 2.2.0) y lo mata el
   OOM tras 29 min; "no PLY files available".

Para comparar productos (nube densa, DSM, DTM, ortomosaico y tiempos) hace falta más memoria en la VM
de Docker. Pendiente de decisión del usuario.

## Fase 4 — DSM, DTM, ortomosaico y reporte (2026-10-18)

Corrida completa lanzada por un agente que solo tenía el MCP (`examples/agents/`): `run` →
`job_status` → `quality_report`. **363 s de las fotos al reporte**, 18/18 checks en verde.

| Etapa | Tiempo | Producto |
|---|---|---|
| features | 12.3 s | |
| matching | 79.3 s | 855 pares verificados |
| sfm | 77.7 s | 77/77 fotos |
| bundle | 11.9 s | 0.961 px; GPS 0.76 m H / 0.91 m V |
| dense | 109.9 s | 19.86 M puntos (GPU) |
| dem | 19.2 s | DSM y DTM 3522×2669 a 11 cm, 62 872 m² |
| ortho | 52.9 s | 7749×5872 a 5 cm (GSD de las fotos 2.8 cm) |
| report | ~3 s | report.html, report.json, 6 vistas previas |

- `estimate` predijo 361 s antes de correr (real: 363 s).
- **QGIS 3.44 LTR** abre `ortho.tif` (EPSG:32617, 4 bandas) y, sobre OpenStreetMap, el mosaico cae
  en Aukerman Park: York Road, el estacionamiento y Valley Parkway coinciden con el mapa
  (`scripts/qgis_check.py`, render guardado fuera del repo).
- Ortomosaico sintético contra la textura verdadera: r = 0.972, desplazamiento 0.18 celdas (1.8 cm).
- Plataformas: suite completa en verde en macOS arm64 (Metal) y en Linux aarch64 sin GPU
  (contenedor `python:3.13-slim` + `libexpat1`, ruta CPU de PatchMatch). Windows: pendiente
  (flujo de CI listo en `.github/workflows/ci.yml`, sin publicar).
- Optimización medida: ortomosaico 265 → 48 s (decodificar y deformar solo las fotos que ganan
  píxeles en cada tesela).

## Otros datasets con GCPs (2026-10-18)

### odm_data_copr — 41 fotos sin GPS (réflex Canon XSi desde cometa), 10 GCPs

`nadir run copr/images -o … --gcp copr/gcp_list.txt`: georreferenciado **solo con GCPs**.

- 38/41 fotos registradas, reproyección 0.35 px, focal 5730 px (EXIF + sensor: 5747 px).
- 9 GCPs de control utilizables (2–3 marcas cada uno): **RMSE 1.77 m horizontal, 0.25 m vertical**.
  Los GCPs del dataset vienen de GPS de mano promediado (`GPS_average.txt`) con altura fija en 0 m:
  el error del levantamiento es de ese orden. `gcp04` se detectó como inconsistente (sus 3 marcas no
  apuntan al mismo punto: 330–590 px) y quedó fuera del ajuste; `gcp00` tiene una sola marca.
- Lo que hubo que corregir para llegar aquí (ver DECISIONS): marcas verificadas sin pérdida robusta
  (antes 12.6 m de RMSE), mapas de profundidad invalidados cuando cambian las cámaras, mediana del
  ortomosaico acotada (1695 s → 4.4 s con un DSM de 1 cm).

### odm_data_bellus — 122 fotos (Canon S110, GPS), 4 GCPs con una sola marca cada uno

- 117/122 fotos, reproyección 0.60 px, 438 s en total.
- Con una sola marca por GCP no hay residuo 3D; por reproyección del punto medido: dos GCPs caen a
  0.1 y 1.4 px de su marca (sobre un blanco visible) y dos a 88 y 198 px (marcas mal etiquetadas en el
  dataset, inspeccionado a ojo). El check `gcp_reproj_px` lo reporta como fallido, con su arreglo.

## Fase 5 — Benchmark público: Nadir vs OpenDroneMap vs COLMAP (2026-10-18)

Misma Mac (Apple M5 Pro, 18 núcleos, 24 GB). Nadir nativo (GPU vía Metal); ODM 3.6.2 en Docker
Desktop con 12 CPU y 16 GB (sin acceso a la GPU de la Mac); COLMAP vía pycolmap 4.2.1 (CPU).
Cada uno con sus valores por defecto (ODM: `--dsm --dtm`). Comparación de caja negra: solo salidas.
Script: `scripts/compare_odm.py`.

### aukerman (77 fotos, 18 MP, eBee)

| | **Nadir** | OpenDroneMap 3.6.2 | COLMAP 4.2.1 |
|---|---|---|---|
| Fotos alineadas | 77/77 | 77/77 | 77/77 |
| Reproyección media | **0.96 px** | 1.12 px | 1.37 px |
| Residuo cámaras vs GPS | 0.76 m H / 0.91 m V (RMSE) | 0.85 m (promedio) | — |
| Puntos dispersos | 50 570 | 57 611 | 45 157 |
| Puntos densos | 25.5 M | 15.9 M | — |
| Área del ortomosaico (completitud) | **90 970 m²** | 88 979 m² | — |
| Resolución orto / DSM | 5 cm / 11 cm | 5 cm / 5 cm | — |
| Tiempo total, fotos → todos los productos | **383 s** | 831 s | 686 s (solo SfM) |
| RAM pico | **7.6 GB** | 11.1 GB (contenedor) | — |

Concordancia entre productos (ambos georreferenciados con el mismo GPS de las fotos):
- Ortomosaicos: desplazamiento de **0.32 m** en la zona central (correlación de fase).
- DSM: diferencia mediana 0.44 m tras quitar un desfase de 0.10 m; las diferencias grandes (p90
  5.6 m) están en copas de árboles, donde ambos son inciertos.

Tiempos por etapa de Nadir: features 12 s, matching 83 s, sfm 78 s, bundle 12 s, dense 106 s,
dem 23 s, ortho 64 s, report 3 s. ODM: opensfm 145 s, openmvs 320 s, malla 115 s, texturizado
174 s, georreferencia 29 s, dem 18 s, orto 6 s, reporte 10 s.

Ajuste de completitud medido (`min_sources`/`min_views` de la etapa densa; área del DSM, y
concordancia con el DSM de ODM):

| fuentes / vistas | Área | Mediana \|Δ\| | p90 \|Δ\| |
|---|---|---|---|
| 2 / 2 (antes) | 64 300 m² | 0.29 m | 1.6 m |
| 1 / 2 | 68 800 m² | 0.31 m | 1.75 m |
| 2 / 1 | 79 100 m² | 0.36 m | 4.3 m |
| **1 / 1 (por defecto, como ODM)** | **91 900 m²** | 0.44 m | 5.6 m |

Los bordes añadidos se revisaron a ojo contra el ortomosaico de ODM (árboles y carretera bien
puestos); la discrepancia de DSM ahí está en copas de árboles.

### Windows (laptop: i5-11400H, 16 GB, RTX 3050 Ti) — aukerman completo

Suite completa en Windows 11 con el código final: **42/42 tests** (12.4 min). Dos fallos propios de
Windows encontrados y corregidos: el `python.exe` del venv es un lanzador (el pid del trabajo no
coincide con el de `Popen`) y una carrera al leer el estado final de un trabajo.

`nadir run` nativo en Windows 11: **1265 s**, todos los checks en verde, 77/77 fotos, 0.963 px,
PatchMatch en la GPU NVIDIA vía WebGPU/Vulkan (19.86 M puntos). Etapas: features 54 s, matching
442 s, sfm 253 s, bundle 37 s, dense 261 s, dem 41 s, ortho 167 s.

### copr (41 fotos sin GPS, réflex desde cometa) georreferenciado con sus GCPs

| | **Nadir** | OpenDroneMap 3.6.2 |
|---|---|---|
| Fotos alineadas | 38/41 | 38/41 |
| Reproyección media | **0.35 px** | 1.50 px |
| Error en GCPs de control | **RMSE 1.79 m** (1.48 X, 0.97 Y, 0.25 Z; 8 puntos) | promedio 7.0 m (RMSE 3.9 X, 3.0 Y, 7.1 Z) |
| Área del ortomosaico | **1 189 m²** | 543 m² |
| Tiempo total | **309 s** | 348 s |
| RAM pico | 5.9 GB | — |

- Los GCPs de COPR se midieron con GPS de mano (altura fija 0 m): ~1–2 m es el error esperable
  del levantamiento. Nadir excluye y reporta `gcp04` (marcas incoherentes entre sí); ODM no dice
  qué puntos usa, así que los conjuntos no son idénticos.
- En la zona común los dos ortomosaicos coinciden a **4 cm** (correlación de fase, pico 0.51).
- Los DSM difieren 3–7 m en vertical: ambos se anclan a GCPs con Z = 0; ODM reporta 7 m de
  error vertical en sus GCPs.

## Fase 6 — Agricultura y riego: cierre (2026-10-18)

### aukerman completo con las etapas nuevas (`terrain`, `indices`)

Misma Mac. `nadir run` de cero: **400 s**, RSS máximo 6.5 GB, todos los checks en verde, 77/77 fotos,
**0.961 px**, GPS 0.76 m H / 0.91 m V, 25.5 M puntos densos, ortomosaico de 90 225 m² a 5 cm. Etapas:
features 14 s, matching 82 s, sfm 79 s, bundle 12 s, dense 113 s, dem 27 s, **terrain 1.5 s**, ortho
66 s, **indices 0 s** (vuelo RGB: no hay bandas), report 4 s. Calidad idéntica a la Fase 5; los
segundos de más están en dense y dem (variación entre corridas; esas etapas no cambiaron).

Concordancia con ODM (mismo `odm_aukerman_16g`): ortomosaicos desplazados **0.305 m** en la mitad
central (correlación de fase, pico 0.45; igual que en la Fase 5); DSM: mediana 0.449 m, p90 5.48 m,
tras corregir el filtro de agua (ver `DECISIONS.md`: con el filtro anterior el p90 era 8.0 m).
Terreno: pendiente mediana 3.83 %, p90 11.1 %; encharcamiento 3 619 m², 1 062 m³, máx. 2.67 m (el
estanque).

### garfield multiespectral (Parrot Sequoia: 28 capturas × 4 bandas, 1.2 MP, noviembre)

Dataset `odm_data_garfield_msp` (su README: "RGB works in agisoft photoscan but not ODM"). Cada uno con
sus valores por defecto; ODM 3.6.2 en Docker (12 CPU, 16 GB), `--dsm`.

| | **Nadir** | OpenDroneMap 3.6.2 |
|---|---|---|
| Capturas alineadas | 28/28 | 28/28 |
| Banda de la geometría | rojo (medida: 512 inliers vs 347 verde) | verde (`auto`) |
| Reproyección media | **0.31 px** | 0.53 px |
| Puntos dispersos | **20 307** | 8 835 |
| Área del ortomosaico | 54 912 m² | 55 553 m² |
| Calibración radiométrica | `relative` (exposición, ganancia, viñeta, negro; avisada por un check) | ninguna (por defecto) |
| Tiempo total | **212 s** | 261 s |

- Ortomosaicos: desplazamiento de 0.09 m (correlación de fase).
- Alineación entre bandas: residuo ≤ 0.2 px (correlación de fase de gradientes sobre el mosaico de
  reflectancia; las líneas del estacionamiento no muestran halos de color).
- NDVI de Nadir vs NDVI calculado de las bandas del ortomosaico de ODM (ambos relativos): r = 0.86
  por píxel, 0.88 a 1 m. El rango difiere (p90 0.75 vs 0.46) porque ODM sin calibración no normaliza
  la exposición de cada banda.
- Nadir: matching 82 s de 212 s (0.25 s por par, 3× más que en aukerman por par: pendiente de perfilar).

### Calibración radiométrica: verificación

- **Sintético estilo DJI** (`tests/test_multispectral.py`): 6 capturas × 4 bandas, desalineación de
  montaje de hasta 8 px y 0.4°, viñeta 1.45× en las esquinas, luz que cambia ±25 % entre capturas
  (registrada por el sensor de luz). Homografías entre bandas: error ≤ 0.01 px. NDVI: error mediano
  **0.0017**, p90 0.0053, sin sesgo; NDRE 0.0026 / 0.0071. Nivel `band_balanced`.
- **MicaSense, contra los valores publicados en los tests de su librería (MIT)**: radiancia media del
  panel en la banda 1 de la RedEdge-MX **0.179068 vs 0.179092** esperado (0.013 %; región de 6 320 vs
  6 166 px); irradiancia horizontal del DLS2 de la Altum idéntica en las 5 bandas.
- **DLS vs panel** (Altum, captura del panel RP06 en el suelo): la reflectancia calculada solo con el
  DLS da 1.39–1.75× el albedo del panel según la banda. Los propios números publicados por MicaSense
  muestran lo mismo (irradiancia del panel 1.148 vs 0.778 del DLS en la RedEdge-MX): en tomas de panel
  en el suelo el DLS no mide la luz que recibe el panel. Siguiente paso natural: calibración con panel.

## Fase 7 — velocidad y escala (2026-10-19)

### aukerman de punta a punta: 309 → 172 s

Misma Mac; corrida base con el código al inicio de la fase (`p7_base`, load 5.4) y después de los
cambios de velocidad (`p7_speed1`, load 3.5 al inicio y 11.7 al final por otros procesos del usuario).

| Etapa | Base | Fase 7 | Cambio (ver `DECISIONS.md`) |
|---|---|---|---|
| features | 13.1 s | 18.7 s* | (sin cambio; *carga de la Mac) |
| matching | 12.8 s | 13.6 s | |
| sfm | 66.8 s | 30.2 s | ecuaciones normales del BA en Numba |
| bundle | 8.7 s | 4.4 s | ídem |
| dense | 109.0 s | 61.2 s | decodificación DCT + prefetch, medio grid, textura, fusión Numba |
| dem | 25.5 s | 11.0 s | cuantil por celda con counting sort |
| ortho | 66.0 s | 23.9 s | proyección Numba, teselas en hilos, medianas en franjas |
| **total** | **309 s** | **172 s** | RSS 6.9 → 6.5 GB |

Calidad (`scripts/compare_odm.py` contra `odm/aukerman_16g`): 77/77, 0.963 → 0.961 px, GPS 0.78/0.91 →
0.77/0.90 m; DSM vs ODM mediana 0.458 → 0.463 m, p90 5.43 → 5.73 m (copas); área del orto 91 075 →
90 491 m². La diferencia viene de decodificar los features reducidos en la DCT; se revirtió para
`features` (commit ab4fd84) y se mide de nuevo en la corrida de cierre.

### odm_data_zoo — 524 fotos por bloques, RAM pico 9.6 GB

Dataset público `OpenDroneMap/odm_data_zoo` (github.com/OpenDroneMap/odm_data_zoo), licencia **CC0-1.0**:
524 fotos Sony DSC-WX220 de 18 MP, zoológico con bosque, edificios y estanques, 1.18 km² mapeados.

| Etapa | Tiempo | RSS pico del proceso |
|---|---|---|
| features + matching (5 799 pares, 4 316 verificados) | 181 s | 7.7 GB |
| sfm por bloques (4 bloques: 170/130/153/176 fotos con traslape) + bundle | 115 s | 3.5 GB |
| dense (508 mapas, fusión por bloque) | 250 s | |
| dem (4 ventanas) + terrain | 69 s | |
| ortho (41 952 × 26 361 px a 5 cm) | 185 s | |
| report | 40 s | |
| **total** | **841 s** | **9.6 GB** (dense → report) |

- 512/524 fotos registradas (una sin matches), 200 832 puntos dispersos, **1.002 px**; 148 M puntos densos.
- Residuo contra GPS 3.66 m H / 10.05 m V. Sin bloques (mismo matching, `block_size = 0`): 513 fotos,
  1.015 px, 3.47 m H / 10.37 m V, SfM 106 s: el residuo es del GPS de este vuelo, no del merge.
- `estimate` predecía 43 GB sin bloques (la fusión cargaba los 524 mapas a la vez y `dem` toda la nube).
- Checks fallidos: `no_isolated_images` (DSC01814) y `reproj_mean_px` 1.002 > 1.0 (igual sin bloques).

### Cierre de la velocidad: aukerman en 110 s (2026-10-19)

Corrida de cierre desde cero (`p7_final`, load 2.1 → 5.3), todos los checks en verde, RSS 7.2 GB:
features 13.1 s, matching 13.9 s, sfm 23.1 s, bundle 3.5 s, dense 31.5 s, dem 6.0 s, terrain 1.3 s,
ortho 13.5 s, report 3.3 s — **110 s** (Fase 6: 400 s; inicio de la Fase 7: 309 s).

| contra ODM (`compare_odm.py`) | inicio Fase 7 | cierre |
|---|---|---|
| reproyección media | 0.963 px | 0.964 px |
| GPS H / V | 0.78 / 0.91 m | 0.79 / 0.91 m |
| puntos densos | 25.44 M | 25.45 M |
| área del ortomosaico | 91 075 m² | **91 616 m²** |
| DSM vs ODM, mediana / p90 | 0.458 / 5.43 m | 0.460 / 5.49 m |
| desplazamiento de los ortomosaicos | 0.62 m | 0.63 m |

El p90 del DSM (copas de árboles) varía ±0.1 m entre corridas con el mismo código (Fase 6: 5.48 m).
El desplazamiento de 0.62 m lo mide `compare_odm.py` sobre todo el mosaico con pico de correlación
bajo (0.10); la Fase 6 reportaba 0.31 m en la mitad central: es la misma medida en otra región.

La app empaquetada (`Nadir.app`, PyInstaller) procesa aukerman en 115 s con los mismos resultados.

### Windows (laptop) con el instalador

**1.0.0 (2026-10-20):** `Nadir-1.0.0-windows-setup.exe /S`, aukerman **351 s**, todos los checks en verde
(build previo a f77caee, que solo cambia el listado de fotos). garfield con la carpeta copiada desde la
Mac (112 archivos `._*`): 233 s, NDVI medio 0.208 (Mac 0.207). AppImage 1.0.0 en WSL de la laptop (solo CPU):
garfield 1317 s, NDVI 0.206. `.dmg` 1.0.0 en la Mac: garfield 71 s (load 10), NDVI 0.207.

Antes (0.0.1):

`Nadir-0.0.1-windows-setup.exe /S` instala en `%LOCALAPPDATA%\Programs\Nadir` (menú Inicio, escritorio,
PATH, desinstalador en Configuración > Aplicaciones). `Nadir.exe run` sobre aukerman: **414 s** (Fase 5:
1265 s), todos los checks en verde, 0.963 px, PatchMatch en la RTX 3050 Ti vía WebGPU/Vulkan. Etapas:
features 66 s, matching 27 s, sfm 82 s, bundle 13 s, dense 117 s, dem 33 s, terrain 13 s, ortho 47 s.
Suite de tests en Windows: 67/68 en la primera pasada (la cita de rutas del comando mostrado por la
GUI usaba comillas POSIX; corregido con `list2cmdline` en 197aac0). Tras el arreglo: **71/71** en Windows
(739 s) y 71/71 en la Mac (150 s), 2026-10-20.

### Linux (Docker, aarch64)

`sh packaging/build_linux.sh` construye `Nadir-0.0.1-aarch64.AppImage` (199 MB) en `python:3.13-slim`;
en un contenedor limpio `--version` funciona; procesar fotos de 18 MP necesita más de los 2.5 GB que
tiene hoy la VM de Docker de la Mac (OOM en `features`).

### garfield con la skill (agente nuevo, solo el plugin)

55 s de las fotos al reporte (antes 212 s), 28/28, 0.31 px, NDVI medio 0.21 (p10 −0.11, p90 0.75),
igual que la corrida de referencia.

### Prueba final: agente con solo computer use (2026-10-19/20)

Claude Code con únicamente las herramientas de pantalla de Claude in Chrome (`computer`, `navigate`,
pestañas; sin terminal, sin MCP de Nadir, sin lectura del DOM) ante un escritorio Linux remoto (noVNC):
escritorio openbox en WSL Ubuntu 24.04 de la laptop Windows (8 CPU, 9 GB, sin GPU: rutas CPU), con la AppImage
x86_64 en Descargas, las 77 fotos y un levantamiento de 4 GCPs (coordenadas + recorte de referencia).
Prompt en `examples/agents/computer_use_prompt.txt`; sesión sin capturas en
`examples/agents/aukerman_computer_use_session.jsonl` (228 turnos).

Sin ayuda: dio permiso de ejecución a la AppImage desde el gestor de archivos, la abrió, hizo inspect,
corrió el vuelo (~1 h en CPU), capturó los 4 GCPs en la pestaña Ground control, marcó cada uno en
3 fotos guiado por la predicción (`locate_gcp`), notó que GCP1 quedaba a ~20 px de la predicción, lo
corrigió, aplicó y reajustó (~50 min: reprocesa desde bundle en CPU) y leyó el reporte:
**20/20 checks**, 0.961 px, **RMSE GCP 0.064 m** (H 0.054, Z 0.034), 90 349 m², 77/77 registradas.
Verificado aparte en `report.json` y `gcp_marks.txt` (12 marcas).
Intentos previos: 1) se detuvo, correctamente, ante los términos de uso de Firefox (se cambió el
navegador por defecto a Epiphany); 2) la laptop se apagó a media corrida.
