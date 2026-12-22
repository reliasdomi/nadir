# Referencias (fuentes limpias)

## Libros
- Hartley & Zisserman, *Multiple View Geometry in Computer Vision*, 2.ª ed. — geometría de 2 vistas, triangulación, BA.
- Szeliski, *Computer Vision: Algorithms and Applications*, 2.ª ed. (gratis en szeliski.org/Book).
- Förstner & Wrobel, *Photogrammetric Computer Vision* — enfoque fotogramétrico y estadístico.

## Papers por etapa
- **Features:** Lowe 2004, "Distinctive Image Features from Scale-Invariant Keypoints" (SIFT).
- **Matching/robustez:** Fischler & Bolles 1981 (RANSAC); Nistér 2004 (algoritmo de 5 puntos).
- **SfM:** Schönberger & Frahm 2016, "Structure-from-Motion Revisited" (COLMAP).
- **Bundle adjustment:** Triggs et al. 2000, "Bundle Adjustment — A Modern Synthesis".
- **MVS:** Schönberger et al. 2016, "Pixelwise View Selection for Unstructured MVS";
  Bleyer et al. 2011, "PatchMatch Stereo".
- **Filtro de suelo:** Pingel et al. 2013 (SMRF); Zhang et al. 2016 (CSF).

## Código abierto para leer
- COLMAP (BSD) — SfM/MVS de referencia.
- OpenMVG / OpenMVS (MPL-2.0 / AGPL) — leer ideas, no copiar código.
- OpenDroneMap (AGPL) — flujo completo de dron; base de comparación.
- Ceres Solver (BSD) — optimización para BA.

## Datasets
- OpenDroneMap `odm_data_aukerman` y otros `odm_data_*` en GitHub.
- ETH3D — benchmark con ground truth láser.

## Usadas en el código (por etapa)
- **ingest:** base de sensores de OpenSfM (`opensfm/data/sensor_data.json`, BSD-2, Mapillary;
  primera versión de digicamdb.com). Prior de focal 1.2·max(w,h): Schönberger & Frahm 2016.
  Conversión ENU: PROJ `topocentric` (EPSG 9837, IOGP Guidance Note 7-2).
- **features:** SIFT, Lowe 2004 (implementación de OpenCV, Apache-2.0; patente vencida en 2020).
- **matching:** RootSIFT, Arandjelović & Zisserman 2012, "Three things everyone should know to
  improve object retrieval". Prueba de razón: Lowe 2004. Verificación: RANSAC (Fischler & Bolles
  1981) con puntaje MAGSAC++ (Barath et al. 2020, "MAGSAC++, a fast, reliable and accurate robust
  estimator"), OpenCV USAC.
- **two-view:** 5 puntos de Nistér 2004 dentro de Graph-Cut RANSAC (Barath & Matas 2018, "Graph-Cut
  RANSAC"); descomposición de E y prueba de quiralidad (Hartley & Zisserman §9.6.2); triangulación
  lineal DLT (H&Z §12.2).
- **inspect:** traslape por homografía entre fotos consecutivas (H&Z §4); nitidez por varianza del
  Laplaciano (Pech-Pacheco et al. 2000, "Diatom autofocusing in brightfield microscopy").
- **MCP:** especificación pública del Model Context Protocol (modelcontextprotocol.io, 2025-06-18).
- **matching en GPU:** teselado de producto de matrices en memoria compartida con bloques de
  registros, Kirk & Hwu, *Programming Massively Parallel Processors* (cap. 5); RootSIFT de norma 1:
  distancia² = 2 − 2·producto punto.
- **terrain:** pendiente de Horn 1981, "Hill shading and the reflectance map"; Priority-Flood + ε,
  Barnes, Lehman & Mulla 2014; D8, O'Callaghan & Mark 1984; curvas con contourpy (BSD).
- **multispectral:** DJI, *Mavic 3M Image Processing Guide* v1.0 (2023, pública, dl.djicdn.com):
  etiquetas XMP, viñeta, normalización y NDVI con el sensor de luz. MicaSense `imageprocessing`
  (MIT, github.com/micasense/imageprocessing): modelo de radiancia (`micasense/image.py`), viñeta
  radial/2D, escala de irradiancia del DLS; sus tests publican valores esperados que usamos como
  comparación de caja negra. Alineación: ECC, Evangelidis & Psarakis 2008, "Parametric Image
  Alignment Using Enhanced Correlation Coefficient Maximization"; correlación de fase, Kuglin & Hines
  1975. Índices: NDVI, Rouse et al. 1974; NDRE, Gitelson & Merzlyak 1994. Paleta RdYlGn de ColorBrewer
  (Brewer 2002, Apache-2.0).
