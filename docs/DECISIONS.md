# Decisiones

Formato: fecha — decisión — por qué. Agregar al final; no borrar, marcar como reemplazada.

- **2026-10-18 — Nombre provisional "Nadir".** Vista de cámara apuntando hacia abajo, el
  caso típico de un vuelo de mapeo. Se puede cambiar antes de publicar.
- ~~**2026-10-18 — Licencia Apache-2.0.**~~ Reemplazada por MIT (ver abajo).
- **2026-10-18 — Desarrollo clean room.** Ver `CLEAN_ROOM.md`. Nada de ingeniería inversa de
  software propietario.
- **2026-10-18 — Python 3.12+ con uv; NumPy, OpenCV, SciPy para el prototipo.** Iterar rápido
  y entender los algoritmos; portar a nativo solo con datos de profiler.
- **2026-10-18 — Etapas independientes que se comunican por disco.** Reanudables,
  comparables contra COLMAP/ODM etapa por etapa, reemplazables.
- **2026-10-18 — Docs internas en español, código en inglés.** El README público se
  traduce al inglés al publicar.
- **2026-10-18 — Licencia MIT (reemplaza Apache-2.0).** Decisión del usuario: la más simple y
  conocida, máxima adopción. Sigue prohibido copiar código GPL/AGPL (ODM, OpenMVS).
- **2026-10-18 — Nadir es "agent-native" (distinguidor principal).** Decisión del usuario.
  Orden de acceso: MCP → CLI `--json` → API Python → GUI apta para computer use. Toda
  funcionalidad sale en todas las capas a la vez. Ver `AGENT_INTERFACE.md`.
- **2026-10-18 — Base de datos de sensores de OpenSfM (BSD-2) vendorizada en `src/nadir/data/`.**
  Sin ancho de sensor, la focal inicial cae al heurístico 1.2·max(w,h) (COLMAP), que en aukerman
  (Sony WX220) queda 66 % lejos de la real; en vuelos nadir sobre terreno plano focal y altura se
  confunden, así que el prior importa. Licencia copiada junto al archivo. Búsqueda difusa
  "marca…modelo" porque el EXIF dice `SONY DSC-WX220` y la base `Sony Cybershot DSC WX220`.
- **2026-10-18 — Servidor MCP propio sobre stdio, sin el SDK oficial.** JSON-RPC línea por línea son
  ~100 líneas sin dependencias (el SDK arrastra pydantic, anyio, starlette, uvicorn…). Se negocian
  las versiones 2025-06-18 / 2025-03-26 / 2024-11-05; los resultados llevan `structuredContent` y
  cada herramienta declara `outputSchema` (los mismos esquemas de `schemas.py` que usa la CLI).
  Reabrir si se necesita transporte HTTP o progreso por notificaciones.
- **2026-10-18 — Matriz esencial con GC-RANSAC (OpenCV `USAC_ACCURATE`).** El RANSAC clásico de
  OpenCV devuelve el modelo de la muestra mínima sin refinar: 0.15–0.9° de error de rotación en
  pares sintéticos; GC-RANSAC con optimización local: 0.003°.
- **2026-10-18 — Pruebas con vuelos sintéticos renderizados (`tests/synthetic.py`).** Terreno
  analítico con textura de ruido multi-octava, trazado de rayos por iteración de punto fijo sobre
  la altura, distorsión radial opcional, EXIF con focal y GPS reales. Da respuesta conocida (poses,
  terreno, focal) para cada etapa sin depender de datasets externos.
- **2026-10-18 — Marco interno ENU vía PROJ (`cart` + `topocentric`).** Las conversiones
  WGS84 ↔ ENU ↔ UTM pasan todas por PROJ, exactas en ambos sentidos (prueba de ida y vuelta < 1 µm).
- **2026-10-18 — PLY con coordenadas `double`.** En UTM (≈ 4.5·10⁶ m) un `float` pierde ~0.5 m;
  `double` conserva mm. PDAL (incluido en QGIS) lo lee sin problema.
- **2026-10-18 — Features repartidos en una rejilla (~80 celdas, los más fuertes por celda).** SIFT
  con tope de N por respuesta amontona puntos en copas de árboles y deja sin puntos el pasto, que es
  donde las fotos vecinas se traslapan. En aukerman: par 232/244 de 14 a 533 inliers, y de 67 a 76
  de 77 fotos registradas. Detección a 2448 px (mitad de 4896, como ODM), 10 000 puntos.
- **2026-10-18 — Bundle adjustment propio: Levenberg-Marquardt con complemento de Schur.**
  Se empezó con `scipy.optimize.least_squares` (TRF + LSMR, Jacobiano analítico disperso), como pedía
  el roadmap. Perfil: el solver iterativo LSMR dominaba (17.2 de 17.9 s en el SfM sintético).
  Con LM + Schur (puntos eliminados por bloques 3×3, sistema denso de cámaras resuelto directo):
  bundle sintético 14.3 → 1.35 s; bundle de aukerman 64 → 12 s; SfM de aukerman 188 → 77 s
  (con el calendario de abajo). Rotaciones por perturbación izquierda R ← exp([δ]×) R.
- **2026-10-18 — Calendario de BA del SfM incremental (como COLMAP).** BA local (foto nueva + 8
  vecinas con más puntos compartidos) tras cada registro; BA global con autocalibración cuando el
  modelo crece 20 %. BA global tras cada registro costaba 268 s en aukerman.
- **2026-10-18 — Priors de GPS en el BA con pseudo-Huber a 3σ y principal point con prior ±2 %.**
  σ por foto desde XMP (senseFly `GPSXYAccuracy`, DJI RTK) o 5 m / 10 m por defecto. El robusto
  evita que una toma con mal GPS arrastre el bloque; el prior del punto principal evita que se
  pierda en vuelos nadir, donde está mal condicionado.
- **2026-10-18 — Tracks con dos features de la misma foto se descartan** (961 de ~60 000 en aukerman).
- **2026-10-18 — Modelo de cámara RADIAL (f, cx, cy, k1, k2), igual al de COLMAP**, para exportar
  sin conversión. Píxeles: convención de OpenCV (centro en enteros); al exportar a COLMAP se suma 0.5.
- **2026-10-18 — PatchMatch MVS en Numba (prototipo CPU).** Hipótesis de plano por píxel, NCC 11×11
  muestreado cada 2 px por homografía inducida, promedio de las mejores K = 2–3 fuentes que ven la
  ventana (mínimo 2, así una sola vista nunca decide), propagación roja-negra con 8 vecinos (Gipuma)
  y 3 refinamientos aleatorios por iteración, RNG por hash (determinista entre hilos). Resolución
  por defecto 1224 px (¼ de aukerman, como `pc-quality medium` de ODM). Aukerman: ~4 s por foto.
- **2026-10-18 — Fusión estilo COLMAP: promedio de vistas consistentes + píxeles marcados.** El
  vóxel-merge 3D sobre la unión dejaba 7.7 GB de pico y no fundía puntos con ruido vertical; marcar
  los píxeles fuente ya usados evita la mayoría de los duplicados (5.0 GB, 29 s) y promediar las
  vistas consistentes baja el ruido. Quedan ~4 puntos por celda de GSD en aukerman (20 M puntos).
- **2026-10-18 — GPU con WebGPU (wgpu-py / wgpu-native), no CUDA ni Metal directo.** Un solo kernel
  WGSL corre en Metal (Mac), Vulkan (Linux) y DX12/Vulkan (Windows); la rueda pesa ~10 MB y se
  instala con `pip`. CUDA dejaría fuera Mac; Metal dejaría fuera Linux/Windows; PyTorch suma GB y
  obliga a expresar PatchMatch como tensores. Floats de 32 bits y RNG PCG de 32 bits: el GPU
  coincide con la CPU en exactitud (diferencia mediana 0.03 % de profundidad), no bit a bit. Sin GPU
  usable (CI sin cabeza, adaptador de software) se usa Numba en CPU automáticamente.
  Aukerman, foto de 1224×918 con 6 fuentes: CPU 3.3 s → GPU 0.70 s; etapa densa 361 → 129 s.
- **2026-10-18 — Mapas de profundidad sin comprimir.** `savez_compressed` costaba 0.35 s por foto
  (27 s en aukerman) para ahorrar 4.6 MB; el disco es más barato que el tiempo.
- **2026-10-18 — GeoTIFF con rasterio (GDAL).** Que el ortomosaico caiga en el lugar correcto en
  QGIS es criterio de terminado; GDAL es la implementación de referencia de GeoTIFF y la que usa
  QGIS. Teselado 256, deflate, overviews. (El aviso "definition of projected CRS ... not the same as
  the EPSG registry" del `gdalinfo` de QGIS por línea de comandos sale solo porque no encuentra su
  `proj.db`; con `PROJ_DATA` apuntando a QGIS desaparece.)
- **2026-10-18 — DSM: mediana por celda al GSD de los mapas densos; relleno armónico multinivel.**
  Push-pull simple aplanaba pendientes (0.86 m de error en un hueco de 4×8 m sobre un plano);
  con 30 barridos de Jacobi de la ecuación de Laplace por nivel: 0.04 m, 0.3 s para 9 Mpx.
  Pozos (más de 2 m bajo la mediana 5×5, p. ej. agua) se quitan antes de rellenar.
- **2026-10-18 — DTM: SMRF con parámetros de PDAL/ODM (celda 1 m, pendiente 0.15, ventana 18 m,
  umbral 0.5 m, escalar 1.25)**, superficie baja con percentil 10 en vez de mínimo, y el suelo
  se cuadricula a ≥ 0.5 m y se remuestrea bilineal (sin "moteado" bajo dosel). Limitación conocida:
  bosque cerrado en el borde del vuelo queda como "suelo" (no hay observaciones del terreno).
- **2026-10-18 — Ortomosaico por píxel sobre el DSM, gana la foto más central, mezcla multibanda.**
  Cada celda toma la altura del DSM (mediana de 1 m: el ruido centimétrico "derretía" el pasto), se
  proyecta con el modelo de cámara completo y gana la foto donde cae más cerca del punto principal
  (vista más nadir: menos desplazamiento por relieve). La centralidad se evalúa sobre un plano a la
  altura mediana de la tesela para que las costuras no sigan el ruido del DSM. Ganancias por foto y
  canal (Brown & Lowe 2007) y `cv2.detail.MultiBandBlender` (Burt & Adelson 1983). Teselas de 1024 px
  con margen de 64 px. Solo las fotos ganadoras en una submuestra se decodifican y deforman:
  aukerman a 5 cm 265 → 48 s. Resolución por defecto: GSD de las fotos, mínimo 5 cm (como ODM).
  Limitación conocida: copas de árboles se ven "derretidas" (DSM de dosel ruidoso); un true-ortho
  con pruebas de visibilidad queda para después.
- **2026-10-18 — GCPs: archivo de texto con el formato de `gcp_list.txt` de ODM** (interoperabilidad:
  primera línea CRS, luego `x y z px py imagen [nombre]`). Nombres `chk*`/`check*` = puntos de
  verificación (fuera del ajuste). Con ≥ 3 puntos de control: similitud de los GCP triangulados a
  los medidos, priors de posición en el BA (σ 2/2/3 cm) y el GPS pasa a prior débil (σ × 10). El
  RMSE se reporta con puntos re-triangulados desde las cámaras finales (control y verificación).
  Sintético con GPS sesgado 2–3 m: verificación < 5 cm. Sin GPS + solo GCPs: no soportado aún.
- **2026-10-18 — Fase 5 sin Metashape (decisión del usuario).** No se puede instalar ni activar la
  prueba de Metashape desde aquí; el benchmark compara contra ODM y COLMAP, reproducibles por
  cualquiera. Metashape queda pendiente en el roadmap para cuando haya licencia de prueba.
- **2026-10-18 — Docker Desktop de la Mac a 12 GB (autorizado por el usuario).** ODM no densificaba
  en 3.8 GB compartidos con otros contenedores. Se subió `vm.resources.memoryMiB` a 12288 vía la API
  local del backend de Docker Desktop; los 16 contenedores del usuario volvieron solos.
- **2026-10-18 — Etapa `terrain` (pendiente, curvas, escurrimiento) en el pipeline por defecto.**
  Pendiente de Horn a 2 m: a 0.5 m el ruido de ~5 cm por celda leía ~6 % de pendiente inexistente
  (campo central de aukerman: 7.2 % → 3.8 % mediana). Curvas con contourpy (marching squares, BSD)
  en GeoJSON WGS84. Hidrología a 0.5 m: Priority-Flood + ε (Barnes et al. 2014), D8 y acumulación;
  encharcamientos ≥ 5 cm. Estadísticas solo sobre suelo observado y liso (`ground.tif` y rugosidad del
  DSM < 0.2 m en 1 m): SMRF toma como suelo las copas de bosque del borde del vuelo.
- **2026-10-18 — Agua: pozos > 3 m bajo la mediana de 25 m se quitan del DSM y del suelo.** El
  matching sobre reflejos pone puntos decenas de metros bajo la orilla (estanque de aukerman: 26 m
  de "encharcamiento"); las zanjas de riego miden menos de 3 m y sobreviven.
- **2026-10-18 — Multiespectral: la geometría sale de una sola banda, elegida midiendo.** SfM, nube
  densa y DSM se calculan con una banda ("primaria"); las demás se proyectan con las mismas poses.
  La primaria es la que da más inliers SIFT entre capturas consecutivas a mitad del vuelo (~1 s por
  banda): en garfield (parque en noviembre) rojo 512 > NIR 349 ≈ verde 347 > red edge 217; sobre
  dosel verde ganaría el NIR. `config {"ingest": {"primary_band": ...}}` la fuerza. Las fotos sin
  banda (RGB de la Mavic 3M en la misma carpeta) y las capturas incompletas quedan fuera con un check.
- **2026-10-18 — Bandas: una homografía por banda para todo el vuelo (mediana de 8 capturas).** Las
  lentes son rígidas y la escena está lejos: la relación entre bandas es una homografía fija (rotación
  de montaje + diferencia de intrínsecos). ECC (Evangelidis & Psarakis 2008) sobre magnitud de
  gradiente normalizado localmente (los bordes coinciden aunque el contraste se invierta entre rojo e
  NIR), piramidal como `imageutils.align` de MicaSense (MIT), sembrado con la `CalibratedHMatrix` de DJI
  o con la traslación por correlación de fase (en tomas cercanas la Altum desfasa 164 px y ECC desde
  la identidad no converge). Sintético: 0.01 px; garfield: residuo ≤ 0.2 px medido con correlación
  de fase sobre el mosaico.
- **2026-10-18 — Calibración radiométrica por documentación de cada fabricante, en tres niveles.**
  DJI: guía pública de la Mavic 3M (señal = (I − negro)/(ganancia·exposición), viñeta multiplicando por
  el polinomio, `SensorGainAdjustment` / `Irradiance`) → `band_balanced` (reflectancia × un factor
  común desconocido: NDVI exacto). MicaSense: modelo de radiancia de su librería MIT (a1, a2, a3,
  viñeta radial o 2D dividiendo) y `HorizontalIrradiance` del DLS2 → `reflectance` absoluta. Parrot
  Sequoia: sin `SensorModel` ni irradiancia documentada en estos archivos → `relative` (el check
  `calibrated_bands` falla y lo explica). Se resta el nivel de negro **antes** de corregir viñeta: la
  viñeta atenúa luz; el negro es un offset electrónico (la guía de DJI no fija el orden).
  Validado contra los valores publicados en los tests de MicaSense: radiancia del panel 0.179068 vs
  0.179092 (0.013 %), irradiancia DLS2 de la Altum idéntica en las 5 bandas.
- **2026-10-18 — `reflectance.tif` sin mezcla multibanda; ganancia común por foto solo en `relative`.**
  El mosaico de reflectancia usa las mismas costuras que el RGB pero asigna valores sin mezclar (la
  mezcla altera valores). Sin irradiancia medida, la luz cambia entre fotos (garfield: exposición
  0.7–2.4 ms con DN estable, nubes): una ganancia por foto (media geométrica de sus ganancias por
  canal, Brown & Lowe) iguala el mosaico y deja intactas las razones entre bandas, o sea el NDVI.
  En `band_balanced`/`reflectance` no se toca: el sensor de luz ya lo corrigió.
- **2026-10-18 — `ortho.tif` de un vuelo multiespectral en infrarrojo falso color (R = NIR, G = rojo,
  B = verde)**, escalado por el percentil 99 de cada banda en todo el vuelo: la vegetación sana se ve
  roja, el convenio de la percepción remota. Índices (`indices`): NDVI y NDRE por bloques.
- **2026-10-18 — Bug: el XMP con espacio de nombres `drone-dji:` no se leía** (`\w+` no acepta el
  guion), así que la altura relativa y la precisión RTK de fotos DJI nunca se usaban. Corregido con
  `[\w-]+`; también se leen listas `rdf:Seq` (bandas, polinomios de MicaSense/Sequoia).
- **2026-10-18 — Corrección: el filtro de agua sale del DSM; ahora se compara contra el suelo.** La
  regla anterior (celdas > 3 m bajo la mediana de 25 m de la superficie) también borraba el suelo
  visto por los claros entre copas y lo rellenaba a la altura del dosel: en aukerman el DSM subió
  > 2 m en 11 350 m² de bosque respecto a la Fase 5 (p90 contra ODM 5.6 → 8.0 m). Encontrado al
  comparar contra ODM en el cierre de la Fase 6. Ahora la mediana de 25 m solo limpia la rejilla de
  **suelo**, y del DSM se quitan solo los retornos > 3 m bajo el DTM (nada está metros bajo el suelo;
  bajo el dosel, sí). Contra ODM: mediana 0.449 m, p90 5.48 m. Queda el borde del vuelo, donde SMRF
  ya tomaba dosel por suelo. Test: `test_canopy_gaps_stay_in_the_dsm_and_water_returns_leave_the_dtm`.
- **2026-10-18 — Matching exhaustivo en la GPU (WGSL), mismo resultado que OpenCV.** El perfil de
  aukerman: 95 % del matching es `knnMatch` por fuerza bruta (66 ms/par, 10 000 × 10 000 × 128; OpenCV
  ya rinde ~390 GFLOPS en los 18 núcleos), la verificación MAGSAC 2 ms. Kernel tipo GEMM: bloques de
  64 consultas × 64 descriptores, 4 × 4 productos punto por hilo en variables explícitas, top-2 por
  fila reducido en memoria compartida (16 KB, el mínimo de WebGPU). Intentos medidos: un hilo por
  consulta 283 ms/par (cuello en memoria compartida); 4 × 4 con arreglos 29 ms; 8 × 4 131 ms (los
  índices dinámicos desbordan registros); **4 × 4 con variables 14.6 ms/par (~2.4 TFLOPS), 4× el CPU**.
  Coincidencias idénticas a las de OpenCV (22 662 de 22 662 en 40 pares). Etapa completa en aukerman:
  **13.1 s** (antes 82 s), con la verificación en hilos del CPU en paralelo. Ojo con Naga: las `var`
  declaradas dentro de un ciclo no se vuelven a poner en cero; se inicializan explícitamente.
- **2026-10-19 — Reducción del Schur del BA en un kernel Numba, no con productos dispersos.** Perfil
  del SfM de aukerman: 95 % en `bundle.adjust`, y de eso el 75 % en `(W Vinv) Wᵀ` con scipy.sparse
  (dimensión interna 3P ≈ 146 000, salida densa n_c × n_c ≈ 417²). Intento medido y descartado:
  `Vinv = L Lᵀ` por bloque y un solo `Z Zᵀ` (5.93 → 5.81 s, nada). El kernel suma
  `W_p Vinv_p W_pᵀ` por pares de observaciones de cada punto (1.3 M pares): 0.196 → 0.064 s por
  intento de λ, mismo resultado hasta 1e-13; `W`, `Y` y `_blockdiag` desaparecen. SfM completo en A/B
  intercalado (con la Mac cargada por otro proceso): **92.6 → 77.0 s**, mismas métricas (77/77,
  1.002 px). Test: `test_schur_reduce_matches_the_dense_product`.
- **2026-10-19 — Etapa densa: cuatro arreglos medidos por perfil (aukerman, A/B intercalado, load 3–6).**
  Perfil (116 s): GPU 53 s, decodificar JPEG 25 s (366 decodificaciones a 18 MP para 77 fotos), `fuse`
  23 s (10 s de ellos en un `np.unique` para el área). (1) `load_image` decodifica reducido en la DCT
  (1/2, 1/4, 1/8) en vez de 18 MP + `resize`, y las fotos se decodifican en hilos por adelantado
  (la foto siguiente mientras la GPU trabaja): mismos puntos ± 0.002 %. (2) El barrido rojo-negro
  lanzaba todos los píxeles y la mitad salía de inmediato; en una SIMD los vecinos alternan color, así
  que la mitad de cada grupo quedaba ociosa. Un hilo por píxel del color activo: 0.705 → 0.388 s por
  foto, mismo resultado (diferencia relativa mediana 7e-5). (3) Fuentes en textura `r8unorm` con
  bilineal por hardware (las fotos grises ya son 8 bits exactos): 0.396 → 0.335 s, p90 de diferencia
  0.03 %. Probado y descartado: ventana de referencia en registros privados (0.381 vs 0.380 s).
  (4) Fusión en un kernel Numba por píxel sobre una pila de mapas: 20.3 → 5.5 s, puntos idénticos.
  El área por celdas con `bincount`: 10 → 0.4 s. Etapa: 116 → 58 s.
- **2026-10-19 — Ortomosaico por teselas en hilos (aukerman 65 → 14 s, píxeles idénticos).** Perfil:
  proyección en NumPy 26 s (dos veces por foto ganadora y tesela), NumPy del ciclo 14 s, decodificar
  9.5 s (caché de 24 → 222 decodificaciones), mediana del DSM 6.7 s, pyproj 4.4 s. Cambios, cada uno con
  A/B intercalado: proyección en un kernel Numba `nogil` (68.7 → 43.3 s); teselas en 6 hilos con caché
  de fotos compartida (futuros bajo un lock: cada foto se decodifica una vez aunque la pidan dos hilos)
  (65 → 22.5 s); medianas de scipy por franjas con halo en hilos — scipy suelta el GIL, resultado
  idéntico — y muestreo de ganancias en hilos (22.4 → 14.1 s). El kernel no usa `prange`: la capa
  "workqueue" de Numba aborta si dos hilos de Python lanzan regiones paralelas a la vez.
- **2026-10-19 — Cuantil por celda con counting sort + Numba (dem 24 → 6 s, DSM/DTM idénticos).** Perfil:
  `cell_stat` (lexsort de 25 M puntos, 3 llamadas) era 18.8 de 24 s. Ahora: conteo por celda, reparto
  O(n) a su segmento y orden de cada celda (decenas de puntos) en paralelo; mismo índice de cuantil.
- **2026-10-19 — Ecuaciones normales del BA en kernels Numba (SfM 65.6 → 24.5 s, bundle 8.7 → 3.7 s).**
  Perfil del SfM: 35 de 66 s eran NumPy propio de `adjust` (Jacobianos por observación con `np.stack`,
  `Jcᵀ Jc` disperso, `inv` de 3×3 por lotes, `einsum`). Ahora `_linearize` acumula U, gc, V_p, g_p y
  W observación por observación (sin matriz dispersa), y la inversa amortiguada de cada bloque, el lado
  derecho reducido y la retrosustitución son kernels propios. Los priors de GPS, intrínsecos y GCP se
  suman a la diagonal en NumPy. Mismas matemáticas: 77/77, 0.9633 → 0.9636 px (orden de sumas en
  `fastmath`). Test contra un Jacobiano por diferencias finitas.
- **2026-10-19 — Procesamiento por bloques (split-merge) por encima de 300 fotos.** Split: k-means sobre
  las posiciones GPS en bloques de 150 fotos de núcleo, más un anillo del grafo de matches (fotos con
  ≥ 100 inliers con el núcleo) como traslape. Cada bloque es un subproyecto en `blocks/bNN/` (features
  por hard link: en Windows no piden permisos, a diferencia de los symlinks) y corre el `sfm` de
  siempre. Merge: árbol de expansión por fotos compartidas (similitud de Umeyama robusta sobre los
  centros comunes), tracks globales triangulados con esas poses y BA global; `bundle` georreferencia
  igual que con un solo bloque. Densa: mapas por foto como siempre; la fusión va bloque por bloque
  (refs = núcleo; se cargan solo sus mapas y fuentes) y cada bloque guarda su celda de Voronoi
  (`dense.ply` global sin duplicados, concatenado en streaming) y su celda + 40 m (entrada de su DEM:
  SMRF y los filtros de agua necesitan contexto). DEM: superficies por ventana de bloque en la rejilla
  global, cada celda toma el bloque dueño. Como OpenSfM split-merge (submodelos por GPS alineados por
  tomas compartidas) y el "hierarchical mapper" de COLMAP (clusters con traslape, similitud, BA global).
  Zoo (524 fotos): el residuo contra GPS es el mismo con y sin bloques (3.5–3.7 m H, 10 m V: el GPS del
  dataset) y 1.002 vs 1.015 px. Techo conocido: el BA global usa el sistema de cámaras denso
  (n_c ≈ 6 × fotos); para > 3000 fotos hará falta un solver disperso o BA jerárquico.
- **2026-10-19 — GUI: página HTML local + pywebview, no Qt ni Tk.** Un servidor HTTP de la stdlib
  (127.0.0.1, token por sesión, solo sirve archivos de los proyectos abiertos) y una página HTML/JS sin
  build; cada acción llama a las mismas funciones que la CLI y el MCP y devuelve su comando CLI, que la
  página muestra. Ventana nativa con pywebview (BSD; WKWebView en macOS, WebView2 en Windows, GTK/Qt en
  Linux) y, si no está, el navegador. Por qué: el HTML trae el árbol de accesibilidad completo
  (`aria-label` únicos, roles de pestaña y de estado) que §4 pide y que Tk no expone en macOS; Qt
  (PySide6) suma ~200 MB y LGPL. Atajos `Alt+letra` por `KeyboardEvent.code` (en macOS `Alt` cambia el
  carácter, no el código). GCPs: el núcleo predice dónde cae el punto en cada foto (`locate_in_photos`),
  la GUI muestra un recorte a resolución completa centrado ahí y un clic (o px/py tecleados) pone la
  marca; se guarda en formato `gcp_list.txt` de ODM y se aplica con `run --gcp`.
- **2026-10-19 — Calibración con panel: línea empírica de un blanco, región del panel automática.**
  Factor por banda = albedo del panel / valor calibrado medido sobre él (Smith & Milton 1999; el
  método que documenta MicaSense), aplicado sobre la calibración por metadatos de siempre. La región
  del panel es la ventana brillante más uniforme (menor coeficiente de variación entre las ventanas
  más brillantes que la mediana) recortada a ±5 % de su mediana: sin depender del QR de MicaSense,
  sirve para paneles de cualquier marca. Con panel en todas las bandas el nivel pasa a `reflectance`
  (`calibration_method: panel`); si no hay sensor de luz, el ortho sigue igualando cada foto con una
  ganancia común (la luz que cambió durante el vuelo nadie la midió). Las tomas del panel van fuera
  de la carpeta del vuelo.
- **2026-10-19 — La skill es un plugin de Claude Code (skill + `.mcp.json`).** Instalar el plugin trae
  la skill y registra `nadir mcp`; para Codex, la misma `SKILL.md` en `~/.codex/skills` y `codex mcp add`.
  Prueba: una sesión nueva (`claude -p --plugin-dir plugin`, sin Bash ni edición) procesó garfield y
  entregó el NDVI y el reporte correctos (`examples/agents/garfield_skill_session.jsonl`).
- **2026-10-19 — Hilos de `features` acotados por la memoria disponible.** SIFT duplica la imagen en su
  primera octava: ~60 bytes por píxel duplicado y por hilo (medido: 2.3 GB con 8 hilos en garfield,
  fotos de 1.2 MP; en aukerman es el pico de 7 GB de toda la corrida). Hilos = mín(8, núcleos,
  ½ memoria / costo por foto), con la memoria física, `MemAvailable` de Linux y el límite del cgroup.
  En la Mac de 24 GB siguen siendo 8 (mismo tiempo); en un contenedor con 620 MB libres, 1.
- **2026-10-19 — Descartado: matching en CPU como producto de matrices (BLAS).** Con RootSIFT de norma 1,
  dist² = 2 − 2·q·t y el kNN cabe en un `@` por bloques; mismos matches que OpenCV (100 %), pero más
  lento: Mac 0.056 → 0.11 s/par, WSL en la laptop Windows (solo CPU) 0.65 → 1.13 s/par. Se queda `BFMatcher`.
- **2026-10-20 — Prueba de computer use en un escritorio Linux de WSL, no en Docker.** Docker Desktop de
  la Mac tiene 2.5 GB compartidos con otros servicios del usuario (OOM en `features`) y el de la laptop Windows no
  arrancó; WSL Ubuntu de esa laptop (9 GB, 8 CPU) con Xvfb + openbox + x11vnc + noVNC da el mismo escritorio
  limpio que `packaging/desktop-test`. El agente solo ve la pantalla por la pestaña de noVNC: sin DOM ni
  terminal. Navegador por defecto Epiphany: Firefox abre una pantalla de términos de uso que el agente,
  con razón, no acepta. Sin GPU en WSL (solo llvmpipe), la corrida va por CPU (~1 h); el reajuste con
  GCPs reprocesa desde `bundle` (~50 min en CPU, ~1 min con GPU en la Mac).
- **2026-10-20 — Rediseño de la GUI: hoja de levantamiento + mesa de luz.** El panel izquierdo es el flujo
  como pasos numerados (fotos → carpeta de resultados → revisar vuelo → procesar → resultados), cada uno
  con su resumen en palabras (traslape en %, GSD, área en **hectáreas**, error en px y m); el comando CLI
  queda fijo abajo. A la derecha, una mesa de luz siempre oscura para que el color lo pongan el orto y el
  NDVI. La cabecera muestra las etapas del pipeline con nombre (hecho, en curso, falló) además del texto
  "Stage 6/11 — dense — 54%". Fuente del sistema a propósito (la app debe sentirse del SO y funcionar sin
  red), cobalto solo para acciones. Se conservan ids, aria-labels, atajos Alt y layout fijo sin
  animaciones (§4); `test_page_keeps_the_computer_use_contract` lo vigila. De paso: el comando de
  `gcp-locate` mostrado redondeaba coordenadas UTM (`%g` → 4.57281e+06) y se mostraba el de `inspect`.
- **2026-12-22 — Pulido de la GUI y del reporte, misma identidad.** Un solo botón principal a la vez: el del
  siguiente paso. Los checks se muestran con palabras (`report.describe`: nombre, valor con unidad y umbral) en
  la GUI y en `report.html`; `report.json`, la CLI y el MCP conservan nombres y valores crudos (contrato
  público). Los atajos dejan de ocupar sitio en cada botón: se ven al mantener Alt, y siempre en
  `aria-keyshortcuts` y en el tooltip. La mesa de luz es negra porque el "sin dato" de las vistas previas es
  negro: el mapa queda sin marco. Único movimiento: la etapa en curso late (nada con `prefers-reduced-motion`),
  y ningún control se mueve (§4). El recorte de la foto en GCP se pide solo dentro de la imagen y se dibuja a su
  escala: antes, junto al borde derecho o inferior, se estiraba y la marca caía en otro píxel.
- **2026-10-20 — Marca: curvas de nivel vistas desde arriba con la cima al centro.** Nadir es el punto
  justo bajo la cámara; las curvas dicen terreno y vista cenital a la vez. Cobalto de la GUI, curvas
  blancas con opacidad creciente hacia la cima. Se descartaron la mira circular anterior (se lee como
  mira de arma), un punto amarillo al centro (se leía como huevo) y una cruz (se lee como «agregar»).
  Fuente en `packaging/nadir.svg`; el PNG se renderiza con Quick Look (el SVG de ImageMagick ignora
  trazos). El `.app` no tenía ícono: faltaba `icon=` en `BUNDLE`.
