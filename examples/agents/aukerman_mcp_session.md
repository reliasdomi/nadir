# Session: an agent with only the Nadir MCP processes aukerman

Claude Code 2.1.302 in print mode, no built-in tools, only the `nadir mcp` server (see README.md for the exact command). 77 photos of odm_data_aukerman.

## Prompt (as a user would write it)

> Procesa el vuelo de dron que está en /home/user/nadir/data/aukerman/images y guarda los resultados en /home/user/nadir/data/runs/agent_aukerman. Quiero ortomosaico, DSM, DTM y nube densa de puntos. Cuando termine, entrégame un reporte de calidad: si pasaron todos los checks (y qué hacer con los que fallen), la precisión (error de reproyección, residuos de GPS), el área cubierta, la resolución, el tiempo de proceso, y revisa la vista previa del ortomosaico para confirmar que se ve bien. Solo tienes las herramientas de Nadir.

## Tool calls

- `inspect_photos` `{"path": "/home/user/nadir/data/aukerman/images"}`
- `estimate` `{"photos": "/home/user/nadir/data/aukerman/images"}`
  - *agent:* Two warnings (low front overlap, 2 blurry photos), but nothing blocking. I'll proceed.
- `run` `{"photos": "/home/user/nadir/data/aukerman/images", "out": "/home/user/nadir/data/runs/agent_aukerman"}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
  - *agent:* Va bien: SfM registró las 77/77 fotos (~50.700 puntos) y ahora está en el ajuste de bloque (bundle). Sigo monitoreando.
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 50}`
- `job_status` `{"job_id": "/home/user/nadir/data/runs/agent_aukerman", "wait_s": 20}`
- `quality_report` `{"project": "/home/user/nadir/data/runs/agent_aukerman"}`
  - *agent:* Proceso terminado (366 s, todos los checks en verde). Ahora reviso la vista previa: el ortomosaico tiene puntos blancos repartidos y quiero confirmar si están en el raster o son solo marcadores.
- `preview` `{"path": "/home/user/nadir/data/runs/agent_aukerman/ortho.tif", "out": "/home/user/nadir/data/runs/agent_aukerman/previews/ortho_check.png", "max_size": 1024}`
- `preview` `{"path": "/home/user/nadir/data/runs/agent_aukerman/dsm.tif", "out": "/home/user/nadir/data/runs/agent_aukerman/previews/dsm_check.png", "max_size": 512}`
  - *agent:* Todo el proceso terminó bien. Las 77 fotos se procesaron y **los 18 checks del pipeline pasaron**. Hay dos avisos de la inspección previa de las fotos y un par de puntos débiles, que detallo abajo.

## Productos (`/home/user/nadir/data/runs/agent_aukerman/`)
| Producto | Archivo | Resol

Turns: 18, wall time: 409 s (processing itself: 363 s), cost: $0.32.

## Final answer (unedited)

Todo el proceso terminó bien. Las 77 fotos se procesaron y **los 18 checks del pipeline pasaron**. Hay dos avisos de la inspección previa de las fotos y un par de puntos débiles, que detallo abajo.

## Productos (`/home/user/nadir/data/runs/agent_aukerman/`)
| Producto | Archivo | Resolución |
|---|---|---|
| Ortomosaico | `ortho.tif` (7749 × 5872 px) | 5 cm/px |
| DSM | `dsm.tif` | 11 cm/px |
| DTM | `dtm.tif` | 11 cm/px |
| Nube densa | `dense.ply` | 19,9 M puntos (~332 pts/m²) |

También están la nube dispersa, el modelo COLMAP y un `report.html`.

## Resumen
- **Área cubierta:** 62.872 m² (~6,3 ha), en EPSG:32617 (UTM 17N)
- **GSD de las fotos:** 2,8 cm, con vuelo a ~89 m sobre el suelo. El ortomosaico sale a 5 cm porque las fotos se leen a la mitad de su tamaño.
- **Tiempo de proceso:** 363 s (~6 min). La estimación previa era de 361 s.
  - Las etapas más largas fueron la nube densa (110 s), el emparejamiento (79 s), la reconstrucción (78 s) y el ortomosaico (53 s).

## Precisión
- **Error de reproyección:** media de 0,96 px y mediana de 0,75 px. Pasa el umbral de 1,0 px, pero por poco.
- **Residuos GPS (RMSE):** 0,76 m en horizontal y 0,91 m en vertical. Es lo normal con el GPS del dron y sin puntos de control.
  - **Precisión absoluta:** del orden de 1 m.
  - **Precisión relativa:** las distancias y volúmenes dentro del modelo son mucho más precisos que eso.
- **Reconstrucción:** se registraron 77 de 77 fotos, con 855 pares de fotos verificados y 50.570 puntos de enlace.

## Checks
**Pipeline:** los 18 pasaron. Uno quedó cerca del límite: el 25,5 % del modelo de elevación (DEM) tuvo que rellenarse por interpolación, con un máximo permitido del 30 %. Son sobre todo los huecos bajo árboles y en los bordes.

**Inspección previa de las fotos:** dos avisos.
1. **Solapamiento frontal bajo:** 43 % de mediana, cuando el mínimo es 60 % y lo recomendado ≥75 %.
   - **Efecto:** bordes recortados y huecos en las zonas arboladas.
   - **Solución:** volver a volar con ≥75 % de solapamiento frontal, o bajar la velocidad o el intervalo de disparo.
2. **Dos fotos borrosas** (DSC00308 y DSC00310). En la práctica no afectaron: en la nube densa dieron un 86 % y un 95 % de píxeles válidos.
   - **Solución:** si vuelves a volar, sube la velocidad de obturación.

**Punto débil adicional:**
- **Fotos DSC00270 y DSC00271:** no aportaron nada a la nube densa (0 % de píxeles válidos). Además, DSC00270 solo se pudo ubicar comparándola con otra foto, porque tenía muy pocos puntos en común con el resto. La zona que cubren puede tener menos detalle.

## Vista previa
- **Ortomosaico:** se ve bien. El estacionamiento, el camino, el edificio, el estanque y los senderos aparecen continuos, sin costuras visibles ni zonas duplicadas, y el color es uniforme. Los bordes tienen huecos negros donde hay árboles, por el solapamiento bajo.
- **Puntos blancos:** en la imagen del reporte se ven puntos blancos repartidos. Abrí el `ortho.tif` directamente y no están en el raster, así que deben ser marcadores dibujados solo sobre la vista previa del reporte. El producto está limpio.
- **DSM:** coherente. El terreno es suave (en azul) y los árboles se ven en rojo, con alturas de hasta ~17,5 m. No hay picos ni pozos falsos.

**Recomendación:** si necesitas precisión absoluta por debajo del metro, añade puntos de control (GCPs) con `add_gcp`. El proceso se rehace desde la reconstrucción en pocos minutos.

## Check against report.json

All figures in the answer match `report.json` of the run: 77/77 photos, 18 checks passed, reprojection 0.96 px mean / 0.75 px median, GPS RMSE 0.76 m H / 0.91 m V, 62,872 m2, 5 cm ortho, 19.9 M dense points, 363 s processing (estimate said 361 s).
