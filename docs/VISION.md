# Visión

## Una frase

El procesador de vuelos de dron que cualquiera puede usar gratis y que da
resultados iguales o mejores que Metashape.

## Problema

- Metashape Professional cuesta miles de dólares; Pix4D es por suscripción.
- Productores, estudiantes, ejidos y técnicos agrícolas en México y Latinoamérica
  no pueden pagarlo.
- La opción abierta actual (OpenDroneMap) funciona, pero es más lenta, más difícil
  de instalar y su calidad queda por debajo en datasets difíciles.

## Usuario objetivo

1. **Técnico agrícola / estudiante:** vuela una parcela con un DJI, quiere
   ortomosaico + DEM + NDVI sin pelearse con la instalación.
2. **Topógrafo / ingeniero de riego:** necesita precisión centimétrica con puntos
   de control (GCP), curvas de nivel, pendientes, volúmenes.
3. **Desarrollador:** quiere usar el pipeline como librería o API.
4. **Agente de IA:** recibe "procesa este vuelo y dime si la parcela tiene problemas de
   drenaje" y lo resuelve de punta a punta con las herramientas de Nadir.

## Cómo ganamos (en orden)

0. **Hecho para agentes (el distinguidor):** un agente de IA puede procesar un vuelo,
   revisar la calidad, detectar problemas y corregirlos sin humano: MCP, CLI con JSON,
   vistas previas para modelos con visión y una GUI manejable con computer use.
   Ver `AGENT_INTERFACE.md`.
1. **Instalación trivial:** un binario o `pip install`, corre en Mac (Apple Silicon/Metal),
   Linux y Windows (CUDA). Sin Docker obligatorio.
2. **Calidad medible:** benchmark público y reproducible contra ODM y Metashape
   (ver `ROADMAP.md`, fase de benchmarks). Si no lo medimos, no lo afirmamos.
3. **Velocidad:** GPU desde el diseño, procesamiento por bloques para vuelos de miles de fotos.
4. **Agricultura de primera clase:** NDVI/multiespectral, DTM limpio bajo cultivo,
   herramientas de riego (pendientes, escurrimiento, trazo) que Metashape no trae.
5. **Pipeline transparente:** cada etapa escribe artefactos abiertos; se puede
   inspeccionar, reemplazar o reanudar cualquier paso.

## Qué NO es (por ahora)

- No es un modelador 3D de objetos pequeños (eso es Meshroom/RealityCapture).
- No es un SIG completo (exportamos GeoTIFF y lo abres en QGIS).
- No es una app web en la nube. Primero local; servidor después.

## Métricas de éxito

- Error de reproyección y error en GCP de control ≤ Metashape en el benchmark.
- Tiempo total ≤ Metashape en el mismo hardware.
- De cero a ortomosaico en < 15 min para un usuario nuevo.
- Un agente (Claude Code u otro) con solo el MCP procesa aukerman y entrega un
  reporte correcto sin intervención humana.
