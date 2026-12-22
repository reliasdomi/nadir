# Interfaz para agentes (diferenciador principal)

Metashape, Pix4D y ODM se diseñaron para personas frente a una GUI. Nadir se diseña
para que **un agente de IA pueda procesar, revisar y corregir un vuelo solo**, y para
que una persona lo pueda usar igual de fácil. Ninguna herramienta de fotogrametría
hace esto hoy.

Orden de preferencia para un agente: **MCP → CLI con `--json` → API Python → GUI con computer use.**
Todas las capas llaman al mismo núcleo; ninguna tiene funciones que las otras no tengan.

## 1. CLI que se puede leer por máquina

- Todo comando acepta `--json`: salida en un solo objeto JSON en stdout, logs en stderr.
- Esquemas estables y versionados (`"schema": "nadir.run/1"`). Cambiar un campo = nueva versión.
- Códigos de salida con significado: `0` ok, `1` error de uso, `2` datos insuficientes
  (p. ej. traslape bajo), `3` falló una etapa, `4` cancelado.
- Errores con causa y **siguiente acción sugerida**:
  `{"error": "low_overlap", "where": [...], "fix": "re-fly with ≥75% front overlap"}`.
- `nadir estimate <fotos>`: tiempo, RAM y disco estimados **antes** de correr.
- `--dry-run` en todo lo que escribe a disco.
- Sin prompts interactivos nunca. Todo por flags o archivo de config.

## 2. Servidor MCP (`nadir mcp`)

Herramientas mínimas (se agregan con las fases que las hacen posibles):

| Herramienta | Qué hace |
|---|---|
| `inspect_photos` | cámaras, GPS, traslape estimado, fotos problemáticas (borrosas, sobreexpuestas) |
| `estimate` | tiempo/RAM/disco antes de procesar |
| `run` / `run_stage` | lanza el pipeline o una etapa; devuelve `job_id` |
| `job_status` | progreso por etapa, ETA, últimos eventos |
| `quality_report` | métricas + checks pasa/falla + correcciones sugeridas |
| `preview` | PNG pequeño de cualquier artefacto (ortho, DSM, nube, cobertura) para modelos con visión |
| `query` | elevación/valor en una coordenada, perfil entre dos puntos |
| `measure` | área, distancia, volumen de corte/relleno en un polígono |
| `add_gcp` | registrar puntos de control y reajustar |

Trabajos largos son asíncronos: `run` responde de inmediato con `job_id`; el agente consulta
`job_status`. Todo es reanudable desde la última etapa completa.

## 3. Calidad verificable sin ojos humanos

- Cada etapa escribe `<etapa>.json` con métricas (reproyección, cámaras alineadas,
  cobertura, RMSE de GCP) y una lista de `checks` con `pass: true/false` y umbral.
- `report.json` es la versión máquina de `report.html`; mismo contenido.
- Cada artefacto raster/nube tiene una vista previa PNG ≤ 1024 px para que un agente la "vea".

## 4. GUI apta para computer use

Cuando exista GUI (fase 7), debe poder manejarla un agente con computer use:

- Todo control con etiqueta accesible única (árbol de accesibilidad completo).
- Atajos de teclado para toda acción; nada que solo se pueda hacer arrastrando. Se ven sobre cada botón al
  mantener Alt y están en `aria-keyshortcuts`.
- Layout estable: mismos paneles en el mismo lugar, sin animaciones que muevan botones.
- Estado visible en texto (no solo color o íconos): "Etapa 4/8 — SfM — 62%".
- Toda acción de la GUI muestra el comando CLI equivalente (copiable).

## 5. Documentación incluida para agentes

- `nadir agent-guide` imprime instrucciones de uso para un agente (flujo típico,
  cómo interpretar checks, errores comunes y su arreglo).
- Se publica una **skill** lista para Claude Code / Codex / otros que envuelve el MCP.
- Ejemplos de sesiones de agente completas en `examples/agents/`.

## Regla para quien implementa

Cada funcionalidad nueva se entrega en **las tres capas a la vez** (núcleo + CLI `--json` +
herramienta MCP cuando aplique) con un test que valida el esquema JSON.
