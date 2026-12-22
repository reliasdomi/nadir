# Nadir

Fotogrametría open source (fotos de dron → nube de puntos → DSM/DTM → ortomosaico georreferenciado). Meta: igualar y superar a Metashape, gratis.

## Comandos

```bash
uv sync                 # instalar dependencias
uv run pytest           # tests
uv run nadir --help     # CLI
```

## Reglas duras

- **Nada de ingeniería inversa de software propietario** (Metashape, Pix4D, RealityCapture, DJI Terra…): ni decompilar, ni desensamblar, ni Ghidra/IDA. Si la rompes, el proyecto muere.
- Algoritmos desde literatura publicada o código con licencia compatible, citando la fuente en un comentario o en `docs/REFERENCES.md`.
- Cada etapa del pipeline es independiente: lee artefactos de disco, escribe artefactos a disco; nunca importa el estado interno de otra.
- Todo algoritmo no trivial deja un test que falla si se rompe (preferir datos sintéticos con respuesta conocida).
- Medir antes de optimizar; cambios de rendimiento con número antes/después.
- Toda funcionalidad sale en núcleo + CLI `--json` + herramienta MCP a la vez.
- Código, identificadores y commits en **inglés**. Documentación interna en español.

## Datos

- `data/` está en `.gitignore`: nunca subir fotos ni resultados.
- Dataset de referencia: `odm_data_aukerman` (github.com/OpenDroneMap/odm_data_aukerman).

## Docs bajo demanda (en docs/)

- Lee `docs/CLEAN_ROOM.md` antes de implementar cualquier algoritmo nuevo o consultar código ajeno.
- Lee `docs/ARCHITECTURE.md` antes de tocar etapas del pipeline, formatos entre etapas o el layout del código.
- Lee `docs/AGENT_INTERFACE.md` antes de añadir/cambiar CLI JSON, MCP, previews o GUI.
- Lee `docs/ROADMAP.md` y `docs/GOAL.md` para saber en qué fase estamos, qué toca y qué es "terminado".
- Lee `docs/DECISIONS.md` antes de cambiar una decisión de diseño (no reabrir sin motivo nuevo).
- Lee `docs/VISION.md` si dudas del alcance o del público; `docs/REFERENCES.md` para fuentes; `docs/BENCHMARKS.md` para números de rendimiento.
