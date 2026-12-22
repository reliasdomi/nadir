# Política Clean Room (obligatoria)

Nadir aspira a competir con software comercial. Para que nadie pueda reclamarlo
legalmente, el conocimiento debe venir **solo** de fuentes limpias.

## Permitido

- Papers, libros, tesis, cursos y documentación pública de algoritmos.
- Código abierto con licencia compatible con MIT (MIT, BSD, Apache-2.0, ISC).
  Código GPL/AGPL (p. ej. OpenDroneMap): se puede **leer para entender ideas**,
  pero no copiar fragmentos. Para usarlo, solo como dependencia externa por
  proceso separado, nunca vendorizado.
- **Comparación de caja negra:** procesar el mismo dataset en Metashape/Pix4D/ODM
  y comparar *salidas* (precisión, tiempo, artefactos visuales).
- Leer **manuales y la API pública documentada** de productos comerciales para
  entender qué funciones esperan los usuarios (el "qué", no el "cómo").
- Leer formatos de proyecto propios del usuario (p. ej. `.psx` = XML/ZIP) con
  fines de **importación/interoperabilidad**.

## Prohibido

- Decompilar, desensamblar o depurar binarios de Metashape, Pix4D,
  RealityCapture, DJI Terra u otro software propietario (incluye REA, Ghidra,
  IDA, Hopper, x64dbg, Frida sobre esos programas).
- Copiar código, shaders, constantes "mágicas" o estructuras internas extraídas
  de esos productos.
- Usar código filtrado o de origen dudoso.

## En la práctica

- Cada algoritmo nuevo cita su fuente (comentario corto + entrada en `REFERENCES.md`).
- Si una idea viene de "vi que Metashape hace X", eso vale solo si se observó
  desde fuera (salida, manual, UI). Anótalo así en el PR.
- Ante la duda, no lo hagas y pregunta.
