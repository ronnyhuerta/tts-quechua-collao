# Comparación escuchando

`comparacion_escuchando.html` pone, para cada una de las 84 frases de prueba, la grabación original y el audio de cada modelo
(Meta base, 284 audios 200 ép., 979 audios 200 ép., B02 200 ép.), con el WER de esa frase y lo que el reconocedor de Meta
entendió. Sirve para pasar de la métrica en número a una escucha real.
![Vista de la comparación escuchando](vista_comparacion.png)

## El archivo no está en este repositorio

Contiene las grabaciones de los hablantes y las voces sintetizadas a partir de ellas. Los hablantes dieron su consentimiento
para que las usen el grupo y el profesor, no para ser publicas aún. Por eso el repositorio es público pero **sin audios**.

## Cómo acceder

El archivo está en una carpeta privada de Drive con acceso restringido:

**Enlace:** [Carpeta de Drive con la comparación de audios (acceso restringido)](https://drive.google.com/drive/folders/1YBfcr9rXFck_kGbxgbqq9-1qx1PgDSXM)*

1. Abrir el enlace. Si pide permiso, pulsar **Solicitar acceso**; lo aprueban los miembros del grupo.
2. Descargar `comparacion_escuchando.html`. Drive no lo muestra como página.
3. Abrirlo en el navegador (Chrome o Edge). Cada fila es una frase y cada columna un modelo.

Los audios no deben compartirse fuera del grupo y el profesor.

## Cómo se genera

Con la celda `../herramientas/generar_comparacion_escuchando.py`, en el cuaderno del servidor.
