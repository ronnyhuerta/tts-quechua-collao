# Comparación escuchando

`comparacion_escuchando.html` pone, para cada una de las 84 frases de prueba, la grabación original y el audio de cada modelo
(Meta base, 284 audios 30 ép., 284 audios 200 ép., 979 audios 200 ép., B02 200 ép.), con el WER de esa frase y lo que el
reconocedor de Meta entendió. Sirve para pasar de la métrica en número a una escucha real.

**Cómo verlo:** descargar el archivo y abrirlo en el navegador (GitHub no reproduce HTML dentro de la página).
Los audios son voces de los hablantes, grabadas con su consentimiento y de uso solo del grupo y el profesor: no compartir fuera.

Se genera con la celda `../herramientas/generar_comparacion_escuchando.py` en el cuaderno del servidor.
