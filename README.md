# TTS quechua Collao (`quz`): ajuste fino de MMS-TTS

**Autor:** Ronny Michael Huerta Firma (código 20184255)
**Curso:** NLP, Maestría en Informática, PUCP. Proyecto grupal: traductor de voz español–quechua para la comunicación entre médico y paciente.
**Mi parte:** el módulo de **síntesis de voz (TTS) en quechua Collao**: ajustar el modelo de Meta con las grabaciones del grupo, evaluarlo y entregarlo al grupo de interfaz (app «Rimay») como servicio.

## Qué se hizo
- Ajuste fino de `facebook/mms-tts-quz` (VITS) con grabaciones del grupo, en el servidor de la universidad.
- Comparación de modelos con la misma prueba (84 frases, 335 palabras): modelo base de Meta, 1 voz, 2 voces y corpus completo (3 voces), todos a 200 épocas.
- Evaluación con tres medidas: **WER/CER** (el reconocedor MMS-ASR `quz` de Meta transcribe el audio sintetizado), **MCD** (parecido con la grabación original) e **intervalos de confianza al 95 %** (remuestreo de las 84 frases).
- Servicio de voz para la app del grupo de interfaz (`tts/`).
- Experimento de línea base con **Tacotron 2** (`cuadernos/Collao_TTS_tacotron2_servidor.ipynb`; sin resultados incluidos en este repositorio).

## Arquitectura (VITS, base de MMS-TTS)

**Inferencia** (lo que usa el modelo entregado: solo texto):

![Esquema de inferencia de VITS](esquema_vits_inferencia.png)

**Entrenamiento** (ajuste fino con texto y audio):

![Esquema de entrenamiento de VITS](esquema_vits_entrenamiento.png)

En entrenamiento el modelo aprende a que lo que predice el texto (prior) coincida con lo que sale del audio real (`z`). En inferencia no hay audio: se parte del texto, se muestrea `z` del prior con algo de ruido y el flujo inverso y HiFi-GAN producen la voz. La velocidad `speaking_rate` es un ajuste de inferencia, no se aprende.

## Resultados (prueba de 84 frases; WER/CER: menos es mejor)
| Modelo | Épocas | WER (%) | IC 95 % | CER (%) | MCD |
|---|---|---|---|---|---|
| Grabación original (referencia) | – | 46.0 | 40.1–52.1 | 10.3 | referencia |
| Meta base, sin ajustar | – | 36.7 | 31.0–42.6 | 6.4 | 114.3 |
| 2 voces (284 audios) | 200 | 47.5 | 41.4–53.8 | 9.0 | 112.1 |
| Corpus completo: 3 voces (979 audios) | 200 | 66.0 | 60.3–72.1 | 14.6 | 101.7 |
| **B02: 1 voz (169 audios), modelo entregado** | 200 | **37.1** | 31.5–42.6 | 7.1 | 112.1 |

Todas las pruebas (también las intermedias: 30 a 300 épocas, repeticiones, texto corregido) están en [`resultados/todas_las_pruebas.csv`](resultados/todas_las_pruebas.csv) y en las imágenes de [`resultados/`](resultados/). Medidas con el reconocedor de Meta, velocidad 0.85 (salvo Meta base, 1.0); MCD vacío = no medido.

**Lectura:** con las mismas 200 épocas, una sola voz clara (B02) queda al nivel del modelo base de Meta (empate técnico, los intervalos se superponen) y supera al modelo anterior del grupo; con más voces el modelo se entiende peor. Una posible explicación, **no verificada**, es la calidad de las grabaciones: el reconocedor se equivoca menos con las grabaciones de B02 (WER 23.0 %) que con las de las otras dos voces (49.1 % y 56.2 %). Para otras tareas (reconocimiento de voz, traducción) el corpus completo podría ser útil; habría que medirlo.

## Límites
- Un entrenamiento por modelo (B02: promedio de 3); entrenamientos iguales difieren unos 3 puntos.
- Prueba pequeña (335 palabras): los intervalos son de unos ±6 puntos.
- El reconocedor también falla con las grabaciones originales (WER 46.0): es una referencia, no un límite.
- Solo 13 de las 84 frases de prueba son de la voz B02.
- Falta la evaluación con hablantes nativos y la revisión de los textos del corpus.
- Experimento de línea base con **Tacotron 2** (`cuadernos/Collao_TTS_tacotron2_servidor.ipynb`), entrenado solo con el conjunto de dos voces (284 audios). Dio errores muy altos y un audio ininteligible, probablemente por la poca cantidad de datos, así que no se incluye en las tablas de resultados.

## Contenido del repositorio
| Carpeta | Qué tiene |
|---|---|
| [`tts/`](tts/) | Servicio de voz para la app «Rimay»: clase `QuechuaTTS` y fábrica `build()` |
| [`evaluacion/`](evaluacion/) | `evaluar_tts.py`: WER, CER, intervalos de confianza, MCD y funciones para sintetizar y transcribir |
| [`entrenamiento/`](entrenamiento/) | Script y comando de entrenamiento |
| [`cuadernos/`](cuadernos/) | Cuaderno de trabajo del servidor (sin audios) y cuaderno de Tacotron 2 |
| [`resultados/`](resultados/) | Tablas finales en imagen y registro de todas las pruebas (CSV) |
| [`muestras/`](muestras/) | Comparación escuchando: audio original y de cada modelo para las 84 frases de prueba |
| [`herramientas/`](herramientas/) | Limpieza de cuadernos antes de compartirlos |

## Datos y modelo (no incluidos)
- **Datos:** las grabaciones se hicieron con el consentimiento de los hablantes y las usa solo el grupo; los textos no están verificados por hablantes nativos. El corpus no se incluye (peso y privacidad). Solo van las muestras de audio de la prueba, para que el profesor pueda escuchar los resultados.
- **Modelo entregado:** en un repositorio privado de Hugging Face del grupo, `LosQuechuas/mms-quz-tts` (rama `main`); el modelo anterior está en la rama `modelo-284-audios`. Los pesos pesan unos 330 MB y no van en git.

## Créditos y licencias
- **Meta MMS-TTS** (`facebook/mms-tts-quz`, VITS): CC BY-NC 4.0, solo uso no comercial. Los pesos derivados heredan esa licencia.
- **Código de entrenamiento:** `ylacombe/finetune-hf-vits` (MIT), usado a través del repositorio `gmezan/speech-to-speech-pipeline` de Gustavo (carpeta `tts/`).
- **Reconocedor de voz para evaluar:** `facebook/mms-1b-all` (adaptador `quz`).
- **Código de este repositorio:** MIT (ver `LICENSE`).

