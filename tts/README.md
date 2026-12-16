# Servicio de voz en quechua para la app «Rimay»

Clase `QuechuaTTS` (`tts_quz.py`) que implementa `TextToSpeech.synthesize(text, lang) -> (wav_bytes, "audio/wav")`
y fábrica `build()` (`build_tts.py`) para el worker del grupo de interfaz.

Modelo: Meta MMS-TTS (`facebook/mms-tts-quz`, VITS) ajustado con la voz B02 (169 audios, 200 épocas), `speaking_rate = 0.85`
guardado en el `config.json` del modelo. Pesos (no están en git): repositorio privado `LosQuechuas/mms-quz-tts`, rama `main`.

## Ejecutar
```
pip install -r requirements.txt            # torch + transformers + numpy
export PYTHONPATH=/carpeta/con/tts_quz.py:/carpeta/con/build_tts.py
RIMAY_MODELS=build_tts:build \
RIMAY_TTS_MODEL=LosQuechuas/mms-quz-tts \
HF_TOKEN=<tu token si el repositorio es privado> \
RIMAY_WORKER_TOKEN=secreto \
uv run uvicorn rimay.worker:create_worker --factory --host 0.0.0.0 --port 9000
```
Variables opcionales: `RIMAY_TTS_RATE`, `RIMAY_TTS_DEVICE` (`cuda` | `mps` | `cpu`), `RIMAY_TTS_TOKENIZER`.
Los pesos se cargan una vez al arrancar: al actualizar el modelo hay que reiniciar el servicio.

## Comprobar
```
curl -s localhost:9000/health -H "Authorization: Bearer secreto"        # tts_quy.mock debe ser false
curl -s localhost:9000/tts -H "Authorization: Bearer secreto" -H "Content-Type: application/json" \
     -d '{"text":"Imaynallan kashanki","lang":"quy"}' -o out.wav         # WAV mono de 16 kHz
```

## Límites conocidos
- Voz de quechua Cusco-Collao (`quz`). `lang` se acepta como `quz` o `quy` y se ignora: el modelo es el mismo.
- El tokenizador no tiene signos de puntuación ni mayúsculas: los signos de interrogación no cambian la entonación.
- Algunas frases de entrenamiento mezclan palabras en español: se pronuncian con las reglas del quechua.
- La ortografía importa: el tokenizador lee letras. Usar la ortografía trivocálica del MINEDU como entrada.
- Licencia de los pesos: CC BY-NC 4.0 (heredada de Meta), solo uso no comercial.
