# Entrenamiento

El ajuste fino usa el código de `ylacombe/finetune-hf-vits` a través del repositorio `gmezan/speech-to-speech-pipeline` (carpeta `tts/`).
[`entrenar_servidor.sh`](entrenar_servidor.sh) prepara el entorno y lanza el entrenamiento en el servidor.

Comando de entrenamiento (desde `speech-to-speech-pipeline/tts`; el token de Hugging Face va en la variable `HF_TOKEN`, nunca en el código):

```
uv run main.py --dataset <dataset-privado> --language-code quz \
  --audio-column audio_quy --text-column text_quy \
  --batch-size 8 --eval-batch-size 4 --epochs 200 \
  --eval-samples 25 --eval-steps 100 \
  --sample-text "¿Hayka watayok cashanki?" --output-dir <carpeta-del-modelo>
```

- Semilla 456. Una GPU. Un entrenamiento de 200 épocas con 169 audios tarda del orden de una hora.
- El dataset debe tener las columnas `text_quy` y `audio_quy`, con divisiones `train` y `validation`.
- Los datasets son privados y no se incluyen. La velocidad `speaking_rate = 0.85` es un ajuste de inferencia y se guarda en `config.json`.
