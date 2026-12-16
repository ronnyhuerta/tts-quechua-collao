#!/usr/bin/env bash
# Entrenamiento del TTS Collao (MMS-TTS / VITS) en el servidor: los mismos pasos del cuaderno (secciones 3 y 6).
#
# Prueba rápida (1 época, para comprobar que el entorno funciona):
#   tmux new -s tts
#   GPU=0 EPOCHS=1 TAG=prueba bash entrenar_servidor.sh
#
# Entrenamiento real (dataset nuevo, 30 épocas):
#   GPU=0 DATASET=Ronny1987/<dataset-nuevo> TAG=484 EPOCHS=30 bash entrenar_servidor.sh
#
# El script pide tu token de Hugging Face al empezar (entrada oculta). No lo pegues en este archivo.
# Todo (repo, entorno, cachés y modelos) queda en BASE, separado de tu tesis.
# Para salir de tmux sin cortar el entrenamiento: Ctrl+b y luego d. Para volver: tmux attach -t tts
set -euo pipefail

GPU="${GPU:-0}"
DATASET="${DATASET:-Ronny1987/collao-tts-284-provisional}"   # privado: columnas id, text_quy, audio_quy, split
TAG="${TAG:-284}"
EPOCHS="${EPOCHS:-30}"
LANG_CODE="${LANG_CODE:-quz}"
SAMPLE_TEXT="${SAMPLE_TEXT:-¿Hayka watayok cashanki?}"
EVAL_SAMPLES="${EVAL_SAMPLES:-25}"      # la validación debe tener al menos tantos audios; si tiene menos, bájalo
# Carpeta propia de ESTE proyecto, separada de la tesis y de otros usuarios. Todo queda dentro de ella.
# Si tu carpeta asignada está en otra ruta:  BASE=/ruta/de/tu/carpeta/tts_collao bash entrenar_servidor.sh
BASE="${BASE:-$HOME/tts_collao}"
RUN="${TAG}-${EPOCHS}ep"
OUT="$BASE/vits-${LANG_CODE}-${RUN}"    # el modelo ajustado queda aquí (no pisa corridas anteriores)
mkdir -p "$BASE"
export HF_HOME="$BASE/hf_cache"         # descargas de Hugging Face dentro de BASE
export UV_CACHE_DIR="$BASE/uv_cache"    # paquetes de uv dentro de BASE

# Espacio en disco (el entorno con PyTorch pesa varios GB y el disco se comparte con otros estudiantes)
libre_gb=$(df -BG --output=avail "$BASE" | tail -1 | tr -dc '0-9')
echo "Espacio libre en $BASE: ${libre_gb} GB"
if [ "${libre_gb:-0}" -lt 12 ]; then echo "Poco espacio: libera disco o cambia BASE."; exit 1; fi

# 1) La GPU elegida debe estar libre (no tocar procesos de otras personas)
usada=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [ "${usada:-0}" -gt 2000 ] && [ "${FORCE:-0}" != "1" ]; then
  echo "La GPU $GPU ya usa ${usada} MiB. Revisa con nvidia-smi y elige otra (GPU=...)."; exit 1
fi
echo "GPU $GPU libre (${usada} MiB usados). Corrida: $RUN"

# 2) Token de Hugging Face (el dataset es privado): se pide con entrada oculta y solo vive en esta ejecución
if [ -z "${HF_TOKEN:-}" ]; then
  read -rsp "Pega tu token de Hugging Face (no se mostrará): " HF_TOKEN; echo
  export HF_TOKEN
fi

# 3) Código de entrenamiento (repo de Gustavo, carpeta tts/) y dependencias, aislados dentro de BASE
cd "$BASE"
[ -d speech-to-speech-pipeline ] || git clone -q https://github.com/gmezan/speech-to-speech-pipeline.git
if ! command -v uv >/dev/null; then          # uv en un entorno propio: no toca el Python de tu tesis
  [ -d "$BASE/uvenv" ] || { python3 -m venv "$BASE/uvenv"; "$BASE/uvenv/bin/pip" install -q uv; }
  export PATH="$BASE/uvenv/bin:$PATH"
fi
cd speech-to-speech-pipeline/tts
uv sync -q                                    # crea .venv dentro de tts/

# 4) Los tres ajustes pequeños a main.py de la sección 3 del cuaderno (se aplican una sola vez)
python3 - <<'PY'
p = "main.py"
s = open(p, encoding="utf-8").read()
if '"save_steps"' not in s:
    for viejo, nuevo in [
        ('"min_duration_in_seconds": 1.0,', '"min_duration_in_seconds": 0.5,'),
        ('"overwrite_output_dir": True,', '"overwrite_output_dir": True,\n        "save_steps": 100000,\n        "save_total_limit": 2,'),
    ]:
        assert viejo in s, f"No encontré: {viejo}"
        s = s.replace(viejo, nuevo)
    open(p, "w", encoding="utf-8").write(s)
    print("main.py ajustado")
else:
    print("main.py ya estaba ajustado")
PY

# 5) Entrenar (mismo comando que la sección 6 del cuaderno)
export MPLBACKEND=Agg
CUDA_VISIBLE_DEVICES="$GPU" uv run main.py \
  --dataset "$DATASET" --language-code "$LANG_CODE" \
  --audio-column audio_quy --text-column text_quy \
  --batch-size 8 --eval-batch-size 4 --epochs "$EPOCHS" \
  --eval-samples "$EVAL_SAMPLES" --eval-steps 100 \
  --sample-text "$SAMPLE_TEXT" --output-dir "$OUT" 2>&1 | tee "$BASE/log_${RUN}.txt"

echo
echo "Listo. Modelo en: $OUT"
echo "Siguiente: subirlo a Hugging Face (sección D.1 del cuaderno, con RUTA=$OUT) o copiarlo a tu Drive."
