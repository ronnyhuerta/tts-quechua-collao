"""Factory for the Rimay worker with the real Quechua TTS and mocks for the rest.

    RIMAY_MODELS=build_tts:build RIMAY_TTS_MODEL=/path/to/vits-quz-284-30ep-v085 \
    RIMAY_WORKER_TOKEN=secret uv run uvicorn rimay.worker:create_worker --factory --host 0.0.0.0 --port 9000

(run it from a folder that has tts_quz.py and this file on PYTHONPATH, with torch + transformers installed)
When the STT / MT of the other members are ready, assign them here too: m.stt_quy = ..., m.mt = ...
"""

from rimay.models.mock import Models

from tts_quz import QuechuaTTS


def build():
    m = Models()          # mocks for stt_quy, stt_es, mt
    m.tts_quy = QuechuaTTS()
    return m
