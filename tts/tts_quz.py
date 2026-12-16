"""Quechua TTS for the Rimay model worker (MMS-TTS / VITS, Collao `quz`, fine-tuned).

Implements the `TextToSpeech` Protocol of rimay/models/interface.py:
    synthesize(text, lang) -> (audio_bytes, mime)

Config (env vars, all optional):
    RIMAY_TTS_MODEL      model folder or HF id           (default: facebook/mms-tts-quz)
    RIMAY_TTS_TOKENIZER  tokenizer folder or HF id       (default: facebook/mms-tts-quz)
    RIMAY_TTS_RATE       speaking_rate override, e.g. 0.85 (default: value stored in the model's config.json)
    RIMAY_TTS_DEVICE     cuda | mps | cpu                (default: auto)

Notes
* The tokenizer has no punctuation and no upper case: it lower-cases and drops what it does not know.
  Question marks therefore do not change the intonation (known limitation).
* Straight apostrophe (') is in the vocabulary; typographic ones are converted to it here.
* Long inputs are split at sentence punctuation (0.25 s pause) and, because the Quechua STT returns text without
  punctuation, sentences of more than MAX_WORDS (14) words are also split into even chunks (0.08 s pause).
* `lang` is accepted but not used: the model is Cusco-Collao whatever the code ("quz" or "quy").
"""

import io
import os
import re
import wave

PAUSE_S = 0.25          # between sentences
SHORT_PAUSE_S = 0.08    # between chunks of one long sentence
MAX_WORDS = 14          # longest chunk sent to the model in one go
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'", "ʼ": "'"})


def normalize(text: str) -> str:
    text = text.translate(_APOSTROPHES).replace("¿", " ").replace("¡", " ")
    return " ".join(text.split())


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"[.?!;:\n]+", text)
    return [p.strip() for p in parts if re.search(r"\w", p)]


def split_long(sentence: str, max_words: int = MAX_WORDS) -> list[str]:
    """Split a long sentence into chunks of similar size (STT output has no punctuation).

    n chunks = ceil(words / max_words); words are spread evenly so no tiny last chunk is left.
    """
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence] if words else []
    n = -(-len(words) // max_words)  # ceil
    size = -(-len(words) // n)
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def wav_bytes(samples, rate: int) -> bytes:
    """float samples in [-1, 1] -> 16-bit mono WAV bytes."""
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype="float32"), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class QuechuaTTS:
    mock = False

    def __init__(self, model=None, tokenizer=None, rate=None, device=None, name=None):
        """`model` / `tokenizer` can be passed in (tests); otherwise they are loaded from the env config."""
        import torch

        self._torch = torch
        path = model if isinstance(model, str) or model is None else None
        if model is None or isinstance(model, str):
            from transformers import VitsModel

            path = model or os.environ.get("RIMAY_TTS_MODEL", "facebook/mms-tts-quz")
            model = VitsModel.from_pretrained(path)
        if tokenizer is None or isinstance(tokenizer, str):
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tokenizer or os.environ.get("RIMAY_TTS_TOKENIZER", "facebook/mms-tts-quz"))

        self.device = device or os.environ.get("RIMAY_TTS_DEVICE") or (
            "cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
        )
        self.model = model.to(self.device).eval()
        self.tok = tokenizer
        rate = rate or os.environ.get("RIMAY_TTS_RATE")
        if rate:
            self.model.speaking_rate = float(rate)
        self.rate = self.model.speaking_rate
        self.sr = self.model.config.sampling_rate
        self.name = name or f"mms-tts-quz:{os.path.basename(str(path).rstrip('/')) if path else 'custom'}@{self.rate}"

    def _speak(self, sentence: str):
        torch = self._torch
        inputs = self.tok(sentence, return_tensors="pt").to(self.device)
        if inputs["input_ids"].shape[-1] == 0:
            return None
        torch.manual_seed(0)  # same text -> same audio
        with torch.no_grad():
            return self.model(**inputs).waveform[0].cpu().numpy()

    def synthesize(self, text: str, lang: str = "quy") -> tuple[bytes, str]:
        import numpy as np

        gap = lambda s: np.zeros(int(s * self.sr), dtype="float32")  # noqa: E731
        parts = []  # audio pieces, each followed by the pause that comes after it
        for sentence in split_sentences(normalize(text)):
            pieces = [w for w in (self._speak(c) for c in split_long(sentence)) if w is not None]
            for i, w in enumerate(pieces):
                parts += [w, gap(SHORT_PAUSE_S if i < len(pieces) - 1 else PAUSE_S)]
        if not parts:  # nothing speakable: 0.2 s of silence instead of an error
            return wav_bytes(gap(0.2), self.sr), "audio/wav"
        return wav_bytes(np.concatenate(parts[:-1]), self.sr), "audio/wav"
