"""Evaluación del TTS quechua Collao: WER/CER, intervalos de confianza y MCD.

Autor: Ronny Michael Huerta Firma (20184255). Funciones usadas en las tablas finales.

Cómo se evalúa un modelo:
  1. Se sintetizan las frases de prueba con `generar` (mismo texto, misma semilla).
  2. Un reconocedor de voz (MMS-ASR `quz` de Meta) transcribe el audio sintetizado.
  3. Se compara la transcripción con el texto original: WER y CER (`wer_cer`).
  4. `ic` da el intervalo de confianza al 95 % (remuestreo de las frases) y `dif` la
     diferencia entre dos modelos con su intervalo.
  5. `mcd` mide la distancia espectral con la grabación original (menos = más parecido).

El token de Hugging Face NO va en el código: se lee de la variable de entorno HF_TOKEN.
"""
import gc
import os
import re

import jiwer
import librosa
import numpy as np
from scipy.fft import dct
from librosa.sequence import dtw

K = 10 / np.log(10) * np.sqrt(2)


# ----------------------------------------------------------------------------- texto
def norm2(t):
    """Ortografía unificada: minúsculas, sin apóstrofes, otros signos como espacio,
    y c -> k salvo antes de h (ch)."""
    t = t.lower().replace("'", "").replace("’", "")
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"c(?!h)", "k", t)
    return " ".join(t.split())


def wer_cer(refs, hyps):
    R = [norm2(r) for r in refs]
    H = [norm2(h) for h in hyps]
    return 100 * jiwer.wer(R, H), 100 * jiwer.cer(R, H)


def errores(refs, hyps):
    """Errores y palabras por frase (para los intervalos de confianza)."""
    R = [norm2(r) for r in refs]
    H = [norm2(h) for h in hyps]
    e = []
    for r, h in zip(R, H):
        o = jiwer.process_words(r, h)
        e.append(o.substitutions + o.deletions + o.insertions)
    return np.array(e), np.array([len(r.split()) for r in R])


def ic(e, n, B=2000, seed=0):
    """Intervalo de confianza 95 % del WER, remuestreando las frases."""
    i = np.random.default_rng(seed).integers(0, len(n), (B, len(n)))
    return np.percentile(100 * e[i].sum(1) / n[i].sum(1), [2.5, 97.5])


def dif(e1, e0, n, B=2000, seed=0):
    """Diferencia de WER (modelo 1 menos modelo 0) con su intervalo, en puntos."""
    i = np.random.default_rng(seed).integers(0, len(n), (B, len(n)))
    d = 100 * (e1[i].sum(1) - e0[i].sum(1)) / n[i].sum(1)
    return d.mean(), np.percentile(d, [2.5, 97.5])


# ----------------------------------------------------------------------------- MCD
def feats(y):
    """Cepstrales (coeficientes 1 a 24) de un audio de 16 kHz."""
    y, _ = librosa.effects.trim(y, top_db=30)
    y = y / (np.abs(y).max() + 1e-9)
    m = librosa.feature.melspectrogram(y=y, sr=16000, n_fft=512, hop_length=128, n_mels=80)
    return dct(np.log(m + 1e-10), type=2, axis=0, norm="ortho")[1:25]


def mcd_par(a, b):
    """MCD entre dos secuencias de cepstrales, alineadas con DTW."""
    _, wp = dtw(X=a, Y=b, metric="euclidean")
    return K * np.linalg.norm(a[:, wp[:, 0]] - b[:, wp[:, 1]], axis=0).mean()


def mcd(audios_ref, audios):
    """Promedio del MCD frase a frase (audios de 16 kHz, mismo orden)."""
    return float(np.mean([mcd_par(feats(r), feats(w)) for r, w in zip(audios_ref, audios)]))


# ----------------------------------------------------------------------------- modelos
def generar(ruta, textos, rate=0.85, device="cuda", token=None, **kw):
    """Sintetiza `textos` con un modelo VITS (carpeta local o id de Hugging Face).
    Semilla fija por frase: el mismo texto da el mismo audio."""
    import torch
    from transformers import AutoTokenizer, VitsModel

    token = token or os.environ.get("HF_TOKEN")
    tok = AutoTokenizer.from_pretrained(ruta, token=token, **kw)
    m = VitsModel.from_pretrained(ruta, token=token, **kw).to(device).eval()
    m.speaking_rate = rate
    sr = m.config.sampling_rate
    out = []
    for t in textos:
        x = tok(t, return_tensors="pt").to(device)
        torch.manual_seed(0)
        with torch.no_grad():
            w = m(**x).waveform[0].cpu().numpy()
        out.append(librosa.resample(w, orig_sr=sr, target_sr=16000) if sr != 16000 else w)
    del m
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def cargar_asr(repo, device="cuda", **kw):
    """Reconocedor de voz. Para el de Meta: cargar_asr("facebook/mms-1b-all", target_lang="quz")."""
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    p = AutoProcessor.from_pretrained(repo, **kw)
    m = Wav2Vec2ForCTC.from_pretrained(repo, ignore_mismatched_sizes=True, **kw).to(device).eval()
    return p, m


def transcribir_con(p, m, w, device="cuda"):
    import torch

    x = p(w, sampling_rate=16000, return_tensors="pt").to(device)
    with torch.no_grad():
        ids = m(**x).logits.argmax(-1)
    return p.decode(ids[0])
