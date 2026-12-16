"""Celda del cuaderno del servidor que genera muestras/comparacion_escuchando.html.
Usa las funciones definidas antes en el cuaderno (generar, cargar_asr, transcribir_con, wer_cer, norm2) y las variables refs, ORIG, test.
Corre con el kernel de evaluación y una GPU libre. Token de Hugging Face: variable TOKEN (nunca escrito en el código)."""
import base64, io, html, soundfile as sf, jiwer
from tqdm.auto import tqdm

M = os.path.expanduser("~/tts_collao/modelos")
COLS = [  # (título de la columna, modelo, velocidad)
    ("Meta base", "facebook/mms-tts-quz", 1.0),
    ("284 audios, 2 voces, 200 ép.", f"{M}/vits-quz-284-200ep", 0.85),
    ("979 audios, 3 voces, 200 ép.", f"{M}/vits-quz-979-200ep", 0.85),
    ("B02, 1 voz, 200 ép. (entregado)", f"{M}/b02-200ep-para-subir", 0.85),
]
HABLANTE = lambda s: "B03" if "pendiente" in str(s) else str(s).replace("hablante_", "")

p1, m1 = cargar_asr("facebook/mms-1b-all", token=TOKEN, target_lang="quz")
SYN, HYP = {}, {}
for t, ruta, v in COLS:
    SYN[t] = generar(ruta, v)
    HYP[t] = [transcribir_con(p1, m1, w) for w in tqdm(SYN[t], desc=t[:25])]
del m1; gc.collect(); torch.cuda.empty_cache()

print("CONTROL (WER total; esperado: Meta 36.7 | 2 voces 47.5 | 3 voces 66.0 | B02 36-38):")
TOT = {}
for t, _, _ in COLS:
    TOT[t] = wer_cer(HYP[t])[0]; print("  %-48s %.1f" % (t, TOT[t]))

def wer1(r, h):
    try:
        return 100 * jiwer.wer(norm2(r), norm2(h))
    except Exception:
        return 100.0

def tag(w):
    buf = io.BytesIO()
    try:
        sf.write(buf, np.asarray(w, dtype="float32"), 16000, format="MP3"); mime = "audio/mpeg"
    except Exception:
        buf = io.BytesIO(); sf.write(buf, np.asarray(w, dtype="float32"), 16000, format="WAV", subtype="PCM_16"); mime = "audio/wav"
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<audio controls preload="none" src="data:{mime};base64,{b64}"></audio>', mime

spk = list(test["speaker_quy"])
filas, mimes = [], set()
for i, r in enumerate(refs):
    a, mm = tag(ORIG[i]); mimes.add(mm)
    celdas = [f"<td>{a}</td>"]
    for t, _, _ in COLS:
        a, mm = tag(SYN[t][i]); mimes.add(mm)
        celdas.append(f'<td><div class="w">WER {wer1(r, HYP[t][i]):.0f} %</div>{a}'
                      f'<div class="h">{html.escape(HYP[t][i])}</div></td>')
    filas.append(f'<tr><td class="f">{html.escape(r)}<div class="s">{HABLANTE(spk[i])}</div></td>' + "".join(celdas) + "</tr>")

cab = "".join(f"<th>{html.escape(t)}<div class='w'>WER total {TOT[t]:.1f} %</div></th>" for t, _, _ in COLS)
HTML = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>TTS quechua Collao: comparación escuchando</title>
<style>
body{{background:#111;color:#ddd;font-family:Arial,sans-serif;margin:16px}}
table{{border-collapse:collapse}} th,td{{border:1px solid #445;padding:6px 8px;vertical-align:top}}
th{{background:#1f3a5f;color:#fff;font-size:13px;position:sticky;top:0}}
td.f{{font-weight:bold;min-width:180px;background:#1b1d1f}} .s{{font-weight:normal;font-size:11px;color:#999}}
.w{{font-size:11px;color:#9ab;font-weight:normal}} .h{{font-size:11px;color:#8a8;max-width:230px}}
audio{{width:230px;height:34px}}
</style></head><body>
<h2>TTS quechua Collao: comparación escuchando (prueba de 84 frases)</h2>
<p>Cada fila es una frase de prueba: la grabación original y lo que produce cada modelo. Debajo de cada audio: el WER de esa frase y,
en verde, lo que el reconocedor de Meta entendió. Una frase tiene pocas palabras: el WER por frase es ruidoso; el total de la columna es el que cuenta.
Etiqueta bajo la frase: hablante de la grabación original (B01, B02, B03). Datos privados: solo para el grupo y el profesor.</p>
<table><tr><th>Frase</th><th>Grabación original</th>{cab}</tr>
{"".join(filas)}
</table></body></html>"""
OUT = os.path.expanduser("~/tts_collao/muestras"); os.makedirs(OUT, exist_ok=True)
RUTA_HTML = f"{OUT}/comparacion_escuchando.html"
open(RUTA_HTML, "w", encoding="utf-8").write(HTML)
print("formatos de audio:", mimes, "| tamaño: %.1f MB" % (os.path.getsize(RUTA_HTML) / 1e6), "|", RUTA_HTML)
