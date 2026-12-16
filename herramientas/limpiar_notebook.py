"""Quita los reproductores de audio de las salidas de un cuaderno (los audios son voces
privadas) y avisa si encuentra algo con forma de token de Hugging Face.

Uso:  python3 limpiar_notebook.py entrada.ipynb salida.ipynb
"""
import json
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
raw = open(src, encoding="utf-8").read()
if re.search(r"hf_[A-Za-z0-9]{20,}", raw):
    sys.exit("ALTO: hay algo con forma de token de Hugging Face. Quítalo antes de compartir.")
nb = json.loads(raw)
quitados = 0
for c in nb["cells"]:
    if c.get("cell_type") != "code":
        continue
    nuevo = []
    for o in c.get("outputs", []):
        d = o.get("data", {})
        h = d.get("text/html", "")
        h = "".join(h) if isinstance(h, list) else h
        if any(k.startswith("audio/") for k in d) or "<audio" in h:
            quitados += 1
            continue
        nuevo.append(o)
    c["outputs"] = nuevo
json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("audios quitados:", quitados)
