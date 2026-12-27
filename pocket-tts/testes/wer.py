#!/usr/bin/env python3
"""WER (protocolo da casa: faster-whisper small, CPU int8, beam 1, lang='pt')
das frases do Pocket-TTS vs referência — por frase e global, com e sem acentos.
Salva transcrições + timestamps de palavras (S3/S4) pra análise de sotaque."""
import json
import re
import unicodedata

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel


def norm(s, strip_acc=False):
    s = s.lower()
    if strip_acc:
        s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-zà-ÿ0-9 ]", " ", s)
    return s.split()


def wer(ref, hyp):
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    return D[n, m] / max(n, 1)


BASE = "/home/hatch/workspace/github-tools/pocket-tts/testes"
refs = json.load(open(f"{BASE}/frases-pt.json"))
model = WhisperModel("small", device="cpu", compute_type="int8")

out = {}
for voice in ("rafael", "vera"):
    out[voice] = {"frases": []}
    all_ref, all_hyp = [], []
    all_ref_s, all_hyp_s = [], []
    for i, ref_text in enumerate(refs):
        x, sr = sf.read(f"{BASE}/{voice}-s{i + 1}.wav")
        if x.ndim > 1:
            x = x[:, 0]
        if sr != 16000:
            n2 = int(len(x) * 16000 / sr)
            x = np.interp(np.linspace(0, len(x) - 1, n2), np.arange(len(x)), x)
        segs, _ = model.transcribe(x.astype(np.float32), language="pt", beam_size=1,
                                    word_timestamps=True)
        segs = list(segs)
        hyp_text = " ".join(s.text for s in segs)
        words = [{"w": w.word, "ini": round(w.start, 2), "fim": round(w.end, 2)}
                 for s in segs for w in (s.words or [])]
        w_acc = wer(norm(ref_text), norm(hyp_text))
        w_str = wer(norm(ref_text, True), norm(hyp_text, True))
        out[voice]["frases"].append({"frase": i + 1, "ref": ref_text, "hyp": hyp_text,
                                     "wer_acentos": round(w_acc * 100, 2),
                                     "wer_sem_acentos": round(w_str * 100, 2),
                                     "palavras": words})
        all_ref += norm(ref_text); all_hyp += norm(hyp_text)
        all_ref_s += norm(ref_text, True); all_hyp_s += norm(hyp_text, True)
        print(f"{voice} S{i + 1}: WER {w_acc * 100:.2f}% (sem acentos {w_str * 100:.2f}%)")
        print(f"   hyp: {hyp_text}")
    out[voice]["global_acentos"] = round(wer(all_ref, all_hyp) * 100, 2)
    out[voice]["global_sem_acentos"] = round(wer(all_ref_s, all_hyp_s) * 100, 2)
    print(f"{voice} GLOBAL: {out[voice]['global_acentos']}% (sem acentos {out[voice]['global_sem_acentos']}%)")

json.dump(out, open(f"{BASE}/wer-resultados.json", "w"), ensure_ascii=False, indent=1)
print("OK -> wer-resultados.json")
