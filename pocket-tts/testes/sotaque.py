#!/usr/bin/env python3
"""(1) WER ajustado: normaliza dígitos da hipótese pras palavras da referência
(1999 -> 'mil novecentos e noventa e nove' etc.) — mede dicção, não formato.
(2) Análise acústica indicativa de sotaque: vogais átonas finais/alvos onde
pt-BR e pt-PT divergem ('noite' S3, 'sempre' S3, 'de' S4): duração, RMS
relativo e estimativa de F1/F2 por envelope espectral (FFT suavizada).
pt-BR: [i] cheio (F2 alto ~2300 Hz), sem redução. pt-PT: [ɨ] reduzido
(F2 ~1400 Hz), curto e fraco."""
import json
import re
import unicodedata

import numpy as np
import soundfile as sf

BASE = "/home/hatch/workspace/github-tools/pocket-tts/testes"
res = json.load(open(f"{BASE}/wer-resultados.json"))

MAPA = {"1999": "mil novecentos e noventa e nove", "25": "vinte e cinco",
        "350": "trezentos e cinquenta", "r": "reais"}


def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-zà-ÿ0-9 ]", " ", s)
    toks = []
    for t in s.split():
        toks += MAPA.get(t, t).split()
    return toks


def wer(ref, hyp):
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    return D[n, m] / max(n, 1)


print("=== WER AJUSTADO (dígitos->palavras) ===")
ajust = {}
for voice in ("rafael", "vera"):
    er = tot = 0
    for f in res[voice]["frases"]:
        r, h = norm(f["ref"]), norm(f["hyp"])
        e = wer(r, h) * len(r)
        er += e
        tot += len(r)
    ajust[voice] = round(100 * er / tot, 2)
    print(f"{voice}: {ajust[voice]}%  (protocolo bruto: {res[voice]['global_acentos']}%)")


def envelope_f1f2(seg, sr):
    """Estima F1/F2 pelo envelope espectral (média móvel ~150 Hz) do trecho."""
    if len(seg) < 512:
        return None
    seg = seg * np.hanning(len(seg))
    N = 1 << 15
    S = np.abs(np.fft.rfft(seg, n=N))
    freqs = np.fft.rfftfreq(N, 1 / sr)
    k = max(1, int(150 / (sr / N)))
    env = np.convolve(S, np.ones(k) / k, mode="same")

    def peak(lo, hi):
        m = (freqs >= lo) & (freqs <= hi)
        i = np.argmax(env[m])
        return float(freqs[m][i])

    return round(peak(200, 650)), round(peak(850, 2900))


def trecho(x, sr, ini, fim, frac_ini):
    a = int((ini + (fim - ini) * frac_ini) * sr)
    b = int(fim * sr)
    return x[a:b]


print("\n=== ACÚSTICA — alvos de redução vocálica ===")
alvos = [  # (frase, palavra-alvo, fração inicial do trecho vogal)
    (3, "noite", 0.45), (3, "sempre", 0.45), (4, "de", 0.35),
]
for voice in ("rafael", "vera"):
    print(f"-- {voice} --")
    for nfrase, alvo, frac in alvos:
        f = res[voice]["frases"][nfrase - 1]
        w = next((w for w in f["palavras"] if w["w"].strip(" .,-").lower() == alvo), None)
        if w is None:
            print(f"  S{nfrase} '{alvo}': timestamp não encontrado")
            continue
        x, sr = sf.read(f"{BASE}/{voice}-s{nfrase}.wav")
        if x.ndim > 1:
            x = x[:, 0]
        seg = trecho(x, sr, w["ini"], w["fim"], frac)
        dur_v = len(seg) / sr
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        rms_full = float(np.sqrt(np.mean(x ** 2)))
        ff = envelope_f1f2(seg, sr)
        print(f"  S{nfrase} '{alvo}': vogal ~{dur_v * 1000:.0f} ms, RMS relativo "
              f"{rms / rms_full:.2f}, F1/F2 estimados {ff} Hz")
print("\nReferência fonética: [i] cheio (pt-BR) F1~300/F2~2300; [ɨ] reduzido (pt-PT) F1~420/F2~1400, curto e fraco.")
