#!/usr/bin/env python3
"""Gera as frases de teste do Pocket-TTS com UMA voz (um processo por voz).

Uso: gen.py <config.yaml> <voz.safetensors> <prefixo-saida> <frases.json>
Imprime JSON com tempos (carga, geração por frase, duração, RTF).
"""
import json
import resource
import sys
import time

import soundfile as sf
from pocket_tts import TTSModel

cfg, voice, outprefix, frases_path = sys.argv[1:5]
sentences = json.load(open(frases_path))

t0 = time.time()
model = TTSModel.load_model(config=cfg)
t_load = time.time() - t0

t0 = time.time()
state = model.get_state_for_audio_prompt(voice)
t_state = time.time() - t0

results = []
for i, text in enumerate(sentences):
    t = time.time()
    audio = model.generate_audio(state, text)
    gen = time.time() - t
    dur = audio.shape[-1] / model.sample_rate
    path = f"{outprefix}-s{i + 1}.wav"
    sf.write(path, audio.numpy().squeeze(), model.sample_rate)
    results.append(
        {"frase": i + 1, "gen_s": round(gen, 2), "dur_s": round(dur, 2),
         "rtf": round(gen / dur, 3), "arquivo": path}
    )
    print(f"frase {i + 1}: gen {gen:.2f}s dur {dur:.2f}s rtf {gen / dur:.3f}", flush=True)

peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(json.dumps({"carga_modelo_s": round(t_load, 2), "carga_voz_s": round(t_state, 2),
                  "sample_rate": model.sample_rate, "pico_ram_mb": round(peak_mb, 1),
                  "resultados": results}, indent=1))
