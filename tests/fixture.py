"""Deterministic miniature arrangements for leakage tests (optional FluidSynth)."""

import os

import fluidsynth
import numpy as np

RATE = 44100


def render(program, notes):
    fs = fluidsynth.Synth(samplerate=float(RATE), gain=0.5)
    try:
        sfid = fs.sfload(
            os.environ.get("SOUNDFONT", "/usr/share/sounds/sf2/TimGM6mb.sf2")
        )
        if sfid < 0:
            raise RuntimeError("Set SOUNDFONT to a GM soundfont")
        fs.program_select(0, sfid, 0, program)
        chunks = []
        for chord in notes:
            for note in chord:
                fs.noteon(0, note, 95)
            chunks.append(fs.get_samples(19100))
            for note in chord:
                fs.noteoff(0, note)
            chunks.append(fs.get_samples(2950))
        x = np.concatenate(chunks).reshape(-1, 2).astype("f")
        return x * 0.045 / np.sqrt(np.mean(x**2))
    finally:
        fs.delete()


def fixture(i):
    chords = [(48, 55, 63), (44, 51, 60), (46, 53, 62)] * 2
    arp = [(n,) for c in chords for n in (c[0] + 12, c[-1] + 12)]
    slow = [c if j % 2 == 0 else () for c in chords for j in range(2)]
    synth = render([89, 81, 98][i], [sum(([c, c] for c in chords), []), arp, slow][i])
    piano = render(0, [tuple(n + 12 for n in c) for c in slow])
    strings = render(48, [(n[0] + 7,) for n in arp[::-1]])
    return np.stack([synth, piano, strings])
