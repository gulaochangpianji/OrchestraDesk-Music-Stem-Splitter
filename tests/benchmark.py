"""Three isolated-reference checks, run from repository root with optional FluidSynth."""

import math
import sys
from pathlib import Path

import numpy as np
from fixture import fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from modern import EXTRA, HERE, Network, score_plus, stft
from split import load_models


def sdr(pred, target):
    return 10 * math.log10(
        np.mean(target.astype(float) ** 2)
        / max(1e-15, np.mean((target - pred).astype(float) ** 2))
    )


def main():
    net = Network(HERE / "models", EXTRA)
    net.options = (65, 50, True)
    net.orch = load_models(HERE / "models")
    print("case / wide protection / synth SDR / piano SDR / strings SDR (dB)")
    for i in range(3):
        y = fixture(i)
        start = 40 * 512
        x = np.pad(
            y.sum(0), ((start, 608 * 512 - start - y.shape[1]), (0, 0)), mode="reflect"
        )
        spec = stft(x, 2048, 512)
        masks = net.predict(spec, lambda _: None)
        for protect in (False, True):
            net.wide_strings = protect
            a = score_plus(x, spec, masks, net, "deep")[:, start : start + y.shape[1]]
            assert a.shape == (17, *y[0].shape) and np.isfinite(a).all()
            pred = (a[:3].sum(0), a[6], a[3])
            print(
                i, protect, *[round(sdr(p, r), 2) for p, r in zip(pred, y)], flush=True
            )


if __name__ == "__main__":
    main()
