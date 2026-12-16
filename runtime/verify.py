"""Check synchronized WAVs against the resampled source. This does not assess isolation."""

import argparse
import contextlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from modern import MODES, decode
from split import FS, labels, resampled


def verify(src, out):
    with decode(src) as path:
        return check(path, out)


def check(src, out):
    out = Path(out)
    report = json.loads((out / "report.json").read_text(encoding="utf8"))
    tracks = report["tracks"]
    mode = report["mode"]
    expected = len(MODES[mode][2]) if mode in MODES else len(labels(mode)[0])
    if len(tracks) != expected:
        raise ValueError("Unexpected number of stems")
    with sf.SoundFile(str(src)) as f, contextlib.ExitStack() as stack:
        start = round(report["start_s"] * f.samplerate)
        f.seek(start)
        n = report.get(
            "source_frames",
            min(f.frames - start, round(report["frames"] * f.samplerate / FS)),
        )
        readers = []
        for tr in tracks:
            p = out / tr["file"]
            if p.resolve().parent != out.resolve():
                raise ValueError("Unexpected path")
            r = stack.enter_context(sf.SoundFile(str(p)))
            if (
                r.frames != report["frames"]
                or r.samplerate != FS
                or r.channels != f.channels
            ):
                raise ValueError("Length or format mismatch: " + p.name)
            readers.append(r)
        err = energy = 0.0
        peak = 0.0
        frames = 0
        for x in resampled(f, n):
            total = sum(r.read(len(x), always_2d=True) for r in readers)
            if x.shape != total.shape or not np.isfinite(total).all():
                raise ValueError("Invalid data")
            e = x - total
            frames += len(x)
            err += np.sum(e * e)
            energy += np.sum(x.astype("d") ** 2)
            peak = max(peak, float(np.max(abs(e), initial=0)))
        if frames != report["frames"]:
            raise ValueError("Unexpected output duration")
        return dict(
            files=len(readers),
            frames=frames,
            peak_error=peak,
            relative_error_db=round(10 * math.log10(max(err, 1e-24) / energy), 2)
            if energy
            else None,
            clipped_samples=sum(t["clipped"] for t in tracks),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    a = p.parse_args()
    print(json.dumps(verify(a.input, a.output), indent=2))
