"""Small offline checks. No model downloads."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from modern import EXTRA, block, generate, istft, stft


class Fake:
    options = (65, 50, False)
    ensemble = True

    def predict(self, s, notify):
        return {k: np.full_like(s, 0.03 if k != "synth" else 0.39) for k in EXTRA}


class Core(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(17).normal(0, 0.03, (23552, 2)).astype("f")

    def test_roundtrip(self):
        z = istft(stft(self.x, 2048, 512), 2048, 512, len(self.x))
        np.testing.assert_allclose(self.x, z, atol=2e-7)

    def test_agreement(self):
        x = self.x
        for v in [x, x[:, ::-1], np.zeros_like(x)]:
            detailed = block(v, Fake(), "deep", lambda p: None)
            single = block(v, Fake(), "expand", lambda p: None)
            self.assertEqual(detailed.shape, (17, len(x), 2))
            self.assertTrue(np.isfinite(detailed).all())
            np.testing.assert_allclose(detailed[:3].sum(0), single[0], atol=1e-6)

    def test_chunk_boundary(self):
        import io

        import soundfile as sf

        for n in (1, 528 * 512, 528 * 512 + 1, 609 * 512, 44100 * 13):
            buf = io.BytesIO()
            sf.write(buf, np.zeros(n, "f"), 44100, format="WAV")
            buf.seek(0)
            with sf.SoundFile(buf) as f:
                chunks = generate(f, n, Fake(), "synth", lambda _: None)
                self.assertEqual(sum(len(x) for x, _ in chunks), n)


if __name__ == "__main__":
    unittest.main()
